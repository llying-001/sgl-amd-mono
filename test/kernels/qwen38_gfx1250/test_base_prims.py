# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next gfx1250 base library: wave32 reductions, the block reductions
across the 16 waves, the accumulator exchange, the launch tables and the residual
sources, on one MI455 through the stage harness.

* wave sum / max / inclusive scan, the 16-lane half reduce, ``block_sums`` /
  ``block_maxs`` / ``block_excl_scan``: against host models (the sums bit-exact in the
  documented order);
* ``store_acc`` / ``red_rows``: a synthetic accumulator of every wave read back in
  the WMMA C layout (D[M = v + 8 (lane // 16)][N = lane % 16]);
* ``load_tables``: the per-request tables in the LDS tail;
* ``src_rstd`` / ``h_quads`` / ``hn_value``: the RMS-norm rstd from the producers'
  sum-of-squares partials for a global, a mailbox and an embedding source.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.version.hip
        and "gfx125" in torch.cuda.get_device_properties(0).gcnArchName
    ),
    reason="needs a gfx1250 GPU",
)

G, THREADS, WAVE, WAVES = 256, 512, 32, 16
HIDDEN, HC_DIM = 2560, 10240


def _key(S=4, **kw):
    from sgl_amd_mono.qwen38_flash_next.gfx1250.config import MonoBuild

    kw.setdefault("plan", "gdn")
    return MonoBuild(nreq=S // 4 if S >= 4 else 1, ntok=4 if S >= 4 else S, **kw)


def build_reductions():
    """CTA b, thread t: x = in[b][t] (f32) and k = kin[b][t] (i32) ->
    out[b][t][0..7] = wave sum, wave max, half sum, block sum, block max,
    (int) wave scan, block exclusive scan, block total."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr import range_constexpr
    from flydsl.expr.typing import T

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.base import rsrc
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    @flyc.jit
    def body(c):
        i = c.bid * THREADS + c.tid
        x = fx.Float32(
            bo.buffer_load(rsrc(c.gptr(LY.G_TEST0)), i, vec_width=1, dtype=T.f32)
        )
        k = fx.Int32(
            bo.buffer_load(rsrc(c.gptr(LY.G_TEST1)), i, vec_width=1, dtype=T.i32)
        )
        ws, wm, hs = c.wave_sum(x), c.wave_max(x), c.half_red(x)
        bs = c.block_sums([x, x * 2.0])
        bm = c.block_maxs([x])
        sc = c.wave_incl_scan(k)
        ex, tot = c.block_excl_scan(k)
        out = rsrc(c.gptr(LY.G_TEST2), G * THREADS * 8 * 4)
        vals = [v.bitcast(fx.Int32) for v in (ws, wm, hs, bs[0], bm[0])] + [sc, ex, tot]
        for j in range_constexpr(8):
            bo.buffer_store(fx.Int32(vals[j]), out, i * 8 + j)

    return build_stage_kernel(_key(), body, name="reductions")


def build_acc(S: int):
    """Every lane's accumulator element v of column tile ct, tile 1 := a code of
    (wave, lane, v, ct); thread (r, t) then reads D[r][t] of each wave through
    ``red_rows`` and CTA 5 stores them."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr import range_constexpr

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.base import rsrc
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    @flyc.jit
    def body(c):
        nct = c.NCT
        acc = []
        for ct in range_constexpr(nct):
            code = fx.Float32((c.wave * 64 + c.lane) * 16 + ct * 8)
            acc.append(
                fx.Vector.from_elements([code + float(v) for v in range(8)], fx.Float32)
            )
        c.store_acc(acc, 1)
        c.barrier()
        out = rsrc(c.gptr(LY.G_TEST0), 16 * 32 * WAVES * 4)
        r = c.tid % 16
        t = c.tid // 16
        if c.bid == 5:
            for w in range_constexpr(WAVES):
                v = c.red_rows(w, 1, r, fx.min(t, c.S - 1), 1)
                if t < c.S:
                    bo.buffer_store(v, out, (c.tid * WAVES + w))
            # and a sum over waves 4..7 (traced first wave)
            v = c.red_rows(c.wave % 4 + 4 - c.wave % 4, 4, r, fx.min(t, c.S - 1), 1)
            if t < c.S:
                bo.buffer_store(v, rsrc(c.gptr(LY.G_TEST1), THREADS * 4), c.tid)

    return build_stage_kernel(_key(S), body, name="acc")


def build_tables(R: int, seq_p0: int, prelude: int):
    """The launch prologue; CTA 9 copies the LDS tail tables out."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.base import rsrc
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    key = _key(4 * R, seq_p0=bool(seq_p0), prelude=bool(prelude), pos_stride=4 * R + 3, map_i64=True,
               first_src="embed" if prelude else "global")  # fmt: skip

    @flyc.jit
    def body(c):
        M = c.M
        n = M.WORDS - M.SL_PFX
        if c.bid == 9:
            if c.tid < n:
                bo.buffer_store(
                    fx.ptr_load(c.xi + (M.SL_PFX + c.tid)),
                    rsrc(c.gptr(LY.G_TEST0), n * 4),
                    c.tid,
                )

    return build_stage_kernel(
        key, body, name=f"tables_r{R}_{seq_p0}{prelude}", prologue=True
    )


def build_rstd(S: int, kind: str):
    """``src_rstd`` of a "global" / "mb" / "embed" residual source into LDS, then every
    CTA normalizes its share of H (``h_quads`` + ``hn_value``) -> bf16 pairs of ``h1``;
    CTA 0 stores the rstd table."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr import range_constexpr

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.base import (
        h_quads,
        hn_value,
        rsrc,
        src_rstd,
    )
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    key = _key(
        S, prelude=kind == "embed", first_src="embed" if kind == "embed" else "global"
    )

    def source(c):
        if kind == "global":
            return ("global", c.h_in, "global", c.gptr(LY.G_HIN_SSQ), LY.NPART)
        if kind == "mb":
            return ("mb", c.mb(0, "h2"), "mb", c.mb(0, "h2ssq"), LY.NPART)
        return ("embed", c.gptr(LY.G_EMBED_W))

    @flyc.jit
    def body(c):
        src = source(c)
        rstd = c.M.OUTS
        src_rstd(c, src, rstd)
        c.fresh()
        # quads of H: CTA b takes quads [b * 10, b * 10 + 10) of every row
        nq = HC_DIM // 4 // G
        for i in range_constexpr((c.S * nq + THREADS - 1) // THREADS):
            j = c.tid + i * THREADS
            if j < c.S * nq:
                t = j // nq
                q = c.bid * nq + j % nq
                hv = h_quads(c, src, [(t, q)])[0]
                o = [
                    hn_value(c, rstd, t, q * 4 + e, hv[e], fx.Float32(0.5))
                    for e in range(4)
                ]
                c.put_bf(c.mb(0, "h1"), t * (HC_DIM // 2) + q * 2, o[0], o[1])
                c.put_bf(c.mb(0, "h1"), t * (HC_DIM // 2) + q * 2 + 1, o[2], o[3])
        if c.bid == 0:
            if c.tid < 4 * c.S:
                bo.buffer_store(
                    fx.ptr_load(c.xs + (rstd + c.tid)),
                    rsrc(c.gptr(LY.G_TEST0), 4 * c.S * 4),
                    c.tid,
                )

    return build_stage_kernel(key, body, name=f"rstd_{kind}", prologue=kind == "embed")


# ---------------------------------------------------------------- tests
def _host(key=None, **kw):
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import StageHost

    return StageHost(key or _key(), **kw)


def test_wave_and_block_reductions():
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    host = _host()
    g = torch.Generator().manual_seed(1)
    x = torch.randn(G, THREADS, generator=g).cuda()
    k = torch.randint(0, 5, (G, THREADS), generator=g, dtype=torch.int32).cuda()
    out = torch.zeros(G, THREADS, 8, dtype=torch.int32, device="cuda")
    for slot, t in ((LY.G_TEST0, x), (LY.G_TEST1, k), (LY.G_TEST2, out)):
        host.set_ptr(host.n_layers, slot, t)
    host.run(build_reductions())
    f = out[..., :5].contiguous().view(torch.float32)
    xw = x.view(G, WAVES, WAVE)

    def butterfly(v, offs):  # v [..., n]: the kernel's xor-butterfly order
        idx = torch.arange(v.shape[-1], device=v.device)
        for o in offs:
            v = v + v[..., idx ^ o]
        return v

    wsum = butterfly(xw, (16, 8, 4, 2, 1))
    assert torch.equal(f[..., 0].view(G, WAVES, WAVE), wsum)
    assert torch.equal(
        f[..., 1].view(G, WAVES, WAVE), xw.amax(-1, keepdim=True).expand_as(xw)
    )
    half = butterfly(x.view(G, WAVES, 2, 16), (8, 4, 2, 1))
    assert torch.equal(f[..., 2].view(G, WAVES, 2, 16), half)
    # block sum: the 16 wave sums added in wave order
    tot = wsum[:, 0, 0].clone()
    for w in range(1, WAVES):
        tot = tot + wsum[:, w, 0]
    assert torch.equal(f[..., 3], tot.view(G, 1).expand(G, THREADS))
    assert torch.equal(f[..., 4], x.amax(-1, keepdim=True).expand(G, THREADS))
    kw = k.view(G, WAVES, WAVE)
    assert torch.equal(out[..., 5].view(G, WAVES, WAVE), kw.cumsum(-1).to(torch.int32))
    assert torch.equal(out[..., 6], (k.cumsum(-1) - k).to(torch.int32))
    assert torch.equal(
        out[..., 7], k.sum(-1, keepdim=True).expand(G, THREADS).to(torch.int32)
    )


@pytest.mark.parametrize("S", [4, 16, 32])
def test_accumulator_exchange_is_the_wmma_c_layout(S):
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    host = _host(_key(S))
    out = torch.zeros(32, 16, WAVES, device="cuda")  # [t][r][wave]
    out2 = torch.zeros(32, 16, device="cuda")
    host.set_ptr(host.n_layers, LY.G_TEST0, out)
    host.set_ptr(host.n_layers, LY.G_TEST1, out2)
    host.run(build_acc(S))
    for t in range(S):
        for r in range(16):
            lane, ct, v = 16 * (r // 8) + t % 16, t // 16, r % 8
            want = torch.tensor(
                [(w * 64 + lane) * 16 + ct * 8 + v for w in range(WAVES)],
                dtype=torch.float32,
            )
            assert torch.equal(out[t, r].cpu(), want), (t, r)
            assert float(out2[t, r]) == float(want[4:8].sum()), (t, r)


@pytest.mark.parametrize("R,seq_p0,prelude", [(1, 0, 0), (2, 1, 1), (8, 1, 0)])
def test_launch_tables(R, seq_p0, prelude):
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    S, L = 4 * R, 4
    launch = build_tables(R, seq_p0, prelude)
    key = _key(S, seq_p0=bool(seq_p0), prelude=bool(prelude), pos_stride=S + 3, map_i64=True,
               first_src="embed" if prelude else "global")  # fmt: skip
    host = _host(key)
    m = LY.lds_map(S)
    g = torch.Generator().manual_seed(R)
    pos = torch.randint(0, 100000, (3, S + 3), generator=g).cuda()  # int64 [3][stride]
    req = torch.randperm(64, generator=g)[:R].cuda()  # int64 request pool indices
    mamba = torch.randint(1, 1000, (64,), generator=g).cuda()  # int64 map
    seq = torch.randint(5000, 90000, (R,), generator=g).cuda()
    ids = torch.randint(0, 248320, (S,), generator=g).cuda()
    n = m.WORDS - m.SL_PFX
    out = torch.zeros(n, dtype=torch.int32, device="cuda")
    gi = host.n_layers
    for slot, t in ((LY.G_POS, pos), (LY.G_REQ, req), (LY.G_MAMBA_MAP, mamba), (LY.G_SEQ, seq),
                    (LY.G_INPUT_IDS, ids), (LY.G_TEST0, out)):  # fmt: skip
        host.set_ptr(gi, slot, t)
    host.run(launch)
    o = out.cpu()

    def tab(name, count):
        a = getattr(m, name) - m.SL_PFX
        return o[a : a + count].tolist()

    assert tab("POS3", 3 * S) == pos[:, :S].reshape(-1).tolist()
    assert tab("RQ_REQ", R) == req.tolist()
    assert tab("RQ_MS", R) == mamba[req].tolist()
    p0 = seq.tolist() if seq_p0 else pos[0, ::L][:R].tolist()
    assert tab("RQ_P0", R) == p0
    pfx, acc = [], 0
    for r in range(R):
        pfx.append(acc)
        acc += ((p0[r] + L) // 4 + 15) // 16
    assert tab("SC_PFX", R + 1) == pfx + [acc]
    pfx, acc = [], 0
    for t in range(S):
        pfx.append(acc)
        acc += max(
            ((p0[t // L] + t % L + 1) // 4 + LY.SEG_BLOCKS - 1) // LY.SEG_BLOCKS, 1
        )
    assert tab("SL_PFX", S + 1) == pfx + [acc]
    if prelude:
        assert tab("EMB_TOK", S) == ids.tolist()


@pytest.mark.parametrize("kind", ["global", "mb", "embed"])
@pytest.mark.parametrize("S", [4, 32])
def test_residual_sources_and_rstd(S, kind):
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    launch = build_rstd(S, kind)
    key = _key(
        S, prelude=kind == "embed", first_src="embed" if kind == "embed" else "global"
    )
    host = _host(key)
    gi = host.n_layers
    g = torch.Generator().manual_seed(S)
    rstd_out = torch.zeros(S, 4, device="cuda")
    host.set_ptr(gi, LY.G_TEST0, rstd_out)
    if kind == "embed":
        emb = (torch.randn(1000, HIDDEN, generator=g) * 0.7).to(torch.bfloat16).cuda()
        ids = torch.randint(0, 1000, (S,), generator=g).cuda()
        pos = torch.zeros(3, S, dtype=torch.int64, device="cuda")
        zero = torch.zeros(64, dtype=torch.int64, device="cuda")
        for slot, t in ((LY.G_EMBED_W, emb), (LY.G_INPUT_IDS, ids), (LY.G_POS, pos), (LY.G_REQ, zero),
                        (LY.G_MAMBA_MAP, zero), (LY.G_SEQ, zero)):  # fmt: skip
            host.set_ptr(gi, slot, t)
        h = emb[ids].repeat(1, 4)
    else:
        h = (
            (torch.randn(S, HC_DIM, generator=g) * torch.logspace(-1, 1, S).view(-1, 1))
            .to(torch.bfloat16)
            .cuda()
        )
        # the producers' sum-of-squares partials: one per 16-element group of a branch
        ssq = h.float().view(S, 4, LY.NPART, 16).pow(2).sum(-1).contiguous()
        if kind == "global":
            host.h_in.copy_(h)
            host.set_ptr(gi, LY.G_HIN_SSQ, ssq)
        else:
            host.publish(0, "h2", h)
            host.publish(0, "h2ssq", ssq)
    host.run(launch)
    assert host.error_words() == [0, 0, 0]
    ms = h.float().view(S, 4, HIDDEN).pow(2).mean(-1)
    ref = (ms.double() + 1e-6).rsqrt()
    rel = ((rstd_out.double() - ref).abs() / ref).max()
    assert float(rel) < 1e-5, float(rel)
    got = host.read(0, "h1", S * HC_DIM // 2).view(S, HC_DIM)
    want = (h.float() * rstd_out.repeat_interleave(HIDDEN, 1) * 1.5).to(torch.bfloat16)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
