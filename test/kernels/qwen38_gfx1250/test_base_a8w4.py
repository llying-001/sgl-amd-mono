# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next gfx1250 base library: the A8W4 MoE unit and the MXFP8
activation quantization on one MI455.

* ``stage_mx8``: MXFP8 codes and E8M0 block scales bit-identical to aiter's MoE rule
  (``emit_mx_e8m0_scale(RoundUp, FP8_E4M3)`` + RNE codes, what
  ``moe_fused_quant_preshuffle_*_fp8`` computes);
* ``unit_a8w4`` + ``mma_units``: FP8 activations x MXFP4 weights in SGLang's gfx1250
  A8W4 layout (GUGU rows, 16 x 16 byte-tile shuffle, n32k4 scales, intermediate 768),
  gate/up (K = 2560) and down (K = 768) tiles of an expert, bit-identical (bf16) to
  aiter's ``flydsl_batched_gemm_a8w4_v2`` and within the WMMA truncation of the
  dequantized float64 product;
* a per-column ``coef`` (the down projection's route weights);
* S = 4, 8, 16, 32, eager and under CUDA graph replay.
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

G, THREADS, WAVES = 256, 512, 16
WIDTHS = [4, 8, 16, 32]
INTER, INTER_PAD, HIDDEN = 640, 768, 2560
INV_448_BITS = 0x3B124925
# which: (K, rows of the matrix, real K chunks)
SHAPES = {"gate_up": (2560, 1536, 20), "down": (768, 2560, 5)}
DEPTH = 8  # K chunks of a wave in flight (a chunk of a super-row: 16 VGPRs + a scale)


def _key(S):
    from sgl_amd_mono.qwen38_flash_next.gfx1250.config import MonoBuild

    return MonoBuild(plan="gdn", nreq=S // 4, ntok=4)


def build_a8w4(which: str, S: int, coef: int = 0, KS: int = 1):
    """x (bf16 [S][K], mailbox ``a.mixx`` / ``kvnew`` used as a K = 2560 / 768 source)
    -> ``stage_mx8`` -> every group of ``KS`` waves one super-row (32 rows) of the
    expert matrix at P_GU / P_GU_S (``unit_a8w4``, a wave chaining its K chunks in K
    order with ``DEPTH`` chunks in flight) -> f32 pairs of ``part`` [S][rows]. With
    ``KS`` > 1 the waves of a super-row relay the accumulator: wave p chains K part p
    from what wave p - 1 left in the exchange slot (``c.load_acc``), so the result
    has the bits of one wave chaining the whole K while every wave holds its K part
    in flight from the start. CTA 0 dumps the codes and scales to G_TEST0 / G_TEST1.
    ``coef`` (KS = 1): a per-row weight from G_TEST2 (f32 [S]) scales the result: 1
    the chained sum once (``acc_axpy``), 2 every unit's own product (a unit ``coef``)."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr import const_expr, range_constexpr

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.base import (
        acc_axpy,
        bcol8,
        mma_units,
        pin,
        rsrc,
        stage_mx8,
        tile_base,
        unit_a8w4,
    )
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    K, ROWS, NCH = SHAPES[which]
    SRC = "a.mixx" if K == HIDDEN else "kvnew"
    NG, CPW = WAVES // KS, NCH // KS
    stride = LY.act_stride8(K)
    nsr = ROWS // 32
    depth = min(DEPTH, CPW)
    assert KS == 1 or not coef

    @flyc.jit
    def relay_phase(c, active, prev, head, unit, nct):
        """The waves of one K part (``active``, wave-uniform) chain their chunks, from
        zero or from the accumulators of wave ``prev``, and leave theirs in the
        exchange slots of the two tiles."""
        if active:
            if const_expr(prev is None):
                acc = c.zero_acc(2 * nct)
            else:
                acc = c.load_acc(prev, 0, nct) + c.load_acc(prev, 1, nct)
            window = dict(enumerate(head))
            for j in range_constexpr(CPW):
                acc = mma_units(c, acc, [window.pop(j)], nct)
                if const_expr(j + depth < CPW):
                    pin(acc)
                    window[j + depth] = unit(j + depth)
            for t in range_constexpr(2):
                c.store_acc(acc[t * nct : (t + 1) * nct], t, nct)

    @flyc.jit
    def body(c):
        M, nct = c.M, c.NCT
        act, sc = (
            M.ACT,
            M.ACT + c.S * stride,
        )  # codes, then the scale dwords [K / 128][32]
        x = c.mb(0, SRC)
        part, grp = c.wave % KS, c.wave // KS
        sr = c.bid * NG + grp
        live = sr < nsr
        r_w = c.rsrc_if(c.ptr(0, LY.P_GU), live, ROWS * K // 2)
        r_s = c.rsrc_if(c.ptr(0, LY.P_GU_S), live, nsr * K)
        srl = live.select(sr, fx.Int32(0))
        # the wave's weights and scales in flight before the activation is staged
        base = {t: tile_base(c, "a8w4", srl, K, part * CPW, t) for t in (0, 1)}
        base["s"] = tile_base(c, "a8w4s", srl, K, part * CPW)
        cf = None
        if const_expr(coef):
            r_c = rsrc(c.gptr(LY.G_TEST2), c.S * 4)
            cfs = [
                fx.Float32(
                    bo.buffer_load(r_c, c.tcol(ct), vec_width=1, dtype=fx.Float32)
                )
                for ct in range(nct)
            ]
            cf = lambda ct: cfs[ct]  # noqa: E731

        def unit(j):
            return unit_a8w4(
                c, r_w, r_s, None, j, K,
                bcol8(c, act, stride, (part * CPW + j) * 128),
                sc + (part * CPW + j) * 32 + c.lane,
                coef=cf if coef == 2 else None, base=base,
            )  # fmt: skip

        head = [unit(j) for j in range(depth)]
        stage_mx8(c, x, K, act, stride, sc)
        if const_expr(KS == 1):
            window = dict(enumerate(head))
            acc = c.zero_acc(2 * nct)
            for j in range_constexpr(CPW):
                acc = mma_units(c, acc, [window.pop(j)], nct)
                if const_expr(j + depth < CPW):
                    pin(
                        acc
                    )  # this WMMA before the next chunk's loads: a rolling window
                    window[j + depth] = unit(j + depth)
            if const_expr(coef == 1):
                acc = acc_axpy(c, c.zero_acc(2 * nct), acc, cf, nct)
            for t in range_constexpr(2):
                c.store_acc(acc[t * nct : (t + 1) * nct], t, nct)
            c.barrier()
        else:
            for ph in range_constexpr(KS):
                relay_phase(
                    c,
                    live & (part == ph),
                    None if ph == 0 else c.wave - 1,
                    head,
                    unit,
                    nct,
                )
                c.barrier()
        out = c.mb(0, "part")
        tpt = THREADS // NG
        q = c.tid % tpt
        for p0 in range_constexpr(0, 32 * c.S, tpt):
            qq = q + p0  # (batch row, tile, row)
            if (qq < 32 * c.S) & live:
                tk = qq // 32
                r = qq % 32
                # the last wave of the super-row holds the whole chain
                v = c.red_rows(grp * KS + KS - 1, 1, r % 16, tk, r // 16, nct)
                c.put(out, tk * ROWS + sr * 32 + r, v)
        c.fresh()
        if c.bid == 0:
            words = c.S * (K // 4)
            o0 = rsrc(c.gptr(LY.G_TEST0), words * 4)
            for i in range_constexpr((words + THREADS - 1) // THREADS):
                w = fx.min(c.tid + i * THREADS, words - 1)
                v = fx.ptr_load(c.xi + (act + (w // (K // 4)) * stride + w % (K // 4)))
                if c.tid + i * THREADS < words:
                    bo.buffer_store(v, o0, w)
            nsc = (K // 128) * 32
            o1 = rsrc(c.gptr(LY.G_TEST1), nsc * 4)
            for i in range_constexpr((nsc + THREADS - 1) // THREADS):
                w = c.tid + i * THREADS
                if (w < nsc) & ((w % 32) < c.S):
                    bo.buffer_store(fx.ptr_load(c.xi + (sc + w)), o1, w)

    return build_stage_kernel(_key(S), body, name=f"a8w4_{which}_c{coef}_ks{KS}")


# ---------------------------------------------------------------- host references
FP4_TABLE = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ]
)


def _fp4_values(packed):
    p = packed.to(torch.int64)
    return torch.stack([FP4_TABLE[p & 0xF], FP4_TABLE[p >> 4]], -1).flatten(-2)


def _dequant(packed, scales):
    """[N, K / 2] packed MXFP4, [N, K / 32] E8M0 -> float64 [N, K]."""
    return _fp4_values(packed).double() * torch.exp2(
        scales.double() - 127.0
    ).repeat_interleave(32, -1)


def mx8_quant_ref(x):
    """aiter's MoE activation rule on the host: bf16 [S, K] -> (codes uint8 [S, K],
    E8M0 uint8 [S, K / 32])."""
    S, K = x.shape
    xb = x.float().view(S, K // 32, 32)
    amax = xb.abs().amax(-1)
    inv = torch.tensor([INV_448_BITS], dtype=torch.int32).view(torch.float32)
    wb = (amax * inv).view(torch.int32)
    e = (((wb >> 23) & 0xFF) + ((wb & 0x7FFFFF) != 0).to(torch.int32)).clamp(0, 254)
    f = ((254 - e) << 23).view(torch.float32)
    q = (xb * f.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.view(torch.uint8).view(S, K), e.to(torch.uint8)


def _expert(which, seed):
    """A random expert matrix as the checkpoint stores it (packed MXFP4 + E8M0) and
    as SGLang keeps it on gfx1250 (padded, GUGU, shuffled, n32k4 scales)."""
    from sglang.srt.layers.quantization.quark.schemes import quark_w4a4_mxfp4_moe as q4

    assert q4._is_gfx1250 and q4._use_aiter_moe_layout, (
        "SGLang did not take its gfx1250 aiter branch"
    )
    g = torch.Generator().manual_seed(seed)
    if which == "gate_up":
        w = torch.zeros(1, 2 * INTER_PAD, HIDDEN // 2, dtype=torch.uint8)
        s = torch.zeros(1, 2 * INTER_PAD, HIDDEN // 32, dtype=torch.uint8)
        for r0 in (0, INTER_PAD):  # gate rows, then up rows; the pad rows stay zero
            w[0, r0 : r0 + INTER] = torch.randint(
                0, 256, (INTER, HIDDEN // 2), generator=g, dtype=torch.uint8
            )
            s[0, r0 : r0 + INTER] = torch.randint(
                118, 126, (INTER, HIDDEN // 32), generator=g, dtype=torch.uint8
            )
        shuf = torch.as_tensor(
            q4.moe_shuffle_weight(w.clone(), is_guinterleave=True, gate_up=True)
        )
        ssh = q4.moe_shuffle_scale(
            s.clone(), experts_cnt=1, is_guinterleave=True, gate_up=True
        )
        idx = torch.arange(2 * INTER_PAD)
        rows = (idx // 2) + (idx % 2) * INTER_PAD  # interleaved row i -> stored row
        ref = _dequant(w[0], s[0])[rows]
    else:
        w = torch.zeros(1, HIDDEN, INTER_PAD // 2, dtype=torch.uint8)
        s = torch.zeros(1, HIDDEN, INTER_PAD // 32, dtype=torch.uint8)
        w[0, :, : INTER // 2] = torch.randint(
            0, 256, (HIDDEN, INTER // 2), generator=g, dtype=torch.uint8
        )
        s[0, :, : INTER // 32] = torch.randint(
            118, 126, (HIDDEN, INTER // 32), generator=g, dtype=torch.uint8
        )
        shuf = torch.as_tensor(q4.moe_shuffle_weight(w.clone()))
        ssh = q4.moe_shuffle_scale(s.clone(), experts_cnt=1)
        ref = _dequant(w[0], s[0])
    return shuf.contiguous().clone().cuda(), ssh.contiguous().clone().cuda(), ref


def _stock(xq, xs, w, s, N, K):
    """aiter's standalone A8W4 GEMM on the same codes and scales: bf16 [S, N]."""
    from aiter.ops.flydsl.batched_gemm_mxfp4 import flydsl_batched_gemm_a8w4_v2

    S = xq.shape[0]
    a = xq.view(torch.float8_e4m3fn).view(1, S, K).contiguous()
    nch = K // 128
    a_sc = torch.zeros((S + 31) // 32, nch, 32, 4, dtype=torch.uint8, device=xq.device)
    a_sc[0, :, :S, :] = xs.view(S, nch, 4).permute(1, 0, 2)
    y = flydsl_batched_gemm_a8w4_v2(
        a, w.view(1, N // 16, -1), a_sc.view(1, -1, K).contiguous(), s.view(1, N // 32, -1), N,
        dtype=torch.bfloat16, layout="bmn",
    )  # fmt: skip
    torch.cuda.synchronize()
    return y.reshape(S, N)


def _acts(which, S, seed):
    g = torch.Generator().manual_seed(seed)
    K = SHAPES[which][0]
    x = torch.randn(S, K, generator=g) * torch.logspace(-1, 1, S).view(-1, 1)
    if which == "down":  # mids: K 640..767 is the zero pad
        x[:, INTER:] = 0
    return x.to(torch.bfloat16).cuda().contiguous()


@pytest.mark.parametrize("S", WIDTHS)
@pytest.mark.parametrize("which,KS", [("gate_up", 1), ("down", 1), ("gate_up", 4)])
def test_a8w4_unit_is_bit_identical_to_aiter(which, KS, S):
    """A super-row's K chained in order as aiter's kernel does, by one wave (KS = 1)
    or by 4 waves relaying the accumulator (KS = 4): bit-identical bf16."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import StageHost

    K, ROWS, nch = SHAPES[which]
    host = StageHost(_key(S))
    w, s, wref = _expert(which, seed=S)
    host.set_ptr(0, LY.P_GU, w)
    host.set_ptr(0, LY.P_GU_S, s)
    xq = torch.zeros(S, K, dtype=torch.uint8, device="cuda")
    xs = torch.zeros(K // 128, 32, 4, dtype=torch.uint8, device="cuda")
    host.set_ptr(host.n_layers, LY.G_TEST0, xq)
    host.set_ptr(host.n_layers, LY.G_TEST1, xs)
    launch = build_a8w4(which, S, 0, KS)
    src = "a.mixx" if K == HIDDEN else "kvnew"
    count = [0, 0]

    def check(x, step):
        rq, re = mx8_quant_ref(x.cpu())
        scales = xs[:, :S].permute(1, 0, 2).reshape(S, K // 32)  # [row][block]
        assert torch.equal(xq.cpu(), rq), "MXFP8 codes differ from aiter's rule"
        assert torch.equal(scales.cpu(), re), "E8M0 scales differ from aiter's rule"
        reg = host.region(0, "part")[: S * ROWS]
        assert bool((reg[:, 1] == LY.launch_tag(step, 0)).all())
        got = reg[:, 0].contiguous().view(torch.float32).view(S, ROWS)
        # the real K chunks only: the kernel skips the zero-padded tail of w2
        xd = rq.view(torch.float8_e4m3fn).double() * torch.exp2(
            re.double() - 127.0
        ).repeat_interleave(32, -1)
        ref = xd @ wref.T
        rel = float((got.cpu().double() - ref).abs().max() / ref.abs().max())
        assert rel < 2e-3, rel
        stock = _stock(xq, scales.contiguous(), w, s, ROWS, K)
        a = got.to(torch.bfloat16).contiguous().view(torch.int16)
        b = stock.contiguous().view(torch.int16)
        bad = int((a != b).sum())
        count[0] += bad
        count[1] += a.numel()
        assert bad == 0, f"{bad} of {a.numel()} outputs differ from aiter's A8W4 GEMM"

    x = _acts(which, S, seed=S)
    host.publish(0, src, x)
    host.run(launch)
    assert host.error_words() == [0, 0, 0]
    check(x, host.step)
    host.next_step()

    step0 = host.step
    graph = host.capture(
        launch, before=lambda: host.publish(0, src, x, tag=host.tag_dev())
    )
    for i in range(2):
        x.copy_(_acts(which, S, seed=40 + i + S))
        graph.replay()
        torch.cuda.synchronize()
        check(x, step0 + i)
    assert host.error_words() == [0, 0, 0]
    print(
        f"A8W4 {which} S={S} KS={KS}: {count[0]} of {count[1]} bf16 outputs differ from aiter"
    )


@pytest.mark.parametrize("S", [4, 32])
def test_a8w4_unit_with_a_per_row_coefficient(S):
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import StageHost

    which = "down"
    K, ROWS, _ = SHAPES[which]
    w, s, _ = _expert(which, seed=3)
    x = _acts(which, S, seed=5)
    cf = torch.rand(S, device="cuda") + 0.25
    outs = []
    for coef in (0, 1, 2):
        host = StageHost(_key(S))
        host.set_ptr(0, LY.P_GU, w)
        host.set_ptr(0, LY.P_GU_S, s)
        xq = torch.zeros(S, K, dtype=torch.uint8, device="cuda")
        xs = torch.zeros(K // 128, 32, 4, dtype=torch.uint8, device="cuda")
        host.set_ptr(host.n_layers, LY.G_TEST0, xq)
        host.set_ptr(host.n_layers, LY.G_TEST1, xs)
        host.set_ptr(host.n_layers, LY.G_TEST2, cf)
        host.publish(0, "kvnew", x)
        host.run(build_a8w4(which, S, coef))
        assert host.error_words() == [0, 0, 0]
        outs.append(host.read(0, "part", S * ROWS).view(S, ROWS).clone())
    want = outs[0] * cf.view(-1, 1)
    # the chained sum scaled once: the same fp32 product
    assert torch.equal(outs[1], want)
    # every unit's product scaled and added on its own: other truncation points
    rel = float((outs[2] - want).abs().max() / want.abs().max())
    assert rel < 2e-3, rel
