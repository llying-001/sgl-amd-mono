# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next gfx1250 base library: the matrix units and GEMM drivers on one
MI455, each launched alone through the stage harness (inputs published into mailbox
regions with the launch's tag, outputs read back from mailbox regions).

* W8A8 (``act_gemm8`` + ``stage_f8``): per-token FP8 quantization bit-identical to
  SGLang's ``per_token_group_quant_fp8``; the GEMM bit-identical (bf16) to
  ``aiter.gemm_a8w8_bpreshuffle`` on SGLang's (16, 16)-shuffled weights: the packed
  GDN in_proj shape (N = 16512, K = 2560: 1032 row tiles), out_proj (N = 2560,
  K = 6144) and two stacked params (QSA qkv_proj + index_qk_proj);
* bf16 (``act_gemm``): row-major weights in place against float64 (rel <= 1e-6): a
  K = 2560 GEMM and the HC down projection's K-sliced form (K = 10240 in 10 slices);
* every case for S = 4, 8, 16, 32 and again under CUDA graph replay.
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

G, THREADS = 256, 512
WIDTHS = [4, 8, 16, 32]
# name: N rows, K, tiles a CTA (tile rg on CTA rg % 256), input region, rows of the
# first param of two stacked ones. The K split ``ks`` is aiter's split_k of the shape.
F8_SHAPES = {
    "in_proj": dict(N=16512, K=2560, nti=5, src="a.mixx"),
    "out_proj": dict(N=2560, K=6144, nti=1, src="og"),
    "qsa_proj": dict(N=13952, K=2560, nti=4, src="a.mixx", n0=13312),
}
# K split over more waves than aiter's split_k (more loads in flight, shorter chains
# a wave): the waves of one aiter K part relay the accumulator, so the bits stay
FINER = [
    ("in_proj", 2),
    ("in_proj", 4),
    ("out_proj", 8),
    ("out_proj", 16),
    ("qsa_proj", 4),
]


def _key(S):
    from sgl_amd_mono.qwen38_flash_next.gfx1250.config import MonoBuild

    return MonoBuild(plan="gdn", nreq=S // 4, ntok=4)


def build_f8(shape: str, S: int, ks: int = 1, dump: int = 0, sk: int = 0):
    """``act_gemm8`` of a [N, K] FP8 weight with K split ``ks`` (``sk``: aiter's
    split_k, default ``ks``): x from mailbox ``src`` -> bf16 pairs of ``part``
    [S][N / 2]. ``dump``: CTA 0 also copies the staged FP8 rows and the per-token
    scales to the global buffers G_TEST0 / G_TEST1."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr import const_expr, range_constexpr

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.base import (
        act_gemm8,
        emit_bf_rows,
        rsrc,
        stage_f8,
    )
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    sh = F8_SHAPES[shape]
    N, K, nti = sh["N"], sh["K"], sh["nti"]
    n0 = sh.get("n0", N)
    stride = LY.act_stride8(K)

    @flyc.jit
    def body(c):
        x = c.mb(0, sh["src"])
        segs = [(c.ptr(0, LY.P_IP), c.ptr(0, LY.P_IP_S), n0 // 16)]
        if const_expr(n0 < N):
            segs.append((c.ptr(0, LY.P_IP2), c.ptr(0, LY.P_IP2_S), (N - n0) // 16))
        act_gemm8(
            c,
            lambda: stage_f8(c, x, K, c.M.ACT, stride),
            segs,
            nti,
            lambda i: c.bid + i * G,
            emit_bf_rows(c, c.mb(0, "part"), N // 2),
            K=K,
            ks=ks,
            sk=sk or ks,
        )
        if const_expr(dump):
            c.fresh()
            if c.bid == 0:
                words = c.S * (K // 4)
                out = rsrc(c.gptr(LY.G_TEST0), words * 4)
                for i in range_constexpr((words + THREADS - 1) // THREADS):
                    q = fx.min(c.tid + i * THREADS, words - 1)
                    w = fx.ptr_load(
                        c.xi + (c.M.ACT + (q // (K // 4)) * stride + q % (K // 4))
                    )
                    if c.tid + i * THREADS < words:
                        bo.buffer_store(w, out, q)
                if c.tid < c.S:
                    sc = fx.ptr_load(c.xs + (c.M.ASC + c.tid))
                    bo.buffer_store(sc, rsrc(c.gptr(LY.G_TEST1), c.S * 4), c.tid)

    return build_stage_kernel(
        _key(S), body, name=f"f8_{shape}_ks{ks}_sk{sk or ks}_d{dump}"
    )


def build_bf16(S: int, N: int = 528, K: int = 2560, ks: int = 16, src: str = "mb"):
    """``act_gemm`` of a row-major bf16 [N, K] weight (16 / ks tiles a CTA): x from the
    mailbox ``a.mixx`` (or the global G_TEST0) -> f32 pairs of ``part`` [S][N]."""
    import flydsl.compiler as flyc

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.base import (
        act_gemm,
        emit_f32_rows,
        stage_bf16,
    )
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    stride = LY.act_stride(K)
    nti = 16 // ks  # a CTA's wave groups take consecutive row tiles

    def xsrc_of(c):
        if src == "mb":
            return ("mb", c.mb(0, "a.mixx"))
        return ("global", c.gptr(LY.G_TEST0))

    @flyc.jit
    def body(c):
        xsrc = xsrc_of(c)
        act_gemm(
            c,
            lambda: stage_bf16(c, xsrc, K, c.M.ACT, stride),
            [(c.ptr(0, LY.P_ROUTER), N // 16)],
            nti,
            lambda i: c.bid * nti + i,
            emit_f32_rows(c, c.mb(0, "part"), N),
            K=K,
            ks=ks,
        )

    return build_stage_kernel(_key(S), body, name=f"bf16_n{N}_k{K}_ks{ks}_{src}")


def build_hc_down(S: int):
    """The HC down projection's shape: 21 row tiles x 10 K slices of 1024 of a bf16
    [336, 10240] weight, one (tile, slice) task a CTA (210 CTAs), H from the global
    ``h_in``; f32 slice partials -> ``part`` as [slice][S][336] (the test sums them)."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import range_constexpr

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.base import act_gemm, stage_bf16
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    KS, RG, ROWS = LY.MIX_KSPLIT, LY.MIX_DOWN_RG, LY.MIX_DOWN_RG * 16
    KSL = LY.MIX_KSLICE
    stride = LY.act_stride(KSL)

    def slice_emit(c, sl, out):
        """A custom emitter: row pair (2 p, 2 p + 1) of the thread's tile, batch row t ->
        f32 pairs [slice][t][16 rg + 2 p (+ 1)]. Built outside the stage body: a
        function with traced control flow that closes over ``c`` cannot be nested in
        another ``@flyc.jit`` function."""

        @flyc.jit
        def emit(e):
            for p0 in range_constexpr(0, 8 * c.S, e.tpt):
                q = e.q + p0
                if (q < 8 * c.S) & e.live:
                    t = q // 8
                    v0, v1 = e.val(t)
                    i = (sl * c.S + t) * ROWS + e.rg * 16 + e.p * 2
                    c.put(out, i, v0)
                    c.put(out, i + 1, v1)

        return emit

    @flyc.jit
    def body(c):
        task = c.placed(0, "spread")
        live = task < KS * RG
        tile = live.select(task // KS, fx.Int32(RG))
        sl = live.select(task % KS, fx.Int32(0))
        act_gemm(
            c,
            lambda: stage_bf16(
                c,
                ("global", c.h_in),
                KSL,
                c.M.ACT,
                stride,
                row_elems=KS * KSL,
                elem0=sl * KSL,
            ),
            [(c.ptr(0, LY.P_HCA_DOWN), RG)],
            1,
            lambda i: tile,
            slice_emit(c, sl, c.mb(0, "part")),
            K=KSL,
            ks=16,
            wk=(KS * KSL, sl * KSL),
        )

    return build_stage_kernel(_key(S), body, name="hc_down", stamps=True)


# ---------------------------------------------------------------- host helpers
def _host(S, stamps=False):
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import StageHost

    return StageHost(_key(S), stamps=stamps)


def _fp8_weight(N, K, seed):
    """A random FP8 [N, K] weight with per-row scales, and SGLang's stored form of it
    (aiter's (16, 16) shuffle)."""
    from aiter.ops.shuffle import shuffle_weight

    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(N, K, generator=g) * 40.0).clamp(-448, 448).to(torch.float8_e4m3fn)
    scale = torch.rand(N, generator=g) * 0.02 + 0.001
    shuf = shuffle_weight(w.clone(), (16, 16)).contiguous()
    return w.cuda(), scale.cuda(), shuf.cuda()


def _acts(S, K, seed, spread=True):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(S, K, generator=g)
    if spread:  # rows of very different magnitude: each gets its own scale
        x = x * torch.logspace(-2, 1, S).view(-1, 1)
    return x.to(torch.bfloat16).cuda().contiguous()


def _bits(t):
    return t.contiguous().view(torch.int16)


@pytest.mark.parametrize(
    "S", WIDTHS + [12]
)  # 12 rows: the general thread mapping of stage_f8
@pytest.mark.parametrize("shape", list(F8_SHAPES))
def test_w8a8_gemm_is_bit_identical_to_aiter(shape, S):
    from aiter import gemm_a8w8_bpreshuffle
    from sglang.srt.layers.quantization.fp8_utils import per_token_group_quant_fp8

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import aiter_split_k

    sh = F8_SHAPES[shape]
    N, K = sh["N"], sh["K"]
    n0 = sh.get("n0", N)
    host = _host(S)
    w, ws, shuf = _fp8_weight(N, K, seed=N + K)
    # two stacked params: each is shuffled on its own, as SGLang keeps them
    if n0 < N:
        from aiter.ops.shuffle import shuffle_weight

        shuf0 = shuffle_weight(w[:n0].cpu().clone(), (16, 16)).contiguous().cuda()
        shuf1 = shuffle_weight(w[n0:].cpu().clone(), (16, 16)).contiguous().cuda()
        assert torch.equal(
            torch.cat([shuf0, shuf1]).view(torch.uint8), shuf.view(torch.uint8)
        )
        ws0, ws1 = ws[:n0].contiguous(), ws[n0:].contiguous()
        host.set_ptr(0, LY.P_IP, shuf0)
        host.set_ptr(0, LY.P_IP_S, ws0)
        host.set_ptr(0, LY.P_IP2, shuf1)
        host.set_ptr(0, LY.P_IP2_S, ws1)
    else:
        host.set_ptr(0, LY.P_IP, shuf)
        host.set_ptr(0, LY.P_IP_S, ws)
    xq_out = torch.zeros(S, K, dtype=torch.uint8, device="cuda")
    xs_out = torch.zeros(S, device="cuda")
    host.set_ptr(host.n_layers, LY.G_TEST0, xq_out)
    host.set_ptr(host.n_layers, LY.G_TEST1, xs_out)
    # aiter's own K split for this shape: the association that makes the sums equal
    ks = aiter_split_k(S, N, K)
    launch = build_f8(shape, S, ks, dump=1)

    def reference(x):
        sq, ss = per_token_group_quant_fp8(
            x, group_size=K
        )  # what apply_fp8_linear feeds the GEMM
        y = gemm_a8w8_bpreshuffle(
            sq, shuf, ss.view(-1, 1), ws.view(-1, 1), dtype=torch.bfloat16
        )
        return sq, ss.view(-1), y

    x = _acts(S, K, seed=S)
    host.publish(0, sh["src"], x)
    host.run(launch)
    assert host.error_words() == [0, 0, 0]
    sq, ss, ref = reference(x)
    assert torch.equal(xq_out, sq.view(torch.uint8)), "FP8 codes differ from SGLang's"
    assert torch.equal(xs_out, ss), "activation scales differ from SGLang's"
    reg = host.region(0, "part")[: S * N // 2]
    assert bool((reg[:, 1] == host.tag()).all()), "an output pair was not written"
    got = reg[:, 0].contiguous().view(torch.bfloat16).view(S, N)
    bad = int((_bits(got) != _bits(ref)).sum())
    assert bad == 0, (
        f"{bad} of {got.numel()} outputs differ from aiter.gemm_a8w8_bpreshuffle"
    )
    assert int(host.written(0, "part").sum()) == S * N // 2
    # sanity against the float product of the same codes (WMMA sums are truncated)
    exact = (
        (sq.view(S, K).double() @ w.double().T) * ws.double() * ss.double().view(-1, 1)
    )
    rel = (got.double() - exact).abs().max() / exact.abs().max()
    assert rel < 1e-2, float(rel)

    # CUDA graph replay: the publish (device ops with the device-side tag), the launch
    # and the read-back are captured; new activations every replay
    host.next_step()
    out = torch.zeros(S * N // 2, 2, dtype=torch.int32, device="cuda")

    def before():
        host.publish(0, sh["src"], x, tag=host.tag_dev())

    def after():
        out.copy_(host.region(0, "part")[: S * N // 2])

    step0 = host.step
    graph = host.capture(launch, before=before, after=after)
    for i in range(2):
        x.copy_(_acts(S, K, seed=100 + i + S))
        graph.replay()
        torch.cuda.synchronize()
        _, _, ref = reference(x)
        assert bool((out[:, 1] == LY.launch_tag(step0 + i, 0)).all())
        assert torch.equal(
            out[:, 0].contiguous().view(torch.int16), _bits(ref).reshape(-1)
        ), f"replay {i}"
    assert host.error_words() == [0, 0, 0]


@pytest.mark.parametrize("S", WIDTHS)
@pytest.mark.parametrize("shape,ks", FINER)
def test_w8a8_gemm_relayed_over_more_waves_is_bit_identical(shape, ks, S):
    """Each of aiter's K parts split over ks / sk waves that chain one after the other
    through the accumulator exchange (``c.load_acc`` as the first C operand): the
    association of one wave chaining the whole part, so still aiter's bits."""
    from aiter import gemm_a8w8_bpreshuffle
    from sglang.srt.layers.quantization.fp8_utils import per_token_group_quant_fp8

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import aiter_split_k

    sh = F8_SHAPES[shape]
    N, K = sh["N"], sh["K"]
    n0 = sh.get("n0", N)
    sk = aiter_split_k(S, N, K)
    if ks <= sk:
        pytest.skip(f"ks {ks} is not finer than aiter's split_k {sk} here")
    assert ks % sk == 0
    host = _host(S)
    w, ws, shuf = _fp8_weight(N, K, seed=N + K)
    host.set_ptr(0, LY.P_IP, shuf[:n0].contiguous())
    host.set_ptr(0, LY.P_IP_S, ws[:n0].contiguous())
    if n0 < N:
        host.set_ptr(0, LY.P_IP2, shuf[n0:].contiguous())
        host.set_ptr(0, LY.P_IP2_S, ws[n0:].contiguous())
    launch = build_f8(shape, S, ks, sk=sk)
    for rep in range(3):
        x = _acts(S, K, seed=S + 3 + rep)
        host.publish(0, sh["src"], x)
        host.run(launch)
        assert host.error_words() == [0, 0, 0]
        sq, ss = per_token_group_quant_fp8(x, group_size=K)
        ref = gemm_a8w8_bpreshuffle(
            sq, shuf, ss.view(-1, 1), ws.view(-1, 1), dtype=torch.bfloat16
        )
        reg = host.region(0, "part")[: S * N // 2]
        assert bool((reg[:, 1] == host.tag()).all())
        got = reg[:, 0].contiguous().view(torch.bfloat16).view(S, N)
        bad = int((_bits(got) != _bits(ref)).sum())
        assert bad == 0, (
            f"{shape} S={S} ks={ks} sk={sk} run {rep}: {bad} of {got.numel()} "
            "outputs differ from aiter.gemm_a8w8_bpreshuffle"
        )
        host.next_step()


@pytest.mark.parametrize("S", WIDTHS)
@pytest.mark.parametrize(
    "N,K,ks,src",
    [
        (528, 2560, 16, "mb"),
        (1024, 2560, 8, "global"),
        (4096, 2560, 4, "mb"),
        (256, 2560, 1, "mb"),
    ],
)
def test_bf16_gemm_matches_float64(S, N, K, ks, src):
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    host = _host(S)
    g = torch.Generator().manual_seed(N + S)
    w = (torch.randn(N, K, generator=g) * 0.05).to(torch.bfloat16).cuda()
    host.set_ptr(0, LY.P_ROUTER, w)
    x = _acts(S, K, seed=S + 7, spread=False)
    if src == "global":
        host.set_ptr(host.n_layers, LY.G_TEST0, x)
    launch = build_bf16(S, N, K, ks, src)

    def check(step):
        reg = host.region(0, "part")[: S * N]
        assert bool((reg[:, 1] == LY.launch_tag(step, 0)).all())
        got = reg[:, 0].contiguous().view(torch.float32).view(S, N)
        ref = x.double() @ w.double().T
        rel = float((got.double() - ref).abs().max() / ref.abs().max())
        assert rel <= 1e-6, rel

    if src == "mb":
        host.publish(0, "a.mixx", x)
    host.run(launch)
    assert host.error_words() == [0, 0, 0]
    check(host.step)
    assert int(host.written(0, "part").sum()) == S * N
    host.next_step()

    def before():
        if src == "mb":
            host.publish(0, "a.mixx", x, tag=host.tag_dev())

    step0 = host.step
    graph = host.capture(launch, before=before)
    for i in range(2):
        x.copy_(_acts(S, K, seed=50 + i + S, spread=False))
        graph.replay()
        torch.cuda.synchronize()
        check(step0 + i)
    assert host.error_words() == [0, 0, 0]


@pytest.mark.parametrize("S", WIDTHS)
def test_hc_down_shape_in_k_slices_matches_float64(S):
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.config import HC_DIM

    host = _host(S, stamps=True)
    rows = LY.MIX_DOWN_RG * 16
    g = torch.Generator().manual_seed(S)
    w = (torch.randn(rows, HC_DIM, generator=g) * 0.02).to(torch.bfloat16).cuda()
    host.set_ptr(0, LY.P_HCA_DOWN, w)
    host.h_in.copy_((torch.randn(S, HC_DIM, generator=g) * 1.5).to(torch.bfloat16))
    launch = build_hc_down(S)
    host.run(launch)
    assert host.error_words() == [0, 0, 0]
    n = LY.MIX_KSPLIT * S * rows
    parts = host.read(0, "part", n).view(LY.MIX_KSPLIT, S, rows)
    assert int(host.written(0, "part").sum()) == n
    got = parts.double().sum(0)
    ref = host.h_in.double() @ w.double().T
    rel = float((got - ref).abs().max() / ref.abs().max())
    assert rel <= 1e-6, rel
    # each slice partial on its own too
    for s in range(LY.MIX_KSPLIT):
        k = slice(s * LY.MIX_KSLICE, (s + 1) * LY.MIX_KSLICE)
        rs = host.h_in[:, k].double() @ w[:, k].double().T
        assert float((parts[s].double() - rs).abs().max() / rs.abs().max()) <= 1e-6, s
