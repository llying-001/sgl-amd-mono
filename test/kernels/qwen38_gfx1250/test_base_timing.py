# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next gfx1250 base library: stage latency and weight bandwidth of the
GEMM drivers on one MI455, inside CUDA graph replays, from in-kernel clock stamps.

A timing launch is [publisher -> stage]: a few producer CTAs publish the stage's
input into its mailbox (after an optional delay, so the consumers' weights are in
flight first, as in a real launch where the stage before is still computing), then
every CTA runs the stage. Latencies are taken from the producers' publish stamp (the
256 CTAs of a launch do not enter at the same moment).

* ``in_proj``: the full GDN input projection, FP8 [16480 of 16512, 2560] = 1030 row
  tiles over 256 CTAs (42.2 MB of weights), S = 4: budget 3 us;
* ``hc_down``: the HC down projection's bf16 GEMM, 21 row tiles x 10 K slices of 1024
  over 210 CTAs (6.9 MB): HC mix budget 3 us (down + up).

``B1_TIMING=1 pytest -s`` prints the table; the assertions only bound the numbers
loosely (a shared node).
"""

import os
import statistics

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
HIDDEN, HC_DIM = 2560, 10240
TICK_NS = 1e9 / 99_850_197  # the device clock
TL_PUB = 3  # the producers' stamp: their pairs are issued


def _key(S):
    from sgl_amd_mono.qwen38_flash_next.gfx1250.config import MonoBuild

    return MonoBuild(plan="gdn", nreq=S // 4, ntok=4)


def make_publisher(
    src_slot: int, region: str, pairs: int, nprod: int, delay: int, mode: str = "spread"
):
    """A test stage: ``nprod`` CTAs (placed ``mode``) copy ``pairs`` bf16 pair words
    from the global buffer at ``src_slot`` into mailbox ``region`` with the launch's
    tag, ``delay`` clock ticks after the launch started; thread 0 stamps TL_PUB."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr import const_expr, range_constexpr, rocdl
    from flydsl.expr.typing import T

    from sgl_amd_mono.qwen38_flash_next.gfx1250.base import clock, rsrc

    per = -(-pairs // nprod)

    @flyc.jit
    def stage_publish(c):
        task = c.placed(0, mode)
        if task < nprod:
            if const_expr(delay > 0):
                if c.tid == 0:
                    t0 = clock()
                    while (clock() - t0) < fx.Int64(delay):
                        rocdl.s_nop(0)
                c.barrier()
            src = rsrc(c.gptr(src_slot))
            mbx = c.mb(0, region)
            for i in range_constexpr(-(-per // THREADS)):
                q = task * per + c.tid + i * THREADS
                if (c.tid + i * THREADS < per) & (q < pairs):
                    w = fx.Int32(bo.buffer_load(src, q, vec_width=1, dtype=T.i32))
                    c.put(mbx, q, w)
            c.barrier()
            c.stamp(TL_PUB)

    return stage_publish


def build_in_proj(
    S: int = 4,
    ks: int = 1,
    sk: int = 1,
    delay: int = 0,
    depth: int = 0,
    nprod: int = 20,
    poll: str = "",
):
    """[publisher of ``a.mixx`` -> the in_proj GEMM -> ``ip``]. ``poll``: the re-poll
    mode (``base.POLL_MODE``) when not the default."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.base import (
        act_gemm8,
        emit_bf_rows,
        stage_f8,
    )
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    publish = make_publisher(LY.G_TEST0, "a.mixx", S * HIDDEN // 2, nprod, delay)
    ng = 16 // ks
    nti = -(-(-(-LY.IP_RG // G)) // ng) * ng if ks > 1 else -(-LY.IP_RG // G)

    def body(c):
        c.poll_mode = poll or c.poll_mode
        publish(c)
        c.fresh()
        x = c.mb(0, "a.mixx")
        act_gemm8(
            c,
            lambda: stage_f8(c, x, HIDDEN, c.M.ACT, LY.act_stride8(HIDDEN)),
            [(c.ptr(0, LY.P_IP), c.ptr(0, LY.P_IP_S), LY.IP_RG)],
            nti,
            lambda i: c.bid + i * G,
            emit_bf_rows(c, c.mb(0, "ip"), LY.IP_ROWS // 2),
            K=HIDDEN,
            ks=ks,
            sk=sk,
            depth=depth or None,
        )

    name = f"t_in_proj_ks{ks}_sk{sk}_d{delay}_w{depth}_p{nprod}{poll}"
    return build_stage_kernel(_key(S), body, name=name, stamps=True)


def build_hc_down(
    S: int = 4,
    delay: int = 0,
    nprod: int = 160,
    mode: str = "spread",
    cm: int = 0,
    poll: str = "",
):
    """[publisher of the residual stream ``h2`` -> the HC down GEMM in 10 K slices ->
    f32 slice partials in ``a.mixd``]."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import range_constexpr

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.base import CM_NT, act_gemm, stage_bf16
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    KS, RG, KSL = LY.MIX_KSPLIT, LY.MIX_DOWN_RG, LY.MIX_KSLICE
    stride = LY.act_stride(KSL)
    publish = make_publisher(LY.G_TEST0, "h2", S * HC_DIM // 2, nprod, delay)

    def slice_emit(c, sl, out):
        @flyc.jit
        def emit(e):
            for p0 in range_constexpr(0, 8 * c.S, e.tpt):
                q = e.q + p0
                # the 20 low-rank tiles go to mixd; the gate tile's rows would go to injp
                if (q < 8 * c.S) & e.live & (e.rg < RG - 1):
                    t = q // 8
                    v0, v1 = e.val(t)
                    i = (sl * c.S + t) * LY.HC_LOWRANK + e.rg * 16 + e.p * 2
                    c.put(out, i, v0)
                    c.put(out, i + 1, v1)

        return emit

    @flyc.jit
    def body(c):
        c.poll_mode = poll or c.poll_mode
        publish(c)
        c.fresh()
        task = c.placed(0, mode)
        live = task < KS * RG
        tile = live.select(task // KS, fx.Int32(RG))
        sl = live.select(task % KS, fx.Int32(0))
        h = c.mb(0, "h2")
        act_gemm(
            c,
            lambda: stage_bf16(
                c, h, KSL, c.M.ACT, stride, row_elems=HC_DIM, elem0=sl * KSL
            ),
            [(c.ptr(0, LY.P_HCA_DOWN), RG)],
            1,
            lambda i: tile,
            slice_emit(c, sl, c.mb(0, "a.mixd")),
            K=KSL,
            ks=16,
            wk=(HC_DIM, sl * KSL),
            cm=CM_NT if cm else 0,
        )

    name = f"t_hc_down_d{delay}_p{nprod}_{mode}_c{cm}{poll}"
    return build_stage_kernel(_key(S), body, name=name, stamps=True)


# ---------------------------------------------------------------- host side
def measure(launch, host, replays=30, warm=5):
    """Replay [launch; step += 1] ``replays`` times; per replay, from the CTAs' stamps
    (microseconds, medians over the replays): the stage latency from the last
    producer's publish to the last CTA's outputs issued (``lat``) and acknowledged
    (``ack``), the weight window from the first weights issued to the last WMMA
    (``wgt``), publish -> activation staged in every CTA (``stg``), staged -> WMMAs
    done (``mma``), the producers' publish time (``pub``) and the whole body
    (``body``) after the first CTA entered, and the CTAs' entry spread."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import base as B
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import (
        TL_DONE,
        TL_ENTER,
        TL_STORED,
    )

    host.run(launch)
    assert host.error_words() == [0, 0, 0]
    host.next_step()
    graph = host.capture(launch)
    rows = []
    us = TICK_NS / 1000.0
    for i in range(replays + warm):
        host.timeline.zero_()
        graph.replay()
        torch.cuda.synchronize()
        if i < warm:
            continue
        tl = host.timeline.cpu().double()
        enter = tl[:, TL_ENTER]
        t0 = float(enter.min())
        pub = tl[:, TL_PUB]
        pub = float(pub[pub > 0].max())
        rows.append(
            dict(
                lat=(float(tl[:, B.TL_GEMM_EMIT].max()) - pub) * us,
                ack=(float(tl[:, TL_STORED].max()) - pub) * us,
                wgt=(
                    float(tl[:, B.TL_GEMM_MMA].max())
                    - float(tl[:, B.TL_GEMM_ISSUED].min())
                )
                * us,
                stg=(float(tl[:, B.TL_GEMM_STAGED].max()) - pub) * us,
                mma=(
                    float(tl[:, B.TL_GEMM_MMA].max())
                    - float(tl[:, B.TL_GEMM_STAGED].max())
                )
                * us,
                pub=(pub - t0) * us,
                body=(float(tl[:, TL_DONE].max()) - t0) * us,
                spread=float(enter.max() - enter.min()) * us,
            )
        )
    assert host.error_words() == [0, 0, 0]
    return {k: statistics.median(r[k] for r in rows) for k in rows[0]} | {
        "n": len(rows)
    }


def in_proj_host(S=4):
    from aiter.ops.shuffle import shuffle_weight

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import StageHost

    host = StageHost(_key(S), stamps=True)
    g = torch.Generator().manual_seed(1)
    w = (
        (torch.randn(LY.IP_PACKED_ROWS, HIDDEN, generator=g) * 40.0)
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
    )
    shuf = shuffle_weight(w, (16, 16)).contiguous().cuda()
    ws = (torch.rand(LY.IP_PACKED_ROWS, generator=g) * 0.02 + 0.001).cuda()
    x = torch.randn(S, HIDDEN, generator=g).to(torch.bfloat16).cuda()
    host.set_ptr(0, LY.P_IP, shuf)
    host.set_ptr(0, LY.P_IP_S, ws)
    host.set_ptr(host.n_layers, LY.G_TEST0, x)
    return host, shuf, ws, x


def hc_down_host(S=4):
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import StageHost

    host = StageHost(_key(S), stamps=True)
    g = torch.Generator().manual_seed(2)
    w = (
        (torch.randn(LY.MIX_DOWN_RG * 16, HC_DIM, generator=g) * 0.02)
        .to(torch.bfloat16)
        .cuda()
    )
    h = (torch.randn(S, HC_DIM, generator=g) * 1.5).to(torch.bfloat16).cuda()
    host.set_ptr(0, LY.P_HCA_DOWN, w)
    host.set_ptr(host.n_layers, LY.G_TEST0, h)
    return host, w, h


def _report(name, m, nbytes):
    print(
        f"B1_TIMING {name}: latency {m['lat']:.2f} us (acknowledged {m['ack']:.2f}); activation staged "
        f"{m['stg']:.2f} us after publish; WMMAs {m['mma']:.2f} us; weights {nbytes / 1e6:.1f} MB in "
        f"{m['wgt']:.2f} us = {nbytes / m['wgt'] / 1e6:.1f} TB/s; body {m['body']:.2f} us; publish at "
        f"{m['pub']:.2f} us; entry spread {m['spread'] * 1000:.0f} ns; n={m['n']}",
        flush=True,
    )


@pytest.mark.parametrize(
    "ks,sk,delay", [(1, 1, 0), (1, 1, 200), (2, 1, 0), (2, 1, 200)]
)
def test_in_proj_latency_and_bandwidth(ks, sk, delay):
    from aiter import gemm_a8w8_bpreshuffle
    from sglang.srt.layers.quantization.fp8_utils import per_token_group_quant_fp8

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    S = 4
    host, shuf, ws, x = in_proj_host(S)
    launch = build_in_proj(S, ks, sk, delay)
    m = measure(launch, host)
    # the timed launch computes the right thing
    host.epoch[:1].sub_(1)
    sq, ss = per_token_group_quant_fp8(x, group_size=HIDDEN)
    ref = gemm_a8w8_bpreshuffle(
        sq, shuf, ss.view(-1, 1), ws.view(-1, 1), dtype=torch.bfloat16
    )
    got = host.read(0, "ip").view(S, LY.IP_ROWS)
    assert torch.equal(
        got.view(torch.int16), ref[:, : LY.IP_ROWS].contiguous().view(torch.int16)
    )
    _report(
        f"in_proj S={S} ks={ks} sk={sk} delay={delay * TICK_NS / 1000:.1f}us",
        m,
        LY.IP_RG * 16 * HIDDEN,
    )
    assert 0 < m["lat"] < 60.0
    if os.environ.get("B1_TIMING_STRICT"):
        assert m["lat"] <= 3.0


@pytest.mark.parametrize("delay", [0, 200])
def test_hc_down_latency_and_bandwidth(delay):
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    S = 4
    host, w, h = hc_down_host(S)
    launch = build_hc_down(S, delay)
    m = measure(launch, host)
    host.epoch[:1].sub_(1)
    parts = host.read(0, "a.mixd").view(LY.MIX_KSPLIT, S, LY.HC_LOWRANK)
    ref = h.double() @ w[: LY.HC_LOWRANK].double().T
    rel = float((parts.double().sum(0) - ref).abs().max() / ref.abs().max())
    assert rel <= 1e-6, rel
    _report(
        f"hc_down S={S} delay={delay * TICK_NS / 1000:.1f}us",
        m,
        LY.MIX_DOWN_RG * 16 * HC_DIM * 2,
    )
    assert 0 < m["lat"] < 60.0
    if os.environ.get("B1_TIMING_STRICT"):
        assert m["lat"] <= 3.0
