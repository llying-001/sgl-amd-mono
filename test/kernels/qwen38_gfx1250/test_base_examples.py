# SPDX-License-Identifier: Apache-2.0
"""The two worked examples of ``gfx1250/BASE_API.md``, each with its harness test: copy
them as the skeleton of a stage and of its test.

* ``stage_example_proj``: a GEMM stage. Weights in place (SGLang's (16, 16)-shuffled
  FP8 with per-row scales) -> ``act_gemm8`` (per-token FP8 activations from a
  mailbox) -> bf16 pairs of a mailbox. Its shape is the GDN input projection:
  ``a.mixx`` [S][2560] -> ``ip`` [S][16480], 1030 row tiles over 256 CTAs.
* ``stage_example_rownorm``: a non-GEMM stage. One task a row, placed on one die:
  poll the row -> RMS norm with a block sum of squares -> put, plus a per-row
  maximum from a block max.

A stage test: build the launch with ``build_stage_kernel``, publish the inputs with
the launch's tag (``StageHost.publish``), run, check the guard's error words, read the
outputs (``StageHost.read`` checks every tag), compare with the reference; then the
same under CUDA graph replay with the step moving on.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import pytest
import torch
from flydsl.expr import range_constexpr

from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
from sgl_amd_mono.qwen38_flash_next.gfx1250.base import (
    THREADS,
    act_gemm8,
    bf2_f32,
    bf16_round,
    emit_bf_rows,
    hw_rsq,
    stage_f8,
)
from sgl_amd_mono.qwen38_flash_next.gfx1250.config import EPS, HIDDEN, MonoBuild
from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import StageHost, build_stage_kernel

needs_gpu = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.version.hip
        and "gfx125" in torch.cuda.get_device_properties(0).gcnArchName
    ),
    reason="needs a gfx1250 GPU",
)


# ---------------------------------------------------------------- example 1: a GEMM stage
def stage_example_proj(c, layer):
    """ip[t] = W8A8(in_proj, a.mixx[t]): row tile rg runs on CTA rg % 256, a wave a
    tile (``ks=1``: a tile's 20 K chunks chained in one wave, aiter's order for this
    shape), so a CTA's 4 or 5 tiles run at once."""
    x = c.mb(layer, "a.mixx")
    act_gemm8(
        c,
        # called once the first round's weights are in flight: polls the activation,
        # quantizes it per token into the LDS rows the WMMAs read, sets the scales
        lambda: stage_f8(c, x, HIDDEN, c.M.ACT, LY.act_stride8(HIDDEN)),
        [(c.ptr(layer, LY.P_IP), c.ptr(layer, LY.P_IP_S), LY.IP_RG)],
        -(-LY.IP_RG // c.G),  # 5 tile slots a CTA
        lambda i: c.bid + i * c.G,  # slot i of this CTA is row tile bid + 256 i
        emit_bf_rows(c, c.mb(layer, "ip"), LY.IP_ROWS // 2),
        K=HIDDEN,
        ks=1,
    )


# ---------------------------------------------------------------- example 2: a non-GEMM stage
@flyc.jit
def stage_example_rownorm(c, layer):
    """og[t] = a.mixx[t] * rsqrt(mean(a.mixx[t]^2) + eps) (bf16), og_amax[t] = max |og[t]|:
    task t on the t-th CTA of die 0, all 512 threads on the row's 1280 pairs."""
    S, NP = c.S, HIDDEN // 2
    row = c.placed(0, "die")
    x, og, amx = c.mb(layer, "a.mixx"), c.mb(layer, "og"), c.mb(layer, "og_amax")
    # CTA-uniform: the CTAs without a task skip the stage (and its barriers) together
    if row < S:
        ni = -(-NP // THREADS)
        idx = [fx.min(c.tid + i * THREADS, NP - 1) for i in range(ni)]
        oks = [c.tid + i * THREADS < NP for i in range(ni)]
        # one pair a lane and round; a masked spec is not waited for and returns 0
        got = c.poll([(x, row * NP + idx[i], 1, oks[i]) for i in range(ni)])
        vals = [bf2_f32(g[0]) for g in got]
        ss = fx.Float32(0.0)
        for lo, hi in vals:
            ss = ss + lo * lo + hi * hi
        tot = c.block_sums([ss])[0]  # wave sums, then the 16 waves through the LDS
        rstd = hw_rsq(tot * (1.0 / HIDDEN) + EPS)
        amax = fx.Float32(0.0)
        for i in range_constexpr(ni):
            y0 = bf16_round(vals[i][0] * rstd)
            y1 = bf16_round(vals[i][1] * rstd)
            amax = fx.max(amax, fx.max(fx.max(y0, -y0), fx.max(y1, -y1)))
            if oks[i]:
                c.put_bf(
                    og, row * NP + idx[i], y0, y1
                )  # half-wave stores: < 256 B each
        top = c.block_maxs([amax])[0]
        if c.tid == 0:
            c.put(amx, row, top, split=False)  # one lane stores: no split needed


# ---------------------------------------------------------------- their harness tests
def _key(S):
    return MonoBuild(plan="gdn", nreq=S // 4, ntok=4)


def build_proj(S, stamps=False):
    return build_stage_kernel(
        _key(S), lambda c: stage_example_proj(c, 0), name="ex_proj", stamps=stamps
    )


def build_rownorm(S, stamps=False):
    return build_stage_kernel(
        _key(S), lambda c: stage_example_rownorm(c, 0), name="ex_rownorm", stamps=stamps
    )


def _acts(S, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(S, HIDDEN, generator=g) * torch.logspace(-1, 1, S).view(-1, 1)
    return x.to(torch.bfloat16).cuda().contiguous()


@needs_gpu
@pytest.mark.parametrize("S", [4, 8, 16, 32])
def test_example_gemm_stage(S):
    from aiter import gemm_a8w8_bpreshuffle
    from aiter.ops.shuffle import shuffle_weight
    from sglang.srt.layers.quantization.fp8_utils import per_token_group_quant_fp8

    # weights in SGLang's post-load form: the packed [16512, 2560] in_proj, shuffled
    g = torch.Generator().manual_seed(7)
    w = (torch.randn(LY.IP_PACKED_ROWS, HIDDEN, generator=g) * 40.0).clamp(-448, 448)
    w[LY.IP_ROWS :] = 0  # SGLang's zero pad rows
    w = w.to(torch.float8_e4m3fn)
    ws = (torch.rand(LY.IP_PACKED_ROWS, generator=g) * 0.02 + 0.001).cuda()
    shuf = shuffle_weight(w.clone(), (16, 16)).contiguous().cuda()

    host = StageHost(_key(S))
    host.set_ptr(0, LY.P_IP, shuf)
    host.set_ptr(0, LY.P_IP_S, ws)
    launch = build_proj(S)

    def reference(x):
        sq, ss = per_token_group_quant_fp8(x, group_size=HIDDEN)
        y = gemm_a8w8_bpreshuffle(
            sq, shuf, ss.view(-1, 1), ws.view(-1, 1), dtype=torch.bfloat16
        )
        return y[:, : LY.IP_ROWS].contiguous()

    # eager: publish with the launch's tag, run, read back (every tag checked)
    x = _acts(S, 1)
    host.publish(0, "a.mixx", x)
    host.run(launch)
    assert host.error_words() == [0, 0, 0]
    got = host.read(0, "ip").view(S, LY.IP_ROWS)
    assert torch.equal(got.view(torch.int16), reference(x).view(torch.int16))
    host.next_step()  # a (step, launch_id) is launched once

    # CUDA graph: publish with the device-side tag, launch, copy out, step += 1
    out = torch.zeros(S * LY.IP_ROWS // 2, 2, dtype=torch.int32, device="cuda")
    step0 = host.step
    graph = host.capture(
        launch,
        before=lambda: host.publish(0, "a.mixx", x, tag=host.tag_dev()),
        after=lambda: out.copy_(host.region(0, "ip")),
    )
    for i in range(2):
        x.copy_(_acts(S, 10 + i))
        graph.replay()
        torch.cuda.synchronize()
        assert bool((out[:, 1] == LY.launch_tag(step0 + i, 0)).all())
        assert torch.equal(
            out[:, 0].contiguous().view(torch.int16),
            reference(x).view(torch.int16).reshape(-1),
        )
    assert host.error_words() == [0, 0, 0]


@needs_gpu
@pytest.mark.parametrize("S", [4, 8, 16, 32])
def test_example_rownorm_stage(S):
    host = StageHost(_key(S))
    launch = build_rownorm(S)
    NP = HIDDEN // 2

    def check(x, step):
        og = host.region(0, "og")[: S * NP]
        am = host.region(0, "og_amax")[:S]
        assert bool((og[:, 1] == LY.launch_tag(step, 0)).all())
        assert bool((am[:, 1] == LY.launch_tag(step, 0)).all())
        got = og[:, 0].contiguous().view(torch.bfloat16).view(S, HIDDEN).float()
        rstd = (x.double().pow(2).sum(-1, keepdim=True) / HIDDEN + EPS).rsqrt()
        want = x.double() * rstd
        # bf16 outputs of an fp32 sum in the kernel's order and a hardware rsqrt
        assert float((got.double() - want).abs().max() / want.abs().max()) < 6e-3
        amax = am[:, 0].contiguous().view(torch.float32)
        assert torch.equal(amax, got.abs().amax(-1))

    x = _acts(S, 3)
    host.publish(0, "a.mixx", x)
    host.run(launch)
    assert host.error_words() == [0, 0, 0]
    check(x, host.step)
    assert (
        int(host.written(0, "og").sum()) == S * NP
        and int(host.written(0, "og_amax").sum()) == S
    )
    host.next_step()
    step0 = host.step
    graph = host.capture(
        launch, before=lambda: host.publish(0, "a.mixx", x, tag=host.tag_dev())
    )
    for i in range(2):
        x.copy_(_acts(S, 20 + i))
        graph.replay()
        torch.cuda.synchronize()
        check(x, step0 + i)
    assert host.error_words() == [0, 0, 0]
