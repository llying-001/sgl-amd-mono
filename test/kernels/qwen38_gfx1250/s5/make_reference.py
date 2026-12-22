# SPDX-License-Identifier: Apache-2.0
"""Dump S5's reference cases (GPU; one gpulock run):

    python3 -m s5.make_reference [real|random] [S ...]      ->  $S5_SCRATCH/ref/<kind>_S<S>.pt

Each case: inputs (x, route), aiter's mid rows, aiter's stage-2 outputs, SGLang's MoE output, and the combine
inputs / SGLang's combined streams; plus host checks of what was captured (printed)."""

import os
import sys

import torch

from s5 import fixture, reference

OUT = os.path.join(os.environ.get("S5_SCRATCH", "/scratch"), "ref")


def make_case(F, S, seed, dev):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(S, reference.HIDDEN, generator=g) * 1.5).to(torch.bfloat16)
    ids, w = reference.route_host(F, x)
    ref = reference.moe_reference(F, x, ids, w, dev)
    # ---- host checks of the capture
    # (1) decoded mid rows x dequantized w2 reproduce aiter's stage-2 output (WMMA truncation apart)
    xd = ref["mid_codes"].view(torch.float8_e4m3fn).double() * fixture.e8m0(
        ref["mid_scales"]
    ).repeat_interleave(32, -1)
    worst = 0.0
    for t in range(S):
        for k in range(reference.NPAIR):
            wd = fixture.w2_dequant(F, int(ids[t, k]))
            exact = wd @ xd[t, k]
            got = ref["down"][t, k].double()
            worst = max(
                worst,
                ((got - exact).abs().max() / exact.abs().max().clamp_min(1e-30)).item(),
            )
    # (2) the pad channels of the mids
    pad_codes = int(ref["mid_codes"][..., reference.INTER :].ne(0).sum())
    pad_scales = ref["mid_scales"][..., reference.INTER // 32 :].unique().tolist()
    # (3) gather-reduce: plain or contracted multiply-add
    y = ref["y"]
    mism = {
        f: int(
            (
                reference.reduce_host(ref["down"], w, f).view(torch.int16)
                != y.view(torch.int16)
            ).sum()
        )
        for f in (False, True)
    }
    # ---- combine: residual streams h1, gate logits (bf16-representable), SGLang's kernel and the host model
    h1 = (torch.randn(S, reference.HC * reference.HIDDEN, generator=g) * 2.0).to(
        torch.bfloat16
    )
    logits = (
        (torch.randn(S, reference.HC, generator=g) * 3.0).to(torch.bfloat16).float()
    )
    h2 = reference.combine_reference(y, h1, logits, dev)
    cmb = {}
    for f in (False, True):
        hh = reference.combine_host(y, h1, reference.gate_host(logits), f)
        if isinstance(h2, torch.Tensor):
            d = (hh.view(torch.int16).int() - h2.view(torch.int16).int()).abs()
            cmb[f] = (int((d != 0).sum()), int(d.max()))
    ref.update(h1=h1, logits=logits, h2=h2 if isinstance(h2, torch.Tensor) else None)
    ns = len(set(ids.view(-1).tolist()))
    print(
        f"S={S} slots={ns} stage2={ref['stage2']} decode_vs_float64_rel={worst:.3e} "
        f"pad_codes_nonzero={pad_codes} pad_scale_codes={pad_scales} "
        f"reduce_mismatch(plain)={mism[False]} reduce_mismatch(fma)={mism[True]} of {y.numel()} "
        f"combine_vs_sglang(plain)={cmb.get(False)} combine_vs_sglang(fma)={cmb.get(True)} "
        f"combine_kernel={'ok' if isinstance(h2, torch.Tensor) else h2}",
        flush=True,
    )
    return ref


def main():
    kind = sys.argv[1] if len(sys.argv) > 1 else "real"
    sizes = [int(a) for a in sys.argv[2:]] or [4, 8]
    dev = torch.device("cuda:0")
    # SGLang took its gfx1250 aiter branch, and its shuffles are the functions the fixture calls
    from aiter.ops import shuffle as ash
    from sglang.srt.layers.quantization.quark.schemes import quark_w4a4_mxfp4_moe as q4

    assert q4._is_gfx1250 and q4._use_aiter_moe_layout, (
        "SGLang did not take its gfx1250 aiter branch"
    )
    assert (
        q4.moe_shuffle_weight is ash.moe_shuffle_weight
        and q4.moe_shuffle_scale is ash.moe_shuffle_scale
    )
    F = fixture.real_moe(0) if kind == "real" else fixture.random_moe(0)
    os.makedirs(OUT, exist_ok=True)
    for S in sizes:
        ref = make_case(F, S, 100 + S, dev)
        torch.save(ref, os.path.join(OUT, f"{kind}_S{S}.pt"))
    print("saved ->", OUT, flush=True)


if __name__ == "__main__":
    main()
