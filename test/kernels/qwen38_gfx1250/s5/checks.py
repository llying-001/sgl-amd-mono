# SPDX-License-Identifier: Apache-2.0
"""Comparisons of a ``stage_down`` launch's outputs with S5's reference (host side)."""

import torch

from s5 import reference

HC, HIDDEN, NPART, GATE_SLOT = reference.HC, reference.HIDDEN, 160, 9


def bits(x):
    return x.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF


def bf16_ulps(a, b):
    """Per-element distance of two bf16 tensors in bf16 steps (sign-magnitude order)."""

    def key(x):
        v = bits(x)
        return torch.where(v >= 0x8000, 0x8000 - v, v)

    return (key(a) - key(b)).abs()


def ssq_host(h2):
    """The stage's sum-of-squares partials of bf16 streams [S, 10240] -> f32 [S, 4, 160], in the kernel's
    order: per channel pair o0^2 + o1^2, then the 8 pairs of a 16-channel tile by xor 4, 2, 1."""
    S = h2.shape[0]
    o = h2.float().view(S, HC, NPART, 8, 2)
    s = o[..., 0] * o[..., 0] + o[..., 1] * o[..., 1]  # [S, 4, 160, 8]
    for off in (4, 2, 1):
        s = s + s[..., [p ^ off for p in range(8)]]
    return s[..., 0]


def injp_image(gate, seed=0):
    """The ``m.injp`` region's values f32 [MIX_KSPLIT, S, 4] for a combine gate f32 [S, 4]: the gate in S1's
    slot 9, noise in the inject-partial slots (the stage must not read them)."""
    S = gate.shape[0]
    img = torch.randn(
        GATE_SLOT + 1, S, HC, generator=torch.Generator().manual_seed(seed)
    )
    img[GATE_SLOT] = gate.float()
    return img


def compare(out, ref, injp):
    """{name: value} of a launch's outputs ``out`` (``Harness.read``) against the reference case ``ref`` for the
    ``m.injp`` image ``injp`` (the gate in slot 9). Down is a bit comparison; the streams are compared bit for
    bit with the host model of ``hc_combine.cuh`` for this gate, and with SGLang's kernel when the gate is
    that of the logits ``ref`` carries its result for."""
    S = ref["x"].shape[0]
    res = {}
    res["tags_ok"] = out["down_tags_ok"] and out["h2_tags_ok"] and out["h2ssq_tags_ok"]
    d = bits(out["down"]) != bits(ref["down"])
    res["down_mismatch"] = int(d.sum())
    res["down_total"] = d.numel()
    gate = injp[GATE_SLOT]
    host = reference.combine_host(ref["y"], ref["h1"], gate, fma=True)
    u = bf16_ulps(out["h2"], host)
    res["h2_vs_host_mismatch"] = int((u != 0).sum())
    res["h2_vs_host_max_ulp"] = int(u.max())
    res["h2_total"] = u.numel()
    if ref.get("h2") is not None and torch.equal(
        gate, reference.gate_host(ref["logits"])
    ):
        u = bf16_ulps(out["h2"], ref["h2"])
        res["h2_vs_sglang_mismatch"] = int((u != 0).sum())
        res["h2_vs_sglang_max_ulp"] = int(u.max())
        hf, rf = out["h2"].float(), ref["h2"].float()
        res["h2_vs_sglang_max_rel"] = float((hf - rf).abs().max() / rf.abs().max())
    exp_ssq = ssq_host(out["h2"])
    res["ssq_bit_equal"] = bool(torch.equal(out["h2ssq"], exp_ssq))
    res["ssq_max_rel"] = float(
        ((out["h2ssq"] - exp_ssq).abs() / exp_ssq.abs().clamp_min(1e-30)).max()
    )
    res["global_equal"] = bool(
        torch.equal(bits(out["h_out"]), bits(out["h2"]))
        and torch.equal(out["hout_ssq"], out["h2ssq"])
    )
    return res


def y_probe(out, ref):
    """With h1 = 0 and the gate exactly 1 every branch of h2 is y: mismatches against SGLang's
    MoE output (aiter's gather-reduce), bit for bit."""
    S = ref["x"].shape[0]
    y4 = ref["y"].view(S, 1, HIDDEN).expand(S, HC, HIDDEN).reshape(S, HC * HIDDEN)
    d = bits(out["h2"]) != bits(y4)
    return int(d.sum()), d.numel()
