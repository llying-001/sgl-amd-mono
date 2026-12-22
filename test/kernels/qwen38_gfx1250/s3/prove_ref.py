# SPDX-License-Identifier: Apache-2.0
"""Prove the S3 torch reference (``ref.py``) against SGLang's own GDN verify kernels, bit for bit.

Runs, on random inputs in SGLang's pool layouts, exactly what ``GDNAttnBackend.forward_extend`` runs
for a target verify on gfx1250 (``TritonGDNKernel``): ``causal_conv1d_update`` (with the deduplicated
intermediate conv window), ``fused_sigmoid_gating_delta_rule_update`` with per-token state snapshots
(``intermediate_states_buffer``, ``disable_state_update``) and the gated RMS norm, and compares every
output and every state write with ``ref.core_ref``.

    python3 prove_ref.py [--R 1 2] [--seeds 3]
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref  # noqa: E402
from ref import BF16, CONV_DIM, F32, HV, IP_ROWS, KEY_DIM, QKVZ  # noqa: E402

L = 4


def make_case(R, seed, dev, slots=8, spec=8, edge=False):
    """Random stage inputs and SGLang-layout pools for R requests (generator-seeded)."""
    g = torch.Generator(device="cpu").manual_seed(seed)

    def rnd(*shape, std=1.0):
        return (torch.randn(*shape, generator=g) * std).to(dev)

    S = R * L
    ip = rnd(S, IP_ROWS, std=1.5).to(BF16)
    # b / a (gate inputs): wider, so softplus meets both sides of its threshold
    ip[:, QKVZ:] = rnd(S, 2 * HV, std=6.0 if edge else 2.5).to(BF16)
    conv_w = rnd(CONV_DIM, 4, std=0.4).to(BF16)
    a_log = (torch.rand(HV, generator=g) * 3.0 - 2.5).to(dev)  # fp32 parameter
    dt_bias = rnd(HV, std=1.0).to(BF16)
    norm_w = (1.0 + rnd(128, std=0.2)).to(BF16)
    conv_pool = rnd(slots + 1, CONV_DIM, 3, std=1.5).to(BF16)
    ssm_pool = rnd(slots + 1, HV, 128, 128, std=0.05).to(BF16)
    if edge:
        ssm_pool[1].zero_()  # a fresh request
        ssm_pool[2, :, ::7, ::5] = -0.0
        ip[0, :CONV_DIM:97] = 0.0
    perm = torch.randperm(slots, generator=g)[:R] + 1
    cache_indices = perm.to(torch.int32).to(dev)
    return dict(
        R=R, S=S, ip=ip, conv_w=conv_w, a_log=a_log, dt_bias=dt_bias, norm_w=norm_w,
        conv_pool=conv_pool, ssm_pool=ssm_pool, cache_indices=cache_indices, spec=spec,
    )  # fmt: skip


def sglang_verify(c):
    """SGLang's verify ops on case ``c`` -> the same dict as ``ref.core_ref`` (without ``ssq``)."""
    from sglang.kernels.ops.attention.fla.layernorm_gated import rms_norm_gated
    from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update

    R, S, dev = c["R"], c["S"], c["ip"].device
    ip = c["ip"]
    mixed_qkv = ip[:, :CONV_DIM].contiguous()
    z = ip[:, CONV_DIM:QKVZ].reshape(S, HV, 128).contiguous()
    b = ip[:, QKVZ : QKVZ + HV].contiguous()
    a = ip[:, QKVZ + HV :].contiguous()
    conv_states = c["conv_pool"].clone()
    ssm_states = c["ssm_pool"].clone()
    # MambaPool's verify scratch: per-token SSM snapshots, and the deduplicated conv window
    # [rows, C, L + 2] viewed as [rows, L, C, 3] (token j's window = columns j .. j + 2)
    issm = torch.zeros(c["spec"] + 1, L, HV, 128, 128, dtype=BF16, device=dev)
    icw_phys = torch.zeros(c["spec"] + 1, CONV_DIM, L + 2, dtype=BF16, device=dev)
    icw = icw_phys.as_strided(
        (c["spec"] + 1, L, CONV_DIM, 3), (icw_phys.stride(0), 1, L + 2, 1)
    )
    isi = torch.arange(R, dtype=torch.int32, device=dev)
    qsl = torch.arange(0, (R + 1) * L, L, dtype=torch.int32, device=dev)
    x = mixed_qkv.view(R, L, -1).transpose(1, 2)
    y = causal_conv1d_update(
        x,
        conv_states,
        c["conv_w"],
        None,
        "silu",
        conv_state_indices=c["cache_indices"][:R],
        intermediate_conv_window=icw,
        intermediate_state_indices=isi,
    )
    y = y.transpose(1, 2).reshape(S, -1)
    q = y[:, :KEY_DIM].reshape(1, S, 16, 128)
    k = y[:, KEY_DIM : 2 * KEY_DIM].reshape(1, S, 16, 128)
    v = y[:, 2 * KEY_DIM :].reshape(1, S, HV, 128)
    o = fused_sigmoid_gating_delta_rule_update(
        A_log=c["a_log"],
        dt_bias=c["dt_bias"],
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        initial_state_source=ssm_states,
        initial_state_indices=c["cache_indices"],
        cu_seqlens=qsl,
        use_qk_l2norm_in_kernel=True,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        is_kda=False,
        disable_state_update=True,
        intermediate_states_buffer=issm,
        intermediate_state_indices=isi,
        cache_steps=L,
        retrieve_parent_token=None,
    )
    o = o.reshape(S * HV, 128)
    og = rms_norm_gated(
        x=o,
        weight=c["norm_w"],
        bias=None,
        z=z.reshape(S * HV, 128),
        eps=ref.NORM_EPS,
        norm_before_gate=True,
        is_rms_norm=True,
        activation="sigmoid",
    )
    torch.cuda.synchronize()
    assert torch.equal(ssm_states, c["ssm_pool"]), (
        "the verify wrote a committed SSM state"
    )
    conv_touched = not torch.equal(conv_states, c["conv_pool"])
    return {
        "y": y.contiguous(),
        "win": icw_phys[:R],
        "o": o.reshape(S, HV, 128),
        "snap": issm[:R],
        "og": og.reshape(S, HV * 128),
        "conv_touched": conv_touched,
        "conv_after": conv_states,
    }


def run_ref(c, parts=1):
    ci = c["cache_indices"].long()
    return ref.core_ref(
        c["ip"], c["conv_pool"][ci], c["conv_w"], c["a_log"], c["dt_bias"], c["norm_w"],
        c["ssm_pool"][ci], c["R"], L, parts,
    )  # fmt: skip


def diff(name, got, want):
    """Bitwise comparison of two bf16 / fp32 tensors -> (mismatches, total, max |diff|)."""
    assert got.shape == want.shape and got.dtype == want.dtype, (
        name,
        got.shape,
        want.shape,
    )
    it = torch.int16 if got.dtype == BF16 else torch.int32
    bad = int((got.contiguous().view(it) != want.contiguous().view(it)).sum())
    mx = float((got.to(F32) - want.to(F32)).abs().max()) if bad else 0.0
    return bad, got.numel(), mx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--seeds", type=int, default=2)
    args = ap.parse_args()
    dev = torch.device("cuda:0")
    fails = 0
    for R in args.R:
        for seed in range(args.seeds):
            edge = seed % 2 == 1
            c = make_case(R, 1000 * R + seed, dev, edge=edge)
            sg = sglang_verify(c)
            rf = run_ref(c)
            line = [f"R={R} seed={seed} edge={int(edge)}"]
            for name in ("y", "win", "o", "snap", "og"):
                bad, tot, mx = diff(name, rf[name], sg[name])
                fails += bad != 0
                line.append(
                    f"{name}: {bad}/{tot}" + (f" (max {mx:.3g})" if bad else "")
                )
            line.append(
                f"sglang overwrote the committed conv slots: {sg['conv_touched']}"
            )
            print(" | ".join(line), flush=True)
    print(
        "PROVE_REF",
        "PASS" if fails == 0 else f"FAIL ({fails} tensors differ)",
        flush=True,
    )
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
