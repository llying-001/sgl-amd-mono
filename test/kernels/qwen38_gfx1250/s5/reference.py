# SPDX-License-Identifier: Apache-2.0
"""S5's reference: what stock SGLang computes on gfx1250 for the MoE down projection, the routing-weighted sum
and the HC combine, taken from the very kernels SGLang runs (private to S5 until B2's oracle is merged).

``moe_reference`` calls ``aiter.fused_moe.fused_moe`` with the arguments SGLang's aiter MoE runner builds for the
Quark MXFP4 scheme on gfx1250 (``quark_w4a4_mxfp4_moe.apply_weights`` + ``moe_runner/aiter.py``: per_1x32,
SiLU, ``GateMode.INTERLEAVE``, bf16 in / out), and records what passes between aiter's kernels:

* stage 1 (``mxfp4_tdm_fp8_*_K2560_e513_act1``, fused ``silu(g) * u`` + MXFP8 requantization) -> ``a2_payload`` /
  ``a2_scale``: the **mid** rows (FP8 codes + E8M0 scales in aiter's preshuffled layout), decoded here to one
  row a (token, rank);
* stage 2 (``mxfp4_tdm_fp8_*_K768_e513``) -> ``grouped_out``: the per-(token, rank) **down outputs**, bf16;
* ``moe_gather_reduce`` -> the MoE output ``y`` [S, 2560] bf16 = bf16(sum_k w[t, k] * down[t, k]) in rank order.

``combine_reference`` is SGLang's ``hc_combine_split`` kernel (``hc_combine.cuh``) on chosen gate logits.
"""

import os

import torch

# SGLang's startup (``arg_groups/platform_hook.handle_amd_specifics``) sets this on gfx1250: aiter then runs the
# MXFP4 experts with MXFP8 activations (A8W4); without it aiter picks FP4 activations (A4W4)
os.environ.setdefault("AITER_FORCE_A8W4", "1")

TOPK, NPAIR = 10, 11
INTER, INTER_PAD, HIDDEN, HC = 640, 768, 2560, 4
SHARED = 512


def route_host(F, x):
    """SGLang's routing on the host: softmax over the 512 router logits, top-10 renormalized, the shared expert
    appended at rank 10 with its sigmoid gate. Returns (ids int32 [S, 11], weights f32 [S, 11])."""
    xf = x.float().cpu()
    p = torch.softmax(xf @ F["router"].float().T, -1)
    w, ids = torch.topk(p, TOPK, dim=-1)
    w = w / w.sum(-1, keepdim=True)
    gate = torch.sigmoid(xf @ F["shared_gate"].float().T)  # [S, 1]
    ids = torch.cat([ids, torch.full_like(ids[:, :1], SHARED)], -1).to(torch.int32)
    return ids, torch.cat([w, gate], -1).float()


class _Capture:
    """Record the calls of aiter's grouped GEMM and gather-reduce inside one ``fused_moe``."""

    def __enter__(self):
        import aiter.ops.flydsl.grouped_gemm_mxfp4 as gg
        import aiter.ops.flydsl.grouped_moe_gfx1250 as gm

        self.gg, self.gm = gg, gm
        self.gemm, self.reduce = (
            gg.flydsl_grouped_gemm_a8w4_masked,
            gm.flydsl_moe_gather_reduce,
        )
        self.gemms, self.reduces = [], []

        def gemm(*a, **k):
            self.gemms.append((a, k))
            return self.gemm(*a, **k)

        def reduce(*a, **k):
            self.reduces.append((a, k))
            return self.reduce(*a, **k)

        gg.flydsl_grouped_gemm_a8w4_masked = gemm
        gm.flydsl_moe_gather_reduce = reduce
        return self

    def __exit__(self, *exc):
        self.gg.flydsl_grouped_gemm_a8w4_masked = self.gemm
        self.gm.flydsl_moe_gather_reduce = self.reduce


def _unshuffle_scale(a_scale, rows, rep, ndw):
    """aiter's preshuffled activation scale (``(Mtile, K / 128, wmma_rep, 16, 4)``) -> [len(rows), 4 ndw] E8M0
    bytes in row order (``moe_fused_route_quant_scatter.py``: dst_dword = tile * (ndw * rep * 16) + dword *
    rep * 16 + wmma_row * 16 + row % 16)."""
    flat = a_scale.reshape(-1).view(torch.uint8)
    rows = rows.to(torch.int64).view(-1, 1, 1)
    d = torch.arange(ndw, device=flat.device).view(1, -1, 1)
    j = torch.arange(4, device=flat.device).view(1, 1, -1)
    tile, wrow, l16 = rows // (rep * 16), (rows % (rep * 16)) // 16, rows % 16
    dw = tile * (ndw * rep * 16) + d * (rep * 16) + wrow * 16 + l16
    return flat[dw * 4 + j].reshape(-1, 4 * ndw)


def moe_reference(F, x, ids, w, dev):
    """Run SGLang's gfx1250 MoE on (x bf16 [S, 2560], ids, w) with the layer tensors F (``fixture``) and return
    the intermediate tensors (CPU)."""
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe
    from aiter.ops.flydsl.moe_common import GateMode

    E = F["w13"].shape[0]
    f4 = getattr(torch, "float4_e2m1fn_x2", torch.uint8)
    w13 = F["w13"].to(dev).view(E, 2 * INTER_PAD, HIDDEN // 2).view(f4)
    w2 = F["w2"].to(dev).view(E, HIDDEN, INTER_PAD // 2).view(f4)
    w13.is_shuffled = True
    w2.is_shuffled = True
    s13 = F["w13_scale"].to(dev).view(E, 2 * INTER_PAD // 32, -1)
    s2 = F["w2_scale"].to(dev).view(E, HIDDEN // 32, -1)
    xg, idg, wg = (
        x.to(dev).contiguous(),
        ids.to(dev).contiguous(),
        w.to(dev).contiguous(),
    )
    S = xg.shape[0]
    with _Capture() as cap:
        y = fused_moe(
            hidden_states=xg,
            w1=w13,
            w2=w2,
            topk_weight=wg,
            topk_ids=idg,
            quant_type=QuantType.per_1x32,
            activation=ActivationType.Silu,
            w1_scale=s13,
            w2_scale=s2,
            a1_scale=None,
            a2_scale=None,
            bias1=None,
            bias2=None,
            expert_mask=None,
            doweight_stage1=False,
            hidden_pad=0,
            intermediate_pad=0,
            gate_mode=GateMode.INTERLEAVE.value,
            moe_sorting_dispatch_policy=0,
        )
        torch.cuda.synchronize()
    assert len(cap.gemms) == 2 and len(cap.reduces) == 1, (
        len(cap.gemms),
        len(cap.reduces),
    )
    (a1, k1), (a2, k2) = cap.gemms
    assert (
        k1["stage1_act"] == 1 and k1["stage1_quant_out"] == 1 and k2["stage1_act"] == 0
    ), (k1, k2)
    assert k2["K"] == INTER_PAD and k2["N"] == HIDDEN and k2["n_experts"] == E
    assert k2["a_is_fp4"] == 0, (
        "aiter ran FP4 activations: AITER_FORCE_A8W4 was not in effect"
    )
    # everything below on the host (an index out of range must not reach the device)
    grouped_out, a2_payload, a2_scale = a2[0].cpu(), a2[1].cpu(), a2[3].cpu()
    (r_args, r_kw) = cap.reduces[0]
    rows, gather_w = r_args[1].cpu(), r_args[2].cpu()
    assert torch.equal(gather_w.float(), w.float()), (
        "aiter reduced with other weights than the route's"
    )
    rows = rows.view(S, NPAIR).to(torch.int64)
    M = grouped_out.numel() // HIDDEN
    assert a2_payload.numel() == M * INTER_PAD and a2_scale.numel() == M * (
        INTER_PAD // 32
    ), (
        a2_payload.shape,
        a2_scale.shape,
        grouped_out.shape,
    )
    assert (
        int(rows.min()) >= 0
        and int(rows.max()) < M
        and rows.unique().numel() == rows.numel()
    )
    rep = int(k1["quant_wmma_rep"])
    codes = (
        a2_payload.view(torch.uint8)
        .view(-1, INTER_PAD)[rows.view(-1)]
        .view(S, NPAIR, INTER_PAD)
    )
    scales = _unshuffle_scale(a2_scale, rows.view(-1), rep, INTER_PAD // 128).view(
        S, NPAIR, INTER_PAD // 32
    )
    down = grouped_out.view(-1, HIDDEN)[rows.view(-1)].view(S, NPAIR, HIDDEN)
    info = {
        k: (int(v) if isinstance(v, (int, bool)) else str(v))
        for k, v in k2.items()
        if k
        in (
            "tile_m",
            "tile_n",
            "tile_k",
            "m_warp",
            "n_warp",
            "k_waves",
            "num_buffers",
            "K",
            "N",
            "n_experts",
        )
    }
    info["quant_wmma_rep"] = rep
    return {
        "x": x.cpu(),
        "ids": ids.cpu(),
        "w": w.cpu(),
        "mid_codes": codes.clone(),  # U8 [S, 11, 768]
        "mid_scales": scales.clone(),  # U8 [S, 11, 24]
        "down": down.clone(),  # bf16 [S, 11, 2560]
        "y": y.cpu(),  # bf16 [S, 2560]
        "rows": rows,
        "stage2": info,
    }


def reduce_host(down, w, fma):
    """aiter's ``moe_gather_reduce`` on the host: acc = acc + w[t, k] * down[t, k] over k in order (fp32), bf16.
    ``fma``: the multiply-add contracted (emulated in float64)."""
    acc = torch.zeros(down.shape[0], down.shape[2], dtype=torch.float32)
    d = down.float()
    for k in range(down.shape[1]):
        wk = w[:, k : k + 1].float()
        if fma:
            acc = (acc.double() + wk.double() * d[:, k].double()).float()
        else:
            acc = acc + wk * d[:, k]
    return acc.to(torch.bfloat16)


def gate_host(logits):
    """The combine gate of gate logits f32 [S, 4] as ``hc_combine.cuh`` writes it: 2 / (1 + exp(-logit / 4)),
    fp32 (what the mixer publishes; its exp and SGLang's may differ in the last bit)."""
    return (2.0 / (1.0 + torch.exp(-logits.float() / HC))).float()


def combine_host(y, h, gate, fma=True):
    """The HC combine on the host as ``hc_combine.cuh`` writes it, for a given gate f32 [S, 4]:
    out = h + gate * y (fp32; ``fma``: contracted), bf16. y bf16 [S, 2560], h bf16 [S, 10240]."""
    S = y.shape[0]
    hv = h.float().view(S, HC, HIDDEN)
    yv = y.float().view(S, 1, HIDDEN)
    av = gate.float().view(S, HC, 1)
    if fma:
        out = (hv.double() + av.double() * yv.double()).float()
    else:
        out = hv + av * yv
    return out.to(torch.bfloat16).view(S, HC * HIDDEN)


def combine_reference(y, h, logits, dev):
    """SGLang's ``hc_combine_split`` kernel on gate logits ``logits`` [S, 4]: the normed residual is built so that
    the kernel's inject dot products are exactly ``logits`` (row t of ``n`` is one-hot at column t, and
    ``W_inj[c, t] = logits[t, c]``; every other product is an exact zero), which needs bf16-representable logits.
    Returns bf16 [S, 10240] (CPU), or the error text when SGLang's JIT module is not available."""
    try:
        from sglang.kernels.ops.elementwise.hc_combine import hc_combine_split

        S = y.shape[0]
        lg = logits.to(torch.bfloat16)
        assert torch.equal(lg.float(), logits.float()), (
            "logits must be bf16-representable"
        )
        n = torch.zeros(S, HC * HIDDEN, dtype=torch.bfloat16)
        winj = torch.zeros(HC, HC * HIDDEN, dtype=torch.bfloat16)
        for t in range(S):
            n[t, t] = 1.0
            winj[:, t] = lg[t]
        out = hc_combine_split(
            y.to(dev).contiguous(),
            h.to(dev).contiguous(),
            n.to(dev),
            winj.to(dev),
            HC,
            HIDDEN,
        )
        torch.cuda.synchronize()
        return out.cpu()
    except Exception as ex:  # noqa: BLE001
        return f"{type(ex).__name__}: {str(ex)[:300]}"
