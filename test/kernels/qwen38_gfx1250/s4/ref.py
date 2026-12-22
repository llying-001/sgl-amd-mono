# SPDX-License-Identifier: Apache-2.0
"""S4's own reference (until B2's oracle is usable): what stock SGLang computes on gfx1250 for the
MoE front half of one layer, from the real checkpoint's tensors through SGLang's own load transforms.

* fixture: a layer's router, shared-expert gate and all 513 experts (512 routed + the shared one at
  index 512) in SGLang's post-load layouts (``quark_w4a4_mxfp4_moe.py`` gfx1250 branch: intermediate
  padded 640 -> 768, GUGU rows + 16x16 tile shuffle, n32k4 scales). Cached on disk.
* routing: SGLang's ``fused_topk`` on the BF16 router logits + ``fused_append_shared_experts_with_weights``
  (``fuse_gate=True``), the calls of ``Qwen2MoeSparseMoeBlock._forward_router_experts``.
* stage 1: ``aiter.fused_moe.fused_moe`` called as ``AiterRunnerCore.run`` calls it, with the grouped
  gfx1250 kernels' arguments captured: the MXFP8 activation codes / scales aiter's route-quant kernel
  writes, and the stage-1 kernel's output (MXFP8 codes of ``silu(g) * u`` and its E8M0 scales), which is
  what ``mid`` must carry bit for bit. The final MoE output is kept as S5's reference.
"""

import json
import os

import torch

# SGLang's startup sets this on gfx1250 (``srt/arg_groups/platform_hook.py::handle_amd_specifics``):
# aiter then runs the MXFP4 experts as a8w4 (MXFP8 activations); its own default there is a4w4.
os.environ.setdefault("AITER_FORCE_A8W4", "1")

MODEL = os.environ.get("S4_MODEL", "/model")
OUT = os.environ.get("S4_OUT", "/s4/out")
HIDDEN, INTER, INTER_PAD, N_EXP, TOPK = 2560, 640, 768, 512, 10
E = N_EXP + 1


def fixture_path(layer):
    return os.path.join(os.path.dirname(OUT.rstrip("/")), f"fix_layer{layer}.pt")


def _reader():
    from safetensors import safe_open

    with open(os.path.join(MODEL, "model.safetensors.index.json")) as f:
        index = json.load(f)["weight_map"]
    handles = {}

    def get(name):
        fn = index[name]
        if fn not in handles:
            handles[fn] = safe_open(os.path.join(MODEL, fn), framework="pt")
        return handles[fn].get_tensor(name)

    return get


def build_fixture(layer=0, prefix="model.language_model"):
    """Real tensors of ``layer`` -> SGLang's gfx1250 layouts (needs the device visible: SGLang binds its
    gfx1250 branch at import)."""
    from sglang.srt.layers.moe.utils import get_moe_weight_sizes
    from sglang.srt.layers.quantization.quark.schemes import quark_w4a4_mxfp4_moe as q4

    assert q4._is_gfx1250 and q4._use_aiter_moe_layout, (
        "SGLang did not take its gfx1250 aiter branch"
    )
    get = _reader()
    p = f"{prefix}.layers.{layer}.mlp."
    out = {
        "router": get(p + "gate.weight"),
        "sgate": get(p + "shared_expert_gate.weight"),
    }
    w13_dim, w2_dim, padded = get_moe_weight_sizes(
        INTER, is_concat=True, is_packed=True, is_aiter_moe=True
    )
    assert (w13_dim, w2_dim, padded) == (2 * INTER_PAD, INTER_PAD // 2, True), (
        w13_dim,
        w2_dim,
        padded,
    )
    w13 = torch.zeros(E, w13_dim, HIDDEN // 2, dtype=torch.uint8)
    w2 = torch.zeros(E, HIDDEN, w2_dim, dtype=torch.uint8)
    s13 = torch.zeros(E, w13_dim, HIDDEN // 32, dtype=torch.uint8)
    s2 = torch.zeros(E, HIDDEN, 2 * w2_dim // 32, dtype=torch.uint8)
    for e in range(E):
        q = p + (f"experts.{e}." if e < N_EXP else "shared_expert.")
        g, u, d = (
            get(q + n + ".weight") for n in ("gate_proj", "up_proj", "down_proj")
        )
        gs, us, ds = (
            get(q + n + ".weight_scale") for n in ("gate_proj", "up_proj", "down_proj")
        )
        assert (
            g.shape == (INTER, HIDDEN // 2)
            and d.shape == (HIDDEN, INTER // 2)
            and g.dtype == torch.uint8
        )
        # FusedMoE._load_w13 / _load_w2 with padded loading: gate rows 0.., up rows w13_dim / 2.., pad zero
        w13[e, :INTER], w13[e, INTER_PAD : INTER_PAD + INTER] = g, u
        s13[e, :INTER], s13[e, INTER_PAD : INTER_PAD + INTER] = (
            gs.view(torch.uint8),
            us.view(torch.uint8),
        )
        w2[e, :, : INTER // 2] = d
        s2[e, :, : INTER // 32] = ds.view(torch.uint8)
    keep = [0, 1, 255, 511, 512]  # raw copies of a few experts, for float references
    out["raw_ids"] = torch.tensor(keep)
    out["w13_raw"], out["s13_raw"] = w13[keep].clone(), s13[keep].clone()
    out["w2_raw"], out["s2_raw"] = w2[keep].clone(), s2[keep].clone()
    out["s13"] = q4.moe_shuffle_scale(
        s13.contiguous(), experts_cnt=E, is_guinterleave=True, gate_up=True
    )
    out["s2"] = q4.moe_shuffle_scale(s2.contiguous(), experts_cnt=E)
    out["w13"] = torch.as_tensor(
        q4.moe_shuffle_weight(w13.contiguous(), is_guinterleave=True, gate_up=True)
    )
    out["w2"] = torch.as_tensor(q4.moe_shuffle_weight(w2.contiguous()))
    for k in ("w13", "w2", "s13", "s2"):
        out[k] = out[k].contiguous().clone()
    torch.save(out, fixture_path(layer))
    return out


def fixture(layer=0):
    path = fixture_path(layer)
    return torch.load(path) if os.path.exists(path) else build_fixture(layer)


def make_x(S, seed=0, ties=False):
    """Plausible MoE-side mixer outputs: bf16 [S, 2560], rows of different scale, a few outliers."""
    gen = torch.Generator().manual_seed(1000 + seed)
    x = torch.randn(S, HIDDEN, generator=gen) * torch.logspace(-0.5, 0.5, S).view(-1, 1)
    hot = torch.randint(0, HIDDEN, (S, 8), generator=gen)
    x.scatter_(1, hot, x.gather(1, hot) * 8.0)
    return x.to(torch.bfloat16)


# ------------------------------------------------------------------ SGLang's routing
def sglang_route(x, logits_bf16, sgate):
    """(ids int32 [S, 11], weights f32 [S, 11]) as ``_forward_router_experts`` builds them."""
    from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
        fused_append_shared_experts_with_weights,
    )
    from sglang.srt.layers.moe.topk import fused_topk

    w, ids = fused_topk(
        hidden_states=x, gating_output=logits_bf16, topk=TOPK, renormalize=True
    )
    ids2, w2 = fused_append_shared_experts_with_weights(
        ids,
        w,
        None,
        1,
        N=N_EXP,
        fuse_gate=True,
        hidden_states=x,
        gate_weight=sgate,
        scale=1.0,
    )
    torch.cuda.synchronize()
    return ids2, w2


# ------------------------------------------------------------------ aiter's grouped MoE, captured
class Capture:
    """Wrap the grouped gfx1250 MoE's route / quant / GEMM calls and keep their tensors."""

    def __init__(self):
        self.gemm, self.quant, self.route, self.pre = [], [], [], []

    def __enter__(self):
        import aiter.ops.flydsl.grouped_gemm_mxfp4 as gg
        import aiter.ops.flydsl.grouped_moe_gfx1250 as gm
        import aiter.ops.flydsl.moe_kernels as mk

        self._saved = [
            (gg, "flydsl_grouped_gemm_a8w4_masked"),
            (mk, "flydsl_moe_fused_quant_preshuffle"),
            (gm, "fused_route_psum_remap"),
            (gm, "contiguous_psum_remap"),
            (gm, "flydsl_moe_scatter_preshuffle_scale"),
        ]
        self._orig = [getattr(m, n) for m, n in self._saved]
        sinks = [self.gemm, self.quant, self.route, self.route, self.pre]
        for (m, n), o, sink in zip(self._saved, self._orig, sinks):
            setattr(m, n, self._wrap(n, o, sink))
        return self

    def __exit__(self, *exc):
        for (m, n), o in zip(self._saved, self._orig):
            setattr(m, n, o)

    @staticmethod
    def _wrap(name, orig, sink):
        def f(*a, **k):
            r = orig(*a, **k)
            sink.append((name, a, k, r))
            return r

        return f


def aiter_moe(x, fx_, ids, w):
    """Run aiter's fused MoE as SGLang's runner does; return the captured stage tensors decoded per
    (row, route): dict with a1 codes / scales per row, stage-1 codes [S, 11, 768] / scales [S, 11, 24],
    the MoE output [S, 2560] and the call facts."""
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe
    from aiter.ops.flydsl.moe_common import GateMode

    S = x.shape[0]
    w13 = (
        fx_["w13"].view(torch.float4_e2m1fn_x2)
        if hasattr(torch, "float4_e2m1fn_x2")
        else fx_["w13"]
    )
    w2 = (
        fx_["w2"].view(torch.float4_e2m1fn_x2)
        if hasattr(torch, "float4_e2m1fn_x2")
        else fx_["w2"]
    )
    w13.is_shuffled = True
    w2.is_shuffled = True
    with Capture() as cap:
        out = fused_moe(
            hidden_states=x,
            w1=w13,
            w2=w2,
            topk_weight=w,
            topk_ids=ids,
            quant_type=QuantType.per_1x32,
            activation=ActivationType.Silu,
            w1_scale=fx_["s13"],
            w2_scale=fx_["s2"],
            a1_scale=None,
            a2_scale=None,
            bias1=None,
            bias2=None,
            expert_mask=None,
            doweight_stage1=False,
            hidden_pad=0,
            intermediate_pad=0,
            gate_mode=GateMode.INTERLEAVE.value,
        )
        torch.cuda.synchronize()
    assert len(cap.gemm) == 2, [c[0] for c in cap.gemm]
    (_, a1, k1, _), (_, a2, k2, _) = cap.gemm
    assert k1.get("stage1_quant_out") == 1 and k1.get("stage1_act") == 1, k1
    facts = {
        kk: k1[kk]
        for kk in ("tile_m", "tile_n", "tile_k", "m_warp", "n_warp", "stage1_act", "swiglu_limit",
                   "quant_wmma_rep", "k_waves", "contiguous_m", "a_preshuffled", "row_major_ascale",
                   "num_buffers", "persistent_workers")
        if kk in k1
    }  # fmt: skip
    facts["stage2"] = {
        kk: k2[kk]
        for kk in ("tile_m", "tile_n", "tile_k", "m_warp", "n_warp", "k_waves")
        if kk in k2
    }
    # each route's row of the expert-grouped ("contiguous") layout: the fused route kernel returns it,
    # ``contiguous_psum_remap`` rewrites ``topids_to_rows`` in place
    name, ra, _, rr = cap.route[0]
    rows = (rr[1] if name == "fused_route_psum_remap" else ra[1]).view(S, -1).long()
    a2_payload, a1_payload, a1_scale = a1[0], a1[1], a1[3]
    a2_scale, rep = k1["quant_scale"], int(k1["quant_wmma_rep"])
    cm = int(k1["contiguous_m"])
    codes2 = a2_payload.view(cm, -1)[rows]  # [S, 11, 768]
    nb2 = codes2.shape[-1] // 32
    dwpr = (2 * codes2.shape[-1] + 255) // 256
    blk = torch.arange(nb2, device=x.device)
    r = rows.unsqueeze(-1)
    at = (
        (((r // (16 * rep)) * dwpr + blk // 4) * rep + (r % (16 * rep)) // 16) * 16
        + r % 16
    ) * 4 + blk % 4
    scales2 = a2_scale.reshape(-1)[at]  # [S, 11, 24]
    codes1 = a1_payload.view(cm, -1)[rows]  # [S, 11, 2560]
    res = {
        "out": out,
        "rows": rows,
        "codes1": codes1,
        "codes2": codes2,
        "scales2": scales2,
        "facts": facts,
        "a1_scale_shape": tuple(a1_scale.shape),
        "a2_scale_shape": tuple(a2_scale.shape),
        "quant_calls": [
            (c[0], {kk: vv for kk, vv in c[2].items() if not torch.is_tensor(vv)})
            for c in cap.quant
        ],
        "pre_calls": len(cap.pre),
        "route_calls": [c[0] for c in cap.route],
    }
    # the activation scales of the rows: the compact [token, 80] buffer when aiter used it, else decoded
    if cap.pre:
        res["scales1_tok"] = cap.pre[0][1][
            0
        ].clone()  # [S, 80] row-major e8m0 of every token
    else:
        rep1 = int(cap.quant[0][2].get("wmma_rep", 1))
        nb1 = HIDDEN // 32
        blk1 = torch.arange(nb1, device=x.device)
        at1 = (
            (
                ((r // (16 * rep1)) * (nb1 // 4) + blk1 // 4) * rep1
                + (r % (16 * rep1)) // 16
            )
            * 16
            + r % 16
        ) * 4 + blk1 % 4
        res["scales1"] = a1_scale.reshape(-1)[at1]  # [S, 11, 80]
    return res


def mx8_quant_host(x):
    """aiter's RoundUp MXFP8 rule on the host: float [R, K] -> (codes uint8 [R, K], E8M0 uint8 [R, K / 32])."""
    R, K = x.shape
    xb = x.float().view(R, K // 32, 32)
    amax = xb.abs().amax(-1)
    inv = torch.tensor([0x3B124925], dtype=torch.int32).view(torch.float32).to(x.device)
    wb = (amax * inv).view(torch.int32)
    e = (((wb >> 23) & 0xFF) + ((wb & 0x7FFFFF) != 0).to(torch.int32)).clamp(0, 255)
    f = ((254 - e.clamp(max=254)) << 23).view(torch.float32)
    q = (xb * f.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.view(torch.uint8).view(R, K), e.to(torch.uint8)


def reference(S, seed=0, layer=0, dev="cuda"):
    """Everything a stage test compares against, for one random x."""
    fx_ = {
        k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in fixture(layer).items()
    }
    x = make_x(S, seed).to(dev)
    logits64 = x.double() @ fx_["router"].double().T
    sg64 = x.double() @ fx_["sgate"].double().T
    logits_bf16 = torch.nn.functional.linear(
        x, fx_["router"]
    )  # BF16 GEMM -> bf16, as SGLang's gate()
    ids, w = sglang_route(x, logits_bf16, fx_["sgate"])
    moe = aiter_moe(x, fx_, ids, w)
    return {"x": x, "fx": fx_, "logits64": logits64, "sg64": sg64, "logits_bf16": logits_bf16,
            "ids": ids, "w": w, **moe}  # fmt: skip


if __name__ == "__main__":
    import sys

    torch.manual_seed(0)
    S = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    r = reference(S)
    print("facts", r["facts"])
    print("a1_scale", r["a1_scale_shape"], "a2_scale", r["a2_scale_shape"], "quant", r["quant_calls"],
          "pre", r["pre_calls"], "route", r["route_calls"])  # fmt: skip
    print("ids", r["ids"].tolist())
    print("w", r["w"].tolist())
    print("rows", r["rows"].tolist())
    ids, w = r["ids"], r["w"]
    lg = r["logits_bf16"].float()
    # does SGLang order the top-10 by descending logit, and how do equal logits order?
    srt = torch.sort(lg, dim=1, descending=True, stable=True)
    print(
        "top10 == stable descending sort:",
        bool(torch.equal(srt.indices[:, :TOPK].int(), ids[:, :TOPK].int())),
    )
    p = torch.softmax(lg.double(), -1).gather(1, ids[:, :TOPK].long())
    p = p / p.sum(-1, keepdim=True)
    print(
        "weights vs float64 softmax/renorm: max abs",
        float((p - w[:, :TOPK].double()).abs().max()),
    )
    print(
        "shared vs sigmoid(float64 dot):",
        float((torch.sigmoid(r["sg64"].view(-1)) - w[:, TOPK].double()).abs().max()),
    )
    # activation quantization of aiter's route-quant kernel vs the host rule
    hq, hs = mx8_quant_host(r["x"])
    c1 = r["codes1"]
    print(
        "a1 codes == host rule:", bool(torch.equal(c1, hq.unsqueeze(1).expand_as(c1)))
    )
    if "scales1_tok" in r:
        print(
            "a1 scales (compact) == host rule:",
            bool(torch.equal(r["scales1_tok"].view(S, -1), hs)),
        )
    else:
        print(
            "a1 scales == host rule:",
            bool(torch.equal(r["scales1"], hs.unsqueeze(1).expand_as(r["scales1"]))),
        )
    c2, s2 = r["codes2"], r["scales2"]
    print("stage1 codes", tuple(c2.shape), "pad all zero:", bool((c2[..., INTER:] == 0).all()),
          "scales", tuple(s2.shape), "pad scales", s2[..., INTER // 32 :].unique().tolist(),
          "real scale range", int(s2[..., : INTER // 32].min()), int(s2[..., : INTER // 32].max()))  # fmt: skip
    torch.save(
        {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in r.items() if k != "fx"},
        f"{OUT}/ref_S{S}.pt",
    )
    print("saved")
