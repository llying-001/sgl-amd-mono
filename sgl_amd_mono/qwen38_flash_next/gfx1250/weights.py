# SPDX-License-Identifier: Apache-2.0
"""The layer views the Qwen3.8-Flash-Next gfx1250 launches read, from SGLang's
params, and the startup checks that refuse any other layout.

On gfx1250 (MI455) SGLang holds the Quark checkpoint as

* GDN input projection: ONE packed FP8 tensor ``linear_attn._fused_in_proj_weight``
  [16512, 2560] (rows q 0:2048, k 2048:4096, v 4096:10240, z 10240:16384, b
  16384:16432, a 16432:16480, zero 16480:16512), every 16-row block in AITER's
  (16, 16) shuffle, with the F32 per-row scale ``_fused_in_proj_scale`` [16512, 1]
  (``Qwen3_5GatedDeltaNet._finalize_fused_fp8_in_proj``);
* the other per-channel FP8 linears (GDN ``out_proj``; QSA ``qkv_proj``,
  ``indexer.index_qk_proj``, ``o_proj``): (16, 16)-shuffled [N, K], kept behind a
  transposed view, with an F32 scale [N, 1];
* the MXFP4 experts in AITER's gfx1250 A8W4 layout: ``w13_weight`` U8 [513, 1536,
  1280] (intermediate padded 640 -> 768, gate / up rows interleaved GUGU, then the
  16 x 16 byte-tile shuffle), ``w2_weight`` U8 [513, 2560, 384], E8M0 scales in the
  n32k4 layout ``w13_weight_scale`` [513, 48, 2560] / ``w2_weight_scale`` [513, 80,
  768], the shared expert fused at index 512;
* everything else (hyper-connection norms and mixers, router, shared-expert gate,
  GDN conv / A_log / dt_bias / gated norm, q / k norms, PLE, MTP input fusion) in
  BF16 (``A_log`` F32) exactly as the checkpoint stores it, row-major [out, in].

The launches read ALL of these in place: the BF16 WMMA takes row-major tiles and
the FP8 / A8W4 WMMAs take AITER's shuffles as they are.
The only copy is the PLE n-gram metadata
table (35 int64). Each pointer the kernel reads is checked first (dtype, shape,
contiguity, shuffle): a weight in another layout would not fault, it would
produce plausible garbage.
"""

from __future__ import annotations

from typing import Optional

import torch

from . import layout as LY
from .config import (
    GDN_CONV_DIM,
    GDN_HV,
    GDN_QKVZ,
    HC_DIM,
    HC_LOWRANK,
    HIDDEN,
    N_EXPERTS,
)

# The SGLang names this module reads, by file under the sglang package (``f(p)``: a
# parameter, ``"x"``: a string literal); test/unit/test_contract.py pins them.
SGLANG_READS = {
    "srt/layers/quantization/fp8_utils.py": ("use_aiter_bpreshuffle_gemm",),
    "srt/layers/moe/fused_moe_triton/layer.py": (
        "num_fused_shared_experts",
        "moe_runner_config",
    ),
    "srt/layers/quantization/quark/schemes/quark_w4a4_mxfp4_moe.py": (
        "w13_weight",
        "w2_weight",
        "w13_weight_scale",
        "w2_weight_scale",
        "is_shuffled",
    ),
    "srt/layers/quantization/quark/schemes/quark_w8a8_fp8.py": (
        "weight",
        "weight_scale",
    ),
    "srt/layers/moe/moe_runner/base.py": ("activation",),
    "srt/layers/hyperconnection.py": (
        "hc_norm",
        "input_mix_weight_down",
        "input_mix_weight_up",
        "block_inject_weight",
    ),
    "srt/models/qwen3_5.py": (
        "layers",
        "mlp",
        "linear_attn",
        "conv1d",
        "A_log",
        "dt_bias",
        "norm",
        "in_proj_qkvz",
        "in_proj_ba",
        "finalize_fused_in_proj",
        "_fused_in_proj_weight",
        "_fused_in_proj_scale",
        "_fused_in_proj_qkvz_width",
        "_fused_in_proj_ba_width",
        "out_proj",
        "qkv_proj",
        "o_proj",
        "q_norm",
        "k_norm",
    ),
    "srt/layers/attention/qsa/qsa_indexer.py": (
        "index_qk_proj",
        "q_layernorm",
        "k_layernorm",
    ),
    "srt/models/qwen2_moe.py": ("gate", "shared_expert_gate", "experts"),
    "srt/models/qwen4_exp_mtp.py": (
        "model",
        "pre_fc_norm_embedding",
        "pre_fc_norm_hidden",
        "fc_embedding",
        "fc_hidden",
    ),
    "srt/models/qwen4_exp.py": (
        "attn_hyper_connection",
        "mlp_hyper_connection",
        "hyper_connection_mixer",
        "indexer",
        "ple",
        "ple_embedding",
        "ngram_embedding",
        '"layer_multipliers"',
        '"ngram_heads_vocab_sizes"',
        '"ngram_heads_offsets"',
        '"weight_scale"',
        "key_proj",
        "value_proj",
        "norm_key",
        "norm_query",
        "norm_conv",
    ),
}

_BF16, _F32, _FP8 = torch.bfloat16, torch.float32, torch.float8_e4m3fn
_HC_NAMES = ("attn_hyper_connection", "mlp_hyper_connection")
# the packed GDN input projection's rows: qkvz, then b and a, padded to 64
IP_QKVZ, IP_BA = GDN_QKVZ, 2 * GDN_HV
IP_ROWS = LY.IP_PACKED_ROWS  # 16512

# The per-channel FP8 linears a layer's launches read besides the packed GDN input
# projection: kernel name -> (SGLang param path in the decoder layer, N, K)
GDN_PROJ = {"out": ("linear_attn.out_proj", HIDDEN, 6144)}
# the QSA decoder layer holds qkv_proj / o_proj itself and the QSA indexer as .indexer
QSA_PROJ = {
    "qp": ("qkv_proj", LY.QP_RG_QKV * 16, HIDDEN),
    "qp2": ("indexer.index_qk_proj", LY.QP_ROWS - LY.QP_RG_QKV * 16, HIDDEN),
    "out": ("o_proj", HIDDEN, 6144),
}
# check mode: the checkpoint tensors each FP8 view holds, in row order
# (kernel name -> checkpoint names in the layer), by layer kind
CHECK_SOURCES = {
    "gdn": {
        "ip": (
            "linear_attn.in_proj_qkv",
            "linear_attn.in_proj_z",
            "linear_attn.in_proj_b",
            "linear_attn.in_proj_a",
        ),
        "out": ("linear_attn.out_proj",),
    },
    "qsa": {
        "qp": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
        "qp2": ("self_attn.indexer.index_qk_proj",),
        "out": ("self_attn.o_proj",),
    },
}


def _hc_tensors(prefix: str, inject: bool = True) -> dict:
    out = {
        f"{prefix}.hc_norm.weight": ((HC_DIM,), (_BF16,)),
        f"{prefix}.input_mix_weight_down.weight": ((HC_LOWRANK, HC_DIM), (_BF16,)),
        f"{prefix}.input_mix_weight_up.weight": ((HC_DIM, HC_LOWRANK), (_BF16,)),
    }
    if inject:
        out[f"{prefix}.block_inject_weight.weight"] = ((4, HC_DIM), (_BF16,))
    return out


# The BF16 (and F32) tensors of a layer the launches read in place, by the
# checkpoint's name in the layer -> (SGLang's param path in the decoder layer,
# shape, dtype). SGLang's loader drops the checkpoint's ``self_attn.``; it keeps
# ``A_log`` as an F32 param.
def _small(kind: str, ple: bool) -> dict:
    t = {}
    for hc in _HC_NAMES:
        t.update({k: (k, *v) for k, v in _hc_tensors(hc).items()})
    t["mlp.gate.weight"] = ("mlp.gate.weight", (N_EXPERTS, HIDDEN), (_BF16,))
    t["mlp.shared_expert_gate.weight"] = (
        "mlp.shared_expert_gate.weight",
        (1, HIDDEN),
        (_BF16,),
    )
    if kind == "gdn":
        # SGLang's recurrence reads A_log in F32 and evaluates exp in the kernel;
        # dt_bias and the gated norm's weight stay bf16
        t["linear_attn.A_log"] = ("linear_attn.A_log", (GDN_HV,), (_F32,))
        t["linear_attn.dt_bias"] = ("linear_attn.dt_bias", (GDN_HV,), (_BF16,))
        t["linear_attn.norm.weight"] = ("linear_attn.norm.weight", (128,), (_BF16,))
        t["linear_attn.conv1d.weight"] = (
            "linear_attn.conv1d.weight",
            (GDN_CONV_DIM, 1, 4),
            (_BF16,),
        )
    else:
        for sg, n in (
            ("q_norm.weight", 256),
            ("k_norm.weight", 256),
            ("indexer.q_layernorm.weight", 128),
            ("indexer.k_layernorm.weight", 128),
        ):
            t[f"self_attn.{sg}"] = (sg, (n,), (_BF16,))
    if ple:
        for name, shape in (
            ("key_proj.weight", (HC_DIM, HIDDEN)),
            ("value_proj.weight", (HIDDEN, HIDDEN)),
            ("norm_key.weight", (HC_DIM,)),
            ("norm_query.weight", (HC_DIM,)),
            ("norm_conv.weight", (HC_DIM,)),
            ("conv1d.weight", (HC_DIM, 1, 4)),
        ):
            t[f"ple.{name}"] = (f"ple.{name}", shape, (_BF16,))
    return t


def _attr(module, path: str):
    """The object at dotted ``path`` under ``module``, or None."""
    obj = module
    for part in path.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


def _get(module, path: str):
    """The tensor at dotted ``path`` under ``module`` (a param's data), or None."""
    obj = _attr(module, path)
    return obj.data if isinstance(obj, torch.nn.Parameter) else obj


def _dtype_name(dtype) -> str:
    return str(dtype).replace("torch.", "")


def _tensor_reason(t, shape, dtypes, what: str) -> Optional[str]:
    if not isinstance(t, torch.Tensor):
        return f"no {what}"
    if tuple(t.shape) != tuple(shape) or t.dtype not in dtypes:
        want = " or ".join(_dtype_name(d) for d in dtypes)
        return (
            f"{what} is {_dtype_name(t.dtype)} {tuple(t.shape)}, the"
            f" kernel reads {want} {tuple(shape)}"
        )
    if not t.is_contiguous():
        return f"{what} is not contiguous"
    return None


def moe_reasons(experts) -> list[str]:
    """What the kernel assumes of SGLang's FusedMoE params on gfx1250: AITER's
    A8W4 layout. The n32k4 scale shapes are the witness of that load branch
    (``quark_w4a4_mxfp4_moe.py``): the same branch interleaves the gate / up rows
    (GUGU) before the tile shuffle, which no shape shows."""
    reasons = []
    if getattr(experts, "num_fused_shared_experts", 0) != 1:
        reasons.append(
            "needs the shared expert fused into the FusedMoE as expert 512 (AITER "
            "shared-expert fusion)"
        )
    activation = getattr(getattr(experts, "moe_runner_config", None), "activation", None)  # fmt: skip
    if activation not in (None, "silu"):
        reasons.append(f"expert activation {activation!r}, the kernel runs silu")
    E = N_EXPERTS + 1
    for name, shape in (
        ("w13_weight", (E, LY.GU_ROWS, HIDDEN // 2)),
        ("w2_weight", (E, HIDDEN, LY.DN_K // 2)),
        ("w13_weight_scale", (E, LY.GU_SR, HIDDEN)),
        ("w2_weight_scale", (E, LY.DN_SR, LY.DN_K)),
    ):
        t = _get(experts, name)
        is_weight = name.endswith("_weight")
        if not is_weight and isinstance(t, torch.Tensor) and t.element_size() == 1:
            dtype = t.dtype  # E8M0 bytes, whichever 1-byte dtype holds them
        else:
            dtype = torch.uint8
        why = _tensor_reason(t, shape, (dtype,), f"experts.{name}")
        if why is not None:
            if not is_weight and isinstance(t, torch.Tensor):
                why += (
                    " (AITER's gfx1250 A8W4 layout: GUGU rows, n32k4 scales; "
                    "SGLANG_USE_AITER on gfx1250 lays the MXFP4 experts out so)"
                )
            reasons.append(why)
        elif is_weight and not getattr(_attr(experts, name), "is_shuffled", False):
            reasons.append(
                f"experts.{name} is not in AITER's tile shuffle (SGLANG_USE_AITER "
                "on gfx1250 shuffles the MXFP4 expert weights at load)"
            )
    return reasons


def _fp8_reason(w, sc, name: str, n: int, k: int) -> Optional[str]:
    """A per-channel FP8 linear as SGLang keeps it on gfx1250: ``w`` the [K, N]
    transposed view of a contiguous [N, K] (16, 16)-shuffled weight (or that
    [N, K] itself), ``sc`` its F32 scale of N elements."""
    from sglang.srt.layers.quantization.fp8_utils import use_aiter_bpreshuffle_gemm

    if not isinstance(w, torch.Tensor):
        return f"no {name}.weight"
    if w.dtype != _FP8:
        return (
            f"{name}.weight is {_dtype_name(w.dtype)}, the kernel reads FP8 E4M3 "
            "(Quark W8A8)"
        )
    if not isinstance(sc, torch.Tensor):
        # SGLang serves a linear it cannot pre-shuffle dequantized
        return f"{name} has no per-channel weight scale"
    if sc.dtype != _F32 or not sc.is_contiguous() or sc.numel() != n:
        return (
            f"{name}.weight_scale is {_dtype_name(sc.dtype)} [{sc.numel()}], the "
            f"kernel reads float32 [{n}]"
        )
    wt = w.t() if tuple(w.shape) == (k, n) else w
    if tuple(wt.shape) != (n, k) or not wt.is_contiguous():
        return (
            f"{name}.weight is {tuple(w.shape)} with strides {w.stride()}, the kernel "
            f"reads a contiguous [{n}, {k}]"
        )
    if not use_aiter_bpreshuffle_gemm(n):
        return (
            f"{name}: SGLang does not pre-shuffle an FP8 linear of {n} rows for "
            "AITER's bpreshuffle GEMM here, the kernel reads the (16, 16) shuffle"
        )
    return None


def proj_reasons(layer, table: dict) -> list[str]:
    """What the kernel assumes of SGLang's per-channel FP8 linears."""
    reasons = []
    for _, (name, n, k) in table.items():
        why = _fp8_reason(
            _get(layer, f"{name}.weight"), _get(layer, f"{name}.weight_scale"), name, n, k
        )  # fmt: skip
        if why is not None:
            reasons.append(why)
    return reasons


def in_proj_reasons(layer) -> list[str]:
    """The packed GDN input projection SGLang builds after load on gfx1250 for
    decode- and verify-sized batches (``_finalize_fused_fp8_in_proj``)."""
    la = getattr(layer, "linear_attn", None)
    # SGLang packs it only before its graph capture, after this check and the build
    # (``prepare_before_cuda_graph_capture``): have it pack now. The method returns
    # at once where the tensor exists, so SGLang's own call then changes nothing.
    pack = getattr(la, "finalize_fused_in_proj", None)
    if pack is not None:
        pack()
    w = getattr(la, "_fused_in_proj_weight", None)
    sc = getattr(la, "_fused_in_proj_scale", None)
    what = "linear_attn._fused_in_proj_weight"
    if not isinstance(w, torch.Tensor) or not isinstance(sc, torch.Tensor):
        return [
            f"no {what} / _scale: SGLang did not pack the FP8 GDN input projection "
            "(LoRA, SGLANG_QWEN35_PACKED_IN_PROJ=0, or in_proj weights it does not "
            "pre-shuffle), the kernel reads the packed [16512, 2560]"
        ]
    reasons = []
    why = _tensor_reason(w, (IP_ROWS, HIDDEN), (_FP8,), what)
    if why is not None:
        reasons.append(why)
    why = _tensor_reason(sc, (IP_ROWS, 1), (_F32,), "linear_attn._fused_in_proj_scale")
    if why is not None:
        reasons.append(why)
    widths = (
        getattr(la, "_fused_in_proj_qkvz_width", None),
        getattr(la, "_fused_in_proj_ba_width", None),
    )
    if widths != (IP_QKVZ, IP_BA):
        reasons.append(
            f"the packed GDN input projection holds {widths} qkvz / ba rows, the "
            f"kernel reads {(IP_QKVZ, IP_BA)}"
        )
    return reasons


def small_reasons(layer, kind: str, ple: bool) -> list[str]:
    return [
        why
        for _, (path, shape, dtypes) in _small(kind, ple).items()
        if (why := _tensor_reason(_get(layer, path), shape, dtypes, path)) is not None
    ]


def layer_reasons(layer, i: int, kind: str, *, block_fp8: bool = False) -> list[str]:
    """Every assumption the kernel makes of decoder layer ``i`` (a ``kind`` layer),
    as "layer i: ..." reasons; none raises."""
    if block_fp8:
        return [f"layer {i}: the gfx1250 kernel reads the Quark MXFP4 checkpoint only"]
    mlp = getattr(layer, "mlp", None)
    reasons = moe_reasons(getattr(mlp, "experts", None))
    if kind == "gdn":
        reasons += in_proj_reasons(layer)
    reasons += proj_reasons(layer, GDN_PROJ if kind == "gdn" else QSA_PROJ)
    reasons += small_reasons(layer, kind, ple=getattr(layer, "ple", None) is not None)
    return [f"layer {i}: {why}" for why in reasons]


def mixer_reasons(mixer) -> list[str]:
    """The model-level hyper-connection mixer (no combine)."""
    return [
        f"hyper_connection_mixer: {why}"
        for path, (shape, dtypes) in _hc_tensors("m", inject=False).items()
        if (why := _tensor_reason(_get(mixer, path[2:]), shape, dtypes, path[2:]))
        is not None
    ]


# ---------------------------------------------------------------- views
def moe_params(experts) -> dict:
    """SGLang's FusedMoE params in AITER's gfx1250 A8W4 layout, read in place."""
    return {
        "gu": experts.w13_weight.data,
        "gu_s": experts.w13_weight_scale.data.view(torch.uint8),
        "dn": experts.w2_weight.data,
        "dn_s": experts.w2_weight_scale.data.view(torch.uint8),
    }


def _fp8_view(layer, name: str, n: int, k: int):
    """(the contiguous (16, 16)-shuffled [N, K] weight, its F32 scale [N]) of an
    SGLang per-channel FP8 linear: views of SGLang's own storage."""
    w, sc = _get(layer, f"{name}.weight"), _get(layer, f"{name}.weight_scale")
    wt = w.t() if tuple(w.shape) == (k, n) else w
    assert tuple(wt.shape) == (n, k) and wt.is_contiguous(), (name, w.shape)
    return wt, sc.reshape(-1)


def proj_params(layer, table: dict) -> dict:
    """The layer's FP8 linears: kernel name -> (weight [N, K], scale [N])."""
    return {key: _fp8_view(layer, name, n, k) for key, (name, n, k) in table.items()}


def in_proj_params(layer):
    """The packed GDN input projection (weight [16512, 2560], scale [16512])."""
    la = layer.linear_attn
    return la._fused_in_proj_weight, la._fused_in_proj_scale.reshape(-1)


def _hc_views(layer, name: str, inject: bool = True) -> dict:
    hc = getattr(layer, name) if name else layer
    views = {
        "norm": hc.hc_norm.weight.data,
        "down": hc.input_mix_weight_down.weight.data,
        "up": hc.input_mix_weight_up.weight.data,
    }
    if inject:
        views["inj"] = hc.block_inject_weight.weight.data
    return views


def _common_views(layer) -> dict:
    return {
        "hca": _hc_views(layer, "attn_hyper_connection"),
        "hcm": _hc_views(layer, "mlp_hyper_connection"),
        "router": layer.mlp.gate.weight.data,
        "sgate": layer.mlp.shared_expert_gate.weight.data,
        "moe": moe_params(layer.mlp.experts),
    }


def _log_copies(copies: dict, kind: str, ids: tuple, views, params: set) -> None:
    """Record every view that is not SGLang's own storage."""
    if isinstance(views, torch.Tensor):
        if views.untyped_storage().data_ptr() not in params:
            copies[(kind, *ids)] = views
    elif isinstance(views, dict):
        for name, v in views.items():
            _log_copies(copies, kind, (*ids, name), v, params)
    elif isinstance(views, tuple):
        for j, v in enumerate(views):
            _log_copies(copies, kind, (*ids, j), v, params)


def param_ptrs(model) -> set:
    """The storages SGLang holds for ``model``: its params and buffers, and the
    packed GDN input projections it derives from them at load."""
    ptrs = {p.untyped_storage().data_ptr() for p in model.parameters()}
    ptrs |= {b.untyped_storage().data_ptr() for b in model.buffers()}
    for mod in model.modules():
        for name in ("_fused_in_proj_weight", "_fused_in_proj_scale"):
            t = getattr(mod, name, None)
            if isinstance(t, torch.Tensor):
                ptrs.add(t.untyped_storage().data_ptr())
    return ptrs


def layer_views(
    layer, i: int, kind: str, copies: dict, params: set, *, block_fp8: bool = False
) -> dict:
    """Decoder layer ``i``'s views, every one SGLang's own storage:

    GDN: hca / hcm {norm, down, up, inj}, ip + ip_s (the packed input projection),
    conv_w [10240, 4], a_log (F32), dt_bias, norm_w, out + out_s, router, sgate,
    moe {gu, gu_s, dn, dn_s}, and ple {wk, wv, nk, nq, nc, cw} on the PLE layer.
    QSA: hca / hcm, qp + qp_s (qkv_proj), qp2 + qp2_s (index_qk_proj), out +
    out_s (o_proj), qnorm, knorm, iqnorm, iknorm, router, sgate, moe.
    """
    assert not block_fp8, "the gfx1250 kernel reads the Quark MXFP4 checkpoint"
    views = _common_views(layer)
    if kind == "gdn":
        la = layer.linear_attn
        views["ip"], views["ip_s"] = in_proj_params(layer)
        views["out"], views["out_s"] = proj_params(layer, GDN_PROJ)["out"]
        views["conv_w"] = la.conv1d.weight.data.view(GDN_CONV_DIM, 4)
        views["a_log"] = la.A_log.data
        views["dt_bias"] = la.dt_bias.data
        views["norm_w"] = la.norm.weight.data
    else:
        proj = proj_params(layer, QSA_PROJ)
        (views["qp"], views["qp_s"]) = proj["qp"]
        (views["qp2"], views["qp2_s"]) = proj["qp2"]
        (views["out"], views["out_s"]) = proj["out"]
        views["qnorm"] = layer.q_norm.weight.data
        views["knorm"] = layer.k_norm.weight.data
        views["iqnorm"] = layer.indexer.q_layernorm.weight.data
        views["iknorm"] = layer.indexer.k_layernorm.weight.data
    if getattr(layer, "ple", None) is not None:
        ple = layer.ple
        views["ple"] = {
            "wk": ple.key_proj.weight.data,
            "wv": ple.value_proj.weight.data,
            "nk": ple.norm_key.weight.data,
            "nq": ple.norm_query.weight.data,
            "nc": ple.norm_conv.weight.data,
            "cw": ple.conv1d.weight.data.view(HC_DIM, 4),
        }
    _log_copies(copies, f"{kind} layer", (i,), views, params)
    return views


def checkpoint_dict(layer, kind: str, ple: bool) -> dict:
    """The layer's BF16 / F32 tensors by their checkpoint names in the layer:
    SGLang's params, read in place (check mode compares them with the
    checkpoint)."""
    return {ck: _get(layer, path) for ck, (path, _, _) in _small(kind, ple).items()}


def check_views(layer, kind: str) -> dict:
    """The FP8 views check mode compares with the checkpoint: kernel name ->
    (weight [N, K], scale [N]) (``CHECK_SOURCES`` names their checkpoint
    tensors)."""
    views = proj_params(layer, GDN_PROJ if kind == "gdn" else QSA_PROJ)
    if kind == "gdn":
        views["ip"] = in_proj_params(layer)
    return views


def mixer_views(mixer, copies: dict, params: set) -> dict:
    """The model-level hyper-connection mixer (no combine): {norm, down, up}."""
    views = _hc_views(mixer, "", inject=False)
    _log_copies(copies, "final mixer", (), views, params)
    return views


def ngram_views(ple_layer, copies: dict, params: set) -> dict:
    """Layer 1's PLE n-gram embedding: the FP8 table and its scale in place, and the
    int64 metadata (layer multipliers, per-head vocab sizes and offsets) as one
    table (the one copy the launches read)."""
    emb = ple_layer.ple_embedding
    meta = (
        torch.cat(
            [
                emb.layer_multipliers,
                emb.ngram_heads_vocab_sizes,
                emb.ngram_heads_offsets,
            ]
        )
        .to(dtype=torch.int64)
        .contiguous()
    )
    _log_copies(copies, "ngram metadata", (1,), meta, params)
    return {
        "meta": meta,
        "table": emb.ngram_embedding.weight,
        "scale": emb.ngram_embedding.weight_scale,
    }


def ngram_reasons(ple_layer) -> list[str]:
    emb = getattr(ple_layer, "ple_embedding", None)
    table = getattr(getattr(emb, "ngram_embedding", None), "weight", None)
    reasons = []
    if not isinstance(table, torch.Tensor) or table.dtype != _FP8:
        reasons.append(
            "layer 1: the PLE n-gram table must be FP8 E4M3 (the PLEFP8 checkpoint, "
            'text_config.ple_embedding_dtype="float8_e4m3fn")'
        )
    elif table.shape[1] != LY.NGRAM_DIM or table.device.type == "cpu":
        reasons.append(
            f"layer 1: the PLE n-gram table is {tuple(table.shape)} on "
            f"{table.device}, the kernel reads it as a device pointer [n, "
            f"{LY.NGRAM_DIM}] (no --ple-offload-embedding)"
        )
    return reasons


# ---------------------------------------------------------------- the MTP draft
_MTP_FUSION = {
    "pre_fc_norm_embedding.weight": (HIDDEN,),
    "pre_fc_norm_hidden.weight": (HC_DIM,),
    "fc_embedding.weight": (HIDDEN, HIDDEN),
    "fc_hidden.weight": (HIDDEN, HIDDEN),
}


def mtp_reasons(lm, *, block_fp8: bool = False) -> list[str]:
    """What the draft launch assumes of SGLang's ``Qwen4ExpForCausalLMMTP``: its QSA
    layer, its input fusion (separate embedding / hidden projections) and its mixer."""
    layers = getattr(getattr(lm, "model", None), "layers", None)
    if layers is None or len(layers) != 1:
        return ["the MTP draft must hold one decoder layer"]
    reasons = layer_reasons(layers[0], 0, "qsa", block_fp8=block_fp8)
    reasons += [
        f"MTP input fusion: {why}"
        for name, shape in _MTP_FUSION.items()
        if (why := _tensor_reason(_get(lm, name), shape, (_BF16,), name)) is not None
    ]
    reasons += mixer_reasons(getattr(lm.model, "hyper_connection_mixer", None))
    return reasons


def mtp_views(lm, copies: dict, params: set, *, block_fp8: bool = False) -> dict:
    """The MTP draft's views, SGLang's own storage: {layer (a QSA layer's views),
    pe, ph (the pre-fusion norms), fce, fch (fc_embedding / fc_hidden, row-major),
    final {norm, down, up}}."""
    assert not block_fp8, "the gfx1250 kernel reads the Quark MXFP4 checkpoint"
    views = {
        "layer": layer_views(lm.model.layers[0], 0, "qsa", {}, params),
        "pe": lm.pre_fc_norm_embedding.weight.data,
        "ph": lm.pre_fc_norm_hidden.weight.data,
        "fce": lm.fc_embedding.weight.data,
        "fch": lm.fc_hidden.weight.data,
        "final": _hc_views(lm.model.hyper_connection_mixer, "", inject=False),
    }
    _log_copies(copies, "mtp", (), views, params)
    return views
