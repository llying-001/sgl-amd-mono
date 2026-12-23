# SPDX-License-Identifier: Apache-2.0
"""A tape of the leaf kernel calls of a forward: SGLang's and aiter's ops, by name,
with a position-sensitive checksum of every tensor argument before and after the
call and of every output.

The proof that the reference oracle is SGLang's forward is made with two tapes of
the same step from the same pool state: one of SGLang's own forward, one of the
oracle's chain. They must list the same ops in the same order, with the same
scalars and bit-identical tensors going in and coming out. The first entry that
differs names the op and the argument, so a plumbing error in the oracle (a wrong
slot, stride or flag) is found where it happens, not at the logits.
"""

from __future__ import annotations

import importlib
import inspect
import sys
from dataclasses import dataclass, field

import torch

# "module:attribute" (a function, or Class.method) of every leaf op a verify,
# draft extend or draft decode forward of Qwen3.8-Flash-Next runs on gfx1250
LEAF_OPS = (
    "sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm:grouped_gemma_rmsnorm",
    "sglang.kernels.ops.layernorm.minimax_m3_rmsnorm:gemma_rmsnorm",
    "sglang.kernels.ops.gemm.hc_mix_twopass:hc_mix_twopass",
    "sglang.kernels.ops.elementwise.hc_combine:hc_combine_split",
    "sglang.srt.layers.quantization.fp8_utils:apply_fp8_linear",
    "aiter.ops.gemm_op_a8w8:gemm_a8w8_bpreshuffle",
    "sglang.kernels.ops.attention.triton_gdn_fused_proj:fused_qkvzba_split_reshape_cat_contiguous",
    "sglang.kernels.ops.attention.triton_gdn_fused_proj:fused_qkv_split_gdn_prefill",
    "sglang.kernels.ops.mamba.causal_conv1d_triton:causal_conv1d_update",
    "sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent:fused_sigmoid_gating_delta_rule_update",
    "sglang.kernels.ops.attention.fla.layernorm_gated:_layer_norm_fwd",
    "aiter.tuned_gemm:TunedGemm.mm",
    "sglang.srt.layers.moe.topk:fused_topk",
    "sglang.kernels.ops.moe.fused_moe_triton_kernels:fused_append_shared_experts_with_weights",
    "aiter.fused_moe:fused_moe",
    "aiter.ops.flydsl.moe_kernels:flydsl_moe_topids_to_rows",
    "aiter.ops.flydsl.moe_kernels:flydsl_moe_fused_quant_preshuffle",
    "aiter.ops.flydsl.grouped_gemm_mxfp4:flydsl_grouped_gemm_a8w4_masked",
    "aiter.ops.flydsl.grouped_moe_gfx1250:flydsl_moe_gather_reduce",
    "sglang.srt.layers.qk_norm:fused_qk_gemma_rmsnorm_with_gate",
    "sglang.kernels.ops.attention.rotary_triton:triton_mrope_fused",
    "sglang.kernels.ops.attention.qsa_indexer:qsa_index_q_norm_rope_store",
    "sglang.kernels.ops.attention.qsa_indexer:qsa_index_k_compress_store",
    "sglang.srt.layers.attention.qsa.mqa:qsa_mqa_decode",
    "sglang.srt.layers.attention.qsa.kernel:qsa_decode_topk",
    "sglang.srt.layers.attention.qsa.kernel:expand_qsa_block_indices",
    "sglang.kernels.ops.kvcache.kvcache:store_cache",
    "sglang.srt.mem_cache.memory_pool:_fp8_store_kv",
    "sglang.srt.layers.attention.qsa.sparse_attn:sparse_gqa_decode_splitk_triton",
    "sglang.kernels.ops.elementwise.elementwise:fused_sigmoid_mul",
    "sglang.kernels.ops.embeddings.qwen4_ngram:fused_qwen4_ngram_hash",
    "sglang.kernels.ops.elementwise.qwen4_gate:fused_qwen4_gate_reduce",
    "sglang.kernels.ops.mamba.qwen4_short_conv:fused_qwen4_verify_conv",
    "sglang.srt.layers.attention.qwen_sparse_attn_backend:QSAMTPSharedSparseIndices.capture",
    "sglang.srt.layers.attention.qwen_sparse_attn_backend:QSAMTPSharedSparseIndices.lookup",
    "torch.nn.functional:embedding",
    "torch.nn.functional:linear",
)
# tensors past this many elements (the pools) are not summed: their content is
# compared once, after the step
MAX_SUM_ELEMENTS = 1 << 23
_MIX = 0x9E3779B97F4A7C15
_MASK = (1 << 63) - 1


def checksum(t: torch.Tensor) -> int:
    """A position-sensitive 63-bit checksum of a tensor's bytes."""
    if t.numel() == 0:
        return 0
    x = t.detach()
    if x.dtype == torch.bool:
        x = x.to(torch.uint8)
    x = x.contiguous()
    size = x.element_size()
    view = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[size]
    v = x.view(view).flatten().to(torch.int64)
    w = torch.arange(1, v.numel() + 1, device=v.device, dtype=torch.int64)
    return int(((v + 0x1234567) * (w * 2654435761 + 97)).sum().item()) & _MASK


def _describe(v, sums: bool, depth: int = 0):
    """A comparable description of an argument or result."""
    if isinstance(v, torch.Tensor):
        head = (str(v.dtype).replace("torch.", ""), tuple(v.shape))
        if not sums:
            return head
        if v.numel() > MAX_SUM_ELEMENTS:
            return head + ("pool",)
        return head + (checksum(v),)
    if isinstance(v, (bool, int, float, str, type(None))):
        return v
    if isinstance(v, (list, tuple)) and depth < 3:
        return tuple(_describe(x, sums, depth + 1) for x in v)
    if isinstance(v, dict) and depth < 3:
        return tuple((k, _describe(x, sums, depth + 1)) for k, x in sorted(v.items()))
    if isinstance(v, torch.dtype):
        return str(v)
    return f"<{type(v).__name__}>"


@dataclass
class Call:
    op: str
    args: tuple  # ((name or index, description before the call), ...)
    after: tuple  # the tensor arguments' checksums after the call (in-place ops)
    out: tuple
    keep: list = field(default_factory=list)  # clones of the outputs (keep=True)
    keep_args: dict = field(default_factory=dict)  # clones of tensor arguments


class Tape:
    """``with Tape() as tape: forward()`` records ``tape.calls``.

    ``keep``: ops whose output tensors (and, with ``keep_args``, input tensors
    below the pool size) are cloned into the record. ``roots``: objects (SGLang's
    attention backends, models) that may hold a leaf op in an attribute (the GDN
    kernel dispatcher keeps its conv update so); they are searched and patched
    too."""

    def __init__(self, keep=(), keep_args=(), ops=LEAF_OPS, roots=()):
        self.calls: list[Call] = []
        self.keep, self.keep_args = set(keep), set(keep_args)
        self.ops, self.roots = ops, roots
        self._undo: list = []
        self._depth: dict = {}

    def _wrap(self, name: str, fn):
        tape = self
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):  # a builtin
            sig = None

        def wrapper(*args, **kwargs):
            # A leaf inside a leaf (fused_moe's stages, apply_fp8_linear's GEMM)
            # is recorded at every level. Arguments are compared by parameter
            # name with the defaults filled in, so the calling style is free.
            named = None
            if sig is not None:
                try:
                    bound = sig.bind(*args, **kwargs)
                    bound.apply_defaults()
                    named = [
                        (k, v)
                        for k, v in bound.arguments.items()
                        if k not in ("self", "cls")
                    ]
                except TypeError:
                    named = None
            if named is None:
                offset = 1 if "." in name.split(":")[1] else 0
                named = [(i, a) for i, a in enumerate(args[offset:])] + sorted(
                    kwargs.items()
                )
            before = tuple((k, _describe(v, True)) for k, v in named)
            call = Call(name.split(":")[1], before, (), ())
            tape.calls.append(call)
            if call.op in tape.keep_args:
                call.keep_args = {
                    k: v.detach().clone()
                    for k, v in named
                    if isinstance(v, torch.Tensor) and v.numel() <= MAX_SUM_ELEMENTS
                }
            result = fn(*args, **kwargs)
            call.after = tuple(
                (k, _describe(v, True)) for k, v in named if isinstance(v, torch.Tensor)
            )
            call.out = _describe(result, True)
            if call.op in tape.keep:
                outs = result if isinstance(result, (list, tuple)) else (result,)
                call.keep = [
                    o.detach().clone() if isinstance(o, torch.Tensor) else o
                    for o in outs
                ]
            return result

        wrapper.__wrapped__ = fn
        wrapper.__name__ = getattr(fn, "__name__", "op")
        return wrapper

    def _patch_held(self, wrapped: dict) -> None:
        """Replace leaf ops held in attributes of the objects under ``roots``."""
        seen, stack = set(), [(r, 0) for r in self.roots]
        while stack:
            obj, depth = stack.pop()
            if id(obj) in seen or depth > 6 or isinstance(obj, torch.Tensor):
                continue
            seen.add(id(obj))
            if isinstance(obj, torch.nn.Module):
                for mod in obj.modules():
                    if mod is not obj:
                        stack.append((mod, depth + 1))
            if isinstance(obj, (list, tuple)):
                stack += [(v, depth + 1) for v in obj]
                continue
            d = getattr(obj, "__dict__", None)
            if not isinstance(d, dict) or isinstance(obj, type):
                continue
            for k, v in list(d.items()):
                w = wrapped.get(id(v))
                if w is not None:
                    d[k] = w
                    self._undo.append((obj, k, v))
                elif isinstance(v, (list, tuple)) or (
                    hasattr(v, "__dict__")
                    and not isinstance(v, (type, torch.Tensor))
                    and type(v).__module__.startswith(("sglang", "aiter"))
                ):
                    stack.append((v, depth + 1))

    def __enter__(self):
        modules = [m for m in list(sys.modules.values()) if m is not None]
        held = {}
        for spec in self.ops:
            mod_name, attr = spec.split(":")
            try:
                mod = importlib.import_module(mod_name)
            except ImportError:
                continue
            if "." in attr:  # a method: patch the class
                cls_name, meth = attr.split(".")
                cls = getattr(mod, cls_name, None)
                if cls is None:
                    continue
                orig = cls.__dict__[meth]
                setattr(cls, meth, self._wrap(spec, orig))
                self._undo.append((cls, meth, orig))
                continue
            orig = getattr(mod, attr, None)
            if orig is None:
                continue
            wrapped = self._wrap(spec, orig)
            held[id(orig)] = wrapped
            # every module that imported the function by name holds its own
            # reference to it
            for m in modules:
                d = getattr(m, "__dict__", None)
                if not isinstance(d, dict):
                    continue
                for k, v in list(d.items()):
                    if v is orig:
                        d[k] = wrapped
                        self._undo.append((m, k, orig))
        self._patch_held(held)
        return self

    def __exit__(self, *exc):
        for obj, name, orig in reversed(self._undo):
            if isinstance(obj, type):
                setattr(obj, name, orig)
            else:
                obj.__dict__[name] = orig
        self._undo.clear()
        return False

    def ops_run(self) -> list:
        return [c.op for c in self.calls]


# Ops the oracle runs its own code for (their effect is compared on the pools and
# on the ops downstream): SGLang's MTP selection capture / lookup.
# And aiter's fused MoE's own stages: their buffers are padded to the tile size
# with uninitialized rows, so only ``fused_moe`` itself (inputs, output) compares.
OWN_OPS = (
    "QSAMTPSharedSparseIndices.capture",
    "QSAMTPSharedSparseIndices.lookup",
    "flydsl_moe_topids_to_rows",
    "flydsl_moe_fused_quant_preshuffle",
    "flydsl_grouped_gemm_a8w4_masked",
    "flydsl_moe_gather_reduce",
)
# (op, argument or "out") that are not compared: the index scores of rows with at
# most 512 blocks are never written (``min_scored_len``), so the score tensor
# holds uninitialized memory there; the proof compares the scored entries itself.
UNINITIALIZED = {("qsa_mqa_decode", "out"), ("qsa_decode_topk", "logits")}


def compare(
    a: Tape,
    b: Tape,
    *,
    ignore_ops=OWN_OPS,
    skip=UNINITIALIZED,
    names=("sglang", "oracle"),
) -> list:
    """The differences of two tapes of one step, as lines (empty: the tapes are
    the same ops on bit-identical tensors)."""
    ca = [c for c in a.calls if c.op not in ignore_ops]
    cb = [c for c in b.calls if c.op not in ignore_ops]
    out = []
    for i, (x, y) in enumerate(zip(ca, cb)):
        if x.op != y.op:
            out.append(f"call {i}: {names[0]} runs {x.op}, {names[1]} runs {y.op}")
            break
        for what, u, v in (("in", x.args, y.args), ("after", x.after, y.after)):
            du, dv = dict(u), dict(v)
            for k in sorted(set(du) | set(dv), key=str):
                if (x.op, k) in skip:
                    continue
                if du.get(k, "<absent>") != dv.get(k, "<absent>"):
                    out.append(
                        f"call {i} {x.op}: argument {k!r} ({what}) differs: "
                        f"{names[0]} {du.get(k, '<absent>')!r}, "
                        f"{names[1]} {dv.get(k, '<absent>')!r}"
                    )
        if x.out != y.out and (x.op, "out") not in skip:
            out.append(
                f"call {i} {x.op}: output differs: {names[0]} {x.out!r}, "
                f"{names[1]} {y.out!r}"
            )
        if len(out) > 40:
            out.append("... (more)")
            break
    if len(ca) != len(cb) and not out:
        n = min(len(ca), len(cb))
        longer, name = (ca, names[0]) if len(ca) > len(cb) else (cb, names[1])
        out.append(
            f"{names[0]} ran {len(ca)} ops, {names[1]} {len(cb)}; the first extra "
            f"one of {name}: {longer[n].op}"
        )
    return out
