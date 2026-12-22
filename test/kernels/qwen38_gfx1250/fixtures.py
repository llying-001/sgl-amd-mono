# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the Qwen3.8-Flash-Next gfx1250 stage tests: a tiny model exactly as
SGLang holds it after load on gfx1250 with the ``agentic`` serving configuration,
the pools SGLang allocates, and real speculative steps (a target verify, the MTP
draft extend and the two draft decodes) SGLang ran on them.

Nothing here is imitated. ``build`` starts SGLang itself in this process
(``sglang_session.Session``) on a tiny checkpoint (``tiny_ckpt``), prefills the
requests, lets SGLang's scheduler and EAGLE worker run speculative steps, and at
the chosen step records, for every forward of the step: the batch tensors SGLang
built, every pool before and after, SGLang's outputs, and the reference oracle's
trace of the same forward (``reference``), which is checked against SGLang op by
op while it is recorded. The record is dumped to ``QWEN38_FIXTURE_DIR`` and a
stage test loads it (``load``) in a few seconds, without SGLang's start-up.

    fx = fixtures.load("r1")          # R = 1: 4 verify rows (kv_fp8=True: FP8 K / V)
    step = fx.step("verify")          # .batch, .pools (before), .post, .trace
    W = fx.target                     # SGLang's params by name, on the GPU
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import torch

from . import reference as REF

FIXTURE_DIR = os.environ.get("QWEN38_FIXTURE_DIR", "/fixtures")
TOKENS = 4  # rows a request in a verify / draft extend


# ---------------------------------------------------------------- pools
class Pools(dict):
    """Pool tensors by name (``reference``'s docstring lists them)."""

    def snapshot(self) -> dict:
        """A deep copy of every distinct storage, by storage address."""
        snap = {}
        for t in self.values():
            key = t.untyped_storage().data_ptr()
            if key not in snap:
                snap[key] = (t.untyped_storage(), _storage_tensor(t).clone())
        return snap

    @staticmethod
    def restore(snap: dict) -> None:
        for storage, saved in snap.values():
            torch.empty(0, dtype=saved.dtype, device=saved.device).set_(storage).copy_(saved)  # fmt: skip

    def bits(self, name: str) -> torch.Tensor:
        t = self[name]
        return t.contiguous().view(torch.uint8).reshape(t.shape[0], -1)

    def changed_rows(self, before: Pools) -> dict:
        """Pool name -> the rows (dim 0) whose bytes differ from ``before``."""
        out = {}
        for name in self:
            ne = (self.bits(name) != before.bits(name)).any(dim=1)
            rows = ne.nonzero().flatten()
            if rows.numel():
                out[name] = rows
        return out

    def clone(self) -> Pools:
        """An independent copy that keeps the aliasing between the tensors (the
        conv-window view and its physical rows share one storage)."""
        copies, out = {}, Pools()
        for name, t in self.items():
            key = t.untyped_storage().data_ptr()
            if key not in copies:
                copies[key] = _storage_tensor(t).clone()
            out[name] = _view_of(copies[key], t)
        return out


def fp8_kv(pools: Pools) -> Pools:
    """``pools`` with FP8 K / V caches in place of the bf16 ones: every row as SGLang's own
    FP8 store casts it (``_fp8_store_kv``), the other pools as they are."""
    from sglang.srt.mem_cache.memory_pool import _fp8_store_kv

    out = Pools(pools)
    for name in [n for n in pools if n.endswith(".k")]:
        k, v = pools[name], pools[name[:-1] + "v"]
        kc, vc = (torch.zeros(k.shape, dtype=REF.FP8, device=k.device) for _ in "kv")
        loc = torch.arange(k.shape[0], device=k.device)
        _fp8_store_kv(k, v, kc, vc, loc, skip_loc=-1)
        out[name], out[name[:-1] + "v"] = kc, vc
    return out


def _storage_tensor(t: torch.Tensor) -> torch.Tensor:
    """The whole storage of ``t`` as a 1-D tensor of its dtype."""
    return torch.empty(0, dtype=t.dtype, device=t.device).set_(t.untyped_storage())


def _view_of(storage_1d: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return torch.as_strided(
        storage_1d, tuple(like.shape), tuple(like.stride()), like.storage_offset()
    )


# ---------------------------------------------------------------- live SGLang
def live_weights(model) -> dict:
    """Every tensor a launch may read of an SGLang model, by SGLang's name: the
    params and buffers, and the derived caches SGLang keeps beside them (the
    packed GDN input projection ``_fused_in_proj_weight`` / ``_scale``)."""
    out = {}
    for name, p in model.named_parameters():
        if "visual" not in name:
            out[name] = p.data
    for name, b in model.named_buffers():
        if "visual" not in name:
            out[name] = b
    for name, mod in model.named_modules():
        for attr in ("_fused_in_proj_weight", "_fused_in_proj_scale"):
            t = getattr(mod, attr, None)
            if isinstance(t, torch.Tensor):
                out[f"{name}.{attr}"] = t
    return out


def _find(obj, cls_name: str, depth: int = 0, seen=None):
    """The first attribute (recursively) whose class is named ``cls_name``."""
    seen = seen if seen is not None else set()
    if id(obj) in seen or depth > 5:
        return None
    seen.add(id(obj))
    values = []
    if isinstance(obj, (list, tuple)):
        values = list(obj)
    elif hasattr(obj, "__dict__"):
        values = list(vars(obj).values())
    for v in values:
        if type(v).__name__ == cls_name:
            return v
    for v in values:
        if isinstance(v, (list, tuple)) or (
            hasattr(v, "__dict__")
            and not isinstance(v, (type, torch.Tensor))
            and type(v).__module__.startswith("sglang")
        ):
            got = _find(v, cls_name, depth + 1, seen)
            if got is not None:
                return got
    return None


def live_pools(session, n_layers: int) -> Pools:
    """SGLang's own pool tensors of the target and the draft, through the
    accessors the runner uses."""
    tr, dr = session.target_runner, session.draft_runner
    rtp, kvp, dkvp = tr.req_to_token_pool, tr.token_to_kv_pool, dr.token_to_kv_pool
    P = Pools()
    P["req_to_token"] = rtp.req_to_token
    P["mamba_map"] = rtp.req_index_to_mamba_index_mapping
    ngram = rtp.ngram_pool
    P["ngram_ctx"], P["ngram_ictx"] = ngram.context, ngram.intermediate_context
    for i in range(n_layers):
        if i % 4 == 3:
            P[f"L{i}.k"] = kvp.get_key_buffer(i)
            P[f"L{i}.v"] = kvp.get_value_buffer(i)
            P[f"L{i}.ring"] = kvp.get_qsa_key_state_buffer(i)
            P[f"L{i}.comp"] = kvp.get_qsa_compressed_k_buffer(i)
            continue
        r = kvp.layer_router.read(i, "state")
        c = r.view.mamba2_layer_cache(r.view_layer_id)
        P[f"L{i}.conv"], P[f"L{i}.ssm"] = c.conv[0], c.temporal
        P[f"L{i}.issm"] = c.intermediate_ssm
        P[f"L{i}.iconv"] = c.intermediate_conv_window[0]
    P["rope_pos"] = kvp.qsa_rope_position_buffer
    r = kvp.layer_router.read(1, "short_conv")
    P["short_conv"] = r.view.layer_cache(r.view_layer_id)
    P["short_conv_ist"] = r.view.layer_intermediate_cache(r.view_layer_id)
    lid = session.draft_model.model.layers[0].attn.layer_id
    P["D.k"], P["D.v"] = dkvp.get_key_buffer(lid), dkvp.get_value_buffer(lid)
    P["D.ring"] = dkvp.get_qsa_key_state_buffer(lid)
    P["D.comp"] = dkvp.get_qsa_compressed_k_buffer(lid)
    P["D.rope_pos"] = dkvp.qsa_rope_position_buffer
    shared = _find(session.draft_worker, "QSAMTPSharedSparseIndices")
    if shared is not None:
        P["D.mtp_indices"], P["D.mtp_len"] = shared.indices, shared.captured_len
    return P


_MODES = {"TARGET_VERIFY": "verify", "DRAFT_EXTEND_V2": "draft_extend", "DECODE": "draft_decode"}  # fmt: skip


def live_batch(fb, session, is_draft: bool) -> REF.Batch:
    """The batch of an SGLang ``ForwardBatch`` (cloned: SGLang reuses the
    buffers)."""
    mode = _MODES[fb.forward_mode.name]
    R = int(fb.batch_size)
    n = int(fb.input_ids.numel())
    rope, scratch, hidden, accept = fb.positions, None, None, None
    if not is_draft:
        # the RoPE coordinates SGLang's target forward applies
        if getattr(session.target_model, "is_mrope_enabled", False):
            rope = fb.mrope_positions
        backend = session.target_runner.attn_backend.linear_attn_backend
        scratch = backend.verify_intermediate_state_indices.clone()
    else:
        hidden = fb.spec_info.hidden_states.clone()
        accept = getattr(fb.spec_info, "num_accept_tokens", None)
        accept = None if accept is None else accept.clone()
    text = session.target_model.config
    text = getattr(text, "text_config", None) or text
    return REF.Batch(
        mode=mode,
        R=R,
        L=n // R,
        input_ids=fb.input_ids.clone(),
        positions=fb.positions.clone(),
        rope_positions=rope.clone(),
        seq_lens=fb.seq_lens.clone(),
        out_cache_loc=fb.out_cache_loc.clone(),
        req_pool_indices=fb.req_pool_indices.clone(),
        scratch_rows=scratch,
        hidden_states=hidden,
        num_accept_tokens=accept,
        eos_token_id=int(text.eos_token_id),
    )


# ---------------------------------------------------------------- dump format
def _pack(tensors: dict) -> dict:
    """name -> tensor, as {storages: [1-D cpu tensors], views: name -> (storage
    index, shape, stride, offset)}: views that share a storage keep sharing it."""
    storages, index, views = [], {}, {}
    for name, t in tensors.items():
        # two dtypes over one storage are two entries (a storage is kept as a
        # 1-D tensor of its views' dtype)
        key = (t.untyped_storage().data_ptr(), t.dtype)
        if key not in index:
            index[key] = len(storages)
            storages.append(_storage_tensor(t).cpu().clone())
        views[name] = (
            index[key],
            tuple(t.shape),
            tuple(t.stride()),
            t.storage_offset(),
        )
    return {"storages": storages, "views": views}


def _unpack(packed: dict, device) -> dict:
    storages = [s.to(device) for s in packed["storages"]]
    return {
        name: torch.as_strided(storages[i], shape, stride, offset)
        for name, (i, shape, stride, offset) in packed["views"].items()
    }


CHUNK = 4096  # elements a pool-diff chunk
_BITS = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _bits(t: torch.Tensor) -> torch.Tensor:
    """A contiguous tensor's elements as integers of their size (a comparison of
    values would call -0.0 and 0.0 equal and a NaN different from itself)."""
    if t.dtype == torch.bool:
        return t.view(torch.uint8)
    return t.view(_BITS[t.element_size()])


def _storages(pools: Pools) -> list:
    """Every distinct storage under the pools as a 1-D tensor, in the order of
    ``_pool_layout``. The pools are recorded by storage: several of them are
    overlapping views of one (the conv windows of the verify scratch)."""
    out, seen = [], set()
    for t in pools.values():
        key = t.untyped_storage().data_ptr()
        if key not in seen:
            seen.add(key)
            out.append(_storage_tensor(t))
    return out


def _chunk_diff(cur: torch.Tensor, ref: Optional[torch.Tensor] = None) -> dict:
    """The ``CHUNK``-element chunks of the 1-D ``cur`` whose bits differ from
    ``ref`` (from zero without it): {idx: chunk numbers, vals: [k, CHUNK], tail:
    the elements past the last whole chunk, or None if they did not change}."""
    ne = _bits(cur) != (0 if ref is None else _bits(ref))
    whole = cur.numel() // CHUNK * CHUNK
    idx = ne[:whole].view(-1, CHUNK).any(dim=1).nonzero().flatten()
    vals = cur[:whole].view(-1, CHUNK)[idx].cpu().clone()
    tail = cur[whole:].cpu().clone() if bool(ne[whole:].any()) else None
    return {"idx": idx.cpu(), "vals": vals, "tail": tail}


def _apply_diff(storages: list, diffs: list) -> None:
    for s, d in zip(storages, diffs):
        whole = s.numel() // CHUNK * CHUNK
        if d["idx"].numel():
            s[:whole].view(-1, CHUNK)[d["idx"].to(s.device)] = d["vals"].to(s.device)
        if d["tail"] is not None:
            s[whole:] = d["tail"].to(s.device)


def _pool_layout(pools: Pools) -> dict:
    """How to rebuild the pools' tensors: per distinct storage its dtype and
    length, per name its view."""
    storages, index, views = [], {}, {}
    for name, t in pools.items():
        key = t.untyped_storage().data_ptr()
        if key not in index:
            index[key] = len(storages)
            base = _storage_tensor(t)
            storages.append((str(base.dtype).replace("torch.", ""), base.numel()))
        dtype = storages[index[key]][0]
        assert dtype == str(t.dtype).replace("torch.", ""), (name, dtype, t.dtype)
        views[name] = (
            index[key],
            tuple(t.shape),
            tuple(t.stride()),
            t.storage_offset(),
        )
    return {"storages": storages, "views": views}


def _empty_pools(layout: dict, device):
    """Zeroed pools of ``layout`` -> (the pools, their storages in layout order)."""
    storages = [
        torch.zeros(n, dtype=getattr(torch, dtype), device=device)
        for dtype, n in layout["storages"]
    ]
    pools = Pools(
        (name, torch.as_strided(storages[i], shape, stride, offset))
        for name, (i, shape, stride, offset) in layout["views"].items()
    )
    return pools, storages


def _to_cpu(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().clone()
    if isinstance(x, dict):
        return {k: _to_cpu(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_to_cpu(v) for v in x)
    return x


def _to_dev(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(x, dict):
        return {k: _to_dev(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_to_dev(v, device) for v in x)
    return x


_BATCH_TENSORS = (
    "input_ids", "positions", "rope_positions", "seq_lens", "out_cache_loc",
    "req_pool_indices", "scratch_rows", "hidden_states", "num_accept_tokens",
)  # fmt: skip


def _batch_dict(b: REF.Batch) -> dict:
    d = {k: getattr(b, k) for k in ("mode", "R", "L", "eos_token_id")}
    d.update({k: _to_cpu(getattr(b, k)) for k in _BATCH_TENSORS})
    return d


def _batch_from(d: dict, device) -> REF.Batch:
    return REF.Batch(**{k: _to_dev(v, device) for k, v in d.items()})


# ---------------------------------------------------------------- weights
def weight_group(name: str, is_draft: bool) -> str:
    """The dump file a weight belongs to: one a decoder layer, one for the rest."""
    prefix = "draft" if is_draft else "target"
    parts = name.split(".")
    if len(parts) > 2 and parts[0] == "model" and parts[1] == "layers":
        return f"{prefix}.L{parts[2]}"
    return f"{prefix}.misc"


# what the host checks of ``gfx1250/weights.py`` read besides tensors, by module
# path -> attribute names
_ATTRS = {
    "mlp.experts": ("num_fused_shared_experts",),
    "mlp.experts.moe_runner_config": ("activation",),
    "linear_attn": ("_fused_in_proj_qkvz_width", "_fused_in_proj_ba_width"),
    "": ("is_qsa",),
}
_TENSOR_ATTRS = ("is_shuffled",)  # flags SGLang sets on a param


def live_attrs(model) -> dict:
    """The non-tensor attributes the host-side layout checks read, by dotted
    path (``model.layers.0.mlp.experts.num_fused_shared_experts`` ...)."""
    out = {}
    named = dict(model.named_modules())
    for path, mod in named.items():
        if "visual" in path:
            continue
        for sub, names in _ATTRS.items():
            obj = mod
            for part in [p for p in sub.split(".") if p]:
                obj = getattr(obj, part, None)
                if obj is None:
                    break
            if obj is None:
                continue
            for n in names:
                if hasattr(obj, n) and not isinstance(getattr(obj, n), torch.Tensor):
                    key = ".".join(p for p in (path, sub, n) if p)
                    out[key] = getattr(obj, n)
    for name, p in model.named_parameters():
        for n in _TENSOR_ATTRS:
            if hasattr(p, n):
                out[f"{name}#{n}"] = getattr(p, n)
    return out


def dump_weights(session, root: str, log=print) -> None:
    """The target's and the draft's tensors after SGLang's load, one file a
    decoder layer (a stage test loads the layers it runs)."""
    os.makedirs(os.path.join(root, "weights"), exist_ok=True)
    for is_draft, model in ((False, session.target_model), (True, session.draft_model)):
        groups: dict = {}
        for name, t in live_weights(model).items():
            groups.setdefault(weight_group(name, is_draft), {})[name] = t
        for group, tensors in groups.items():
            path = os.path.join(root, "weights", f"{group}.pt")
            torch.save(_pack(tensors), path)
            log(f"  weights/{group}.pt: {len(tensors)} tensors")
        attrs = live_attrs(model)
        torch.save(attrs, os.path.join(root, "weights", f"{'draft' if is_draft else 'target'}.attrs.pt"))  # fmt: skip


class Weights:
    """SGLang's tensors of one model by SGLang's name, loaded a layer file at a
    time on first use: ``W["model.layers.0.linear_attn.out_proj.weight"]``. A
    mapping, as ``reference``'s functions take it."""

    def __init__(self, root: str, is_draft: bool, device="cuda"):
        self.root, self.is_draft, self.device = root, is_draft, device
        self._loaded: dict = {}
        self._groups: set = set()
        self.attrs = torch.load(
            os.path.join(
                root, "weights", f"{'draft' if is_draft else 'target'}.attrs.pt"
            ),
            weights_only=False,
        )

    def _load(self, group: str) -> None:
        if group in self._groups:
            return
        path = os.path.join(self.root, "weights", f"{group}.pt")
        self._loaded.update(_unpack(torch.load(path, weights_only=False), self.device))
        self._groups.add(group)

    def __getitem__(self, name: str) -> torch.Tensor:
        self._load(weight_group(name, self.is_draft))
        return self._loaded[name]

    def __contains__(self, name: str) -> bool:
        try:
            self[name]
        except (KeyError, FileNotFoundError):
            return False
        return True

    def names(self, prefix: str = "") -> list:
        """The names under ``prefix`` (a layer prefix loads that layer's file)."""
        parts = prefix.split(".")
        if len(parts) > 2 and parts[1] == "layers":
            self._load(weight_group(prefix, self.is_draft))
        else:
            self._load(f"{'draft' if self.is_draft else 'target'}.misc")
        return sorted(n for n in self._loaded if n.startswith(prefix))

    def module(self, prefix: str):
        """A module-like view of the tensors under ``prefix`` (``model.layers.3``,
        ``model.hyper_connection_mixer``, ``""`` for the draft's top level), with
        the attributes ``gfx1250/weights.py`` reads: what its views and checks
        take in place of SGLang's module. Weights are ``nn.Parameter``-like
        tensors (``.data`` is the tensor itself)."""
        from types import SimpleNamespace

        root = SimpleNamespace()
        base = prefix + "." if prefix else ""

        def node(path: str):
            obj = root
            for part in [p for p in path.split(".") if p]:
                if not hasattr(obj, part):
                    setattr(obj, part, SimpleNamespace())
                obj = getattr(obj, part)
            return obj

        for name in self.names(prefix):
            rel = name[len(base) :]
            if "." in rel:
                owner, leaf = rel.rsplit(".", 1)
            else:
                owner, leaf = "", rel
            t = self[name]
            for attr in _TENSOR_ATTRS:
                if f"{name}#{attr}" in self.attrs:
                    setattr(t, attr, self.attrs[f"{name}#{attr}"])
            setattr(node(owner), leaf, t)
        for key, value in self.attrs.items():
            if "#" not in key and key.startswith(base):
                owner, _, leaf = key[len(base) :].rpartition(".")
                setattr(node(owner), leaf, value)
        if not hasattr(root, "ple"):
            root.ple = None
        return root


# ---------------------------------------------------------------- steps
@dataclass
class Step:
    """One forward SGLang ran: ``kind`` (verify / draft_extend / draft_decode),
    its ``batch``, the pools before (``pools()``) and after (``post()``) it,
    SGLang's outputs ``out`` {h, logits} and the oracle's ``trace`` of it.
    ``proof``: what was checked while it was recorded (``test_reference_proof``
    re-checks it live)."""

    kind: str
    index: int
    batch: REF.Batch
    out: dict
    trace: dict
    proof: dict
    _fixture: Fixture = field(repr=False, default=None)
    _order: int = 0

    def pools(self) -> Pools:
        """A fresh copy of every pool as it was before this forward."""
        return self._fixture._pools_at(self._order, after=False)

    def post(self) -> Pools:
        """A fresh copy of every pool as SGLang's forward left it."""
        return self._fixture._pools_at(self._order, after=True)


class Fixture:
    """A dumped session: ``target`` / ``draft`` weights, ``meta``, and the steps.

    ``kv_fp8``: the recorded steps as SGLang computes them with ``--kv-cache-dtype
    fp8_e4m3`` (needs a GPU). The sessions ran with bf16 K / V: a step starts from the
    recorded pools with the K / V caches cast by SGLang's own store (``fp8_kv``), and its
    trace and the pools after it are the oracle's chain of SGLang's operators on them."""

    def __init__(self, name: str, root: Optional[str] = None, device="cuda", kv_fp8=False):  # fmt: skip
        self.name, self.device, self.kv_fp8 = name, device, kv_fp8
        self.root = root or os.path.join(FIXTURE_DIR, "fx")
        self.dir = os.path.join(self.root, name)
        if not os.path.exists(os.path.join(self.dir, "meta.pt")):
            raise FileNotFoundError(
                f"no fixture {name!r} in {self.root}: build it on a GPU with "
                f"`python3 -m qwen38_gfx1250.fixtures build {name}`"
            )
        self.meta = torch.load(os.path.join(self.dir, "meta.pt"), weights_only=False)
        wdir = os.path.join(self.root, self.meta.get("weights", "."))
        self.target = Weights(wdir, False, device)
        self.draft = Weights(wdir, True, device)
        self._records: dict = {}
        self._fp8: dict = {}  # order -> (trace, the pools after the step)

    @property
    def n_layers(self) -> int:
        return self.meta["n_layers"]

    @property
    def R(self) -> int:
        return self.meta["R"]

    def kinds(self) -> list:
        """(kind, index) of every recorded forward, in the order SGLang ran them."""
        return list(self.meta["steps"])

    def _file(self, what: str, order: Optional[int] = None):
        name = f"{what}.pt" if order is None else f"{what}{order:03d}.pt"
        key = (what, order)
        if key not in self._records:
            self._records[key] = torch.load(os.path.join(self.dir, name), weights_only=False)  # fmt: skip
        return self._records[key]

    def step(self, kind: str, index: int = 0) -> Step:
        """The ``index``-th recorded forward of ``kind``."""
        order = self.meta["steps"].index((kind, index))
        rec = self._file("step", order)
        step = Step(
            kind=kind,
            index=index,
            batch=_batch_from(rec["batch"], self.device),
            out=_to_dev(rec["out"], self.device),
            trace=_to_dev(rec["trace"], self.device),
            proof=rec["proof"],
            _fixture=self,
            _order=order,
        )
        if self.kv_fp8:
            if order not in self._fp8:
                pools = step.pools()
                trace = oracle_forward(step, self.weights(kind), pools, self.n_layers)
                self._fp8[order] = _to_cpu(trace), pools
            step.trace = _to_dev(self._fp8[order][0], self.device)
            step.out, step.proof = {}, {}  # SGLang's bf16 forward's
        return step

    def steps(self, kind: Optional[str] = None) -> list:
        """Every recorded forward (of ``kind``), in the order SGLang ran them."""
        return [self.step(k, i) for k, i in self.meta["steps"] if kind in (None, k)]

    def _pools_at(self, order: int, after: bool) -> Pools:
        if self.kv_fp8 and after:
            return self._fp8[order][1].clone()
        pools, storages = _empty_pools(self.meta["pool_layout"], self.device)
        _apply_diff(storages, self._file("base"))
        for k in range(order + 1):
            rec = self._file("pools", k)
            if rec["pre"] is not None:
                _apply_diff(storages, rec["pre"])
            if k < order or after:
                _apply_diff(storages, rec["post"])
        return fp8_kv(pools) if self.kv_fp8 else pools

    def weights(self, kind: str) -> Weights:
        """The model a step of ``kind`` runs."""
        return self.target if kind == "verify" else self.draft


def load(name: str, root: Optional[str] = None, device="cuda", kv_fp8=False) -> Fixture:  # fmt: skip
    return Fixture(name, root, device, kv_fp8)


# ---------------------------------------------------------------- building
# name -> the requests' context lengths (tokens prefilled before the first
# speculative step). A context of more than 32768 tokens has more than one
# 8192-block index segment, one of at most 2048 tokens is never scored; 6
# consecutive speculative steps of a request cover every alignment of the 4-token
# compression groups with the verify window (the accept length varies).
CASES = {
    "r1": (32790,),
    "r2": (32790, 9013),
    "r1s": (71,),
    "r1_100k": (100003,),
    "r3": (32790, 9013, 71),
    "r4": (32790, 9013, 71, 2049),
    "r8": (32790, 9013, 71, 2049, 1203, 60, 4500, 515),
}
STEPS = 6
# index scores are compared where SGLang scores: rows with more than 512 blocks
_SCORED = REF.BLOCK_TOPK


def _same(a, b) -> bool:
    if a is None or b is None:
        return a is b
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        )
    )


def _pools_differ(pools: Pools, expected: list) -> list:
    """The names of the pools over a storage whose bits are not ``expected``'s
    (the storages of ``_storages(pools)``, whole: a write outside every named
    view counts too)."""
    bad, seen = set(), {}
    for cur, exp in zip(_storages(pools), expected):
        if not torch.equal(_bits(cur), _bits(exp)):
            bad.add(cur.untyped_storage().data_ptr())
    return [n for n, t in pools.items() if t.untyped_storage().data_ptr() in bad]


def oracle_forward(step: Step, W, pools: Pools, n_layers: int) -> dict:
    """The oracle's chain of a recorded forward on ``pools`` (written in place)
    -> its trace, with ``logits`` for the rows SGLang returned them of."""
    batch = step.batch
    if step.kind == "verify":
        tr = REF.verify_forward(W, pools, batch, n_layers)
    else:
        tr = REF.draft_forward(W, pools, batch)
    ref = step.out.get("logits")
    if ref is not None:
        x = tr["x"]
        if ref.shape[0] != x.shape[0]:
            rows = torch.arange(1, batch.R + 1, device=x.device) * batch.L - 1
            if batch.num_accept_tokens is not None:
                rows = rows - (batch.L - batch.num_accept_tokens.long())
            x = x[rows]
        tr["logits"] = REF.lm_head(x, W["lm_head.weight"])
    return tr


def trace_diff(a, b, path: str = "") -> list:
    """The leaves of two traces (nested dicts / lists of tensors) whose bits
    differ, by path."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append(f"{path}{k}: only in one trace")
            else:
                out += trace_diff(a[k], b[k], f"{path}{k}.")
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            out.append(f"{path}: {len(a)} entries against {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            out += trace_diff(x, y, f"{path}{i}.")
    elif isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        if not _same(a, b):
            out.append(path.rstrip("."))
    elif a != b:
        out.append(path.rstrip("."))
    return out


# trace leaves that hold memory SGLang's kernels leave unwritten: the index
# scores of rows with at most 512 blocks (and past a row's block count)
UNWRITTEN = ("ilog",)


def replay(step: Step) -> dict:
    """Recompute a recorded forward in THIS process (no SGLang scheduler) from
    the dumped weights and the pools before it, against what SGLang's forward
    returned and left in the pools, and against the trace recorded when the
    fixture was built -> {h, logits, pools: [names that differ], trace: [leaves
    that differ], ok}. All comparisons are bitwise."""
    fx = step._fixture
    pools, W = step.pools(), fx.weights(step.kind)
    tr = oracle_forward(step, W, pools, fx.n_layers)
    torch.cuda.synchronize()
    out = {"h": True, "logits": True}
    ref_h = step.out.get("h")
    if ref_h is not None:
        h, batch = tr["h"], step.batch
        if ref_h.shape[0] != h.shape[0]:
            rows = torch.arange(1, batch.R + 1, device=h.device) * batch.L - 1
            if batch.num_accept_tokens is not None:
                rows = rows - (batch.L - batch.num_accept_tokens.long())
            h = h[rows]
        out["h"] = _same(ref_h, h)
    if step.out.get("logits") is not None:
        out["logits"] = _same(step.out["logits"], tr["logits"])
    post = step.post()
    out["pools"] = _pools_differ(pools, _storages(post))
    out["trace"] = [
        leaf
        for leaf in trace_diff(step.trace, tr)
        if leaf.rsplit(".", 1)[-1] not in UNWRITTEN
    ]
    out["ok"] = bool(out["h"] and out["logits"] and not out["pools"] and not out["trace"])  # fmt: skip
    return out


def prompt_ids(length: int, seed: int, eos: int) -> list:
    """Random prompt tokens; an EOS near the end puts an n-gram window across one."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 248000, (length,), generator=g)
    if length > 8:
        ids[-2] = eos
    return ids.tolist()


class Recorder:
    """Hooks ``ModelRunner.forward`` of a session's target and draft runners:
    every forward of the chosen speculative steps is run by SGLang and, from the
    same pool state, by the oracle, and both are compared (tape, pools,
    outputs). ``records``: the steps, in order."""

    def __init__(
        self, session, n_layers: int, R: int, warm: int, steps: int, log=print
    ):
        from . import optape

        self.s, self.n_layers, self.R = session, n_layers, R
        self.warm, self.steps, self.log = warm, steps, log
        self.optape = optape
        self.W = live_weights(session.target_model)
        self.WD = live_weights(session.draft_model)
        self.P = live_pools(session, n_layers)
        # speculative steps [draft decode x 2, verify, draft extend] of the whole
        # batch completed since the first one that started at a draft decode
        self.started, self.iteration = False, 0
        self.records: list = []
        self.counts: dict = {}
        self.base = None
        self._last = None
        self.roots = (
            session.target_runner.attn_backend,
            session.draft_worker,
            session.target_model,
            session.draft_model,
        )
        self._hooked: list = []
        for runner, is_draft in (
            (session.target_runner, False),
            (session.draft_runner, True),
        ):
            self._hooked.append((runner, runner.forward))
            self._hook(runner, is_draft)

    def done(self) -> bool:
        return self.started and self.iteration >= self.warm + self.steps

    def close(self) -> None:
        """Take the hooks off the runners."""
        for runner, orig in self._hooked:
            runner.forward = orig
        self._hooked = []

    def _hook(self, runner, is_draft: bool) -> None:
        orig = runner.forward

        def forward(fb, *a, **k):
            mode = _MODES.get(fb.forward_mode.name)
            if mode is None or int(fb.batch_size) != self.R:
                return orig(fb, *a, **k)
            if not self.started:
                if mode != "draft_decode":
                    return orig(fb, *a, **k)  # mid-step: wait for a step's start
                self.started = True
            try:
                if self.warm <= self.iteration < self.warm + self.steps:
                    return self._record(mode, fb, lambda: orig(fb, *a, **k), is_draft)
                return orig(fb, *a, **k)
            finally:
                if mode == "draft_extend":
                    self.iteration += 1

        runner.forward = forward

    def _record(self, mode: str, fb, run, is_draft: bool):
        optape, P = self.optape, self.P
        batch = live_batch(fb, self.s, is_draft)
        if self.base is None:
            self.base = [_chunk_diff(c) for c in _storages(P)]
            pre_diff = None
        else:
            pre_diff = [_chunk_diff(c, l) for c, l in zip(_storages(P), self._last)]
        pre = P.snapshot()
        pre_list = [c.clone() for c in _storages(P)]
        keep = ("qsa_mqa_decode",)
        with optape.Tape(keep=keep, roots=self.roots) as ta:
            out = run()
        torch.cuda.synchronize()
        lo = out.logits_output
        sg = {
            "h": None if lo.hidden_states is None else lo.hidden_states.clone(),
            "logits": None
            if lo.next_token_logits is None
            else lo.next_token_logits.clone(),
        }
        after = P.snapshot()
        post_list = [c.clone() for c in _storages(P)]

        # SGLang returns the streams (and logits) of every row, or of each request's
        # last accepted row (a draft extend under the graph's select index)
        def last_rows(n_out: int, n_rows: int):
            if n_out == n_rows:
                return None
            rows = (
                torch.arange(1, batch.R + 1, device=batch.positions.device) * batch.L
                - 1
            )
            if batch.num_accept_tokens is not None:
                rows = rows - (batch.L - batch.num_accept_tokens.long())
            return rows

        Pools.restore(pre)
        with optape.Tape(keep=keep, roots=self.roots) as tb:
            if mode == "verify":
                tr = REF.verify_forward(self.W, P, batch, self.n_layers)
                head = self.W["lm_head.weight"]
            else:
                tr = REF.draft_forward(self.WD, P, batch)
                head = self.WD["lm_head.weight"]
            # the logits are SGLang's own GEMM on the final mixer's output, inside
            # its forward: on the tape like every other op
            if sg["logits"] is not None:
                lrows = last_rows(sg["logits"].shape[0], tr["x"].shape[0])
                tr["logits"] = REF.lm_head(
                    tr["x"] if lrows is None else tr["x"][lrows], head
                )
        torch.cuda.synchronize()
        proof = {"tape": optape.compare(ta, tb), "ops": len(ta.calls), "oracle_ops": len(tb.calls)}  # fmt: skip
        proof["pools"] = _pools_differ(P, post_list)
        h = tr["h"]
        if sg["h"] is not None:
            rows = last_rows(sg["h"].shape[0], h.shape[0])
            proof["h"] = _same(sg["h"], h if rows is None else h[rows])
        else:
            proof["h"] = True
        if sg["logits"] is not None:
            proof["logits"] = _same(sg["logits"], tr["logits"])
        # the index scores, where SGLang computes them
        ka = [c for c in ta.calls if c.op == "qsa_mqa_decode"]
        kb = [c for c in tb.calls if c.op == "qsa_mqa_decode"]
        proof["ilog"] = True
        for ca, cb in zip(ka, kb):
            la, lb = ca.keep[0], cb.keep[0]
            lens = torch.div(batch.positions + 1, REF.RATIO, rounding_mode="floor")
            cols = torch.arange(la.shape[1], device=la.device)
            scored = (lens[:, None] > _SCORED) & (cols[None, :] < lens[:, None])
            proof["ilog"] &= bool(torch.equal(la[scored], lb[scored]))
            proof["ilog_scored"] = int(scored.sum())
        # the oracle is deterministic: a second run from the same state is bitwise
        Pools.restore(pre)
        if mode == "verify":
            tr2 = REF.verify_forward(self.W, P, batch, self.n_layers)
        else:
            tr2 = REF.draft_forward(self.WD, P, batch)
        proof["repeat"] = _same(tr2["h"], tr["h"]) and not _pools_differ(P, post_list)
        Pools.restore(after)
        ok = not proof["tape"] and not proof["pools"] and proof["h"] and proof["ilog"]
        ok = ok and proof.get("logits", True) and proof["repeat"]
        proof["ok"] = bool(ok)
        index = self.counts.get(mode, 0)
        self.counts[mode] = index + 1
        self.log(
            f"  step {len(self.records):2d} {mode:12s} #{index} positions "
            f"{batch.positions.tolist()} : {'PROVEN bitwise' if ok else 'MISMATCH'} "
            f"({proof['ops']} ops; h {proof['h']}, logits {proof.get('logits')}, pools "
            f"{not proof['pools']}, index scores {proof['ilog']} on "
            f"{proof.get('ilog_scored', 0)}, repeat {proof['repeat']})"
        )
        for line in proof["tape"][:12]:
            self.log("      " + line[:300])
        if proof["pools"]:
            self.log(f"      pools that differ: {proof['pools']}")
        post_diff = [_chunk_diff(c, b) for c, b in zip(_storages(P), pre_list)]
        self._last = [c.clone() for c in _storages(P)]
        self.records.append(
            {
                "kind": mode,
                "index": index,
                "batch": _batch_dict(batch),
                "out": _to_cpu(sg),
                "trace": _to_cpu(tr),
                "proof": proof,
                "pools": {"pre": pre_diff, "post": post_diff},
            }
        )
        return out


def build(
    name: str,
    *,
    contexts=None,
    steps: int = STEPS,
    warm: int = 1,
    layers: int = 4,
    seed: int = 0,
    source: str = "random",
    root: Optional[str] = None,
    dump: bool = True,
    session=None,
    max_seconds: float = 240.0,
    log=print,
) -> dict:
    """Run SGLang on the tiny checkpoint with ``contexts`` (one request each),
    record ``steps`` speculative steps after ``warm`` unrecorded ones, prove
    the oracle on each forward, and dump the fixture. Needs a GPU; one call a
    process (SGLang's context is published once). Returns the report {ok,
    steps: [(kind, index, ok)], ...}."""
    from . import tiny_ckpt
    from .sglang_session import Session

    contexts = tuple(contexts or CASES[name.split(".")[0]])
    R = len(contexts)
    root = root or os.path.join(FIXTURE_DIR, "fx")
    ckpt = tiny_ckpt.default_dir(FIXTURE_DIR, layers=layers, seed=seed, source=source)
    tiny_ckpt.build(ckpt, layers=layers, seed=seed, source=source, log=log)
    total = sum(contexts) + R * (4 * (warm + steps) + 64)
    if session is None:
        session = Session(
            ckpt,
            conc=R,
            eager=True,
            max_total_tokens=max(131072, (total + 65535) // 65536 * 65536),
            # SGLang caps the running requests at mamba slots // 5 ("max_running_
            # requests is capped to .. by the mamba state cache"): a batch of R
            # never forms below 5 R slots
            max_mamba_cache_size=max(32, 8 * R),
        )
        log(f"SGLang session up in {session.boot_seconds:.1f} s")
    log(f"{name}: contexts {contexts}")
    eos = int(getattr(session.target_model.config, "eos_token_id", 248044))
    rec = Recorder(session, layers, R, warm, steps, log)
    for r, c in enumerate(contexts):
        session.submit(
            prompt_ids(c, seed * 100 + r, eos), max_new_tokens=4 * (warm + steps) + 48
        )
    try:
        # bounded well under a GPU lock's turn: a batch of R that never forms must
        # fail, not idle on the GPU
        session.run(rec.done, max_seconds=max_seconds)
    finally:
        rec.close()
    assert rec.records, "no speculative step of the whole batch was recorded"
    report = {
        "name": name,
        "ok": all(r["proof"]["ok"] for r in rec.records),
        "steps": [(r["kind"], r["index"], r["proof"]["ok"]) for r in rec.records],
    }
    if dump:
        os.makedirs(os.path.join(root, name), exist_ok=True)
        wdir = os.path.join(root, "weights." + os.path.basename(ckpt))
        if not os.path.exists(os.path.join(wdir, "weights", "draft.attrs.pt")):
            dump_weights(session, wdir, log)
        torch.save(rec.base, os.path.join(root, name, "base.pt"))
        for k, r in enumerate(rec.records):
            torch.save(r.pop("pools"), os.path.join(root, name, f"pools{k:03d}.pt"))
            torch.save(r, os.path.join(root, name, f"step{k:03d}.pt"))
        meta = {
            "name": name,
            "contexts": contexts,
            "R": R,
            "n_layers": layers,
            "ckpt": ckpt,
            "weights": "weights." + os.path.basename(ckpt),
            "argv": session.argv,
            "env": session.env,
            "steps": [(r["kind"], r["index"]) for r in rec.records],
            "pool_layout": _pool_layout(rec.P),
            "proven": report["ok"],
        }
        torch.save(meta, os.path.join(root, name, "meta.pt"))
        log(
            f"fixture {name}: {len(rec.records)} forwards dumped to {os.path.join(root, name)}"
        )
    report["session"], report["recorder"] = session, rec
    # let the requests finish: the session can serve the next case
    session.drain()
    return report


if __name__ == "__main__":
    import argparse
    import sys

    ap = argparse.ArgumentParser(
        description="build (and prove against SGLang) a fixture on a GPU, or "
        "check a dumped one without SGLang's scheduler"
    )
    ap.add_argument("command", choices=("build", "check", "list"))
    ap.add_argument("name", nargs="?", default="r1")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--source", default="random", choices=("random", "real"))
    a = ap.parse_args()
    if a.command == "list":
        for n, c in CASES.items():
            print(f"{n:10s} contexts {c}")
        sys.exit(0)
    if a.command == "check":
        REF.setup()
        fx, bad = load(a.name), 0
        for kind, index in fx.kinds():
            r = replay(fx.step(kind, index))
            bad += not r["ok"]
            print(f"{kind:12s} #{index}: {'bitwise' if r['ok'] else 'MISMATCH ' + str(r)[:600]}")  # fmt: skip
        print("OK" if not bad else f"{bad} forwards differ")
        sys.exit(1 if bad else 0)
    name = a.name if a.source == "random" or "." in a.name else a.name + ".real"
    rep = build(name, steps=a.steps, layers=a.layers, source=a.source)
    print("PROVEN" if rep["ok"] else "MISMATCH", rep["steps"])
    sys.exit(0 if rep["ok"] else 1)
