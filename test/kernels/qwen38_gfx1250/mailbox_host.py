# SPDX-License-Identifier: Apache-2.0
"""Host side of a single-stage launch on a fixture step.

``StageBench(step, layer)`` is B1's ``harness.StageHost`` set up from a recorded
SGLang forward (``fixtures``): the launch's build key from the step's batch and
SGLang's pool strides, the pointer table rows built by the gfx1250 host code
(``gfx1250/weights.py`` views of SGLang's tensors, ``gfx1250/packing.py`` rows)
on the fixture's weights and a fresh copy of the pools before the forward, and
the oracle's value of every mailbox region of the layer (``reference.
layer_trace``).

    bench = StageBench(fx.step("verify"), layer=0)
    launch = build_stage_kernel(bench.key, lambda c: stage_in_proj(c, 0), name="in_proj")
    bench.publish("a.mixx")                  # the stage's inputs, the launch's tag
    bench.run(launch)                        # asserts the guard's error words
    rep = bench.compare("ip")                # read back, compare with the oracle
    assert rep.ok, rep                       # rep: first mismatch, max abs / rel error
    assert not bench.compare_pools()         # the layer's state writes, SGLang's bits

``compare`` / ``compare_pools`` work on any tensors (``Report``); ``decode`` /
``encode`` map a region's pairs to the oracle's row-major value.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
from sgl_amd_mono.qwen38_flash_next.gfx1250 import packing
from sgl_amd_mono.qwen38_flash_next.gfx1250 import weights as WV
from sgl_amd_mono.qwen38_flash_next.gfx1250.config import (
    HC_DIM,
    HIDDEN,
    ConvStrides,
    MonoBuild,
)

from . import reference as REF

_INT = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


# ---------------------------------------------------------------- compare
@dataclass
class Report:
    """The outcome of one comparison. ``ok``: nothing out of tolerance and no
    compared element unwritten. ``exact``: every compared element bit-identical."""

    name: str
    mode: str
    tol: float
    total: int  # elements compared
    bad: int  # out of tolerance
    same_bits: int  # bit-identical
    stale: int  # compared elements the launch did not write (tag not current)
    first: Optional[tuple] = None  # index of the first bad (or stale) element
    got: Optional[float] = None
    want: Optional[float] = None
    max_abs: float = 0.0
    max_rel: float = 0.0  # of the row's largest |value|
    max_ulp: float = 0.0  # bf16 steps (ulp mode)

    @property
    def ok(self) -> bool:
        return self.bad == 0 and self.stale == 0

    @property
    def exact(self) -> bool:
        return self.ok and self.same_bits == self.total

    def __str__(self) -> str:
        head = f"{self.name}: {self.mode}" + (
            f" (tol {self.tol:g})" if self.tol else ""
        )
        body = f"{self.same_bits} of {self.total} bit-identical"
        if self.ok:
            if self.same_bits != self.total:
                body += f", the rest within tolerance (max abs {self.max_abs:.3g}, "
                body += f"rel {self.max_rel:.3g}" + (f", {self.max_ulp:g} ulp)" if self.mode == "ulp" else ")")  # fmt: skip
            return f"{head}: OK, {body}"
        out = f"{head}: MISMATCH, {self.bad} of {self.total} out of tolerance"
        if self.stale:
            out += f", {self.stale} not written (stale tag)"
        if self.first is not None:
            row, *col = self.first
            out += f"; first at row {row}" + (f", column {tuple(col) if len(col) > 1 else col[0]}" if col else "")  # fmt: skip
            out += f": got {self.got!r}, want {self.want!r}"
        out += f"; max abs error {self.max_abs:.4g}, max rel (of the row maximum) {self.max_rel:.4g}"  # fmt: skip
        if self.mode == "ulp":
            out += f", max {self.max_ulp:g} bf16 steps"
        return out + f"; {body}"


def _bits(t: torch.Tensor) -> torch.Tensor:
    t = t.contiguous()
    return t.view(torch.uint8) if t.dtype == torch.bool else t.view(_INT[t.element_size()])  # fmt: skip


def _bf16_order(t: torch.Tensor) -> torch.Tensor:
    """bf16 -> an integer that steps by 1 between neighbouring values (-0.0 and
    +0.0 both 0)."""
    b = t.contiguous().view(torch.int16).to(torch.int32)
    return torch.where(b < 0, -(b & 0x7FFF), b)


def compare(
    got: torch.Tensor, expect: REF.Expect, written=None, name: str = ""
) -> Report:
    """``got`` (shaped as ``expect.value``) against the oracle's ``expect`` in its
    mode; ``written``: bool, which elements the launch wrote (None: all)."""
    want = expect.value
    assert tuple(got.shape) == tuple(want.shape), (name, tuple(got.shape), tuple(want.shape))  # fmt: skip
    mode, tol = expect.mode, expect.tol
    mask = torch.ones(want.shape, dtype=torch.bool, device=want.device)
    if expect.mask is not None:
        mask &= expect.mask
    rows = want.shape[0] if want.dim() else 1
    same = torch.zeros_like(mask)
    if got.dtype == want.dtype:
        same = _bits(got) == _bits(want)
    g64, w64 = got.double(), want.double()
    err = (g64 - w64).abs()
    err = torch.where(torch.isnan(err) | torch.isinf(err), torch.full_like(err, float("inf")), err)  # fmt: skip
    err = torch.where(same, torch.zeros_like(err), err)
    scale = w64.abs().reshape(rows, -1).amax(dim=1).clamp_min(1e-30)
    scale = scale.reshape(rows, *([1] * (want.dim() - 1))) if want.dim() else scale
    ulp = torch.zeros_like(err)
    if mode == "bitwise":
        assert got.dtype == want.dtype, (name, got.dtype, want.dtype)
        bad = ~same
    elif mode == "ulp":
        assert got.dtype == want.dtype == torch.bfloat16, (name, got.dtype, want.dtype)
        ulp = (_bf16_order(got) - _bf16_order(want)).abs().double()
        ulp = torch.where(torch.isfinite(g64) & torch.isfinite(w64), ulp, err)
        ulp = torch.where(same, torch.zeros_like(ulp), ulp)
        bad = ulp > tol
    elif mode == "rel":
        bad = err > tol * scale
    elif mode == "set":
        key = lambda t: torch.where(t >= 0, t, torch.iinfo(torch.int32).max).sort(dim=-1).values  # fmt: skip
        sg, sw = key(got.to(torch.int64)), key(want.to(torch.int64))
        bad = (sg != sw).any(dim=-1, keepdim=True).expand_as(want)
        same = ~bad
    else:
        raise ValueError(mode)
    bad = bad & mask
    stale = torch.zeros_like(mask) if written is None else (mask & ~written)
    rep = Report(
        name=name,
        mode=mode,
        tol=tol,
        total=int(mask.sum()),
        bad=int(bad.sum()),
        same_bits=int((same & mask).sum()),
        stale=int(stale.sum()),
    )
    if rep.total:
        e = torch.where(mask, err, torch.zeros_like(err))
        finite = e[torch.isfinite(e)]
        rep.max_abs = float(e.max())
        rep.max_rel = float((e / scale).max()) if finite.numel() == e.numel() else float("inf")  # fmt: skip
        rep.max_ulp = float(torch.where(mask, ulp, torch.zeros_like(ulp)).max())
    wrong = bad | stale
    if bool(wrong.any()):
        idx = tuple(int(i) for i in wrong.nonzero()[0])
        rep.first = idx
        rep.got, rep.want = got[idx].item(), want[idx].item()
    return rep


# pools that SGLang's own verify kernels write and a launch does not (the commit
# restores them), and rows that are SGLang's reserved padding slot (its kernels
# park the writes of unused plan entries there)
SGLANG_ONLY = REF.SGLANG_ONLY_WRITES
RESERVED_ROWS = {"comp": (0,)}


def compare_pools(
    got, want, names=None, mode: str = "bitwise", tol: float = 0.0
) -> list:
    """The pools ``got`` (a launch wrote them) against ``want`` (SGLang's, e.g.
    ``step.post()``), whole: a write to a wrong row counts. -> the ``Report`` of
    every pool that differs (empty: all equal). ``names``: the pools to compare
    (default: all but SGLang's own committed conv windows); a row is dim 0."""
    out = []
    for name in names if names is not None else list(want):
        leaf = name.rsplit(".", 1)[-1]
        if names is None and leaf in SGLANG_ONLY:
            continue
        g, w = got[name], want[name]
        g2, w2 = g.reshape(g.shape[0], -1), w.reshape(w.shape[0], -1)
        mask = None
        if leaf in RESERVED_ROWS:
            mask = torch.ones(w2.shape, dtype=torch.bool, device=w2.device)
            mask[list(RESERVED_ROWS[leaf])] = False
        m = mode if w.dtype == torch.bfloat16 or mode != "ulp" else "bitwise"
        rep = compare(g2, REF.Expect(w2, m, tol if m == mode else 0.0, mask=mask), name=name)  # fmt: skip
        if not rep.ok:
            out.append(rep)
    return out


# ---------------------------------------------------------------- regions
def _elements(name: str, words: torch.Tensor) -> torch.Tensor:
    """A region's value words as its elements (bf16: two a pair)."""
    kind = LY.region_kind(name)
    if kind == "bf16":
        return words.contiguous().view(torch.bfloat16)
    return words.contiguous().view(torch.float32) if kind == "f32" else words


def decode(name: str, reg: torch.Tensor, tag: int, expect: REF.Expect):
    """A region's pairs (int32 [pairs, 2]: value word, tag word) as the oracle's
    row-major value -> (got, written), both shaped as ``expect.value``."""
    v = expect.value
    n = v.shape[0]
    per = 2 if LY.region_kind(name) == "bf16" else 1
    el = _elements(name, reg[:, 0])
    ok = (reg[:, 1] == tag).repeat_interleave(per)
    if expect.reduce == "sum0":  # K-split partials [KSPLIT][n][width]
        width = v[0].numel()
        el = el[: LY.MIX_KSPLIT * n * width].view(LY.MIX_KSPLIT, n, width)
        ok = ok[: LY.MIX_KSPLIT * n * width].view(LY.MIX_KSPLIT, n, width)
        return el.double().sum(0).float().view(v.shape), ok.all(0).view(v.shape)
    if expect.reduce == "rows_max_blocks":  # f32 [n][MAX_BLOCKS]
        el, ok = el.view(n, LY.MAX_BLOCKS), ok.view(n, LY.MAX_BLOCKS)
        return el[:, : v.shape[1]], ok[:, : v.shape[1]]
    if expect.reduce == "sel":  # (block, loc) x 512, the count at pair 1024
        el, ok = el.view(n, LY.SEL_STRIDE), ok.view(n, LY.SEL_STRIDE)
        count = el[:, 1024:1025].clamp(0, 512)
        slot = torch.arange(512, device=el.device)[None, :]
        used = (slot < count) & ok[:, 1024:1025]
        blocks = torch.where(used, el[:, 0:1024:2], torch.full_like(el[:, 0:1024:2], -1))  # fmt: skip
        written = torch.where(slot < count, ok[:, 0:1024:2], ok[:, 1024:1025].expand(n, 512))  # fmt: skip
        return blocks.to(v.dtype), written
    count = v.numel()
    return el[:count].view(v.shape), ok[:count].view(v.shape)


def encode(name: str, expect: REF.Expect, req_to_token=None, row_requests=None) -> list:
    """The oracle's value of a region as what a producer stage would publish:
    [(first pair, values)] for ``StageHost.publish``."""
    v = expect.value
    n = v.shape[0]
    if expect.reduce == "sum0":
        # valid partials of the sum: the value in split 0, zero in the others
        width = v[0].numel()
        full = torch.zeros(
            LY.MIX_KSPLIT, n, width, dtype=torch.float32, device=v.device
        )
        full[0] = v.reshape(n, width)
        return [(0, full)]
    if expect.reduce == "rows_max_blocks":
        return [(t * LY.MAX_BLOCKS, v[t]) for t in range(n)]
    if expect.reduce == "sel":
        assert req_to_token is not None and row_requests is not None, "sel needs req_to_token"  # fmt: skip
        out = torch.zeros(n, LY.SEL_STRIDE, dtype=torch.int32, device=v.device)
        count = (v >= 0).sum(dim=1)
        blocks = v.clamp_min(0).long()
        locs = req_to_token[row_requests.long()[:, None], blocks * REF.RATIO]
        out[:, 0:1024:2] = blocks.to(torch.int32)
        out[:, 1:1024:2] = locs.to(torch.int32)
        out[:, 1024] = count.to(torch.int32)
        return [(0, out)]
    if v.dtype not in (torch.bfloat16, torch.float32):
        v = v.to(torch.int32)
    return [(0, v)]


# ---------------------------------------------------------------- the bench
def _ssq_partials(h: torch.Tensor) -> torch.Tensor:
    """The sum-of-squares partials f32 [S, 4, NPART] a residual stream carries."""
    n = h.shape[0]
    return h.double().pow(2).view(n, 4, LY.NPART, -1).sum(-1).float()


class StageBench:
    """A recorded forward's layer, ready for single-stage launches.

    ``step``: a ``fixtures.Step`` (verify, draft_extend or draft_decode);
    ``layer``: the target's layer (a draft has its one QSA layer). The launch's
    key has that one layer, so the stage runs as ``stage_xxx(c, 0)`` and its
    regions are ``L0.<name>``; the pointer table's rows are [the layer, the
    globals, the final mixer] with every pointer a real launch has.

    Attributes: ``key`` (``MonoBuild``), ``host`` (``StageHost``), ``pools`` (a
    fresh copy of SGLang's pools before the forward: the launch writes them),
    ``W`` (SGLang's weights by name), ``views`` (the gfx1250 layer views),
    ``t`` (the oracle's trace of the layer), ``regions`` (name -> ``Expect``),
    ``writes`` (the pools the layer's stages write), ``batch``.
    """

    def __init__(self, step, layer: int = 0, *, stamps: bool = False, deadline_s: float = 20.0, **key_fields):  # fmt: skip
        from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import StageHost

        self.step, self.fx, self.batch = step, step._fixture, step.batch
        b = self.batch
        self.draft = step.kind != "verify"
        self.layer = 0 if self.draft else layer
        self.W = self.fx.weights(step.kind)
        self.pools = step.pools()
        self._post = None
        kind = step.trace["layers"][self.layer]["kind"]
        lt = REF.layer_trace(step.trace, b, self.layer, self.W, post=self.post if kind == "qsa" else None)  # fmt: skip
        self.kind, self.t = lt["kind"], lt["t"]
        self.regions, self.writes = lt["regions"], lt["writes"]
        self.P = "D." if self.draft else f"L{self.layer}."
        self.module = self.W.module(f"model.layers.{self.layer}")
        self.views = WV.layer_views(self.module, self.layer, self.kind, {}, set())
        self.key = MonoBuild(**{**self._key_fields(), **key_fields})
        self.host = StageHost(self.key, deadline_s, stamps)
        self._keep = []
        self._tables()
        self.host.h_in.copy_(self._h_in())

    # ---- the fixture side
    def _h_in(self):
        """The residual streams the launch gets: the layer's input, or for the PLE
        layer (its launch runs the PLE first) the streams before the PLE."""
        if not self.draft and self.layer == 1:
            return self.step.trace["layers"][0]["h"]
        return self.t["h_in"]

    @property
    def post(self):
        """SGLang's pools after the forward (what the layer's writes must equal)."""
        if self._post is None:
            self._post = self.step.post()
        return self._post

    def _rope_layer(self) -> str:
        if self.draft:
            return "model.layers.0."
        return f"model.layers.{max(i for i in range(self.fx.n_layers) if i % 4 == 3)}."

    def _key_fields(self) -> dict:
        b, p = self.batch, self.pools
        pos = b.rope_positions
        f = dict(
            plan=self.kind,
            nreq=b.R,
            ntok=b.L,
            rtt_stride=p["req_to_token"].stride(0),
            pos_stride=pos.stride(0) if pos.dim() == 2 else 0,
            eos_token_id=b.eos_token_id,
            ring=p[self.P + "ring"].shape[0] // p["req_to_token"].shape[0]
            if self.kind == "qsa"
            else 8,  # fmt: skip
            kv_fp8=self.kind == "qsa" and p[self.P + "k"].dtype == REF.FP8,
        )
        if self.draft:
            f.update(first_src="mtp", final_mix=True)
            if "D.mtp_indices" in p:
                f["mtp_index_stride"] = p["D.mtp_indices"].shape[-1]
            return f
        icw, issm = p["L0.iconv"], p["L0.issm"]
        f.update(
            seq_p0=True,
            map_i64=p["mamba_map"].dtype == torch.int64,
            iconv=ConvStrides(
                icw.stride(1), icw.stride(2), icw.stride(3), icw.stride(0)
            ),
            issm_row=issm.stride(0),
            ple_ist_row=p["short_conv_ist"].stride(0),
            ictx_row=p["ngram_ictx"].stride(0),
            ple_first=self.layer == 1,
        )
        return f

    def _tables(self) -> None:
        b, p, W, host = self.batch, self.pools, self.W, self.host
        dev = host.dev
        P = self.P
        if self.kind == "gdn":
            row = packing.gdn_ptr_row(self.views, p[P + "conv"], p[P + "ssm"])
            row[LY.P_ISSM] = p[P + "issm"].data_ptr()
            row[LY.P_ICONV] = p[P + "iconv"].data_ptr()
            if self.layer == 1:
                packing.add_ple_ptrs(row, self.views["ple"], p["short_conv"])
                row[LY.P_PLE_ISTATE] = p["short_conv_ist"].data_ptr()
        else:
            last_qsa = self.draft or self._rope_layer() == f"model.layers.{self.layer}."
            row = packing.qsa_ptr_row(
                self.views, p[P + "k"], p[P + "v"], p[P + "ring"], p[P + "comp"],
                rp_store=last_qsa,
            )  # fmt: skip
        cos = W[self._rope_layer() + "rotary_emb.cos_sin_cache"]
        rope_pos = p["D.rope_pos" if self.draft else "rope_pos"]
        g = packing.global_ptr_row(
            b.rope_positions if not self.draft else b.positions,
            b.out_cache_loc,
            b.req_pool_indices,
            b.seq_lens,
            p["req_to_token"],
            cos,
            rope_pos,
            p["mamba_map"],
        )
        # buffers a real launch gets from the runner
        self.x_buf = torch.zeros(host.S, HIDDEN, dtype=torch.bfloat16, device=dev)
        self.emb_buf = torch.zeros(host.S, HIDDEN, dtype=torch.bfloat16, device=dev)
        self.hin_ssq = _ssq_partials(self._h_in()).contiguous()
        self.hout_ssq = torch.zeros(host.S, 4, LY.NPART, dtype=torch.float32, device=dev)  # fmt: skip
        g[LY.G_FIN_OUT] = self.x_buf.data_ptr()
        g[LY.G_PLE_EMB] = self.emb_buf.data_ptr()
        g[LY.G_HIN_SSQ] = self.hin_ssq.data_ptr()
        g[LY.G_HOUT_SSQ] = self.hout_ssq.data_ptr()
        g[LY.G_INPUT_IDS] = b.input_ids.data_ptr()
        g[LY.G_EMBED_W] = W["model.embed_tokens.weight"].data_ptr()
        if self.draft:
            self.mtp = WV.mtp_views(self._draft_lm(), {}, set())
            g[LY.G_MTP_HIN] = b.hidden_states.data_ptr()
            g[LY.G_MTP_PE] = self.mtp["pe"].data_ptr()
            g[LY.G_MTP_PH] = self.mtp["ph"].data_ptr()
            g[LY.G_MTP_FCE] = self.mtp["fce"].data_ptr()
            g[LY.G_MTP_FCH] = self.mtp["fch"].data_ptr()
            if "D.mtp_indices" in p:
                g[LY.G_MTP_INDICES] = p["D.mtp_indices"].data_ptr()
                g[LY.G_MTP_CAPTURED_LEN] = p["D.mtp_len"].data_ptr()
            if b.num_accept_tokens is not None:
                g[LY.G_MTP_ACCEPT] = b.num_accept_tokens.data_ptr()
            final = self.mtp["final"]
        else:
            self.ngram = WV.ngram_views(self.W.module("model.layers.1").ple, {}, set())
            self.emb_buf.copy_(self.step.trace["prelude"]["ngram_emb"])
            g[LY.G_NGRAM_W] = self.ngram["table"].data_ptr()
            g[LY.G_NGRAM_SCALE] = self.ngram["scale"].data_ptr()
            g[LY.G_NGRAM_META] = self.ngram["meta"].data_ptr()
            g[LY.G_NGRAM_CTX] = p["ngram_ctx"].data_ptr()
            g[LY.G_NGRAM_ICTX] = p["ngram_ictx"].data_ptr()
            final = WV.mixer_views(self.W.module("model.hyper_connection_mixer"), {}, set())  # fmt: skip
        rows = [row, g, packing.mixer_ptr_row(final)]
        if host.timeline is not None:
            rows[1][LY.G_TIMELINE] = host.timeline.data_ptr()
        host.ptab.copy_(torch.tensor(rows, dtype=torch.int64, device=dev).flatten())
        self._keep += [cos, self.views, final]

    def _draft_lm(self):
        """The draft model's top level as ``weights.mtp_views`` reads it."""
        lm = self.W.module("")
        lm.model.layers = [self.W.module("model.layers.0")]
        return lm

    def switch(self, step) -> None:
        """The bench on another recorded forward of the same kind and shape, IN
        PLACE: the batch tensors, the pools, the streams and the oracle's region
        values are overwritten where they are, so a captured graph (which reads
        those addresses) replays on the new forward. A region whose shape
        changes (the index scores when the context grows a page) gets a new
        tensor: re-capture a graph that publishes it."""
        from . import fixtures as FX

        assert step._fixture is self.fx and step.kind == self.step.kind
        nb, b = step.batch, self.batch
        assert (nb.R, nb.L) == (b.R, b.L)
        for f in FX._BATCH_TENSORS:
            cur, new = getattr(b, f), getattr(nb, f)
            if cur is not None:
                cur.copy_(new)
        for cur, new in zip(FX._storages(self.pools), FX._storages(step.pools())):
            cur.copy_(new)
        self.step, self._post = step, None
        t = step.trace["layers"][self.layer]
        lt = REF.layer_trace(step.trace, b, self.layer, self.W, post=self.post if t["kind"] == "qsa" else None)  # fmt: skip
        for name, e in lt["regions"].items():
            cur = self.regions[name]
            if cur.value.shape == e.value.shape:
                cur.value.copy_(e.value)
                if cur.mask is not None:
                    cur.mask.copy_(e.mask)
            else:
                self.regions[name] = e
        self.t = lt["t"]
        self.host.h_in.copy_(self._h_in())
        self.hin_ssq.copy_(_ssq_partials(self._h_in()))
        if not self.draft:
            self.emb_buf.copy_(step.trace["prelude"]["ngram_emb"])

    def set_test_ptr(self, k: int, tensor) -> None:
        """Global slot ``G_TEST0 + k`` := a test's own buffer (a stage's exports)."""
        self.host.set_ptr(1, LY.G_TEST0 + k, tensor)

    # ---- mailboxes
    def publish(self, *names, launch_id: int = 0, tag=None) -> None:
        """Write the oracle's value of the regions ``names`` with the launch's
        tag: a stage's inputs, exactly as SGLang computed them. ``tag``:
        ``host.tag_dev()`` inside a graph capture."""
        b = self.batch
        for name in names:
            parts = encode(name, self.regions[name], self.pools["req_to_token"], b.row_requests())  # fmt: skip
            for pair0, values in parts:
                self.host.publish(0, name, values, launch_id, pair0, tag)

    def read(self, name: str, launch_id: int = 0):
        """Region ``name`` after a launch -> (got, written), shaped as the
        oracle's value of it."""
        e = self.regions[name]
        return decode(name, self.host.region(0, name), self.host.tag(launch_id), e)

    def compare(self, name: str, launch_id: int = 0, mode: Optional[str] = None, tol: Optional[float] = None) -> Report:  # fmt: skip
        """Region ``name`` after a launch against the oracle. ``mode`` / ``tol``
        override the region's acceptance (``mode="bitwise"`` for a stage built
        to reproduce SGLang's kernel bit for bit)."""
        e = self.regions[name]
        if mode is not None or tol is not None:
            e = REF.Expect(e.value, mode or e.mode, e.tol if tol is None else tol, e.reduce, e.mask, e.note)  # fmt: skip
        got, written = self.read(name, launch_id)
        return compare(got, e, written, f"L{self.layer}.{name} ({self.step.kind} #{self.step.index})")  # fmt: skip

    def compare_pools(
        self, names=None, mode: str = "bitwise", tol: float = 0.0
    ) -> list:
        """The pools the launch wrote against SGLang's after the forward ->
        the reports of those that differ. ``names``: default the layer's own
        writes (``self.writes``); ``"all"``: every pool (only meaningful once
        every stage that writes state has run)."""
        if names is None:
            names = self.writes
        elif names == "all":
            names = None
        return compare_pools(self.pools, self.post, names, mode, tol)

    def untouched(self, names) -> list:
        """The pools of ``names`` that no longer equal their state before the
        forward (a stage must write only what is its to write)."""
        before = self.step.pools()
        return [r.name for r in compare_pools(self.pools, before, list(names))]

    # ---- launching
    def run(self, launch, launch_id: int = 0) -> None:
        """One eager launch; the guard's error words must be clean."""
        self.host.run(launch, launch_id)
        words = self.host.error_words()
        assert words == [0, 0, 0], f"guard error words {words} (deadline, peer, fault)"

    def capture(self, launch, inputs=(), outputs=(), launch_id: int = 0):
        """A CUDA graph of [publish ``inputs`` with the device-side tag; the
        launch; copy the regions ``outputs`` out; step += 1] -> (graph, {name:
        int32 [pairs, 2] copy}). Run the launch eagerly once before (nothing may
        compile inside a capture); ``read_copy`` decodes a copy."""
        host = self.host
        copies = {n: torch.zeros_like(host.region(0, n)) for n in outputs}

        def before():
            if inputs:
                self.publish(*inputs, launch_id=launch_id, tag=host.tag_dev(launch_id))

        def after():
            for n, c in copies.items():
                c.copy_(host.region(0, n))

        graph = host.capture(launch, (launch_id,), before, after)
        return graph, copies

    def compare_copy(self, name: str, copy: torch.Tensor, step: int, launch_id: int = 0, mode=None) -> Report:  # fmt: skip
        """A region copied out inside a graph replay of step ``step`` against the
        oracle."""
        e = self.regions[name]
        if mode is not None:
            e = REF.Expect(e.value, mode, e.tol, e.reduce, e.mask, e.note)
        got, written = decode(name, copy, LY.launch_tag(step, launch_id), e)
        return compare(got, e, written, f"L{self.layer}.{name} (replay, step {step})")

    def replay_us(self, graph, replays: int = 200, warmup: int = 20) -> float:
        """Wall microseconds a replay of ``graph`` (launch + its publishes and
        copies), the median of ``replays``: an upper bound of the stage's time.
        The stage's own time is ``stage_us`` (a stamping build)."""
        import time

        for _ in range(warmup):
            graph.replay()
        torch.cuda.synchronize()
        times = []
        for _ in range(replays):
            t0 = time.perf_counter()
            graph.replay()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        return sorted(times)[len(times) // 2] * 1e6

    def stage_us(self, graph, replays: int = 50) -> float:
        """The stage's time inside a graph replay, from the launch's own clock
        stamps (a ``stamps=True`` bench and build): first CTA's TL_ENTER to the
        last CTA's TL_DONE, the median of ``replays``, in microseconds."""
        from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import TL_DONE, TL_ENTER

        assert self.host.timeline is not None, "StageBench(..., stamps=True)"
        ticks = []
        for _ in range(replays):
            graph.replay()
            torch.cuda.synchronize()
            ticks.append(self.host.stage_ticks(TL_ENTER, TL_DONE))
        return sorted(ticks)[len(ticks) // 2] * TICK_US


TICK_US = 0.010015  # the launch clock: 99.85 MHz
__all__ = ["Report", "StageBench", "compare", "compare_pools", "decode", "encode"]
_ = HC_DIM
