# SPDX-License-Identifier: Apache-2.0
"""``stage_down`` alone in one launch, on B1's stage harness (``harness.build_stage_kernel`` /
``StageHost``), with S5's host roles on top.

The host plays the producers: it publishes the launch's tagged pairs (``mid`` in S4's record format, ``h1``,
``m.injp``) and writes S4's route-table image into a buffer (global slot ``G_TEST0``) that the launch's
prologue copies into LDS at ``c.M.PERS`` (what ``route`` leaves there); after the launch it reads ``dpart``,
``h2``, ``h2ssq`` and the global ``h_out`` / ``G_HOUT_SSQ``.

Timeline marks (``stamps``): the harness's TL_ENTER / TL_DONE / TL_STORED (0..2), ``TL_START`` (3: the stage
starts; with ``sync_start`` in all CTAs at once), ``TL_FED`` (4: ``mid`` published from inside the launch)
and the stage's ``TL0`` .. ``TL0 + 5``.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import CM_DEV, clock, rsrc, uniform
from sgl_amd_mono.common.plan import BLOCKS, THREADS
from sgl_amd_mono.common.sync import MASK_OOB
from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
from sgl_amd_mono.qwen38_flash_next.gfx1250.config import MonoBuild
from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import (
    TL_DONE,
    TL_ENTER,
    TL_STORED,
    StageHost,
    build_stage_kernel,
)
from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import moe_down as md

HIDDEN, HC, HC_DIM, NPAIR, TOPK = md.HIDDEN, md.HC, md.HC_DIM, md.NPAIR, md.TOPK
TL_START = 3
TL_FED = 4
LAUNCH_ID = 3
# a build that records only these has four fewer clock reads inside the stage
END_MARKS = (TL_ENTER, TL_DONE, TL_STORED, TL_START, TL_FED, md.TL0 + 3, md.TL0 + 5)
# and without the mark between wave 0's down task and its combine: the closest to a launch without marks
DONE_MARKS = (TL_ENTER, TL_DONE, TL_STORED, TL_START, TL_FED, md.TL0 + 5)


def key(S):
    return MonoBuild(plan="gdn", nreq=S // 4, ntok=4)


def _only_marks(c, marks):
    """Record only the timeline points in ``marks`` (a build-time filter on ``c.stamp``)."""
    stamp = c.stamp
    c.stamp = lambda point: stamp(point) if point in marks else None


def _ticks(us):
    return int(round(us * 99.85))


@flyc.jit
def _wait_boundary(ticks):
    """Spin until ``ticks`` clock ticks after the launch's synchronization boundary (the last multiple of 2^12
    ticks). Only wave 0 of a CTA may call it: the clock is a message to a shared service, and more than a few
    hundred waves asking in a loop starve the other waves' reads (seen: CTAs left the synchronized start
    late while 512 waves span on the clock)."""
    t_sync = (clock() >> 12) << 12
    while uniform(fx.Int32(clock() - t_sync)) < ticks:
        rocdl.s_sleep(1)


@flyc.jit
def _sync_start(c):
    if c.wave == 0:
        t0 = uniform(fx.Int32(clock() >> 12))
        while uniform(fx.Int32(clock() >> 12)) == t0:
            rocdl.s_sleep(1)
    c.barrier()


@flyc.jit
def _lead(c, ticks):
    if c.wave == 0:
        _wait_boundary(ticks)
    c.barrier()


@flyc.jit
def _feed(c, mid, ticks, npairs):
    """The test's gate/up stage: wave 0 of every CTA waits until ``ticks`` after the boundary, then publishes
    the ``mid`` pairs the host left with a stale tag (lane l of CTA b: pairs (32 b + l) per + i): each pair's
    own value word with this launch's tag, device scope, half-wave store instructions (128 B each)."""
    per = -(-npairs // (BLOCKS * md.WAVE))
    if c.wave == 0:
        fs = [(c.bid * md.WAVE + c.lane) * per + i for i in range(per)]
        oks = [f < npairs for f in fs]
        vs = [
            fx.Int32(
                bo.buffer_load(
                    rsrc(mid, MASK_OOB),
                    ok.select(f * 2, fx.Int32(MASK_OOB // 4)),
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            for f, ok in zip(fs, oks)
        ]
        _wait_boundary(ticks)
        c.stamp(TL_FED)
        for i in range_constexpr(per):
            for hh in range_constexpr(2):
                if oks[i] & (c.half1 if hh else c.half0):
                    bo.buffer_store(
                        fx.Vector.from_elements([vs[i], c.tag], fx.Int32),
                        rsrc(mid),
                        fs[i] * 2,
                        cache_modifier=CM_DEV,
                    )


# -- timing diagnostics: the stage with a part left out (outputs are then wrong / missing on purpose)
@flyc.jit
def _no_combine(c, layer, h1_src, hout_ssq, rg, t):
    pass


def _diag_patch(diag):
    """Swap parts of the stage for a timing experiment; returns what to restore. ``nocombine``: everything
    but the combine. ``nostore``: the down rows are computed but not published, no combine. ``die0``: only the
    CTAs of die 0 stage and compute (the mid records are then polled from one cache die only), no combine."""
    saved = (md._put_task, md._combine_row, md.down_plan)
    plan0 = md.down_plan
    if diag == "nostore":

        def _put(c, dpart, base, words, ok):
            md._pin([fx.Vector.from_elements(words, fx.Int32)])

        md._put_task = _put
    elif diag == "die0":

        def _plan(c, layer, out_global=False):
            P = plan0(c, layer, out_global)
            live = c.die == 0
            P["k_hi"] = live.select(P["k_hi"], P["k_lo"])
            P["c_hi"] = live.select(P["c_hi"], P["c_lo"])
            return P

        md.down_plan = _plan
    else:
        assert diag == "nocombine", diag
    md._combine_row = _no_combine
    return saved


def _diag_restore(saved):
    md._put_task, md._combine_row, md.down_plan = saved


def build(
    S,
    out_global=True,
    stop=False,
    stamps=True,
    sync_start=False,
    marks=None,
    lead_us=0.0,
    feed_us=0.0,
    diag=None,
):
    """The launcher of a ``stage_down``-only launch for S rows. ``stop=False``: a wait past its deadline sets
    the guard's error word and the launch runs on (tests read the word); True is the serving build.
    ``sync_start``: before the stage, wave 0 of every CTA spins until the next multiple of 2^12 clock ticks
    (41 us) and the CTA's other waves wait for it at a barrier, so the stage starts in all CTAs at once (as
    inside a real launch, where every CTA is resident) and the launch's entry spread is not in its timeline.
    ``marks``: the timeline points recorded (default all).

    Models of the real launch, where the stage is not alone (they need ``sync_start``):
    ``lead_us``: the stage starts that long after the boundary (the plan is taken before it).
    ``feed_us``: the host leaves ``mid`` stale and the launch itself publishes it ``feed_us`` after the
    boundary (``_feed``; mark ``TL_FED``): the stage has issued its weights and waits for its input, as
    behind a gate/up stage; the stage's critical path is then what follows the feed."""
    assert sync_start or not (lead_us or feed_us)
    rt_words = md.RouteLayout(S).words
    n_mid = S * NPAIR * md.MID_DW
    assert lead_us < 20 and feed_us < 20  # inside the boundary's 41 us period

    def feed(c):
        _feed(c, c.mb(0, "mid"), _ticks(feed_us), n_mid)

    @flyc.jit
    def body(c):
        # the route tables, as ``route`` leaves them in LDS
        route = c.gptr(LY.G_TEST0)
        for i in range_constexpr(-(-rt_words // THREADS)):
            q = c.tid + THREADS * i
            if q < rt_words:
                fx.ptr_store(
                    fx.Int32(bo.buffer_load(rsrc(route), q, vec_width=1, dtype=T.i32)),
                    c.xi + (c.M.PERS + q),
                )
        c.barrier()
        if const_expr(marks is not None):
            _only_marks(c, marks)
        saved = _diag_patch(diag) if diag else None
        # as a launch would: the plan as soon as the route tables are there
        plan = md.down_plan(c, 0, out_global)
        if const_expr(sync_start):
            _sync_start(c)
        if const_expr(lead_us):
            _lead(c, _ticks(lead_us))
        c.stamp(TL_START)
        md.stage_down(
            c,
            0,
            ("mb", c.mb(0, "h1")),
            out_global,
            feed if feed_us else None,
            plan,
            tap=True,
        )
        _diag_restore(saved) if diag else None

    name = (
        f"s5down_g{int(out_global)}_sy{int(sync_start)}_m{'a' if marks is None else len(marks)}"
        f"_l{_ticks(lead_us)}_f{_ticks(feed_us)}_d{diag or 0}_v{int(md.VSHARED)}"
    )
    return build_stage_kernel(key(S), body, name=name, stop=stop, stamps=stamps)


# ------------------------------------------------------------------ host side
def route_tables_host(ids, w):
    """S4's LDS route-table image (mirrors ``moe_route.route_tables_host``) of
    ids int [S, 11] / w f32 [S, 11] (rank order, the shared expert last): int32 words, and the slot list."""
    S = ids.shape[0]
    L = md.RouteLayout(S)
    rows = LY.N_EXPERTS + 16
    img = torch.zeros(L.words, dtype=torch.int32)
    fimg = img.view(torch.float32)
    union = sorted(set(ids[:, :TOPK].reshape(-1).tolist()))
    slots = union + [LY.N_EXPERTS]
    img[L.NSV] = len(slots)
    fimg[L.SHG : L.SHG + S] = w[:, TOPK].float()
    topi = torch.full((S, 16), -1, dtype=torch.int32)
    topi[:, :NPAIR] = ids.to(torch.int32)
    topw = torch.zeros(S, 16, dtype=torch.float32)
    topw[:, :NPAIR] = w.float()
    img[L.TOPI : L.TOPI + 16 * S] = topi.reshape(-1)
    fimg[L.TOPW : L.TOPW + 16 * S] = topw.reshape(-1)
    slot_of = torch.full((rows,), -1, dtype=torch.int32)
    slot_e = torch.zeros(rows, dtype=torch.int32)
    for sl, e in enumerate(slots):
        slot_e[sl] = e
        slot_of[e] = sl
    img[L.SLOT_E : L.SLOT_E + rows] = slot_e
    img[L.SLOT_OF : L.SLOT_OF + rows] = slot_of
    prk = torch.full((L.NS_MAX, L.PRK_STRIDE), -1, dtype=torch.int8)
    for t in range(S):
        for r in range(NPAIR):
            prk[int(slot_of[int(topi[t, r])]), t] = r
    img[L.PRK : L.words] = prk.reshape(-1).view(torch.int32)
    return img, slots


def mid_records(mid_codes, mid_scales):
    """S4's ``mid`` records of aiter's stage-1 rows: codes U8 [S, 11, >= 640], scales U8 [S, 11, >= 20] ->
    int32 value words [S, 11, MID_DW] (pairs 180..183 are never written: 0)."""
    S = mid_codes.shape[0]
    words = torch.zeros(S, NPAIR, md.MID_DW, dtype=torch.int32)
    codes = mid_codes[..., : md.MOE_INTER].contiguous().view(S, NPAIR, md.MID_CODE, 4)
    words[:, :, : md.MID_CODE] = codes.view(torch.int32).view(S, NPAIR, md.MID_CODE)
    sc = mid_scales[..., : md.MID_SCALE].to(torch.int32)
    shift = 8 * (torch.arange(md.MID_SCALE) % 4)
    words[:, :, md.MID_CODE : md.MID_CODE + md.MID_SCALE] = sc << shift
    return words


class Harness:
    """One ``stage_down`` launch for S rows: B1's ``StageHost`` buffers plus the route-table image, the
    weights, and S5's producer / consumer roles."""

    def __init__(
        self,
        S,
        dev=None,
        out_global=True,
        stop=False,
        deadline_s=5.0,
        sync_start=False,
        marks=None,
        lead_us=0.0,
        feed_us=0.0,
        diag=None,
    ):
        self.S, self.out_global, self.feed = S, out_global, bool(feed_us)
        self.launch = build(
            S, out_global, stop, True, sync_start, marks, lead_us, feed_us, diag
        )
        self.h = h = StageHost(key(S), deadline_s=deadline_s, stamps=True)
        self.dev = h.dev
        self.route = torch.zeros(
            md.RouteLayout(S).words, dtype=torch.int32, device=self.dev
        )
        self.hout_ssq = torch.zeros(
            S, HC, md.NPART, dtype=torch.float32, device=self.dev
        )
        h.set_ptr(h.n_layers, LY.G_TEST0, self.route)
        h.set_ptr(h.n_layers, LY.G_HOUT_SSQ, self.hout_ssq)
        self.h_out = h.h_out
        self.copies, self.copy = 1, 0
        # (region, pairs used by this stage)
        self.n_in = {
            "mid": S * NPAIR * md.MID_DW,
            "h1": S * HC_DIM // 2,
            "m.injp": md.MIX_KSPLIT * S * HC,
        }
        self.n_out = {
            "dpart": S * NPAIR * md.DP_PAIRS,
            "h2": S * HC_DIM // 2,
            "h2ssq": S * HC * md.NPART,
        }
        for name, n in {**self.n_in, **self.n_out}.items():
            assert n <= h.pairs[name], (name, n, h.pairs[name])

    # -- helpers
    def tag(self):
        return self.h.tag(LAUNCH_ID)

    def pairs(self, name):
        """The int32 [n, 2] (value word, tag word) view of the pairs of a region this stage uses."""
        n = self.n_in.get(name) or self.n_out[name]
        return self.h.region(0, name)[:n]

    def set_weights(self, F, copies=1):
        """The layer's down weights in SGLang's layout (``P_DN`` / ``P_DN_S``). ``copies`` > 1 (timing): a pool
        of copies that ``rotate`` steps through, so a replay reads weights last read ``copies`` replays ago."""
        self.copies, self.copy = copies, 0
        w2 = F["w2"].to(self.dev).reshape(1, -1).expand(copies, -1).contiguous()
        s2 = F["w2_scale"].to(self.dev).reshape(1, -1).expand(copies, -1).contiguous()
        self.keep = [w2, s2]
        self.w_base = torch.tensor(
            [w2.data_ptr(), s2.data_ptr()], dtype=torch.int64, device=self.dev
        )
        self.w_stride = torch.tensor(
            [w2.shape[1], s2.shape[1]], dtype=torch.int64, device=self.dev
        )
        assert LY.P_DN_S == LY.P_DN + 1
        self.wptr = self.h.ptab[LY.P_DN : LY.P_DN + 2]  # layer row 0
        self.wptr.copy_(self.w_base)

    def rotate(self):
        """Device op (graph-capturable): the launch's weight pointers move to the next copy of the pool;
        ``rewind`` (host, between replays) wraps them."""
        self.wptr.add_(self.w_stride)
        self.copy += 1

    def rewind(self):
        if self.copies > 1 and self.copy >= self.copies - 1:
            self.wptr.copy_(self.w_base)
            self.copy = 0

    # -- producers
    def write_inputs(self, ids, w, mid_codes, mid_scales, h1, injp):
        """ids / w [S, 11]; mid_codes U8 [S, 11, >= 640], mid_scales U8 [S, 11, >= 20] (aiter's stage-1 rows);
        h1 bf16 [S, 10240]; injp f32 [MIX_KSPLIT, S, 4] (``checks.injp_image``). Published with the current
        step's tag."""
        S, tag = self.S, self.tag()
        tab, self.slots = route_tables_host(ids.cpu(), w.cpu())
        self.route.copy_(tab.to(self.dev))
        mid = self.pairs("mid").view(S, NPAIR, md.MID_DW, 2)
        mid.zero_()
        mid[..., 0] = mid_records(mid_codes.cpu(), mid_scales.cpu()).to(self.dev)
        if not self.feed:
            mid[:, :, : md.MID_CODE + md.MID_SCALE, 1] = tag
        hp = self.pairs("h1")
        hp[:, 0] = h1.contiguous().view(torch.int32).view(-1).to(self.dev)
        hp[:, 1] = tag
        # S1's layout: slot 9 carries the gate; the inject partials of slots 0..8 are not this stage's input
        # and stay unpublished (tag 0)
        ip = self.pairs("m.injp")
        ip[:, 0] = injp.contiguous().view(torch.int32).view(-1).to(self.dev)
        ip[:, 1] = 0
        ip[md.GATE_SLOT * S * HC :, 1] = tag

    def retag_inputs(self):
        """Device ops (graph-capturable): the input pairs' tags := the current step's launch tag."""
        tag = self.h.tag_dev(LAUNCH_ID)
        S = self.S
        if not self.feed:  # (a feeding launch publishes ``mid`` itself)
            mid = self.pairs("mid").view(S, NPAIR, md.MID_DW, 2)
            mid[:, :, : md.MID_CODE + md.MID_SCALE, 1] = tag
        self.pairs("h1")[:, 1] = tag
        self.pairs("m.injp")[md.GATE_SLOT * self.S * HC :, 1] = tag

    def clear_outputs(self):
        for name in self.n_out:
            self.pairs(name).zero_()
        self.h_out.zero_()
        self.hout_ssq.zero_()
        self.h.timeline.zero_()

    # -- the launch
    def run(self, sync=True):
        """One launch of the current step (its tag must not have been launched before: ``next_step``)."""
        self.h.run(self.launch, LAUNCH_ID, sync=sync)

    def next_step(self):
        self.h.next_step()

    def errors(self):
        return self.h.error_words()

    # -- consumers
    def read(self, tag=None):
        """Outputs on the host: down bf16 [S, 11, 2560], h2 bf16 [S, 10240], h2ssq f32 [S, 4, 160], whether
        every pair of each region carries ``tag`` (default: the current step's), and the global outputs."""
        S = self.S
        tag = self.tag() if tag is None else tag
        dp, h2, sq = (self.pairs(n).cpu() for n in ("dpart", "h2", "h2ssq"))
        # dpart is super-row-major (``md.dp_pair``): [sr 80][rank 11][row S][tile 2][8 pairs]
        down = dp[:, 0].contiguous().view(torch.bfloat16)
        down = down.view(md.SR, NPAIR, S, 4 * md.DP_TILE).permute(2, 1, 0, 3)
        return {
            "down": down.reshape(S, NPAIR, HIDDEN),
            "down_tags_ok": bool((dp[:, 1] == tag).all()),
            "h2": h2[:, 0].contiguous().view(torch.bfloat16).view(S, HC_DIM),
            "h2_tags_ok": bool((h2[:, 1] == tag).all()),
            "h2ssq": sq[:, 0].contiguous().view(torch.float32).view(S, HC, md.NPART),
            "h2ssq_tags_ok": bool((sq[:, 1] == tag).all()),
            "h_out": self.h_out.cpu(),
            "hout_ssq": self.hout_ssq.cpu(),
        }

    def timeline(self):
        """The CTAs' clock marks, int64 [256, TL_POINTS] ticks (0: never marked)."""
        assert self.h.timeline.shape == (BLOCKS, LY.TL_POINTS)
        return self.h.timeline.cpu()
