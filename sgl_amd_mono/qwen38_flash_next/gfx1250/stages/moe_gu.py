# SPDX-License-Identifier: Apache-2.0
"""MoE expert gate/up stage of the gfx1250 launch (work package S4).

For every expert slot of the step (the union of the rows' top-10 + the shared expert) the gate and up
projections of all S rows, ``silu(g) * u``, requantized to MXFP8 and published for the routed
(row, expert) pairs only: the ``mid`` hand-off (``moe_route.MID_*``).

Numerics are stock SGLang's on gfx1250 (aiter's A8W4 grouped MoE, stage-1 kernel
``mxfp4_tdm_fp8_t64x256x128_w1x4_*_K2560_e513_act1_q1r4``): MXFP8 activations x MXFP4 weights through
``v_wmma_scale_f32_16x16x128_f8f6f4``, reading SGLang's FusedMoE ``w13_weight`` / ``w13_weight_scale``
in place (GUGU rows, 16x16 tile shuffle, n32k4 scales), the 20 K chunks chained through
one accumulator in ascending K as aiter's kernel chains them, its epilogue
``g * (0.5 * (1 + tanh(g / 2))) * u`` (``v_tanh_f32``), the block amax over the 32 channels of an MX
block, ``emit_mx_e8m0_scale(RoundUp, FP8_E4M3)`` and ``v_cvt_scalef32_pk8_fp8_f32``.

Tasks. A wave takes one (slot, super-row) = 32 interleaved w13 rows = 16 channels (two 16-row WMMA tiles
sharing the n32k4 scale dword), all rows as the WMMA's N columns. The two waves of a "pair" take the two
super-rows of one MX block (32 channels); the block amax is the only thing they exchange (LDS). A CTA
has 8 pairs; block task ``i = slot' * 20 + block`` (slot' 0 = the shared expert, 1 + s = routed slot s)
runs in round ``i // 2048`` on pair ``(i // 256) % 8`` of the CTA at position ``i % 256`` (positions
0..127 on one cache die, 128..255 on the other, XCDs interleaved). Pad rows (channels 640..767) are
never read: 1.64 MB + 0.10 MB of scales an expert.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from .. import layout as LY
from ..base import CM_NT, WAVES, fresh, rsrc, uniform
from .moe_route import (
    HIDDEN,
    MID_CODE,
    MID_DW,
    MID_PAIR,
    SHARED_EXPERT,
    X_CHUNKS,
    XQ_STRIDE,
    XS_STRIDE,
    RouteLayout,
    cat,
    e8m0_round_up,
    ld4,
    lds4,
    moe_lds,
    n_slots,
    pair_rank,
    route,
    route_weights,
    s4_opt,
    s4_stamp,
    s4_state,
    stage_x,
)

INTER = 640
INTER_PAD = 768
GU_BLOCKS = INTER // 32  # MX blocks (= block tasks) an expert
GU_BYTES = (
    2 * INTER_PAD * (HIDDEN // 2)
)  # packed FP4 bytes of an expert's w13 (1536 rows x 1280 B)
GU_SBYTES = (
    2 * INTER_PAD // 32
) * HIDDEN  # n32k4 scale bytes of an expert (48 super-rows x 2560 B)
TILE_WORDS = 16 * (HIDDEN // 2) // 4  # dwords of a 16-row tile
SR_SWORDS = HIDDEN // 4  # scale dwords of a super-row
PAIRS = WAVES // 2  # block tasks a CTA a round
POSITIONS = 256
GU_WINDOW = 4  # K chunks in flight a wave (4 x b128 + 1 scale dword each: 8.7 KB); measured best of 4, 6, 8, 10
FLT_MAX = 3.4028234663852886e38


def gu_position(bid):
    """CTA ``bid``'s position 0..255 in the task order: 0..127 = the die of XCDs {0, 5, 6, 7}, 128..255 =
    {1, 2, 3, 4} (``bid % 8`` is the XCD), consecutive positions on consecutive XCDs of the die."""
    xcd = bid & 7
    die = (xcd >= 1) & (xcd <= 4)
    a = die.select(xcd - 1, (xcd == 0).select(fx.Int32(0), xcd - 4))
    return die.select(fx.Int32(128), fx.Int32(0)) + (bid >> 3) * 4 + a


def position_host(bid):
    xcd = bid & 7
    die = 1 <= xcd <= 4
    a = xcd - 1 if die else (0 if xcd == 0 else xcd - 4)
    return (128 if die else 0) + (bid >> 3) * 4 + a


def silu_mul(g, u):
    """aiter's stage-1 epilogue (``batched_silu_swiglu``, silu, limit = inf): the clamps are kept (they are
    the identity on finite values), then g * (0.5 * (1 + tanh(g / 2))) * u."""
    g = fx.minnumf(fx.Float32(g), fx.Float32(float("inf")))
    u = fx.Float32(rocdl.fmed3(T.f32, fx.Float32(u).ir_value(), fx.Float32(float("-inf")).ir_value(),
                               fx.Float32(float("inf")).ir_value()))  # fmt: skip
    th = fx.Float32(rocdl.tanh(T.f32, (g * fx.Float32(0.5)).ir_value()))
    sig = fx.Float32(0.5) * (fx.Float32(1.0) + th)
    return g * sig * u


def amax_tree(vals):
    """max |v| as aiter's ``emit_amax_e8m0_native_scale`` reduces it (ternary maxnum tree, capped at FLT_MAX)."""
    level = [abs(fx.Float32(v)) for v in vals]
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 3):
            acc = level[i]
            for v in level[i + 1 : i + 3]:
                acc = fx.maxnumf(acc, v)
            nxt.append(acc)
        level = nxt
    return fx.minnumf(level[0], fx.Float32(FLT_MAX))


def wmma_a8w4(a, b, acc, sa, sb, sel_a, sel_b):
    """``v_wmma_scale_f32_16x16x128_f8f6f4``: A = 128 FP4 a lane (weights), B = 64 E4M3 a lane (rows),
    E8M0 scale dwords ``sa`` (lane half ``sel_a``) / ``sb`` (lane half ``sel_b``)."""
    return fx.Vector(
        rocdl.wmma_scale_f32_16x16x128_f8f6f4(
            T.vec(8, T.f32), a, b, acc, sa, sb, fmtA=4, fmtB=0, scaleAType=sel_a, scaleBType=sel_b,
            fmtScaleA=0, fmtScaleB=0,
        )
    )  # fmt: skip


def gu_wave_map(c):
    """(pair, which, stamping wave) of this wave: the pair's two waves are always 2 q and 2 q + 1.
    "hi" (default): pair 0 = waves 15 / 14, pair 7 = waves 1 / 0 (the waves that rank rows come last);
    "lo": pair q = waves 2 q + 1 / 2 q; "spread": pairs 0..3 on waves 0-1, 4-5, 8-9, 12-13."""
    wave = c.wave
    mode = s4_opt(c, "gu_waves", "hi")
    q = wave >> 1
    if mode == "hi":
        return uniform(PAIRS - 1 - q), uniform((WAVES - 1 - wave) & 1), WAVES - 1
    if mode == "lo":
        return uniform(q), uniform(wave & 1), 0
    assert mode == "spread", mode
    return uniform((q >> 1) + (PAIRS // 2) * (q & 1)), uniform(wave & 1), 0


def _touch(vals):
    """A fake use of loaded words (timing experiments): the loads stay, and stay in order."""
    from flydsl._mlir.dialects import llvm
    from flydsl.expr.typing import as_ir_value

    for i in range(0, len(vals), 8):
        part = vals[i : i + 8]
        llvm.InlineAsmOp(None, [as_ir_value(fx.Int32(v)) for v in part], "", ",".join(["v"] * len(part)),
                         has_side_effects=True)  # fmt: skip


def gu_lane_off(c):
    """This lane's word offsets in a super-row's weights / scale dwords, as opaque registers known to be
    small: LLVM then folds ``offset + constant`` into the load instructions' offset fields (one address
    register for all the loads of a task instead of one a load; ``base.tile_base``'s rule)."""
    st = s4_state(c)
    if "gu_off" not in st:
        lane = c.lane
        st["gu_off"] = (
            fresh((lane % 16) * 4 + (lane // 16) * 64) & 0x1FFFFFFF,
            fresh(lane) & 0x1FFFFFFF,
        )
    return st["gu_off"]


def gu_issue(c, rw, rs, kc):
    """K chunk ``kc`` of a super-row: the two tiles' A operands (8 dwords a lane each) and the scale dword.
    ``rw`` / ``rs``: buffer resources at the super-row's first weight / scale byte, so the lane offset is
    the same register for every load and the rest is in the instruction's offset field."""
    lane = c.lane
    cm = s4_opt(c, "gu_cm", CM_NT)
    off, soff = gu_lane_off(c)
    tiles = []
    for t in range(2):
        lo = ld4(rw, off + (t * TILE_WORDS + kc * 256), cm)
        hi = ld4(rw, off + (t * TILE_WORDS + kc * 256 + 128), cm)
        tiles.append(cat([lo, hi]))
    sa = fx.Int32(
        bo.buffer_load(rs, soff + kc * 32, vec_width=1, dtype=T.i32, cache_modifier=cm)
    )
    return tiles, sa


def gu_chain(c, rw, rs, pend=None):
    """The super-row's two accumulators a column tile: 20 chunks chained in ascending K, ``GU_WINDOW``
    chunks of weights in flight (``pend``: the first window, issued already)."""
    NCT, lane, xi = c.NCT, c.lane, c.xi
    L = moe_lds(c)
    m, h = lane % 16, lane // 16
    xq = xi + L.XQ
    xs = xi + L.XS
    accs = [
        [fx.Vector.filled(8, 0.0, fx.Float32) for _ in range(NCT)] for _ in range(2)
    ]
    W = s4_opt(c, "gu_window", GU_WINDOW)
    pend = (
        list(pend) if pend is not None else [gu_issue(c, rw, rs, kc) for kc in range(W)]
    )
    rocdl.sched_barrier(0)
    for kc in range(X_CHUNKS):
        if kc + W < X_CHUNKS:
            pend.append(gu_issue(c, rw, rs, kc + W))
        a, sa = pend[kc]
        sb = fx.ptr_load(xs + (kc * XS_STRIDE + lane))
        for ct in range(NCT):
            # the row slot of this lane's column (conflict-free in LDS; slots >= S: never published)
            p = xq + ((ct * 16 + m) * XQ_STRIDE + kc * 32 + h * 4)
            b = cat([cat([lds4(p), lds4(p + 8)]), cat([lds4(p + 16), lds4(p + 24)])])
            for t in range(2):
                if s4_opt(
                    c, "gu_nowmma", 0
                ):  # a timing experiment: the loads without the matrix ops
                    _touch(
                        [a[t][e] for e in range(8)]
                        + [b[e] for e in range(16)]
                        + [sa, sb]
                    )
                else:
                    accs[t][ct] = wmma_a8w4(a[t], b, accs[t][ct], sa, sb, t, ct)
        rocdl.sched_barrier(0)
    return accs


def gu_ptrs(c, layer):
    """The layer's w13 / w13-scale base addresses, loaded once (at the stage's start, off the task path)."""
    key = ("gu_ptrs", layer)
    if key not in s4_state(c):
        s4_state(c)[key] = (c.ptr(layer, LY.P_GU), c.ptr(layer, LY.P_GU_S))
    return s4_state(c)[key]


def gu_rsrc(c, layer, e, sr, live=None):
    """Buffer resources at super-row ``sr`` of expert ``e``'s w13 / w13 scales (``live`` false: zero-size,
    loads return zeros without traffic)."""
    pw, ps = gu_ptrs(c, layer)
    w13 = pw + fx.Int64(e) * GU_BYTES + fx.Int64(sr) * (2 * TILE_WORDS * 4)
    s13 = ps + fx.Int64(e) * GU_SBYTES + fx.Int64(sr) * (SR_SWORDS * 4)
    if s4_opt(
        c, "gu_dry", 0
    ):  # a timing experiment: no memory traffic (every load returns zeros)
        return rsrc(w13, fx.Int64(0)), rsrc(s13, fx.Int64(0))
    if live is None:
        return rsrc(w13), rsrc(s13)
    nb = live.select(fx.Int64(0xFFFFFFFF), fx.Int64(0))
    return rsrc(w13, nb), rsrc(s13, nb)


@flyc.jit
def gu_finish(c, layer, accs, sl, blk, which, par):
    """A wave's super-row from its accumulators to the published ``mid`` pairs: ``silu(g) * u``, the MX
    block's amax with the pair's other wave (LDS, one barrier), E8M0 scale, E4M3 codes, and the stores of
    the rows routed to slot ``sl`` (None: the shared expert, every row at rank 10)."""
    S, NCT, lane, wave = c.S, c.NCT, c.lane, c.wave
    L = moe_lds(c)
    m, h = lane % 16, lane // 16
    sr = 2 * blk + which
    amx = c.xs + (L.AMX + par * (WAVES * 16 * NCT))
    vals, own = [], []
    for ct in range_constexpr(NCT):
        v = [
            silu_mul(accs[t][ct][2 * p], accs[t][ct][2 * p + 1])
            for t in range(2)
            for p in range(4)
        ]
        a16 = amax_tree(v)
        a16 = fx.maxnumf(a16, a16.shuffle_xor(16, 32))
        vals.append(v)
        own.append(a16)
        if lane < 16:
            fx.ptr_store(a16, amx + ((wave * NCT + ct) * 16 + lane))
    c.barrier()
    mid = c.mb(layer, "mid")
    put = c.put  # bound here: a method called on ``c`` inside a traced block would make ``c`` block state
    for ct in range_constexpr(NCT):
        other = fx.ptr_load(amx + (((wave ^ 1) * NCT + ct) * 16 + m))
        e8 = e8m0_round_up(fx.maxnumf(own[ct], other))
        codes = fx.Vector(
            rocdl.cvt_scalef32_pk8_fp8_f32(
                T.vec(2, T.i32),
                fx.Vector.from_elements(vals[ct], fx.Float32).ir_value(),
                (e8 << 23).bitcast(fx.Float32).ir_value(),
            )
        )
        tok = ct * 16 + m
        tc = fx.min(tok, fx.Int32(S - 1))
        rk = fx.Int32(MID_PAIR - 1) if sl is None else pair_rank(c, sl, tok)
        ok = (tok < S) & (rk < MID_PAIR)
        rec = (tc * MID_PAIR + fx.min(rk, fx.Int32(MID_PAIR - 1))) * MID_DW
        # a store instruction stays under 256 B: at most 16 lanes x 8 B
        if const_expr(S <= 8):
            if ok:
                put(mid, rec + 4 * sr + h, codes[0], False)
                put(mid, rec + 4 * sr + 2 + h, codes[1], False)
        else:
            for hh in range_constexpr(2):
                if ok & (h == hh):
                    put(mid, rec + 4 * sr + h, codes[0], False)
                    put(mid, rec + 4 * sr + 2 + h, codes[1], False)
        if ok & (h == 0) & (which == 0):
            put(mid, rec + MID_CODE + blk, e8 << ((blk % 4) * 8), False)


def gu_task(c, layer, e, sl, blk, which, par, sw=None):
    """One wave's (expert ``e`` of slot ``sl``, MX block ``blk``, super-row ``which`` of the block) from the
    weight loads to the published ``mid`` pairs (``sw``: the wave whose lane 0 stamps the timeline)."""
    rw, rs = gu_rsrc(c, layer, e, 2 * blk + which)
    if sw is not None:
        s4_stamp(c, 10, sw)
    accs = gu_chain(c, rw, rs)
    if sw is not None:
        s4_stamp(c, 11, sw)
    gu_finish(c, layer, accs, sl, blk, which, par)
    if sw is not None:
        s4_stamp(c, 12, sw)


# ---------------------------------------------------------------- the shared expert, started early
def gu_early_ok(c):
    """The early shared-expert phase uses waves 14 / 15 (pair 0 of the "hi" wave map) while waves
    0 .. S - 1 rank the rows."""
    on = bool(s4_opt(c, "gu_early", False))
    assert not on or s4_opt(c, "gu_waves", "hi") == "hi"
    return on and c.S <= WAVES - 2


def gu_early(c, layer):
    """Call before ``stage_router`` (else ``stage_gate_up`` does it at its start): the shared expert's 20
    block tasks are known before the routing, so their pair (waves 15 / 14 of the CTAs at positions 0..19)
    issues its first window of chunks now; the chain runs while the other waves wait for the logits and
    rank them (``gu_shared_phase``). Every other wave's loads read a zero-size buffer."""
    if not gu_early_ok(c) or ("sh", layer) in s4_state(c):
        return
    wave = c.wave
    pos = uniform(gu_position(c.bid))
    live = (
        uniform(
            ((pos < GU_BLOCKS) & (wave >= WAVES - 2)).select(fx.Int32(1), fx.Int32(0))
        )
        != 0
    )
    blk = uniform(fx.min(pos, fx.Int32(GU_BLOCKS - 1)))
    which = uniform((WAVES - 1 - wave) & 1)
    rw, rs = gu_rsrc(c, layer, fx.Int32(SHARED_EXPERT), 2 * blk + which, live)
    pend = [gu_issue(c, rw, rs, kc) for kc in range(s4_opt(c, "gu_window", GU_WINDOW))]
    s4_state(c)[("sh", layer)] = (live, blk, which, rw, rs, pend)


@flyc.jit
def gu_shared_phase(c, layer, topk):
    """``route``'s top-k phase with the shared expert's pair busy: that pair finishes its chain and
    publishes (its amax barrier is the phase's closing barrier); every other wave runs ``topk``."""
    live, blk, which, rw, rs, pend = s4_state(c)[("sh", layer)]
    barrier = c.barrier
    if live:
        gu_finish(c, layer, gu_chain(c, rw, rs, pend), None, blk, which, 1)
    else:
        topk()
        barrier()


@flyc.jit
def stage_gate_up(c, layer):
    """Every CTA: stage x (unless the router stage did), ``route``, then this CTA's block tasks in rounds
    of up to 8 (a pair of waves each)."""
    early = gu_early_ok(c)
    # (taken inside this layer's tasks: another layer's do not dominate them)
    s4_state(c).pop("gu_off", None)
    gu_ptrs(c, layer)
    gu_early(c, layer)
    stage_x(c, layer)
    # the tables gate/up needs (slots, ranks); the weights are fetched after the tasks
    if const_expr(early):
        route(c, layer, lambda c_, topk: gu_shared_phase(c_, layer, topk), finish=False)
    else:
        route(c, layer, finish=False)
    first = GU_BLOCKS if early else 0  # the shared expert's tasks are done
    S, bid, xi = c.S, c.bid, c.xi
    L = moe_lds(c)
    rl = RouteLayout(S)
    ns = n_slots(c)
    ntask = ns * GU_BLOCKS
    pos = uniform(gu_position(bid))
    pair, which, sw = gu_wave_map(c)
    nround = uniform((ntask - pos + (PAIRS * POSITIONS - 1)) // (PAIRS * POSITIONS))
    slot_e = xi + (L.RT + rl.SLOT_E)
    barrier = c.barrier  # bound here: a method called on ``c`` inside a traced block would make ``c`` loop state
    s4_stamp(c, 5)
    for r in range(0, nround):
        i = uniform((r * PAIRS + pair) * POSITIONS + pos)
        if (i < ntask) & (i >= first):
            slotp = i // GU_BLOCKS
            blk = i % GU_BLOCKS
            sl = (slotp == 0).select(ns - 1, slotp - 1)
            e = uniform(fx.ptr_load(slot_e + sl))
            gu_task(c, layer, e, sl, blk, which, r % 2, sw)
        else:
            barrier()
    s4_stamp(c, 6)
    route_weights(
        c, layer
    )  # (ends with the LDS barrier that also publishes PRK to a CTA without tasks)
