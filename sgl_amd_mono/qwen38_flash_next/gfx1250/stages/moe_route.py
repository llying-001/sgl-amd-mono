# SPDX-License-Identifier: Apache-2.0
"""MoE router and routing of the gfx1250 launch.

``stage_router`` 33 CTAs (``ROUTER_RG`` tiles of 16 experts, the last one the shared expert's gate): the
                 activations ``m.mixx`` [S][2560] (bf16 pairs) into LDS, the BF16 router GEMM
                 (``v_wmma_f32_16x16x32_bf16`` on the row-major weight in place), and per row the tile's ten
                 largest logits, sorted, as keys (``sort_key``). They also publish the f32 logits (region
                 ``logit``; no stage reads them) and stage x as MXFP8 rows for their own experts, or publish
                 those rows for every CTA (``shares_x8``).
``route_ids``    every CTA: the ten largest of a row are the ten largest of the 32 sorted tile lists; the union
                 of the rows' experts as a bitmap in LDS. The waves that rank no row stage x as MXFP8 rows
                 (the experts' B operand: E4M3 codes, one E8M0 scale a 32-value block, aiter's ``RoundUp``
                 rule and its native ``v_cvt_scalef32_pk8_fp8_bf16``: bit-identical to the codes SGLang's
                 stock path feeds the expert GEMM); under ``shares_x8`` every wave reads the published rows.
``union`` / ``slot_expert``  a wave's own task needs one lookup in the bitmap, no table.
``tables`` / ``ranks`` / ``rank_weights``  the LDS route tables (``RouteLayout``), off the path to the expert
                 stream: the slots, the rows' ranks, the softmax weights renormalized over the top-10 and the
                 shared expert's sigmoid gate.

SGLang's router GEMM returns bf16 and its top-k ranks those: ties are common and go to the lower expert id.
The keys carry the logit rounded to bf16, so ranking and softmax see SGLang's values.

Traffic decides how long a hand-off takes here: 256 CTAs wait for the same words. So no lane polls before
there is something to wait for (``go_pair``: the router's first CTA has seen x), a wait re-polls one load a
lane until something is current, and the 32 lanes of a load read whole consecutive cache lines.

``moe_gu.stage_gate_up`` runs ``route_ids`` and the rest around the expert stream; all tables are valid when it
returns. The context ``c`` is ``base.Ctx`` (``BASE_API.md``); what the MoE stages hand to each other at build
time hangs off it as ``c.moe`` (``moe_state``). ``c.s4_stamp`` is a test's timeline hook.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import (
    butterfly,
    popcount,
    read_lane_i32,
    wmma_bf16,
    xshfl,
)
from sgl_amd_mono.common.plan import cdiv

from .. import layout as LY
from ..base import (
    THREADS,
    WAVES,
    bf16_pair,
    hw_exp,
    rsrc,
    uniform,
    wave_incl_scan,
    wave_max,
)

WAVE = 32
HIDDEN = 2560
N_EXPERTS = 512
TOPK = 10
SHARED_EXPERT = N_EXPERTS
ROUTER_ROWS = N_EXPERTS + 16  # 512 routed logits + the shared gate + 15 unused
ROUTER_RG = ROUTER_ROWS // 16  # 33 row tiles
# shared_expert_gate.weight [1, 2560] bf16 in place: a layer slot of the pointer table (the router reads
# SGLang's gate.weight [512, 2560] in place, so the shared gate's row needs its own pointer)
P_SGATE = getattr(LY, "P_SGATE", 38)
X_BLOCKS = HIDDEN // 32  # MX blocks a row
X_CHUNKS = HIDDEN // 128  # 128-K chunks a row

# ---------------------------------------------------------------- `mid` (gate/up -> down)
MID_PAIR = (
    TOPK + 1
)  # records a row: rank 0..9 of the row's top-10, 10 = the shared expert
MID_CODE = 160  # code dwords a record (640 channels, row-major E4M3 bytes)
MID_SCALE = 20  # scale pairs a record (one a 32-channel block, pre-shifted to its byte of the scale dword)
# pairs a record: whole cache lines. A line that CTAs of both dies write while others poll it arrives late, and
# a record's last words and the next record's first are other experts' tasks
MID_DW = 192


# ---------------------------------------------------------------- the router's lists (router CTAs -> every CTA)
# In the tail of the ``mid`` region: [S][LIST_Q][32 tiles][2] key pairs, ranks 2 q and 2 q + 1 of a tile side by
# side (lane l of a load takes tile l: a load of a wave is 512 consecutive bytes), then the S shared-gate logits
# (f32) and, on a line of its own, the go pair. Under ``shares_x8`` x's MXFP8 rows follow (``x8_index``).
LIST_Q = TOPK // 2
LIST_ROW = LIST_Q * 2 * WAVE


def max_slots(S):
    """Union of the routed experts of S rows + the shared expert."""
    return min(TOPK * S, N_EXPERTS) + 1


class RouteLayout:
    """Word offsets (from the route base) of the LDS route tables."""

    def __init__(self, S):
        self.S = S
        self.NS_MAX = max_slots(S)
        self.NSV = 0
        self.SHG = 16
        self.TOPI = 48
        self.TOPW = self.TOPI + 16 * S
        self.SLOT_E = self.TOPW + 16 * S
        self.SLOT_OF = self.SLOT_E + ROUTER_ROWS
        self.PRK = self.SLOT_OF + ROUTER_ROWS  # int8 [NS_MAX][PRK_STRIDE]
        self.PRK_STRIDE = (S + 3) // 4 * 4  # bytes a slot
        self.words = self.PRK + self.NS_MAX * self.PRK_STRIDE // 4


def route_tables_host(topk_ids, topk_w, shg):
    """The LDS image ``route`` leaves (int32 words, ``RouteLayout(S).words`` of them) from SGLang's
    routing: ``topk_ids`` [S, 10] (rank order), ``topk_w`` [S, 10] f32, ``shg`` [S] f32. For tests that
    run a consumer stage with host-computed tables."""
    import torch

    S = topk_ids.shape[0]
    L = RouteLayout(S)
    ids = topk_ids.detach().cpu().to(torch.int64)[:, :TOPK]
    w = topk_w.detach().cpu().to(torch.float32)[:, :TOPK]
    g = shg.detach().cpu().to(torch.float32).reshape(S)
    img = torch.zeros(L.words, dtype=torch.int32)
    fimg = img.view(torch.float32)
    union = sorted(set(ids.reshape(-1).tolist()))
    ns = len(union) + 1
    img[L.NSV] = ns
    fimg[L.SHG : L.SHG + S] = g
    topi = torch.full((S, 16), -1, dtype=torch.int32)
    topi[:, :TOPK] = ids.to(torch.int32)
    topi[:, TOPK] = SHARED_EXPERT
    topw = torch.zeros(S, 16, dtype=torch.float32)
    topw[:, :TOPK] = w
    topw[:, TOPK] = g
    img[L.TOPI : L.TOPI + 16 * S] = topi.reshape(-1)
    fimg[L.TOPW : L.TOPW + 16 * S] = topw.reshape(-1)
    slot_of = torch.full((ROUTER_ROWS,), -1, dtype=torch.int32)
    slot_e = torch.zeros(ROUTER_ROWS, dtype=torch.int32)
    for sl, e in enumerate(union + [SHARED_EXPERT]):
        slot_e[sl] = e
        slot_of[e] = sl
    img[L.SLOT_E : L.SLOT_E + ROUTER_ROWS] = slot_e
    img[L.SLOT_OF : L.SLOT_OF + ROUTER_ROWS] = slot_of
    prk = torch.full((L.NS_MAX, L.PRK_STRIDE), -1, dtype=torch.int8)
    for t in range(S):
        for r in range(TOPK + 1):
            prk[int(slot_of[int(topi[t, r])]), t] = r
    img[L.PRK : L.words] = prk.reshape(-1).view(torch.int32)
    return img


XQ_STRIDE = (
    HIDDEN // 4 + 4
)  # words of an E4M3 row in LDS; (stride / 4) odd: see ``MoeLds``
XB_STRIDE = HIDDEN // 2 + 4  # words of a bf16 row
XS_STRIDE = 33  # E8M0 dwords of a K chunk: [32 rows] + 1


class MoeLds:
    """The MoE stages' LDS words (absolute word offsets in the arena, map ``M = layout.lds_map(S)``): the
    staged activations and gate/up scratch in the work area (from ``M.ACT``), the router's accumulators in
    the exchange slots (``M.RED``), the route tables at ``M.PERS`` (live until the layer's down stage ends).

    LDS bank conflicts set the layout of the staged rows. A WMMA's B operand is loaded by 32 lanes at once
    (lane (m, h): row ``16 ct + m``, 16 B at K ``16 h``); with the natural row stride (a multiple of 32
    dwords) all 16 rows of a load hit one bank. So the row stride is 4 dwords more than the row ((stride /
    4) odd: the 16 rows spread over the 8 bank quads, 4-way, the floor of a 16 B load by 32 lanes), and
    there are always 16 row slots a column tile: the lanes of the columns >= S read their own (never
    written) slot instead of all re-reading row S - 1; their columns are never published. This nearly
    halves the gate/up chain of a wave at S = 8."""

    def __init__(self, S, M=None):
        M = LY.lds_map(S) if M is None else M
        nct = LY.nct(S)
        self.NROW = 16 * nct
        self.RED = M.RED  # router accumulators [column tile][wave][lane][8]
        self.XB = M.ACT  # bf16 rows [NROW][XB_STRIDE]
        self.XQ = self.XB + self.NROW * XB_STRIDE  # E4M3 rows [NROW][XQ_STRIDE]
        self.XS = (
            self.XQ + self.NROW * XQ_STRIDE
        )  # E8M0 dwords [20 K chunks][XS_STRIDE]
        self.AMX = (
            self.XS + X_CHUNKS * XS_STRIDE
        )  # gate/up block amax [round parity][wave][column tile][16]
        # what ``stage_router`` clears: the union's bitmap [16 words of 32 experts] and gate/up's two progress
        # counters [32], a copy a lane (32 lanes that read one word are served one after another)
        self.BITS = self.AMX + 2 * WAVES * 16 * nct
        self.PROG = self.BITS + N_EXPERTS // 32
        self.CLEAR = self.PROG + 2 * WAVE - self.BITS
        self.end = self.BITS + self.CLEAR
        self.RT = M.PERS
        assert nct * LY.RED_SLOT <= M.W0, "router accumulators past the exchange slots"
        assert self.end <= M.PERS, (
            f"S = {S}: the staged rows do not fit the LDS work area ({self.end} > {M.PERS})"
        )
        assert RouteLayout(S).words <= M.TAIL - M.PERS, (
            f"S = {S}: the route tables ({RouteLayout(S).words} words) do not fit PERS ({M.TAIL - M.PERS})"
        )


def moe_lds(c):
    return MoeLds(c.S, c.M)


def moe_state(c):
    """The MoE stages' per-launch build state on the context."""
    if not hasattr(c, "moe"):
        c.moe = {}
    return c.moe


def s4_stamp(c, i, wave=0):
    """A timeline point of the stage tests (``c.s4_stamp``: lane 0 of ``wave`` stores the clock)."""
    hook = getattr(c, "s4_stamp", None)
    if hook is not None:
        hook(c, i, wave)


# ---------------------------------------------------------------- small device helpers
def _v4():
    return fx.Vector.make_type(4, fx.Int32)


def ld4(r, i, cm=0):
    return fx.Vector(bo.buffer_load(r, i, vec_width=4, dtype=T.i32, cache_modifier=cm))


def _flag(cond):
    """A wave-uniform traced bool."""
    return uniform(cond.select(fx.Int32(1), fx.Int32(0))) != 0


def cat(parts):
    """Concatenate equal-length vectors (in order)."""
    parts = list(parts)
    while len(parts) > 1:
        n = 2 * len(fx.Vector(parts[0]))
        parts = [
            fx.Vector(parts[i]).shuffle(fx.Vector(parts[i + 1]), list(range(n)))
            for i in range(0, len(parts), 2)
        ]
    return fx.Vector(parts[0])


def lds4(p):
    """Four i32 words of LDS at word pointer ``p``."""
    return fx.Vector(fx.ptr_load(p, result_type=_v4()))


def e8m0_round_up(amax):
    """aiter's ``emit_mx_e8m0_scale(RoundUp, FP8_E4M3)``: the E8M0 code (Int32, 0..255) of a block whose
    max |x| is ``amax``: biased exponent of fp32(amax * fp32(1 / 448)), plus one when a mantissa bit is set."""
    wb = (fx.Float32(amax) * fx.Int32(0x3B124925).bitcast(fx.Float32)).bitcast(fx.Int32)
    e = ((wb >> 23) & 0xFF) + ((wb & 0x7FFFFF) != 0).select(fx.Int32(1), fx.Int32(0))
    return fx.min(fx.max(e, fx.Int32(0)), fx.Int32(0xFF))


def cvt_pk8_fp8_bf16(bf16x8, scale_f32):
    """``v_cvt_scalef32_pk8_fp8_bf16``: eight bf16 / 2^(E - 127) (E = ``scale_f32``'s exponent field) -> eight
    E4M3 codes (RNE) as <2 x i32>; the instruction aiter's route-quant kernel emits on gfx1250."""
    return fx.Vector(
        llvm.inline_asm(
            T.vec(2, T.i32),
            [fx.Vector(bf16x8).ir_value(), fx.Float32(scale_f32).ir_value()],
            "v_cvt_scalef32_pk8_fp8_bf16 $0, $1, $2",
            "=v,v,v",
            has_side_effects=False,
        )
    )


def _lds_bytes(xi):
    return fx.recast_iter(
        fx.PointerType.get(
            elem_ty=fx.Int8.ir_type, address_space=fx.AddressSpace.Shared, alignment=1
        ),
        xi,
    )


# ---------------------------------------------------------------- the lists
def lists_at(c, layer):
    return c.mb(layer, "mid") + fx.Int64(8 * c.S * MID_PAIR * MID_DW)


def go_pair(c, layer):
    """(mailbox, pair) of "x has arrived": the router's first CTA publishes it, every CTA without a router
    tile waits for it with one lane before it polls anything."""
    return lists_at(c, layer), go_index(c.S)


def go_index(S):
    return (S * LIST_ROW + S + 31) // 16 * 16


def sort_key(v, e):
    """The logit ``v`` (f32) of expert ``e`` as an integer in SGLang's ranking order: the bf16 bits (RNE, as
    torch's bf16 GEMM output; -0.0 ranks as +0.0) in sort order << 9 | (511 - expert). Unique; larger = better,
    equal logits by lower expert id."""
    b = bf16_pair(v, v).bitcast(fx.Int32) & 0xFFFF
    b = (b == 0x8000).select(fx.Int32(0), b)
    k = ((b & 0x8000) != 0).select(b ^ 0xFFFF, b | 0x8000)
    return (k << 9) | ((N_EXPERTS - 1) - e)


def key_logit(key):
    """The bf16 logit (as f32) of a ``sort_key``."""
    k = key >> 9
    b = ((k & 0x8000) != 0).select(k ^ 0x8000, k ^ 0xFFFF)
    return (b << 16).bitcast(fx.Float32)


def key_expert(key):
    return (N_EXPERTS - 1) - (key & (N_EXPERTS - 1))


@flyc.jit
def put_lists(c, layer, tile, t, r, v):
    """Publish a tile's part of the lists. A 16-lane half holds the logits ``v`` of row ``t``'s experts
    16 tile + r (lane r): each lane counts the larger keys of its half, the ten largest go out at their ranks.
    Tile 32: the shared gate's logit (r = 0). Rows ``t`` >= S: nothing."""
    S, lane = c.S, c.lane
    lists = lists_at(c, layer)
    put = c.put  # bound here: a method called on ``c`` inside a traced block would make ``c`` block state
    if tile < ROUTER_RG - 1:
        key = sort_key(v, tile * 16 + r)
        rk, o = fx.Int32(0), key
        for i in range_constexpr(1, 16):
            o = xshfl(o, i & -i)  # a Gray code: every other lane of the half once
            rk = rk + (o > key).select(fx.Int32(1), fx.Int32(0))
        at = t * LIST_ROW + ((rk >> 1) * WAVE + tile) * 2 + (rk & 1)
        for half in range_constexpr(2):  # a store instruction a row
            if (t < S) & (rk < TOPK) & (lane // 16 == half):
                put(lists, at, key, False)
    else:
        if (t < S) & (r == 0):
            put(lists, S * LIST_ROW + t, v, False)


# ---------------------------------------------------------------- staging of x
# A lane takes one two-pair load (4 values), a wave a (row, 128-value K chunk): four whole cache lines a load.
def x_items(c, w0):
    """[(ok, row, chunk)] of this wave when the waves w0 .. 15 share the S x 20 chunks (``ok`` None: always).
    The round that every wave has comes last: ``Ctx.poll`` waits on its last load."""
    n, nw = c.S * X_CHUNKS, WAVES - w0
    out = []
    for i in reversed(range(cdiv(n, nw))):
        it = c.wave - w0 + nw * i
        ok = None if (i + 1) * nw <= n else it < n
        it = it if ok is None else fx.min(it, fx.Int32(n - 1))
        t = fx.Int32(fx.Uint32(it) // X_CHUNKS)
        out.append((ok, t, it - t * X_CHUNKS))
    return out


def x_poll(c, layer, items, mode):
    """The items' two pair words a lane, polled in ``mode`` (``Ctx.poll_mode``: "full" for the few CTAs that
    wait for nothing else, "probe" where all of them wait)."""
    mixx = c.mb(layer, "m.mixx")
    old, c.poll_mode = c.poll_mode, mode
    specs = [
        (mixx, t * (HIDDEN // 2) + kc * 64 + c.lane * 2, 2, *(() if ok is None else (ok,)))
        for ok, t, kc in items
    ]  # fmt: skip
    got = c.poll(specs)
    c.poll_mode = old
    return got


@flyc.jit
def x_store_bf16(c, items, got):
    """A router CTA's rows (all 16 waves: no item is masked for S x 20 a multiple of 16)."""
    L = moe_lds(c)
    for i in range_constexpr(len(items)):
        ok, t, kc = items[i]
        live = c.lane >= 0 if ok is None else ok
        if live:
            at = L.XB + t * XB_STRIDE + kc * 64 + c.lane * 2
            fx.ptr_store(fx.Vector.from_elements(got[i], fx.Int32), c.xi + at)


def quant_mx8(words):
    """(E8M0 code, E4M3 code dword) of this lane's four values (two bf16 pair words); a block is 8 lanes."""
    w0, w1 = words
    zero = fx.Int32(0)
    mx = fx.max(
        fx.max(w0 & 0x7FFF, (w0 >> 16) & 0x7FFF),
        fx.max(w1 & 0x7FFF, (w1 >> 16) & 0x7FFF),
    )
    mx = butterfly(mx, (4, 2, 1), fx.max)
    e8 = e8m0_round_up((mx << 16).bitcast(fx.Float32))
    quad = fx.Vector.from_elements([w0, w1, zero, zero], fx.Int32)
    scale = (e8 << 23).bitcast(fx.Float32)
    return e8, cvt_pk8_fp8_bf16(quad.bitcast(fx.BFloat16), scale)[0]


@flyc.jit
def x_store_mx8(c, items, got):
    """The items' E4M3 codes (XQ) and block scales (XS): a 32-value block is 8 lanes."""
    L = moe_lds(c)
    lane, xi = c.lane, c.xi
    xs8 = _lds_bytes(xi)
    for i in range_constexpr(len(items)):
        ok, t, kc = items[i]
        e8, code = quant_mx8(got[i])
        live = lane >= 0 if ok is None else ok
        if live:
            fx.ptr_store(code, xi + (L.XQ + t * XQ_STRIDE + kc * WAVE + lane))
            if lane % 8 == 0:
                at8 = (L.XS + kc * XS_STRIDE + t) * 4 + lane // 8
                fx.ptr_store(fx.Uint8(e8), xs8 + at8)


# ---------------------------------------------------------------- x as MXFP8 rows (router CTAs -> every CTA)
# Behind the go pair: [S][640] E4M3 code dwords, then [S][20] scale dwords (the four E8M0 codes of a 128-K chunk).
X8_ROW = HIDDEN // 4


def shares_x8(S):
    """Whether the router's CTAs publish x as MXFP8 rows and every CTA reads those: half the bytes of the bf16
    rows. With many rows a CTA's loads return in order behind x, the lists it polls among them, so x's size
    decides when the experts are known. (Up to 4 rows the other waves rank meanwhile: ``rank_waves``. More
    than 16 rows would fit the region too, but no launch has them.)"""
    return WAVES // 4 < S <= WAVES


def x8_index(S):
    """(first code pair, first scale pair, end), counted from ``lists_at``."""
    codes = cdiv(go_index(S) + 16, WAVE) * WAVE
    scales = codes + S * X8_ROW
    return codes, scales, scales + S * X_CHUNKS


@flyc.jit
def put_x8(c, layer, tile, items, got):
    """Router tile i publishes the i-th of each wave's items (``x_items``: every router CTA holds all of x)."""
    lane, put = c.lane, c.put
    mb = lists_at(c, layer)
    codes, scales, _ = x8_index(c.S)
    for i in range_constexpr(len(items)):
        if tile == i:
            ok, t, kc = items[i]
            e8, code = quant_mx8(got[i])
            e8 = butterfly(e8 << (lane // 8 * 8), (16, 8), lambda a, b: a | b)
            live = lane >= 0 if ok is None else ok
            for half in range_constexpr(2):  # a store instruction stays under 256 B
                if live & (lane // 16 == half):
                    put(mb, codes + t * X8_ROW + kc * WAVE + lane, code, False)
            if live & (lane == 0):
                put(mb, scales + t * X_CHUNKS + kc, e8, False)


def x8_items(c):
    """[(ok, row, pair of 128-K chunks)] of this wave: ``x_items`` for loads of two code pairs a lane."""
    n, npair = c.S * X_CHUNKS // 2, X_CHUNKS // 2
    out = []
    for i in reversed(range(cdiv(n, WAVES))):
        it = c.wave + WAVES * i
        ok = None if (i + 1) * WAVES <= n else it < n
        it = it if ok is None else fx.min(it, fx.Int32(n - 1))
        t = fx.Int32(fx.Uint32(it) // npair)
        out.append((ok, t, it - t * npair))
    return out


@flyc.jit
def stage_x8(c, layer):
    """The published MXFP8 rows -> XQ, XS."""
    L = moe_lds(c)
    tid, lane, xi = c.tid, c.lane, c.xi
    mb = lists_at(c, layer)
    codes, scales, _ = x8_index(c.S)
    items = x8_items(c)
    ns = c.S * X_CHUNKS
    old, c.poll_mode = c.poll_mode, "probe"
    got = c.poll(
        [(mb, scales + tid, 1, tid < ns)]
        + [
            (mb, codes + t * X8_ROW + k2 * 2 * WAVE + lane * 2, 2)
            + (() if ok is None else (ok,))
            for ok, t, k2 in items
        ]
    )
    c.poll_mode = old
    if tid < ns:
        t = tid // X_CHUNKS
        at = L.XS + (tid - t * X_CHUNKS) * XS_STRIDE + t
        fx.ptr_store(got[0][0], xi + at)
    for i in range_constexpr(len(items)):
        ok, t, k2 = items[i]
        live = lane >= 0 if ok is None else ok
        if live:
            at = L.XQ + t * XQ_STRIDE + k2 * 2 * WAVE + lane * 2
            fx.ptr_store(fx.Vector.from_elements(got[1 + i], fx.Int32), xi + at)


# ---------------------------------------------------------------- router GEMM
CPW = HIDDEN // 32 // WAVES  # 32-K steps a wave


def router_loads(c, layer, base):
    """This wave's share of its CTA's router row tile, in flight: K steps ``CPW wave ..`` (32 K each) of the 16
    rows, 32 B a lane a step straight from the row-major bf16 weight. A CTA without a router tile reads a
    zero-size buffer (zeros, no traffic). Returns (weights, tile, live)."""
    lane, wave = c.lane, c.wave
    m, h = lane % 16, lane // 16
    pos = c.placed(base, "die")
    live = pos < ROUTER_RG
    tile = uniform(fx.min(pos, fx.Int32(ROUTER_RG - 1)))
    sg = tile == ROUTER_RG - 1  # the shared expert's gate row: one row, its own tensor
    wr = c.ptr(layer, LY.P_ROUTER)
    ws = c.ptr(layer, P_SGATE)
    addr = sg.select(ws, wr + fx.Int64(tile) * (16 * HIDDEN * 2))
    nb = live.select(
        sg.select(fx.Int64(HIDDEN * 2), fx.Int64(16 * HIDDEN * 2)), fx.Int64(0)
    )
    r = rsrc(addr, nb)
    row = sg.select(fx.Int32(0), m * (HIDDEN // 2))
    ws_ = []
    for k in range(CPW):
        word = row + (wave * CPW + k) * 16 + h * 8
        ws_.append(cat([ld4(r, word), ld4(r, word + 4)]).bitcast(fx.BFloat16))
    return ws_, tile, live


@flyc.jit
def _router_b(c):
    """The B operands [step][column tile] of the wave's K steps. Only the lanes of rows < S load (the other
    columns of the product are not used): all 32 lanes of all 16 waves would keep the LDS busy for longer than
    the multiplies take."""
    L, m, h = moe_lds(c), c.lane % 16, c.lane // 16
    q = [
        [[fx.Vector.filled(4, 0, fx.Int32) for _ in range(2)] for _ in range(c.NCT)]
        for _ in range(CPW)
    ]
    for ct in range_constexpr(c.NCT):
        if ct * 16 + m < c.S:
            for k in range_constexpr(CPW):
                step = (c.wave * CPW + k) * 16
                p = c.xi + (L.XB + (ct * 16 + m) * XB_STRIDE + step + h * 8)
                q[k][ct] = [lds4(p), lds4(p + 4)]
    return [[cat(v).bitcast(fx.BFloat16) for v in row] for row in q]


@flyc.jit
def router_tile(c, layer, loads):
    """A router CTA: x in (the bf16 rows first: the GEMM waits for nothing else), the tile's GEMM (16 waves
    split K, the accumulators summed through LDS in wave order), its lists, the f32 logits (pairs ``row * 528 +
    expert``, the shared gate's at expert 512), and last the MXFP8 rows that the CTA's experts need. Under
    ``shares_x8`` it publishes its part of those rows once it has x, and stages none itself."""
    ws_, tile, _ = loads
    S, NCT, tid, lane, wave, xs_ = c.S, c.NCT, c.tid, c.lane, c.wave, c.xs
    L = moe_lds(c)
    m = lane % 16
    put = c.put  # bound here: a method called on ``c`` inside a traced block would make ``c`` block state
    items = x_items(c, 0)
    got = x_poll(c, layer, items, "full")
    s4_stamp(c, 7)
    if const_expr(shares_x8(S)):
        put_x8(c, layer, tile, items, got)
    go = go_pair(c, layer)
    if (tile == 0) & (tid == 0):
        put(*go, fx.Int32(1), False)
    x_store_bf16(c, items, got)
    c.barrier()
    s4_stamp(c, 1)
    bs = _router_b(c)
    accs = [fx.Vector.filled(8, 0.0, fx.Float32) for _ in range(NCT)]
    for k in range_constexpr(CPW):
        for ct in range_constexpr(NCT):
            accs[ct] = wmma_bf16(ws_[k], bs[k][ct], accs[ct])
    r2 = (lane >> 2) & 1
    for ct in range_constexpr(NCT):
        pr = xs_ + (L.RED + ((ct * WAVES + wave) * WAVE + lane) * 8)
        for k in range_constexpr(2):
            first = r2 == k  # bank-friendly order of the lane's two quads
            val = fx.Vector.from_elements(
                [first.select(accs[ct][e], accs[ct][4 + e]) for e in range(4)],
                fx.Float32,
            )
            if ct * 16 + m < S:
                fx.ptr_store(val, pr + first.select(fx.Int32(0), fx.Int32(4)))
    c.barrier()
    logit = c.mb(layer, "logit")
    r = tid % 16
    for i in range_constexpr(cdiv(16 * S, THREADS)):
        if wave * WAVE + i * THREADS < 16 * S:
            t = tid // 16 + i * (THREADS // 16)
            ct, n = t // 16, t % 16
            parts = [
                fx.ptr_load(
                    xs_
                    + (
                        L.RED
                        + ((ct * WAVES + w) * WAVE + 16 * (r // 8) + n) * 8
                        + r % 8
                    )
                )
                for w in range(WAVES)
            ]
            rocdl.sched_barrier(0)  # all 16 in flight before the first add
            tot = fx.Float32(0.0)
            for w in range_constexpr(WAVES):
                tot = tot + parts[w]
            put_lists(c, layer, tile, t, r, tot)
            ok = (t < S) & ((tile < ROUTER_RG - 1) | (r == 0))
            for half in range_constexpr(2):
                if ok & (lane // 16 == half):
                    put(logit, t * ROUTER_ROWS + tile * 16 + r, tot, False)
    s4_stamp(c, 2)
    if const_expr(not shares_x8(S)):
        x_store_mx8(c, items, got)


@flyc.jit
def stage_router(c, layer, base=0):
    """Router tiles on die-ordered slots ``base .. base + 32``: on one die, so no line of the lists is written
    from both, the die of the mixer that produces x (half of x comes from the other die where the mixer runs
    on both: ``MixPlace.dies``), and on CTAs that are not among the last to leave the mixer. The tile's weights are issued before x is polled. A CTA without a tile only clears gate/up's
    words."""
    loads = router_loads(c, layer, base)
    clear_words(c)
    if _flag(loads[2]):
        router_tile(c, layer, loads)
    moe_state(c)[("router", layer)] = loads[2]


@flyc.jit
def clear_words(c):
    """The union's bitmap and gate/up's progress counters := 0 (a barrier has to follow)."""
    L = moe_lds(c)
    if c.tid < L.CLEAR:
        fx.ptr_store(fx.Int32(0), c.xi + (L.BITS + c.tid))


# ---------------------------------------------------------------- routing
def _sigmoid(v):
    return fx.Float32(1.0) / (fx.Float32(1.0) + hw_exp(-v))


def rank_waves(S):
    """How many waves (0 .., a row each) rank while the others stage x; 0: every wave stages x, then the waves
    rank (many rows: x is the longer half)."""
    return S if S <= WAVES // 4 else 0


@flyc.jit
def rank_row(c, layer, t):
    """Row ``t``'s top-10: lane l holds tile l's sorted list, ten rounds take the wave's largest head. The ids
    -> TOPI and the union's bitmap. Returns <16 x i32>, the same in every lane: the ten keys in rank order and
    the shared gate's logit."""
    S, lane, xi = c.S, c.lane, c.xi
    L = moe_lds(c)
    lists = lists_at(c, layer)
    at = t * LIST_ROW + lane * 2
    old, c.poll_mode = c.poll_mode, "probe"
    got = c.poll(
        [(lists, S * LIST_ROW + t, 1)]
        + [(lists, at + q * 2 * WAVE, 2) for q in reversed(range(LIST_Q))]
    )
    c.poll_mode = old
    s4_stamp(c, 9)
    ks = [got[LIST_Q - r // 2][r % 2] for r in range(TOPK)]
    sel = []
    for r in range_constexpr(TOPK):
        top = fx.Int32(wave_max(ks[0]))
        sel.append(top)
        # after round r a lane can still give at most 9 - r more: its list shrinks by one a round
        if const_expr(r < TOPK - 1):
            hit = ks[0] == top
            ks = [hit.select(ks[i + 1], ks[i]) for i in range(len(ks) - 1)]
    e = (lane == TOPK).select(fx.Int32(SHARED_EXPERT), fx.Int32(-1))
    for r in range_constexpr(TOPK):
        e = (lane == r).select(key_expert(sel[r]), e)
    if lane < 16:
        fx.ptr_store(e, xi + (L.RT + RouteLayout(S).TOPI + t * 16 + lane))
    if lane < TOPK:
        bit = fx.Int32(1) << (e & 31)
        fx.atomic_or(xi + (L.BITS + (e >> 5)), bit, syncscope="workgroup")
    s4_stamp(c, 13)
    zeros = [fx.Int32(0)] * (16 - TOPK - 1)
    return fx.Vector.from_elements(sel + [got[0][0]] + zeros, fx.Int32)


@flyc.jit
def rank_weights(c, t, keys):
    """Row ``t``'s softmax weights renormalized over its top-10 and its shared gate (``rank_row``'s keys)
    -> TOPW, SHG."""
    S, lane, xs_ = c.S, c.lane, c.xs
    rl = RouteLayout(S)
    RT = moe_lds(c).RT
    lg = [key_logit(keys[r]) for r in range(TOPK)]
    ws = [hw_exp(lg[r] - lg[0]) for r in range(TOPK)]
    tot = ws[0]
    for r in range_constexpr(1, TOPK):
        tot = tot + ws[r]
    inv = fx.Float32(1.0) / tot
    shg = _sigmoid(keys[TOPK].bitcast(fx.Float32))
    w = (lane == TOPK).select(shg, fx.Float32(0.0))
    for r in range_constexpr(TOPK):
        w = (lane == r).select(ws[r] * inv, w)
    if lane < 16:
        fx.ptr_store(w, xs_ + (RT + rl.TOPW + t * 16 + lane))
    if lane == TOPK:
        fx.ptr_store(shg, xs_ + (RT + rl.SHG + t))


@flyc.jit
def _x_mx8(c, layer, w0):
    items = x_items(c, w0)
    x_store_mx8(c, items, x_poll(c, layer, items, "probe"))


@flyc.jit
def route_ids(c, layer, x=True):
    """x as MXFP8 rows in LDS (``x`` False, a test without the router stage: not staged), every row's top-10
    (TOPI) and the bitmap of their union; ends with the LDS barrier. A router CTA has the rows already, but
    under ``shares_x8`` it reads the published ones like every other. Returns the ranking wave's ``rank_row``
    keys (row = wave, + 16 a round)."""
    S, wave = c.S, c.wave
    router = moe_state(c).get(("router", layer))
    if const_expr(router is None):  # a test without the router stage
        clear_words(c)
        need = _flag(c.tid >= 0)
    else:
        need = _flag(router.select(fx.Int32(0), fx.Int32(1)) != 0)
        if need & (c.tid == 0):
            c.poll([(*go_pair(c, layer), 1)])
    c.barrier()
    nr = rank_waves(S)
    keys = []
    if const_expr(nr > 0):
        k = fx.Vector.filled(16, 0, fx.Int32)
        if wave < nr:
            k = rank_row(c, layer, wave)
        else:
            if need & x:
                _x_mx8(c, layer, nr)
        keys.append(k)
    else:
        if const_expr(router is not None and shares_x8(S)):
            stage_x8(c, layer)
        else:
            if need & x:
                _x_mx8(c, layer, 0)
        for i in range_constexpr(cdiv(S, WAVES)):
            k = fx.Vector.filled(16, 0, fx.Int32)
            if wave + WAVES * i < S:
                k = rank_row(c, layer, wave + WAVES * i)
            keys.append(k)
    c.barrier()
    s4_stamp(c, 3)
    return keys


def union(c):
    """After ``route_ids``: (bitmap word, slots before it, bits in it) of this lane's word 0..15 (lanes past
    them: no bits), and the number of routed experts, wave-uniform."""
    lane = c.lane
    w = fx.ptr_load(c.xi + (moe_lds(c).BITS + fx.min(lane, fx.Int32(15))))
    w = (lane < 16).select(w, fx.Int32(0))
    n = popcount(w)
    incl = wave_incl_scan(n, lane)
    return w, incl - n, n, read_lane_i32(incl, WAVE - 1)


def slot_expert(c, un, s):
    """The expert of slot ``s`` (wave-uniform): the (s + 1)-th set bit of the ``union``, the shared expert in
    the last slot."""
    w, before, n, total = un
    j = s - before
    hit = (j >= 0) & (j < n)
    pos, v = fx.Int32(0), w
    for sh in (16, 8, 4, 2, 1):
        lo = popcount(v & ((1 << sh) - 1))
        up = j >= lo
        j = up.select(j - lo, j)
        v = up.select((v >> sh) & ((1 << (32 - sh)) - 1), v)
        pos = up.select(pos + sh, pos)
    e = wave_max(hit.select(c.lane * WAVE + pos, fx.Int32(-1)))
    return uniform((s == total).select(fx.Int32(SHARED_EXPERT), e))


def row_ranks(c, e):
    """[column tile] rank (0..10; 255: not routed) of expert ``e`` in the list of this lane's row."""
    rl = RouteLayout(c.S)
    out = []
    for ct in range(c.NCT):
        t = fx.min(ct * 16 + c.lane % 16, fx.Int32(c.S - 1))
        p = c.xi + (moe_lds(c).RT + rl.TOPI + t * 16)
        ids = [q for i in range(3) for q in [lds4(p + 4 * i)[j] for j in range(4)]]
        rk = fx.Int32(255)
        for r in range(TOPK + 1):
            rk = (ids[r] == e).select(fx.Int32(r), rk)
        out.append(rk)
    return out


@flyc.jit
def tables(c, un):
    """NSV, SLOT_E, SLOT_OF, and PRK = -1 (``ranks`` fills it behind the next barrier): thread e is expert e,
    its bitmap word is its wave's."""
    S, tid, lane, wave, xi = c.S, c.tid, c.lane, c.wave, c.xi
    rl = RouteLayout(S)
    RT = moe_lds(c).RT
    w, before, _, total = un
    word, first = read_lane_i32(w, wave), read_lane_i32(before, wave)
    on = ((word >> lane) & 1) != 0
    slot = first + popcount(word & ((fx.Int32(1) << lane) - 1))
    fx.ptr_store(on.select(slot, fx.Int32(-1)), xi + (RT + rl.SLOT_OF + tid))
    if on:
        fx.ptr_store(tid, xi + (RT + rl.SLOT_E + slot))
    if tid < ROUTER_ROWS - THREADS:
        v = (tid == 0).select(total, fx.Int32(-1))
        fx.ptr_store(v, xi + (RT + rl.SLOT_OF + THREADS + tid))
    if tid == 0:
        fx.ptr_store(fx.Int32(SHARED_EXPERT), xi + (RT + rl.SLOT_E + total))
        fx.ptr_store(total + 1, xi + (RT + rl.NSV))
    nprk = rl.words - rl.PRK
    for i in range_constexpr(cdiv(nprk, THREADS)):
        v = tid + THREADS * i
        if v < nprk:
            fx.ptr_store(fx.Int32(-1), xi + (RT + rl.PRK + v))


@flyc.jit
def ranks(c):
    """PRK from TOPI and SLOT_OF (both behind a barrier)."""
    S, tid, xi = c.S, c.tid, c.xi
    rl = RouteLayout(S)
    RT = moe_lds(c).RT
    prk8 = _lds_bytes(xi)
    for i in range_constexpr(cdiv(16 * S, THREADS)):
        v = tid + THREADS * i
        t, r = v // 16, v % 16
        if (t < S) & (r <= TOPK):
            e = fx.ptr_load(xi + (RT + rl.TOPI + t * 16 + r))
            sl = fx.ptr_load(xi + (RT + rl.SLOT_OF + e))
            at8 = (RT + rl.PRK) * 4 + sl * rl.PRK_STRIDE + t
            fx.ptr_store(fx.Uint8(r), prk8 + at8)


@flyc.jit
def all_rank_weights(c, keys):
    """``rank_weights`` on every wave that ranked a row."""
    for i in range_constexpr(len(keys)):
        if c.wave + WAVES * i < c.S:
            rank_weights(c, c.wave + WAVES * i, keys[i])


@flyc.jit
def route(c, layer):
    """The route tables alone, from the router's lists (a test: no x, no experts)."""
    keys = route_ids(c, layer, x=False)
    tables(c, union(c))
    all_rank_weights(c, keys)
    c.barrier()
    ranks(c)
    c.barrier()
