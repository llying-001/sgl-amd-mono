# SPDX-License-Identifier: Apache-2.0
"""MoE router and routing of the gfx1250 launch (work package S4).

``stage_x``      every CTA: the MoE-side mixer output ``m.mixx`` [S][2560] (bf16 pairs) into LDS, as bf16
                 rows (the router's B operand) and as MXFP8 rows (the experts' B operand: E4M3 codes,
                 one E8M0 scale a 32-value block, aiter's ``RoundUp`` rule and its native
                 ``v_cvt_scalef32_pk8_fp8_bf16``: bit-identical to the codes SGLang's stock path feeds
                 the expert GEMM).
``stage_router`` 33 CTAs: the BF16 router GEMM (512 expert logits + the shared expert's gate logit a row)
                 with ``v_wmma_f32_16x16x32_bf16`` on the row-major weight in place -> ``logit`` f32.
``route``        per row the top-10 of the logits **rounded to bf16** (SGLang's router GEMM returns
                 bf16, and its top-k ranks those: ties are common and go to the lower expert id), the
                 softmax renormalized over the top-10, the shared expert's sigmoid gate, and the sorted
                 union of the rows' experts (+ the shared expert) = the step's expert slots, as LDS
                 tables in every CTA (``RouteLayout``). Two route CTAs (one a cache die) rank the rows
                 and publish 21 pairs a row (ids first, weights after); every CTA builds the union and
                 its tables from the ids (``route_hops`` 1: every CTA ranks the rows itself).

Order in a launch: ``stage_router(c, layer, base)`` then ``moe_gu.stage_gate_up(c, layer)`` (which runs
``route``); ``TOPW`` / ``SHG`` are valid when ``stage_gate_up`` returns, the other tables when the expert
stream starts.

The context ``c`` is ``base.Ctx`` (``BASE_API.md``). S4's own per-launch state hangs off it as ``c.s4``
(what is staged / issued already) and ``c.s4_opts`` (tuning knobs a stage test sets); ``c.s4_stamp`` is a
test's timeline hook.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import popcount, wmma_bf16
from sgl_amd_mono.common.plan import cdiv

from .. import layout as LY
from ..base import THREADS, WAVES, bf16_pair, hw_exp, rsrc, uniform, wave_max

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
MID_DW = 184  # pairs a record


# ---------------------------------------------------------------- route records (route CTAs -> every CTA)
# The rows are ranked by two "route CTAs" (one a cache die) and every CTA builds its tables from their
# records: 24 pairs a row in the unused tail of the ``mid`` region (gfx950's size), one copy a die.
RT_REC = 24  # pairs a row: [0..9] expert ids (rank order); [12..21] weights (f32), [22] shared gate (f32)
RT_W = 12
RC_BIDS = (
    248,
    249,
)  # the route CTAs: XCD 0 (die {0, 5, 6, 7}) and XCD 1 (die {1, 2, 3, 4})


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
    """S4's LDS words (absolute word offsets in the arena, from B1's map ``M = layout.lds_map(S)``): the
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
        self.WTOT = self.AMX + 2 * WAVES * 16 * nct
        self.end = self.WTOT + WAVES
        self.RT = M.PERS
        assert nct * LY.RED_SLOT <= M.W0, "router accumulators past the exchange slots"
        assert self.end <= M.PERS, (
            f"S = {S}: S4's staged rows do not fit the LDS work area ({self.end} > {M.PERS})"
        )
        assert RouteLayout(S).words <= M.TAIL - M.PERS, (
            f"S = {S}: the route tables ({RouteLayout(S).words} words) do not fit PERS ({M.TAIL - M.PERS})"
        )


def moe_lds(c):
    return MoeLds(c.S, c.M)


def s4_state(c):
    """S4's per-launch build state on the context: what a layer has staged / issued already."""
    if not hasattr(c, "s4"):
        c.s4 = {}
    return c.s4


def s4_opt(c, name, default):
    """A tuning knob (``c.s4_opts``, set by the stage tests; the defaults are the measured best)."""
    return getattr(c, "s4_opts", {}).get(name, default)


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


@functools.cache
def sort_pairs(n):
    """Batcher's odd-even merge sort of n = 2^k elements: compare-exchange pairs (a, b), a < b; after
    them element 0 holds the largest when each exchange leaves the larger in a."""
    out = []

    def merge(lo, hi, r):
        step = r * 2
        if step < hi - lo:
            merge(lo, hi, step)
            merge(lo + r, hi, step)
            out.extend((i, i + r) for i in range(lo + r, hi - r, step))
        else:
            out.append((lo, lo + r))

    def sort(lo, hi):
        if hi - lo >= 1:
            mid = lo + (hi - lo) // 2
            sort(lo, mid)
            sort(mid + 1, hi)
            merge(lo, hi, 1)

    sort(0, n - 1)
    return tuple(out)


@functools.cache
def top_pairs(n, keep):
    """``sort_pairs(n)`` without the exchanges that only order positions >= ``keep``: after them the
    elements 0 .. keep - 1 are the ``keep`` largest, in order (the rest is not sorted)."""
    live, kept = set(range(keep)), []
    for a, b in reversed(sort_pairs(n)):
        if a in live or b in live:
            kept.append((a, b))
            live |= {a, b}
    return tuple(reversed(kept))


# ---------------------------------------------------------------- staging of x
def stage_x(c, layer, keep_bf16=None, gate=None):
    """Every CTA: ``m.mixx`` -> LDS, once a layer (the router stage and gate/up share it). ``keep_bf16``
    (wave-uniform): this CTA also keeps the bf16 rows (the router's B operand). ``gate`` = (wait, post),
    wave-uniform: a CTA with ``wait`` first waits for the go pair, the CTA with ``post`` publishes it
    (see ``_stage_x``)."""
    st = s4_state(c)
    if not st.get(("x", layer)):
        st[("x", layer)] = True
        _stage_x(c, layer, keep_bf16, gate)


def go_pair(c, layer):
    """The pair (in the tail of ``mid``, after the route records) that tells the CTAs that need x late
    that it has arrived."""
    return c.mb(layer, "mid") + fx.Int64(
        8 * c.S * MID_PAIR * MID_DW + 2 * 8 * c.S * RT_REC
    )


def _flag(cond):
    """A wave-uniform traced bool."""
    return uniform(cond.select(fx.Int32(1), fx.Int32(0))) != 0


def _mux4(quads, j):
    """``quads[j]`` (four <4 x i32>) for a per-lane j in 0..3."""
    out = []
    for e in range(4):
        lo = (j == 0).select(quads[0][e], quads[1][e])
        hi = (j == 2).select(quads[2][e], quads[3][e])
        out.append((j < 2).select(lo, hi))
    return fx.Vector.from_elements(out, fx.Int32)


@flyc.jit
def _stage_x(c, layer, keep_bf16, gate):
    """A thread takes one (row, 32-value block): 16 pairs polled (threads past the rows do nothing), the
    block's E8M0 scale and E4M3 codes stored (XS / XQ), on a router CTA also the bf16 words (XB). A lane's
    quads are stored in a lane-dependent order, so that the 32 lanes of a store instruction spread over
    the LDS banks (4-way instead of 8- / 16-way). Ends with an LDS barrier.

    Every CTA needs x, but only the router's and the route CTAs need it at once. 256 CTAs polling the
    same 40 KB (S = 4) keep the L2 busy (the router's CTAs then wait twice as long for x), so
    the other CTAs first wait, with one lane, for the go pair that the router's first CTA publishes when
    it has seen x; their x is then staged before the route records arrive."""
    S, tid, lane, xi = c.S, c.tid, c.lane, c.xi
    L = moe_lds(c)
    mixx = c.mb(layer, "m.mixx")
    xs8 = _lds_bytes(xi)
    n = S * X_BLOCKS
    gated = gate is not None and bool(s4_opt(c, "x_after", 1))
    go = go_pair(c, layer)
    put = c.put
    if const_expr(gated):
        if gate[0]:
            if tid == 0:
                c.poll([(go, 0, 1)])
            c.barrier()
    for i in range_constexpr(cdiv(n, THREADS)):
        v = tid + THREADS * i
        t, blk = v // X_BLOCKS, v % X_BLOCKS
        if v < n:
            got = c.poll(
                [(mixx, t * (HIDDEN // 2) + blk * 16 + 2 * j, 2) for j in range(8)]
            )
            if const_expr(gated and i == 0):
                if gate[1] & (tid == 0):
                    put(go, 0, fx.Int32(1), False)
            words = [got[j][q] for j in range(8) for q in range(2)]
            quads = [
                fx.Vector.from_elements(words[4 * j : 4 * j + 4], fx.Int32)
                for j in range(4)
            ]
            if const_expr(keep_bf16 is not None):
                # the router's rows first: its GEMM waits for nothing else
                pb = xi + (L.XB + t * XB_STRIDE + blk * 16)
                r4 = (lane >> 1) & 3
                if keep_bf16:
                    for k in range_constexpr(4):
                        j = (r4 + k) & 3
                        fx.ptr_store(_mux4(quads, j), pb + j * 4)
            mx = fx.Int32(0)
            for w in words:
                mx = fx.max(mx, fx.max(w & 0x7FFF, (w >> 16) & 0x7FFF))
            e8 = e8m0_round_up((mx << 16).bitcast(fx.Float32))
            scale = (e8 << 23).bitcast(fx.Float32)
            codes = [
                cvt_pk8_fp8_bf16(quads[j].bitcast(fx.BFloat16), scale) for j in range(4)
            ]
            cq = [cat(codes[0:2]), cat(codes[2:4])]
            r2 = (lane >> 2) & 1
            pq = xi + (L.XQ + t * XQ_STRIDE + blk * 8)
            for k in range_constexpr(2):
                first = r2 == k  # this store takes the lane's low quad
                val = fx.Vector.from_elements(
                    [first.select(cq[0][e], cq[1][e]) for e in range(4)], fx.Int32
                )
                fx.ptr_store(val, pq + first.select(fx.Int32(0), fx.Int32(4)))
            fx.ptr_store(
                fx.Uint8(e8), xs8 + ((L.XS + (blk // 4) * XS_STRIDE + t) * 4 + blk % 4)
            )
    c.barrier()


# ---------------------------------------------------------------- router GEMM
def router_loads(c, layer, base):
    """This wave's share of its CTA's router row tile, in flight: K chunks ``5 wave .. 5 wave + 4`` (32 K
    each) of the 16 rows, 32 B a lane a chunk straight from the row-major bf16 weight. A CTA without a
    router tile reads a zero-size buffer (zeros, no traffic). Returns (weights, tile, live)."""
    lane, wave = c.lane, c.wave
    m, h = lane % 16, lane // 16
    pos = c.placed(base, "bid")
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
    for k in range(HIDDEN // 32 // WAVES):
        word = row + (wave * (HIDDEN // 32 // WAVES) + k) * 16 + h * 8
        ws_.append(cat([ld4(r, word), ld4(r, word + 4)]).bitcast(fx.BFloat16))
    return ws_, tile, live


@flyc.jit
def router_gemm(c, layer, loads):
    """The router tile of this CTA (a CTA without one does nothing) from ``router_loads`` and the staged
    bf16 rows: 16 waves split K, the accumulators summed through LDS in wave order, the logits published
    (f32 pairs ``row * 528 + expert``; the shared gate's logit at expert 512)."""
    if _flag(loads[2]):
        _router_gemm(c, layer, loads)


@flyc.jit
def _router_gemm(c, layer, loads):
    ws_, tile, live = loads
    S, NCT, tid, lane, wave, xi, xs_ = c.S, c.NCT, c.tid, c.lane, c.wave, c.xi, c.xs
    L = moe_lds(c)
    base = 0
    m, h = lane % 16, lane // 16
    CPW = HIDDEN // 32 // WAVES
    accs = [fx.Vector.filled(8, 0.0, fx.Float32) for _ in range(NCT)]
    for k in range_constexpr(CPW):
        for ct in range_constexpr(NCT):
            # the row slot of this lane's column (slots >= S hold nothing: their columns are not published)
            p = xi + (
                base + L.XB + (ct * 16 + m) * XB_STRIDE + (wave * CPW + k) * 16 + h * 8
            )
            b = cat([lds4(p), lds4(p + 4)]).bitcast(fx.BFloat16)
            accs[ct] = wmma_bf16(ws_[k], b, accs[ct])
    r2 = (lane >> 2) & 1
    for ct in range_constexpr(NCT):
        pr = xs_ + (base + L.RED + ((ct * WAVES + wave) * WAVE + lane) * 8)
        for k in range_constexpr(2):
            first = r2 == k  # bank-friendly order of the lane's two quads
            val = fx.Vector.from_elements(
                [first.select(accs[ct][e], accs[ct][4 + e]) for e in range(4)],
                fx.Float32,
            )
            fx.ptr_store(val, pr + first.select(fx.Int32(0), fx.Int32(4)))
    c.barrier()
    logit = c.mb(layer, "logit")
    put = c.put  # bound here: a method called on ``c`` inside a traced block would make ``c`` block state
    r = tid % 16
    for i in range_constexpr(cdiv(16 * S, THREADS)):
        tk = tid // 16 + i * (THREADS // 16)
        ct, n16 = tk // 16, tk % 16
        tot = fx.Float32(0.0)
        for w in range_constexpr(WAVES):
            tot = tot + fx.ptr_load(
                xs_
                + (
                    base
                    + L.RED
                    + ((ct * WAVES + w) * WAVE + 16 * (r // 8) + n16) * 8
                    + r % 8
                )
            )
        ok = live & (tk < S) & ((tile < ROUTER_RG - 1) | (r == 0))
        # two stores a wave (a row each, 128 B): a store of 256 B or more takes longer to arrive
        for half in range_constexpr(2):
            if ok & (lane // 16 == half):
                put(logit, tk * ROUTER_ROWS + tile * 16 + r, tot, False)


@flyc.jit
def stage_router(c, layer, base=0):
    """Router tiles on CTAs ``base .. base + 32`` (mod 256). The tile's weights are issued before the
    activations are polled; every CTA stages x (``stage_x``), which gate/up reuses: the router's and the
    route CTAs at once, the others when the router's first CTA has seen x."""
    loads = router_loads(c, layer, base)
    s4_stamp(c, 7)
    tile, live = loads[1], loads[2]
    early = live | is_route_cta(c)
    stage_x(
        c,
        layer,
        live,
        (_flag(early.select(fx.Int32(0), fx.Int32(1)) != 0), _flag(live & (tile == 0))),
    )
    s4_stamp(c, 1)
    router_gemm(c, layer, loads)
    s4_stamp(c, 2)


# ---------------------------------------------------------------- routing
def _sigmoid(v):
    return fx.Float32(1.0) / (fx.Float32(1.0) + hw_exp(-v))


@flyc.jit
def topk_row(c, logit, t, rt=None):
    """One wave: row ``t``'s top-10 and shared gate, into the LDS route tables or (``rt``: a route CTA)
    published as the row's route record. Lane l holds logits 16 l .. 16 l + 15 as keys (bf16 bits in sort
    order) << 9 | (511 - expert): unique, larger = better, equal logits by lower expert id; each lane
    sorts its 16, then ten rounds take the wave's largest head."""
    S, lane, xi, xs_ = c.S, c.lane, c.xi, c.xs
    rl = RouteLayout(S)
    RT = moe_lds(c).RT
    NI = N_EXPERTS // WAVE
    got = c.poll(
        [(logit, t * ROUTER_ROWS + lane * NI + 2 * i, 2) for i in range(NI // 2)]
        + [(logit, t * ROUTER_ROWS + N_EXPERTS, 1)]
    )
    s4_stamp(c, 9)
    ks = []
    for i in range_constexpr(NI):
        v = got[i // 2][i % 2].bitcast(fx.Float32)
        b = (
            bf16_pair(v, v).bitcast(fx.Int32) & 0xFFFF
        )  # RNE, as torch's bf16 GEMM output
        b = (b == 0x8000).select(fx.Int32(0), b)  # -0.0 ranks as +0.0
        key = ((b & 0x8000) != 0).select(b ^ 0xFFFF, b | 0x8000)
        ks.append((key << 9) | ((N_EXPERTS - 1) - (lane * NI + i)))
    for a_, b_ in top_pairs(NI, TOPK):
        hi, lo = fx.max(ks[a_], ks[b_]), fx.min(ks[a_], ks[b_])
        ks[a_], ks[b_] = hi, lo
    # a lane's 10 largest, in order: round r takes the wave's largest head; after it a lane can still
    # give at most 9 - r more, so its list shrinks by one a round
    ks = ks[:TOPK]
    sel = []
    for r in range_constexpr(TOPK):
        top = fx.Int32(wave_max(ks[0]))
        sel.append(top)
        if const_expr(r < TOPK - 1):
            hit = ks[0] == top
            ks = [hit.select(ks[i + 1], ks[i]) for i in range(len(ks) - 1)]
    ids, lg = [], []
    for r in range_constexpr(TOPK):
        ids.append((N_EXPERTS - 1) - (sel[r] & (N_EXPERTS - 1)))
        key = sel[r] >> 9
        b = ((key & 0x8000) != 0).select(key ^ 0x8000, key ^ 0xFFFF)
        lg.append((b << 16).bitcast(fx.Float32))
    e_l = (lane == TOPK).select(fx.Int32(SHARED_EXPERT), fx.Int32(-1))
    for r in range_constexpr(TOPK):
        e_l = (lane == r).select(ids[r], e_l)
    put = c.put  # bound here: a method called on ``c`` inside a traced block would make ``c`` block state
    if const_expr(rt is not None):
        # the ids leave first: the union (and with it the expert stream) waits only for them
        if lane < TOPK:
            put(rt, t * RT_REC + lane, e_l, False)
    ws = [hw_exp(lg[r] - lg[0]) for r in range(TOPK)]
    tot = ws[0]
    for r in range_constexpr(1, TOPK):
        tot = tot + ws[r]
    inv = fx.Float32(1.0) / tot
    shg = _sigmoid(got[NI // 2][0].bitcast(fx.Float32))
    w_l = (lane == TOPK).select(shg, fx.Float32(0.0))
    for r in range_constexpr(TOPK):
        w_l = (lane == r).select(ws[r] * inv, w_l)
    if const_expr(rt is not None):
        if lane <= TOPK:
            put(rt, t * RT_REC + RT_W + lane, w_l, False)
    else:
        if lane < 16:
            fx.ptr_store(e_l, xi + (RT + rl.TOPI + t * 16 + lane))
            fx.ptr_store(w_l, xs_ + (RT + rl.TOPW + t * 16 + lane))
        if lane < TOPK:
            fx.ptr_store(fx.Int32(1), xi + (RT + rl.SLOT_OF + e_l))
        if lane == 0:
            fx.ptr_store(shg, xs_ + (RT + rl.SHG + t))


def route_hops(c):
    """2 (default): two route CTAs rank the rows and every CTA polls their 21-pair records; 1: every CTA
    polls the 513 logits of every row and ranks them itself (gfx950's scheme; slower at
    S = 4 and 8: 256 CTAs polling the same 16 KB a row-quad keep the L2 busy, and every CTA pays the
    top-k)."""
    return s4_opt(c, "route_hops", 2)


def is_route_cta(c):
    """Wave-uniform: this CTA ranks the rows for its die (two-hop routing)."""
    if route_hops(c) == 1:
        return fx.Int32(0) != 0
    return _flag((c.bid == RC_BIDS[0]) | (c.bid == RC_BIDS[1]))


def rt_region(c, layer):
    """This CTA's die's route records: pairs in the tail of ``mid``."""
    x = c.bid & 7
    die = uniform(((x >= 1) & (x <= 4)).select(fx.Int32(1), fx.Int32(0)))
    return (
        c.mb(layer, "mid")
        + fx.Int64(8 * c.S * MID_PAIR * MID_DW)
        + fx.Int64(die) * (8 * c.S * RT_REC)
    )


@flyc.jit
def _topk_all(c, logit, rt=None):
    """The waves that own a row rank it (16 rows a round)."""
    S, wave = c.S, c.wave
    for t0 in range_constexpr(0, S, WAVES):
        t = wave + t0
        if t < S:
            topk_row(c, logit, t, rt)


@flyc.jit
def _rank_phase(c, layer, logit):
    """The rows' top-10 ids into this CTA's LDS tables (TOPI and the union flags); with ``route_hops`` 1
    also the weights and the shared gate (TOPW, SHG), which ``route_weights`` fetches otherwise."""
    if const_expr(route_hops(c) == 1):
        _topk_all(c, logit)
    else:
        S, tid, xi = c.S, c.tid, c.xi
        rl = RouteLayout(S)
        RT = moe_lds(c).RT
        rt = rt_region(c, layer)
        if is_route_cta(c):
            _topk_all(c, logit, rt)
        s4_stamp(c, 13)
        for i in range_constexpr(cdiv(16 * S, THREADS)):
            v = tid + THREADS * i
            t, r = fx.min(v // 16, fx.Int32(S - 1)), v % 16
            ok = v < 16 * S
            isid = r < TOPK
            if ok & isid:
                e = c.poll([(rt, t * RT_REC + r, 1)])[0][0]
                fx.ptr_store(e, xi + (RT + rl.TOPI + t * 16 + r))
                fx.ptr_store(fx.Int32(1), xi + (RT + rl.SLOT_OF + e))
            if ok & (r >= TOPK):
                fx.ptr_store(
                    (r == TOPK).select(fx.Int32(SHARED_EXPERT), fx.Int32(-1)),
                    xi + (RT + rl.TOPI + t * 16 + r),
                )
        s4_stamp(c, 14)


@flyc.jit
def route_weights(c, layer, sync=True):
    """Every CTA: the rows' renormalized weights and shared gate into TOPW / SHG (two-hop routing: they
    leave the route CTAs after the ids; nothing of gate/up needs them, the down stage does). ``sync``:
    end with the LDS barrier."""
    if const_expr(route_hops(c) != 1):
        S, tid, xi = c.S, c.tid, c.xi
        rl = RouteLayout(S)
        RT = moe_lds(c).RT
        rt = rt_region(c, layer)
        for i in range_constexpr(cdiv(16 * S, THREADS)):
            v = tid + THREADS * i
            t, r = fx.min(v // 16, fx.Int32(S - 1)), v % 16
            ok = v < 16 * S
            if ok & (r <= TOPK):
                w = c.poll([(rt, t * RT_REC + RT_W + r, 1)])[0][0]
                fx.ptr_store(w, xi + (RT + rl.TOPW + t * 16 + r))
                if r == TOPK:
                    fx.ptr_store(w, xi + (RT + rl.SHG + t))
            if ok & (r > TOPK):
                fx.ptr_store(fx.Int32(0), xi + (RT + rl.TOPW + t * 16 + r))
    if const_expr(sync):
        c.barrier()


@flyc.jit
def route(c, layer, side=None, finish=True):
    """Every CTA: the route tables of ``layer`` (``RouteLayout``) from the ``logit`` mailbox. ``side(c,
    topk)``: gate/up's early shared-expert phase; it runs ``topk()`` on the waves it does not use and ends
    with the LDS barrier that closes the top-k phase. ``finish`` False (gate/up, which starts the expert
    stream first): the caller runs ``route_weights`` and an LDS barrier before anything reads PRK / TOPW."""
    S, tid, lane, wave, xi = c.S, c.tid, c.lane, c.wave, c.xi
    rl = RouteLayout(S)
    L = moe_lds(c)
    RT = L.RT
    WTOT = L.WTOT
    logit = c.mb(layer, "logit")
    # flags of the union (they become SLOT_OF) and PRK = -1
    fx.ptr_store(fx.Int32(0), xi + (RT + rl.SLOT_OF + tid))
    if tid < ROUTER_ROWS - THREADS:
        fx.ptr_store(fx.Int32(-1), xi + (RT + rl.SLOT_OF + THREADS + tid))
    nprk = rl.words - rl.PRK
    for i in range_constexpr(cdiv(nprk, THREADS)):
        v = tid + THREADS * i
        if v < nprk:
            fx.ptr_store(fx.Int32(-1), xi + (RT + rl.PRK + v))
    c.barrier()
    s4_stamp(c, 8)
    if const_expr(side is None):
        _rank_phase(c, layer, logit)
        c.barrier()
    else:
        side(c, lambda: _rank_phase(c, layer, logit))
    s4_stamp(c, 3)
    f = fx.ptr_load(xi + (RT + rl.SLOT_OF + tid)) != 0
    bal = fx.Int32(rocdl.ballot(T.i32, f))
    below = popcount(bal & ((fx.Int32(1) << lane) - 1))
    if lane == 0:
        fx.ptr_store(popcount(bal), xi + (WTOT + wave))
    c.barrier()
    before = fx.Int32(0)
    total = fx.Int32(0)
    for w in range_constexpr(WAVES):
        wc = fx.ptr_load(xi + (WTOT + w))
        before = before + (wave > w).select(wc, fx.Int32(0))
        total = total + wc
    slot = before + below
    fx.ptr_store(f.select(slot, fx.Int32(-1)), xi + (RT + rl.SLOT_OF + tid))
    if f:
        fx.ptr_store(tid, xi + (RT + rl.SLOT_E + slot))
    if tid == 0:
        fx.ptr_store(fx.Int32(SHARED_EXPERT), xi + (RT + rl.SLOT_E + total))
        fx.ptr_store(total, xi + (RT + rl.SLOT_OF + SHARED_EXPERT))
        fx.ptr_store(total + 1, xi + (RT + rl.NSV))
    c.barrier()
    prk8 = _lds_bytes(xi)
    for i in range_constexpr(cdiv(16 * S, THREADS)):
        v = tid + THREADS * i
        t, r = v // 16, v % 16
        if (t < S) & (r <= TOPK):
            e = fx.ptr_load(xi + (RT + rl.TOPI + t * 16 + r))
            sl = fx.ptr_load(xi + (RT + rl.SLOT_OF + e))
            fx.ptr_store(
                fx.Uint8(r), prk8 + ((RT + rl.PRK) * 4 + sl * rl.PRK_STRIDE + t)
            )
    if const_expr(finish):
        route_weights(c, layer)
    s4_stamp(c, 4)


def pair_rank(c, sl, t):
    """``PRK[sl][t]`` as Int32: the rank 0..10 of slot ``sl``'s expert in row ``t``'s list, 255 when the row is
    not routed to it."""
    rl = RouteLayout(c.S)
    at = (moe_lds(c).RT + rl.PRK) * 4 + sl * rl.PRK_STRIDE + t
    return fx.Int32(fx.ptr_load(_lds_bytes(c.xi) + at)) & 0xFF


def n_slots(c):
    """The step's expert slots (after ``route``), wave-uniform."""
    return uniform(fx.ptr_load(c.xi + (moe_lds(c).RT + RouteLayout(c.S).NSV)))
