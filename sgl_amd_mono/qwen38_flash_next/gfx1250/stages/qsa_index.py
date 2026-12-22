# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: B008, B023, E501, SIM102
"""The QSA indexer of the Qwen3.8-Flash-Next gfx1250 monokernel: index scores, the exact
top-512 blocks of every row, and the MTP draft's captured selection.

What SGLang computes on gfx1250 (``kernels/ops/attention/qsa_mqa.py``,
``srt/layers/attention/qsa/kernel.py``; row t = request r = t // L, step j = t % L,
at position p0_r + j):

* row t sees the blocks ``b < nb_t = (p0_r + j + 1) // 4``;
* ``logit[t][b] = sum over the 4 index heads of relu(q[t][h] . k[b]) / fl32(sqrt(128))``;
  the key of block b is compressed slot ``req_to_token[req][64 (b // 16)] // 64 * 16 +
  b % 16`` (16 compressed slots a 64-token page); rows with nb_t <= 512 are not scored;
* the selection is the 512 largest logits in the order of
  ``ord = bits ^ ((bits >> 31) & 0x7fffffff)`` (int32; every NaN the largest), ties at
  the 512th value to the smallest block; rows with nb_t <= 512 take blocks 0..nb_t-1.

Stages (each ``stage_xxx(c, layer, ...)``, ``c`` the launch context of ``base.py``):

``stage_qsa_scores``
    Work item = (request, tile of 16 blocks = one 64-token page of its committed
    context ``[0, p0 // 4)``). Item k runs on die ``k % 2``, on its scoring CTA
    ``(k // 2) % n`` and wave ``(k // 2n) % 16`` (``IndexPlace``): one item a wave up
    to 3072 tiles at R = 1, so 6.4 MB of keys at 100K come through 192 WGPs of both
    dies, 4 KB a wave. A wave issues the key loads of its first two tiles (one
    page-table word, then 8 x 16 B a lane, each) before it polls ``qi``. WMMA
    ``16x16x32 bf16`` x 4 K steps: A = the request's 16 (row, head) index-q rows from
    LDS, B = the tile's 16 keys read in place (run16: 32 contiguous bytes a lane and
    step). Lane (m, h) then holds D[(row 2h, head 0..3) | (row 2h + 1, head 0..3)][block
    m]: both rows' relu-sums are in-lane. The block a request completes inside the batch
    (``p0 // 4``) comes from ``cnew``, on one wave of its own (``nb`` task).
    Output ``ilog``: pair ``t * MAX_BLOCKS + b`` = (f32 logit, tag), four half-wave
    stores of 128 B a tile.

``stage_qsa_select``
    Task (row t, segment of 8192 blocks), one CTA: thread tid holds the 16 blocks
    ``8192 sg + 16 tid ..`` (block order = thread order, so a scan over the CTA is a
    scan over blocks). ``radix_select``: exact top-512 of the CTA's keys in registers.
    One segment: the result is final -> ``sel[t]``; more: -> ``cand_k`` / ``cand_bl``.
    Rows with at most 512 blocks publish blocks 0..nb-1 without polling a score.

``stage_qsa_merge_select``
    One CTA a row with more than one segment: the segments' candidates in (segment,
    slot) order = block order, ``radix_select`` again -> ``sel[t]``.

``stage_qsa_capture_mtp``
    Draft extend: each request's last accepted row's selection, expanded to SGLang's
    logical token list, -> SGLang's shared MTP buffers (``QSAMTPSharedSparseIndices``),
    which the draft decode steps read instead of running the indexer.

``sel[t]`` (read by the sparse attention): pair ``2 s`` = block, pair ``2 s + 1`` = KV
location of its first token (``req_to_token[req][4 block]``), for slot s < count, blocks
ascending; pair 1024 = count.
"""

import math
import struct
from types import SimpleNamespace
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import (
    CM_DEV,
    div_rn,
    read_lane_i32,
    rsrc,
    uniform,
    uniform64,
    wmma_bf16,
)
from sgl_amd_mono.common.plan import THREADS, WAVES
from sgl_amd_mono.common.sync import _spin

from .. import layout as LY
from ..config import MAX_R

# ---------------------------------------------------------------- geometry (plain Python)
TOPK = 512  # blocks a row selects (index budget 2048 tokens / compress ratio 4)
TILE = 16  # blocks a scoring tile: the compressed slots of one 64-token page
HEADS = 4  # index-q heads
HEAD_DIM = 128
SEG = LY.SEG_BLOCKS  # blocks a select task
ITEMS = SEG // THREADS  # 16 blocks a thread of a select task
QS = 68  # LDS row stride (words) of an index-q row [128] bf16 ((QS / 4) odd)
NB_WAVE = WAVES - 1  # the wave of the in-batch block's task
HIST_BINS = 256
PASSES = 5  # of a radix select: two windows and three refinements at most
WIN_BITS = 26  # the first window: the 2^26 largest key values (8 binades of float keys)
WIN = 1 << WIN_BITS
assert ITEMS == 16 and LY.NSEG_MAX * SEG == LY.MAX_BLOCKS


def _f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


SCALE = _f32(math.sqrt(HEAD_DIM))  # SGLang divides by the fp32 of sqrt(128)
RSCALE = _f32(1.0 / SCALE)

# timeline points of a stamping build (harness stamps 0..2)
TL_SC_Q, TL_SC_DONE, TL_SEL_POLLED, TL_SEL_DONE, TL_MG_POLLED, TL_MG_DONE = range(3, 9)
# ... of a radix select: after the bound, after pass p's histogram (1 + 2 p) and scan
# (2 + 2 p), before the tie scan (13), around the slot scan (14, 15); 16: a select task
# before its poll
TL_PROF = 16
PROFILE = False  # stamp those (a clock read costs the wave time: not in a timing build)
FINISH = (
    32  # a bucket of at most a wave of keys is finished by one wave (no more passes)
)


def _prof(c, k):
    if PROFILE:
        c.stamp(TL_PROF + k)


class IndexPlace(NamedTuple):
    """Where the indexer's tasks run (a tuning knob of the launch program; results do not
    depend on it). ``bid % 8`` is the XCD and two groups of four XCDs are the two cache
    dies (``layout.die_slot``): a tagged pair arrives sooner within a die than
    across the two. A die has 128 CTAs, numbered here from its top slot down (index ``q``).

    * Up to ``rsv_rows`` rows, the ``rsv`` top slots of each die take no scoring item:
      they are the die's task CTAs, which reach their polls while the others score.
      With more rows every CTA scores and every slot of a die is a task CTA.
    * Scoring item k runs on die k % 2, on the (k // 2 % n)-th of its n scoring CTAs
      (wave k // 2n % 16): both dies stream keys.
    * Row t's tasks run on die t % 2, in this order from q = 0: the select tasks of the
      die's rows (row after row, each its segments), one merge task a row, the in-batch
      block of request r (die r % 2, wave 15), the MTP capture of request r. Past the
      die's task CTAs the tasks wrap around (a CTA then runs several, one after
      another)."""

    rsv: int = 32
    rsv_rows: int = 8


PLACE = IndexPlace()


def task_ctas(S: int, place: IndexPlace = PLACE) -> int:
    """Task CTAs of a die for a launch of S rows."""
    return place.rsv if S <= place.rsv_rows else LY.DIE_CTAS


def task_cta(die: int, q: int) -> int:
    """The CTA of task index ``q`` of ``die`` (host side)."""
    return LY.slot_cta(die * LY.DIE_CTAS + (LY.DIE_CTAS - 1 - q % LY.DIE_CTAS))


def lds_words(c) -> dict:
    """Word offsets of the indexer's LDS areas (inside the stage work area)."""
    w0 = c.M.W0
    a = {"QI": w0}  # [MAX_R * 16][QS] index-q rows of the requests
    a["NEWK"] = a["QI"] + MAX_R * 16 * QS  # [64] the in-batch key (one wave)
    a["HIST"] = a["NEWK"] + 64  # [PASSES][256] digit histograms of a radix select
    a["SCR"] = a["HIST"] + PASSES * HIST_BINS  # scratch of a radix select
    a["BITS"] = a["SCR"] + 256  # [512][16] a select task's logits (for its emits)
    a["END"] = a["BITS"] + THREADS * ITEMS
    assert a["END"] <= c.M.PERS, "indexer LDS areas do not fit the stage work area"
    return a


# scratch words of a radix select (offsets from SCR)
_S_STAT = 0  # [2][16 waves] the waves' smallest / largest thread maximum
_S_STAT2 = 32  # [16 waves] the waves' smallest key
_S_PASS = 64  # [PASSES][4] a pass's (digit, keys left, bucket size, total)
_S_EQ = 96  # [16] wave totals of the tie scan
_S_SEL = 112  # [16] wave totals of the slot scan
_S_CUR = 128  # [1] the bucket list's cursor
_S_FIN = 132  # [4] the finishing wave's (threshold key, equal keys to take, tie)
_S_BK = 144  # [FINISH] the dd of a small bucket's keys


# ---------------------------------------------------------------- host-side mirrors
def row_blocks(p0: int, j: int) -> int:
    """Blocks row j of a request whose first row is at position ``p0`` sees."""
    return (p0 + j + 1) // 4


def score_tiles(p0: int, L: int) -> int:
    """Scoring items of a request: the tiles of its committed blocks ``[0, p0 // 4)``
    when some row has more than 512 blocks (else the request is not scored)."""
    return (p0 // 4 + TILE - 1) // TILE if (p0 + L) // 4 > TOPK else 0


def select_segments(nb: int) -> int:
    return max((nb + SEG - 1) // SEG, 1)


def host_plan(p0s, L: int, place: IndexPlace = PLACE) -> dict:
    """The task map on the host (the mirror of ``_plan``): the CTA of every scoring
    item's first wave, select task, merge, in-batch block and capture, and per die the
    first task index no task uses (tests put their own CTAs from there)."""
    R = len(p0s)
    S = R * L
    cap = task_ctas(S, place)
    nsc = LY.DIE_CTAS - (place.rsv if S <= place.rsv_rows else 0)
    nb = [row_blocks(p0s[t // L], t % L) for t in range(S)]
    nseg = [select_segments(x) for x in nb]
    out = {
        "cap": cap,
        "nsc": nsc,
        "select": {},
        "merge": {},
        "newblk": {},
        "capture": {},
        "free": [],
    }
    nsel = [0, 0]
    for t in range(S):
        for sg in range(nseg[t]):
            out["select"][(t, sg)] = task_cta(t % 2, nsel[t % 2] % cap)
            nsel[t % 2] += 1
    nrow = [(S + 1) // 2, S // 2]
    nreq = [(R + 1) // 2, R // 2]
    for t in range(S):
        if nseg[t] > 1:
            out["merge"][t] = task_cta(t % 2, (nsel[t % 2] + t // 2) % cap)
    for r in range(R):
        if (p0s[r] + L) // 4 > TOPK and (p0s[r] + L) // 4 > p0s[r] // 4:
            out["newblk"][r] = task_cta(
                r % 2, (nsel[r % 2] + nrow[r % 2] + r // 2) % cap
            )
        out["capture"][r] = task_cta(
            r % 2, (nsel[r % 2] + nrow[r % 2] + nreq[r % 2] + r // 2) % cap
        )
    out["free"] = [nsel[d] + nrow[d] + 2 * nreq[d] for d in (0, 1)]
    tiles = [score_tiles(p, L) for p in p0s]
    out["tiles"] = sum(tiles)
    return out


def score_cta(k: int, S: int, place: IndexPlace = PLACE):
    """(CTA, wave, round) of scoring item ``k`` of a launch of S rows."""
    nsc = LY.DIE_CTAS - (place.rsv if S <= place.rsv_rows else 0)
    return (
        LY.slot_cta((k % 2) * LY.DIE_CTAS + (k // 2) % nsc),
        (k // (2 * nsc)) % WAVES,
        k // (2 * nsc * WAVES),
    )


# ---------------------------------------------------------------- traced helpers
def _tree(vals, op):
    """Pairwise reduction of a Python list of traced values (log depth)."""
    t = list(vals)
    while len(t) > 1:
        t = [op(t[i], t[i + 1]) for i in range(0, len(t) - 1, 2)] + (
            t[-1:] if len(t) % 2 else []
        )
    return t[0]


def _cat(lo, hi):
    return fx.Vector(lo).shuffle(fx.Vector(hi), list(range(8)))


def _pick(vals, r):
    """``vals[r]`` of a Python list of wave-uniform values, r a Python int or traced."""
    if isinstance(r, int):
        return vals[r]
    v = vals[0]
    for k in range(1, len(vals)):
        v = (r == k).select(vals[k], v)
    return v


def _geom(c):
    """Per-request wave-uniform values as Python lists (index = request): first position,
    request pool index, first in-batch block, blocks of the last row, scoring tiles and
    their prefix sums, whether a group completes inside the batch."""
    R, L = c.R, c.L
    p0s, reqs, gf, nba, ntile, pfx, newb = [], [], [], [], [], [], []
    acc = fx.Int32(0)
    for r in range(R):
        p0 = uniform(fx.ptr_load(c.xi + (c.M.RQ_P0 + r)))
        req = uniform(fx.ptr_load(c.xi + (c.M.RQ_REQ + r)))
        gfirst = p0 >> 2
        nball = (p0 + L) >> 2
        scored = nball > TOPK
        nt = scored.select((gfirst + (TILE - 1)) >> 4, fx.Int32(0))
        p0s.append(p0)
        reqs.append(req)
        gf.append(gfirst)
        nba.append(nball)
        ntile.append(nt)
        pfx.append(acc)
        newb.append(scored & (nball > gfirst))
        acc = acc + nt
    pfx.append(acc)
    return p0s, reqs, gf, nba, ntile, pfx, newb


def _plan(c, geo, place):
    """The launch's task map as wave-uniform values: this CTA's die and task index, the
    rows' blocks / segments / first select task, the dies' task counts."""
    p0s = geo[0]
    S, L, R = c.S, c.L, c.R
    rsv = place.rsv if S <= place.rsv_rows else 0
    P = SimpleNamespace()
    P.cap = task_ctas(S, place)  # task CTAs of a die (a power of two)
    P.nsc = LY.DIE_CTAS - rsv  # scoring CTAs of a die
    P.die = c.die
    slot = c.dslot & (LY.DIE_CTAS - 1)
    P.slot = slot
    P.q = fx.Int32(LY.DIE_CTAS - 1) - slot
    P.tasks = P.q < P.cap  # this CTA is one of its die's task CTAs
    P.nb, P.nseg, P.q0 = [], [], []
    acc = [fx.Int32(0), fx.Int32(0)]
    for t in range(S):
        nb = (p0s[t // L] + (t % L + 1)) >> 2
        ns = fx.max((nb + (SEG - 1)) >> 13, fx.Int32(1))
        P.nb.append(nb)
        P.nseg.append(ns)
        P.q0.append(acc[t % 2])
        acc[t % 2] = acc[t % 2] + ns
    on0 = P.die == 0
    P.nsel = on0.select(acc[0], acc[1])  # select tasks of this die
    P.nrow = on0.select(fx.Int32((S + 1) // 2), fx.Int32(S // 2))  # its rows
    P.nreq = on0.select(fx.Int32((R + 1) // 2), fx.Int32(R // 2))  # its requests
    return P


def _sel_task(c, P, i):
    """(row, segment) of select task ``i`` (wave-uniform, below ``P.nsel``) of this die."""
    S = c.S
    zero, one = fx.Int32(0), fx.Int32(1)
    idx = [zero, zero]
    for t in range(S):
        idx[t % 2] = idx[t % 2] + (i >= P.q0[t] + P.nseg[t]).select(one, zero)
    t = (P.die == 0).select(idx[0] * 2, idx[1] * 2 + 1)
    return t, i - _pick(P.q0, t)


def _sload32(addr):
    """The wave-uniform int32 at device address ``addr``, which nobody writes during the
    launch (a scalar load: it never waits on the vector loads in flight)."""
    p = llvm.inttoptr(ir.Type.parse("!llvm.ptr<4>"), uniform64(addr).ir_value())
    return fx.Int32(llvm.load(T.i32, p, alignment=4, invariant=True))


def _rtt_base(c, req):
    """Address of request ``req``'s req_to_token row (int32)."""
    return c.gptr(LY.G_RTT) + fx.Int64(req) * (c.key.rtt_stride * 4)


def _okey(bits):
    """aiter's ``_f32_to_ord``: the f32 bits as an int32 whose signed order is the
    selection order (-0.0 < +0.0, every NaN the largest)."""
    o = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    nan = (bits & 0x7FFFFFFF) > 0x7F800000
    return nan.select(fx.Int32(0x7FFFFFFF), o)


@flyc.jit
def _okeys(bits):
    """The ordered keys of this lane's logit bits (a Python list). SGLang's scores are
    sums of relus: never negative, never NaN, and then the bits are the keys; the
    conversion runs only in a wave that holds something else."""
    orr = _tree(bits, lambda a, b: a | b)
    top = _tree(bits, fx.max)
    plain = (orr >= 0) & (top <= 0x7F800000)
    keys = list(bits)
    if fx.Int32(rocdl.ballot(T.i32, plain)) != -1:
        keys = [_okey(b) for b in bits]
    return keys


@flyc.jit
def _put_if(res, i, v, tag, pred):
    """Tagged pair ``i`` := (v, tag) in the lanes where ``pred`` holds."""
    bits = v.bitcast(fx.Int32) if isinstance(v, fx.Float32) else fx.Int32(v)
    if pred:
        bo.buffer_store(
            fx.Vector.from_elements([bits, tag], fx.Int32),
            res,
            fx.Int32(i) * 2,
            cache_modifier=CM_DEV,
        )


@flyc.jit
def _put2_if(res, i, a, b, tag, pred):
    """Pairs ``i``, ``i + 1`` := (a, tag), (b, tag) (one 16 B store a lane)."""
    if pred:
        bo.buffer_store(
            fx.Vector.from_elements([fx.Int32(a), tag, fx.Int32(b), tag], fx.Int32),
            res,
            fx.Int32(i) * 2,
            cache_modifier=CM_DEV,
        )


# ---------------------------------------------------------------- scores
def _key_loads(c, comp_res, blk_word):
    """This lane's B operands of the 4 K steps: 32 contiguous bytes a step of the key at
    word ``blk_word`` of ``comp_res`` (run16: dims 32 ks + 16 h .. + 15)."""
    kb = []
    for ks in range_constexpr(HEAD_DIM // 32):
        w = blk_word + (ks * 16) + c.h * 8
        lo = bo.buffer_load(comp_res, w, vec_width=4, dtype=T.i32)
        hi = bo.buffer_load(comp_res, w + 4, vec_width=4, dtype=T.i32)
        kb.append(_cat(lo, hi).bitcast(fx.BFloat16))
    return kb


def _page_res(c, layer, req, tile, live):
    """Buffer descriptor of the compressed keys of page ``tile`` of request ``req`` (16
    keys x 256 B), empty when ``live`` is false. The page-table word is a scalar load."""
    word = _sload32(_rtt_base(c, req) + fx.Int64(tile) * 256)
    page = fx.max(word, fx.Int32(0)) >> 6
    base = c.ptr(layer, LY.P_COMP) + fx.Int64(page) * (TILE * 256)
    return c.rsrc_if(base, live, TILE * 256)


def _tile_scores(c, qi_off, r, kb):
    """(logit of row 2 h, logit of row 2 h + 1) of this lane's block: 4 WMMA steps of
    request ``r``'s index-q rows (LDS) against the key operands ``kb``."""
    arow = qi_off + (r * 16 + c.m) * QS + c.h * 8
    acc = fx.Vector.filled(8, 0.0, fx.Float32)
    for ks in range_constexpr(HEAD_DIM // 32):
        lo = fx.ptr_load(c.xi + (arow + ks * 16), result_type=c.v4i)
        hi = fx.ptr_load(c.xi + (arow + ks * 16 + 4), result_type=c.v4i)
        acc = wmma_bf16(_cat(lo, hi).bitcast(fx.BFloat16), kb[ks], acc)
    z = fx.Float32(0.0)
    out = []
    for q in range_constexpr(2):
        s = fx.max(acc[4 * q], z)
        for e in range_constexpr(1, HEADS):
            s = s + fx.max(acc[4 * q + e], z)
        out.append(div_rn(s, SCALE, RSCALE))
    return out


@flyc.jit
def _score_store(c, layer, r, p0, blk, lane_ok, lg):
    """Publish this lane's two logits of block ``blk`` for the rows that score it."""
    L = c.L
    res = rsrc(c.mb(layer, "ilog") + fx.Int64(r) * (L * LY.MAX_BLOCKS * 8))
    for j in range_constexpr(L):
        nb = (p0 + (j + 1)) >> 2
        pred = lane_ok & (c.h == j // 2) & (nb > TOPK) & (blk < nb)
        _put_if(res, j * LY.MAX_BLOCKS + blk, lg[j % 2], c.tag, pred)


@flyc.jit
def _score_item(c, layer, geo, qi_off, item, kb):
    """Scoring item ``item`` (wave-uniform, valid): its tile's logits -> ``ilog``."""
    p0s, reqs, gf, nba, ntile, pfx, newb = geo
    R = c.R
    r = fx.Int32(0)
    for k in range_constexpr(1, R):
        r = r + (item >= pfx[k]).select(fx.Int32(1), fx.Int32(0))
    tile = item - _pick(pfx, r)
    blk = tile * TILE + c.m
    lg = _tile_scores(c, qi_off, r, kb)
    _score_store(c, layer, r, _pick(p0s, r), blk, blk < _pick(gf, r), lg)


def _item_keys(c, layer, geo, item, live):
    """The key operands of scoring item ``item`` (loads return zeros without traffic
    when the wave-uniform ``live`` is false)."""
    p0s, reqs, gf, nba, ntile, pfx, newb = geo
    R = c.R
    it = live.select(item, fx.Int32(0))
    r = fx.Int32(0)
    for k in range_constexpr(1, R):
        r = r + (it >= pfx[k]).select(fx.Int32(1), fx.Int32(0))
    tile = it - _pick(pfx, r)
    res = _page_res(c, layer, _pick(reqs, r), tile, live)
    return _key_loads(c, res, c.m * (HEAD_DIM // 2))


@flyc.jit
def _stage_q(c, layer, qi_off):
    """Poll the index q rows [S][4][128] bf16 (``qi``) into LDS: row ``16 r + 4 j + head``
    of ``QS`` words, the A rows of request r's WMMA tile."""
    L, NW = c.L, 256 * c.S
    niw = -(-NW // THREADS)
    qi = c.mb(layer, "qi")
    qs = [fx.min(c.tid + i * THREADS, NW - 1) for i in range(niw)]
    got = c.poll([(qi, q, 1) for q in qs], batch=niw)
    for i in range_constexpr(niw):
        q = qs[i]
        t = q >> 8
        row = (t // L) * 16 + (t % L) * 4 + ((q >> 6) & 3)
        if c.tid + i * THREADS < NW:
            fx.ptr_store(got[i][0], c.xi + (qi_off + row * QS + (q & 63)))


@flyc.jit
def _score_new(c, layer, geo, A, r):
    """The block request ``r`` completes inside this batch (``p0 // 4``): its key comes
    from ``cnew`` (the prep stage's compression), not from the cache."""
    p0s, reqs, gf, nba, ntile, pfx, newb = geo
    cn = c.mb(layer, "cnew") + fx.Int64(r) * (LY.cnew_slots(c.L) * 64 * 8)
    got = c.poll([(cn, c.lane * 2, 2)])
    nk = A["NEWK"]
    fx.ptr_store(got[0][0], c.xi + (nk + c.lane * 2))
    fx.ptr_store(got[0][1], c.xi + (nk + c.lane * 2 + 1))
    # the wave reads its own stores back in order: every lane takes the one key
    kb = []
    for ks in range_constexpr(HEAD_DIM // 32):
        lo = fx.ptr_load(c.xi + (nk + ks * 16 + c.h * 8), result_type=c.v4i)
        hi = fx.ptr_load(c.xi + (nk + ks * 16 + c.h * 8 + 4), result_type=c.v4i)
        kb.append(_cat(lo, hi).bitcast(fx.BFloat16))
    lg = _tile_scores(c, A["QI"], r, kb)
    _score_store(c, layer, r, _pick(p0s, r), _pick(gf, r), c.m == 0, lg)


@flyc.jit
def stage_qsa_scores(c, layer, place=PLACE, end_barrier=True):
    """Index logits of every row that selects by score (module docstring)."""
    R = c.R
    A = lds_words(c)
    geo = _geom(c)
    p0s, reqs, gf, nba, ntile, pfx, newb = geo
    P = _plan(c, geo, place)
    total = pfx[R]
    # scoring item k: die k % 2, scoring CTA k // 2 % nsc, wave k // (2 nsc) % 16
    per_round = 2 * P.nsc * WAVES
    scores = P.slot < P.nsc
    item0 = scores.select(P.slot * 2 + P.die + c.wave * (2 * P.nsc), total)
    # the in-batch block of request 2 nq + die
    nq = (P.q - P.nsel - P.nrow) & (P.cap - 1)
    nbr = fx.min(nq * 2 + P.die, fx.Int32(R - 1))
    nb_live = P.tasks & (nq < P.nreq) & _pick(newb, nbr)
    if (scores & (P.slot * 2 + P.die < total)) | nb_live:
        has0 = item0 < total
        item1 = uniform(item0 + per_round)
        has1 = item1 < total
        # the keys of the wave's first two tiles go out before the wait for the index q
        kb0 = _item_keys(c, layer, geo, item0, has0)
        kb1 = _item_keys(c, layer, geo, item1, has1)
        _stage_q(c, layer, A["QI"])
        c.barrier()
        c.stamp(TL_SC_Q)
        if has0:
            _score_item(c, layer, geo, A["QI"], item0, kb0)
        if has1:
            _score_item(c, layer, geo, A["QI"], item1, kb1)
        # more tiles than twice the scoring waves: more rounds of the grid
        item = item1 + per_round
        while item < total:
            # (a loop-carried value: through readfirstlane, or LLVM takes what derives
            # from it for lane-varying and loops over the lanes' buffer descriptors)
            it = uniform(item)
            kb = _item_keys(c, layer, geo, it, it < total)
            _score_item(c, layer, geo, A["QI"], it, kb)
            item = item + per_round
        if (c.wave == NB_WAVE) & nb_live:
            _score_new(c, layer, geo, A, nbr)
        c.stamp(TL_SC_DONE)
        if const_expr(end_barrier):
            c.barrier()


# ---------------------------------------------------------------- radix select
_IMIN, _IMAX = -(2**31), 2**31 - 1
_DPP_ROW_SHR = 0x110  # row_shr:n is _DPP_ROW_SHR | n (inside a 16-lane row)


def _scan16(v):
    """Inclusive prefix sum of an Int32 inside each 16-lane row (4 DPP steps: a lane
    whose source falls outside its row adds 0)."""
    zero = fx.Int32(0)
    for sh in (1, 2, 4, 8):
        v = v + fx.Int32(update_dpp_i32(zero, v, _DPP_ROW_SHR | sh))
    return v


def _scan32(c, v):
    """Inclusive prefix sum of an Int32 over the wave's 32 lanes."""
    v = _scan16(v)
    low = read_lane_i32(v, 15)
    return v + (c.lane >= 16).select(low, fx.Int32(0))


@flyc.jit
def _excl_scan(c, v, off):
    """Exclusive prefix sum of the per-thread Int32 ``v`` over the CTA in thread order
    (one LDS barrier; ``off``: 16 scratch words no other scan of this select uses)."""
    incl = _scan32(c, v)
    if c.lane == LY.LANES - 1:
        fx.ptr_store(incl, c.xi + (off + c.wave))
    c.barrier()
    tot = fx.ptr_load(c.xi + (off + (c.lane & 15)))
    before = _scan16(tot) - tot  # lane w: the waves before wave w
    return incl - v + read_lane_i32(before, c.wave)


@flyc.jit
def _clear_hist(c, A):
    """Zero the digit histograms of a radix select (before its first barrier)."""
    n = PASSES * HIST_BINS // 4
    if c.tid < n:
        fx.ptr_store(fx.Vector.filled(4, 0, fx.Int32), c.xi + (A["HIST"] + c.tid * 4))
    if c.tid == 0:
        fx.ptr_store(fx.Int32(0), c.xi + (A["SCR"] + _S_CUR))


@flyc.jit
def _wave_exchange(c, vals, ops, off):
    """CTA reductions of per-thread Int32 values (``ops``: fx.ReductionOp of each), in
    every thread as wave-uniform values: a wave reduction, the 16 wave results through
    LDS (``off``: 16 words a value), a second wave reduction (one LDS barrier)."""
    n = len(vals)
    ws = [
        fx.Int32(fx.coop.warp_reduce(vals[i], ops[i], width=LY.LANES)) for i in range(n)
    ]
    if c.lane == 0:
        for i in range_constexpr(n):
            fx.ptr_store(ws[i], c.xi + (off + i * WAVES + c.wave))
    c.barrier()
    out = []
    for i in range_constexpr(n):
        w = fx.ptr_load(c.xi + (off + i * WAVES + (c.lane & 15)))
        out.append(uniform(fx.coop.warp_reduce(w, ops[i], width=LY.LANES)))
    return out


@flyc.jit
def _hist_scan(c, hp, remain, off):
    """Wave 0 scans a 256-bin histogram from bin 0 up (bin 0 holds the largest keys) for
    the bin of the ``remain``-th key and stores (bin, keys still to take inside it, its
    size, total) at scratch ``off``. Two levels of 16: 16 lanes sum a group of 16 bins
    each, then the 16 bins of the group found."""
    xi, lane = c.xi, c.lane
    zero = fx.Int32(0)
    low = lane < 16
    g = lane & 15
    cnt16 = []
    for q in range_constexpr(4):
        v = fx.Vector(fx.ptr_load(xi + (hp + g * 16 + 4 * q), result_type=c.v4i))
        cnt16 += [v[e] for e in range(4)]
    gsum = low.select(_tree(cnt16, lambda a, b: a + b), zero)
    incl = _scan16(gsum)
    tot = read_lane_i32(incl, 15)
    above = incl - gsum
    hit = low & (above < remain) & (incl >= remain)
    gstar = fx.min(fx.Int32(fx.cttz(fx.Int32(rocdl.ballot(T.i32, hit)))), fx.Int32(15))
    run0 = read_lane_i32(above, gstar)
    cnt = low.select(fx.ptr_load(xi + (hp + gstar * 16 + g)), zero)
    incl2 = _scan16(cnt)
    run = run0 + incl2 - cnt
    hit2 = low & (run < remain) & (run + cnt >= remain)
    ln = fx.min(fx.Int32(fx.cttz(fx.Int32(rocdl.ballot(T.i32, hit2)))), fx.Int32(15))
    digit = gstar * 16 + ln
    nrem = remain - read_lane_i32(run, ln)
    bcnt = read_lane_i32(cnt, ln)
    if lane == 0:
        fx.ptr_store(
            fx.Vector.from_elements([digit, nrem, bcnt, tot], fx.Int32), xi + off
        )


@flyc.jit
def _finish(c, A, nbase, shift, nrem, bcnt, kmax):
    """Wave 0 finishes a bucket of at most ``FINISH`` keys whose dd the lanes collected
    at scratch ``_S_BK``: the ``nrem``-th smallest dd, found bit by bit with a ballot a
    bit (scalar work), then the equal keys to take. Stores (threshold key, equal keys to
    take, tie) at ``_S_FIN``."""
    xi, lane = c.xi, c.lane
    scr = A["SCR"]
    U = fx.Uint32
    zero, one = fx.Int32(0), fx.Int32(1)
    v = fx.ptr_load(xi + (scr + _S_BK + lane))
    rel = (lane < bcnt).select(
        v - nbase, fx.Int32(-1)
    )  # a lane without a key: past every bit
    res = zero
    b = shift - 1
    while b >= 0:
        cand = res | (one << b)
        below = fx.Int32(fx.ctpop(fx.Int32(rocdl.ballot(T.i32, U(rel) < U(cand)))))
        res = (below < nrem).select(cand, res)
        b = b - 1
    cgt = fx.Int32(fx.ctpop(fx.Int32(rocdl.ballot(T.i32, U(rel) < U(res)))))
    ceq = fx.Int32(fx.ctpop(fx.Int32(rocdl.ballot(T.i32, rel == res))))
    need = nrem - cgt
    if lane == 0:
        fx.ptr_store(
            fx.Vector.from_elements(
                [kmax - (nbase + res), need, (ceq > need).select(one, zero), zero],
                fx.Int32,
            ),
            xi + (scr + _S_FIN),
        )


@flyc.jit
def _radix_select(c, A, keys, topk, nthr):
    """Exact top-``topk`` of the CTA's items, ties at the threshold to the lowest scan
    order (thread, then item: the callers lay blocks out in that order).

    ``keys``: per-thread list of ordered int32 keys (``_okey``); an item that does not
    exist holds the smallest int32, which is no key. ``topk`` (wave-uniform) is at most
    the number of items and at most 512; ``nthr`` (wave-uniform): threads that hold an
    item. The histograms are zero (``_clear_hist``). Returns (selected mask: bit j =
    item j, the thread's first slot): a thread's selected items take consecutive slots
    in item order, the CTA's in thread order.

    1. A lower bound ``m`` with at least ``topk`` keys at or above it: the smallest
       thread maximum when ``nthr >= topk``, else the smallest key. ``M``: the largest.
       Keys at or below ``m`` never enter a histogram.
    2. MSD radix on ``dd = M - key`` (0 = the largest key), 8-bit digits, in a shared
       256-bin LDS histogram a pass that wave 0 scans (``_hist_scan``). The first pass
       is a window: all of ``(m, M]`` when it spans less than 2^26 key values (the bins
       then spread over the keys' actual range: a bin that most lanes hit costs an order
       of magnitude more), else the top 2^26 (8 binades of float keys; what lies below
       is a second window, only when the first holds fewer than ``topk`` keys). A pass
       that finds the bin of the ``topk``-th key refines inside it, until the bin holds
       exactly the keys still to take or is one key value. Fewer than ``topk`` keys
       above ``m``: the threshold is ``m`` itself.
    3. A tie at the threshold (more equal keys than slots left) ranks the equal ones
       (one CTA scan); one more scan gives the slots.
    """
    n = len(keys)
    xi, wave = c.xi, c.wave
    scr, hist = A["SCR"], A["HIST"]
    imin, imax = fx.Int32(_IMIN), fx.Int32(_IMAX)
    one, zero, ones = fx.Int32(1), fx.Int32(0), fx.Int32(-1)
    U = fx.Uint32
    MIN, MAX = fx.ReductionOp.MIN, fx.ReductionOp.MAX
    # ---- 1. the bound m and the maximum M
    tmax = _tree(keys, fx.max)
    bound, kmax = _wave_exchange(c, [tmax, tmax], [MIN, MAX], scr + _S_STAT)
    m = bound
    if nthr < topk:
        tmin = _tree([(k == imin).select(imax, k) for k in keys], fx.min)
        kmin = _wave_exchange(c, [tmin], [MIN], scr + _S_STAT2)
        m = kmin[0]
    _prof(c, 0)
    # ---- 2. radix on dd = M - key: the keys above m have dd in [0, dlim)
    dlim = kmax - m
    dd = [kmax - k for k in keys]
    hi = fx.Int32(31) - fx.Int32(fx.ctlz(dlim - 1))
    shift = fx.min(fx.max(hi - 7, zero), fx.Int32(WIN_BITS - 8))
    base = zero  # dd of the current window / bin
    active = (dlim != 0).select(one, zero)
    thr = m  # the threshold key
    need_eq = topk  # equal keys to take (tie mode)
    tie = one  # 1: keys > thr and the first need_eq equal ones; 0: every key >= thr
    remain = topk
    for p in range_constexpr(PASSES):
        if active != 0:
            hp = hist + p * HIST_BINS
            bq = fx.shrui(base, shift)
            dgs = []
            for j in range_constexpr(n):
                dg = fx.shrui(dd[j], shift) - bq
                inb = (U(dg) < 256) & (U(dd[j]) < U(dlim))
                if const_expr(p == 0):
                    dgs.append(
                        inb.select(dg, ones)
                    )  # the first window's digit of the item
                # (an LDS atomic costs the wave tens of ns even when no lane takes part)
                if fx.Int32(rocdl.ballot(T.i32, inb)) != 0:
                    if inb:
                        fx.atomic_add(xi + (hp + dg), one, syncscope="workgroup")
            c.barrier()
            _prof(c, 1 + 2 * p)
            if wave == 0:
                _hist_scan(c, hp, remain, scr + _S_PASS + p * 4)
            c.barrier()
            _prof(c, 2 + 2 * p)
            res = fx.Vector(
                fx.ptr_load(xi + (scr + _S_PASS + p * 4), result_type=c.v4i)
            )
            digit, nrem, bcnt, tot = (
                uniform(res[0]),
                uniform(res[1]),
                uniform(res[2]),
                uniform(res[3]),
            )
            found = tot >= remain
            exact = bcnt == nrem
            nbase = base + (digit << shift)  # the bin: dd in [nbase, nbase + 2^shift)
            width = one << shift
            room = dlim - nbase
            edge = nbase + (U(width) < U(room)).select(width, room)
            refine = found & (bcnt != nrem) & (shift != 0)
            more = (tot < remain) & (shift != 24) & (U(dlim) > U(WIN))
            # found: an exact bin is taken whole (every key with dd below its end), a bin of
            # one key value is the threshold (a tie). Not found in the last window: fewer
            # than topk keys above m, the threshold is m
            thr = found.select(exact.select(kmax - edge + 1, kmax - nbase), m)
            need_eq = found.select(nrem, remain - tot)
            tie = (found & exact).select(zero, one)
            active = (refine | more).select(one, zero)
            if const_expr(p == 0):
                if refine & (bcnt <= FINISH):
                    # a small bucket: its keys' dd -> LDS, one wave finishes (no more passes)
                    for j in range_constexpr(n):
                        inb = dgs[j] == digit
                        if fx.Int32(rocdl.ballot(T.i32, inb)) != 0:
                            if inb:
                                at = fx.atomic_add(
                                    xi + (scr + _S_CUR), one, syncscope="workgroup"
                                )
                                fx.ptr_store(
                                    dd[j],
                                    xi + (scr + _S_BK + (fx.Int32(at) & (FINISH - 1))),
                                )
                    c.barrier()
                    if wave == 0:
                        _finish(c, A, nbase, shift, nrem, bcnt, kmax)
                    c.barrier()
                    fin = fx.Vector(fx.ptr_load(xi + (scr + _S_FIN), result_type=c.v4i))
                    thr, need_eq, tie = (
                        uniform(fin[0]),
                        uniform(fin[1]),
                        uniform(fin[2]),
                    )
                    active = zero
                    refine = refine & (bcnt > FINISH)
            base = refine.select(nbase, more.select(fx.Int32(WIN), base))
            remain = found.select(nrem, remain - tot)
            shift = refine.select(fx.max(shift - 8, zero), fx.Int32(24))
    _prof(c, 13)
    # ---- 3. the selected mask and the slots
    mask = zero
    for j in range_constexpr(n):
        mask = mask | (keys[j] >= thr).select(fx.Int32(1 << j), zero)
    if tie != 0:
        eqm = zero
        for j in range_constexpr(n):
            eqm = eqm | (keys[j] == thr).select(fx.Int32(1 << j), zero)
        # the equal keys this thread may take: need_eq minus those of the threads before
        quota = need_eq - _excl_scan(c, fx.Int32(fx.ctpop(eqm)), scr + _S_EQ)
        keep = zero
        for j in range_constexpr(n):
            rank = fx.Int32(fx.ctpop(eqm & ((1 << j) - 1)))
            keep = keep | (rank < quota).select(fx.Int32(1 << j), zero)
        mask = mask & ((eqm ^ ones) | keep)
    _prof(c, 14)
    base_slot = _excl_scan(c, fx.Int32(fx.ctpop(mask)), scr + _S_SEL)
    _prof(c, 15)
    return mask, base_slot


def _slot_of(mask, base, j):
    """(item j is selected, its slot) from ``_radix_select``'s mask and first slot."""
    slot = base + fx.Int32(fx.ctpop(mask & ((1 << j) - 1))) if j else base
    return (mask & (1 << j)) != 0, slot


# ---------------------------------------------------------------- select
@flyc.jit
def _emit_all(c, sel, rtt, nb):
    """A row with at most 512 blocks takes every block: thread tid publishes block tid
    (four quarter-wave stores of 128 B a wave) and thread 0 the count."""
    loc = fx.Int32(bo.buffer_load(rtt, c.tid * 4, vec_width=1, dtype=T.i32))
    res = rsrc(sel)
    for q in range_constexpr(4):
        _put2_if(res, c.tid * 2, c.tid, loc, c.tag, ((c.lane >> 3) == q) & (c.tid < nb))
    _put_if(res, 2 * TOPK, nb, c.tag, c.tid == 0)


@flyc.jit
def _poll_ilog(c, res, word0, nok):
    """This thread's 16 logit pairs (8 x 16 B loads) once its first ``nok`` carry the
    tag. A tile's 16 pairs of a row leave the scoring wave in one 128 B store, so the
    wait first polls the tile's last valid pair alone (4 KB a CTA and round, not 64 KB)."""
    tag = c.tag
    has = nok > 0
    last = word0 + fx.max(nok - 1, fx.Int32(0)) * 2

    def load_one():
        return fx.Vector(
            bo.buffer_load(res, last, vec_width=2, dtype=T.i32, cache_modifier=CM_DEV)
        )

    _spin(load_one, lambda v: (v[1] != tag) & has)
    _prof(c, 11)

    def load_all():
        ws = []
        for q in range_constexpr(ITEMS // 2):
            v = fx.Vector(
                bo.buffer_load(
                    res, word0 + 4 * q, vec_width=4, dtype=T.i32, cache_modifier=CM_DEV
                )
            )
            ws += [v[e] for e in range(4)]
        return fx.Vector.from_elements(ws, fx.Int32)

    def pending(v):
        bad = (v[1] != tag) & has
        for j in range_constexpr(1, ITEMS):
            bad = bad | ((v[2 * j + 1] != tag) & (nok > j))
        return bad

    v = _spin(load_all, pending)
    return [v[2 * j] for j in range(ITEMS)]


@flyc.jit
def _select_seg(c, layer, A, t, sg, nb, nseg, rtt, sel):
    """Select task (row ``t``, segment ``sg``) of a row with more than 512 blocks.

    Thread tid holds the segment's blocks ``16 tid ..`` = one 64-token page, so the KV
    location of its block j is ``req_to_token[64 page] + 4 j`` (the page-aligned
    allocation SGLang's own compressed-key addressing relies on)."""
    tid, tag, xi = c.tid, c.tag, c.xi
    b0 = sg * SEG
    nbs = fx.min(nb - b0, fx.Int32(SEG))  # blocks of the segment
    blk0 = b0 + tid * ITEMS
    nok = fx.min(fx.max(nb - blk0, fx.Int32(0)), fx.Int32(ITEMS))  # ... of this thread
    loc0 = fx.Int32(
        bo.buffer_load(rtt, fx.min(blk0, nb - 1) * 4, vec_width=1, dtype=T.i32)
    )
    _clear_hist(c, A)
    _prof(c, 16)
    ilog = rsrc(c.mb(layer, "ilog") + fx.Int64(t) * (LY.MAX_BLOCKS * 8))
    bits = _poll_ilog(c, ilog, blk0 * 2, nok)
    c.stamp(TL_SEL_POLLED)
    single = nseg == 1
    if nseg != 1:
        # a candidate carries its logit: kept in LDS for the emit loop
        for q in range_constexpr(ITEMS // 4):
            fx.ptr_store(
                fx.Vector.from_elements(bits[4 * q : 4 * q + 4], fx.Int32),
                xi + (A["BITS"] + tid * ITEMS + 4 * q),
            )
    imin = fx.Int32(_IMIN)
    ok = _okeys(bits)
    keys = [(nok > j).select(ok[j], imin) for j in range(ITEMS)]
    # every block of a segment of at most 512 (the last of a longer row) is a candidate
    mask = (fx.Int32(1) << nok) - 1
    base = tid * ITEMS
    if nbs > TOPK:
        mask, base = _radix_select(c, A, keys, fx.Int32(TOPK), (nbs + (ITEMS - 1)) >> 4)
    # publish the selected blocks, a lane's next one a round (a store a round, not one an
    # item): one segment -> sel[t] (block, loc); more -> cand_bl (logit, block)
    cs = (t * LY.NSEG_MAX + sg) * TOPK
    out = single.select(sel, c.mb(layer, "cand_bl") + fx.Int64(cs) * 16)
    res = rsrc(uniform64(out))
    rem = mask
    slot = base
    while fx.Int32(rocdl.ballot(T.i32, rem != 0)) != 0:
        j = fx.Int32(fx.cttz(rem)) & (ITEMS - 1)
        blk = blk0 + j
        lg = fx.ptr_load(xi + (A["BITS"] + tid * ITEMS + j))
        a = single.select(blk, lg)
        b = single.select(loc0 + j * 4, blk)
        _put2_if(res, slot * 2, a, b, tag, rem != 0)
        rem = rem & (rem - 1)
        slot = slot + 1
    if single:
        _put_if(res, 2 * TOPK, fx.Int32(TOPK), tag, tid == 0)
    c.stamp(TL_SEL_DONE)


@flyc.jit
def _select_task(c, layer, A, geo, P, i):
    """Select task ``i`` of this CTA's die."""
    p0s, reqs, gf, nba, ntile, pfx, newb = geo
    t, sg = _sel_task(c, P, i)
    nb = _pick(P.nb, t)
    rtt = rsrc(uniform64(_rtt_base(c, _pick(reqs, t // c.L))))
    sel = c.mb(layer, "sel") + fx.Int64(t) * (LY.SEL_STRIDE * 8)
    if nb <= TOPK:
        _emit_all(c, sel, rtt, nb)
    if nb > TOPK:
        _select_seg(c, layer, A, t, sg, nb, _pick(P.nseg, t), rtt, sel)


@flyc.jit
def stage_qsa_select(c, layer, place=PLACE, end_barrier=True):
    """The exact top-512 blocks of every row, or its segments' candidates (module
    docstring)."""
    A = lds_words(c)
    geo = _geom(c)
    P = _plan(c, geo, place)
    if P.tasks & (P.q < P.nsel):
        # one task a CTA; more select tasks than task CTAs on the die: several rounds
        i = P.q
        while i < P.nsel:
            # (a loop-carried value: through readfirstlane, or LLVM takes what derives
            # from it for lane-varying and loops over the lanes' buffer descriptors)
            _select_task(c, layer, A, geo, P, uniform(i))
            i = i + P.cap
            c.barrier()


# ---------------------------------------------------------------- merge select
@flyc.jit
def stage_qsa_merge_select(c, layer, place=PLACE, end_barrier=True):
    """Rows with more than one segment: the segments' candidates -> ``sel[t]``."""
    A = lds_words(c)
    geo = _geom(c)
    p0s, reqs, gf, nba, ntile, pfx, newb = geo
    P = _plan(c, geo, place)
    S, L, NS = c.S, c.L, LY.NSEG_MAX
    tid, tag = c.tid, c.tag
    mq = (P.q - P.nsel) & (P.cap - 1)
    t = fx.min(mq * 2 + P.die, fx.Int32(S - 1))
    nb = _pick(P.nb, t)
    nseg = _pick(P.nseg, t)
    if P.tasks & (mq < P.nrow) & (nseg > 1):
        # candidates in (segment, slot) order: every segment but the last holds 512
        # (thread tid takes candidates [tid ntot / 512, (tid + 1) ntot / 512): at least
        # one each, so the thread maxima bound the selection; at most nseg)
        ntot = (nseg - 1) * TOPK + fx.min(nb - (nseg - 1) * SEG, fx.Int32(TOPK))
        v0 = (tid * ntot) >> 9
        v1 = ((tid + 1) * ntot) >> 9
        vs = [v0 + e for e in range(NS)]
        oks = [vs[e] < v1 for e in range(NS)]
        cb = c.mb(layer, "cand_bl") + fx.Int64(t) * (NS * TOPK * 16)
        _clear_hist(c, A)
        got = c.poll([(cb, vs[e] * 2, 2, oks[e]) for e in range(NS)], batch=NS)
        c.stamp(TL_MG_POLLED)
        # the winners' KV locations: loads issued now, back before the emit
        rtt = rsrc(uniform64(_rtt_base(c, _pick(reqs, t // L))))
        locs = [
            fx.Int32(bo.buffer_load(rtt, got[e][1] * 4, vec_width=1, dtype=T.i32))
            for e in range(NS)
        ]
        imin = fx.Int32(_IMIN)
        ok = _okeys([got[e][0] for e in range(NS)])
        keys = [oks[e].select(ok[e], imin) for e in range(NS)]
        mask, base = _radix_select(c, A, keys, fx.Int32(TOPK), fx.Int32(THREADS))
        res = rsrc(uniform64(c.mb(layer, "sel") + fx.Int64(t) * (LY.SEL_STRIDE * 8)))
        for e in range_constexpr(NS):
            if nseg > e:
                f, slot = _slot_of(mask, base, e)
                _put2_if(res, slot * 2, got[e][1], locs[e], tag, f)
        _put_if(res, 2 * TOPK, fx.Int32(TOPK), tag, tid == 0)
        c.stamp(TL_MG_DONE)
        if const_expr(end_barrier):
            c.barrier()


# ---------------------------------------------------------------- MTP capture
@flyc.jit
def stage_qsa_capture_mtp(c, layer, place=PLACE):
    """Draft extend: the selection of each request's last accepted row -> SGLang's
    shared draft indices (``QSAMTPSharedSparseIndices``: int32 [slots, 2051 + steps + 1]
    logical tokens, valid entries first, -1 after; captured sequence length a slot).

    Row ``n - 1`` of request r (n = its bonus-inclusive accept count, G_MTP_ACCEPT) at
    sequence length ``seq = p0 + n``: tokens ``4 b .. 4 b + 3`` of its selected blocks
    in ``sel`` order, then the uncompressed tail ``4 (seq // 4) .. seq - 1``, as
    SGLang's ``expand_qsa_block_indices``. Requests of pool slot 0 (padding) and accept
    counts outside 1..L are skipped."""
    R, L = c.R, c.L
    stride = c.key.mtp_index_stride
    assert stride >= 4 * TOPK + 3, (
        "stage_qsa_capture_mtp needs SGLang's shared index buffer"
    )
    tid = c.tid
    P = _plan(c, _geom(c), place)
    cq = (P.q - P.nsel - P.nrow - P.nreq) & (P.cap - 1)
    rr = (P.tasks & (cq < P.nreq)).select(cq * 2 + P.die, fx.Int32(R))
    r = fx.min(rr, fx.Int32(R - 1))
    req = uniform(fx.ptr_load(c.xi + (c.M.RQ_REQ + r)))
    p0 = uniform(fx.ptr_load(c.xi + (c.M.RQ_P0 + r)))
    if rr < R:
        n = uniform(
            bo.buffer_load(rsrc(c.gptr(LY.G_MTP_ACCEPT)), r, vec_width=1, dtype=T.i32)
        )
        if (req > 0) & (n > 0) & (n <= L):
            t = r * L + n - 1
            seq = p0 + n
            sel = c.mb(layer, "sel") + fx.Int64(t) * (LY.SEL_STRIDE * 8)
            nsel = uniform(c.poll([(sel, 2 * TOPK, 1)])[0][0])
            blk = c.poll([(sel, tid * 2, 1, tid < nsel)])[0][0]
            tail = (seq >> 2) << 2
            ri = rsrc(c.gptr(LY.G_MTP_INDICES) + fx.Int64(req) * (stride * 4))
            toks = []
            for j in range_constexpr(4):
                tl = ((tid == nsel) & (tail + j < seq)).select(tail + j, fx.Int32(-1))
                toks.append((tid < nsel).select(blk * 4 + j, tl))
            bo.buffer_store(fx.Vector.from_elements(toks, fx.Int32), ri, tid * 4)
            if tid < 3:
                tl = ((nsel == TOPK) & (tail + tid < seq)).select(
                    tail + tid, fx.Int32(-1)
                )
                bo.buffer_store(tl, ri, 4 * TOPK + tid)
            if tid == 0:
                bo.buffer_store(seq, rsrc(c.gptr(LY.G_MTP_CAPTURED_LEN)), req)
