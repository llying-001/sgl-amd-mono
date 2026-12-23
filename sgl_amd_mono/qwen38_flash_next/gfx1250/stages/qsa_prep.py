# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: B008, B023, E501, SIM102
"""QSA prep of the Qwen3.8-Flash-Next gfx1250 monokernel: ``stage_qsa_prep``.

Turns the QSA projection's output (``qp``: [S][13952] bf16 = 24 x (q 256 | gate 256),
k 2 x 256, v 2 x 256, index q 4 x 128, index k 128) into what the indexer and the sparse
attention read, and writes the new tokens' state as SGLang's verify step does. Row t =
request r = t // L, step j = t % L, at sequence position ``p0_r + j`` (``RQ_P0``) with
the RoPE positions the forward passes (``POS3``: MRoPE's three axes).

Every task is ONE wave: a row of 256 (128) values is 8 (4) consecutive elements a lane,
so the norm's sum is a wave reduction and the RoPE partner (element e <-> e + 32) is
lane ^ 4 (lane ^ 8). No LDS, no barrier, no wait on another wave of the CTA: a wave
issues the loads that do not depend on ``qp`` (norm weights, the RoPE table rows, the
older ring members), polls its own pairs of ``qp``, computes and publishes.

====================  =========================================================================
task (waves)          does
====================  =========================================================================
IQ(t, h)   4 S        index q head h of row t: Gemma norm (``q_layernorm``), RoPE -> ``qi``
CK(r)      R          request r: the raw index keys of its L rows -> the pending ring (slot
                      ``req * ring + pos % ring``) and their RoPE positions -> the position
                      ring (one buffer for all QSA layers); the group of 4 positions the
                      step completes (its last member is row ``3 - p0 % 4``): mean of the 4
                      raw keys (members before the batch from the ring, read before any
                      store) -> Gemma norm (``k_layernorm``) -> RoPE at the first member's
                      RoPE position -> ``cnew`` [r][0], then SGLang's compressed cache
Q(t, hq)   24 S       attention q head: Gemma norm (``q_norm``), RoPE -> ``q``
K(t, kvh)  2 S        attention k head: ``k_norm``, RoPE -> ``kvnew``, then K[out_cache_loc]
V(t, kvh)  2 S        v head: copy -> ``kvnew``, then V[out_cache_loc]
====================  =========================================================================

The index tasks come first in every wave's code and have CTAs of their own
(``PrepPlace``): ``qi`` and ``cnew`` are what the scoring stage waits for. A draft
decode that reuses the draft extend's selection runs no indexer (``index=False``), as
SGLang: no ring store and no compression.

Arithmetic: what SGLang's kernels compute on gfx1250, operation for operation (read off
their compiled code and confirmed bit for bit; ``test/kernels/qwen38_gfx1250/s6/ref.py``
is the model; fp32, ``bf`` = round to bf16 nearest even, ``rsq`` = ``v_rsq_f32``):

* Gemma norm ``bf((x * rsq(ss / n + 1e-6)) * (1 + w))``; ``ss`` sums the (exact) squares
  in the order of SGLang's kernel of that row: index rows as ``qsa_indexer.cuh``
  (sequential sums of 8, the xor butterfly over the 16), attention rows as the Triton
  ``tl.sum`` of ``fused_qk_gemma_rmsnorm_with_gate`` (pairs; the butterfly inside each
  16-lane row of a warp; the two rows; the four warps);
* RoPE of dims 0..63, pair i = (e, e + 32) at the position of the pair's MRoPE axis
  (interleaved sections [11, 11, 10]), cos / sin from SGLang's fp32 table (``G_COS``:
  ``rotary_emb.cos_sin_cache`` [positions][64], read in place). Attention rows
  (Triton): ``bf(fma(x1, c, -(x2 s)))``, ``bf(fma(x2, c, x1 s))``. Index rows (hipcc):
  c, s rounded to bf16, ``bf(fma(x1, c, -bf(x2 s)))``, ``bf(fma(x2, c, bf(x1 s)))``;
* compressed key: ``bf((((k0 + k1) + k2) + k3) * 0.25)``, index norm, index RoPE.

State writes (what SGLang's ``qsa_index_q_norm_rope_store`` / ``qsa_index_k_compress_store``
/ ``store_kvcache`` write for the same rows): ring and position slots of the L rows, the
compressed slot ``req_to_token[req][pos] // 4`` of the completing row, K / V at
``out_cache_loc``. SGLang's graph also makes every row that completes no group write
compressed slot 0 (its dump); the kernel leaves slot 0 alone. A pad request (pool slot
0, ``seq_lens`` 1, loc 0) is computed like any other: its rows land in the dump slots
(ring rows [0, ring), compressed slot 0); its K / V are not stored (SGLang's
``store_cache`` skips the reserved KV slot 0, and so does the kernel).

An FP8 KV cache (``key.kv_fp8``) gets the bytes of SGLang's ``_fp8_store_kv``: the bf16 K / V
cast to E4M3 (nearest even, no scale; past the FP8 range a NaN of the value's sign, as torch's
cast). SGLang's attention reads this step's tokens back from the cache, so ``kvnew`` carries
the values of the stored codes. The index keys stay bf16.
"""

from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import (
    CM_DEV,
    bf2_f32,
    fp8_pack4,
    hw_rsq,
    rsrc,
    sload64,
    uniform,
    uniform64,
    xshfl,
)
from sgl_amd_mono.common.plan import kernel_sources

from .. import layout as LY
from ..base import fp8_bf16x8
from ..config import EPS

SOURCES = kernel_sources(__name__)

# ---------------------------------------------------------------- geometry (plain Python)
QH, KVH, HD = 24, 2, 256  # attention q heads, KV heads, head dim
IH, ID = 4, 128  # index q heads, index head dim
ROT = 64  # rotated dims of a head (partial rotary 0.25 of 256)
HALF = ROT // 2
RATIO = 4  # tokens a compressed index key
QP_PAIRS = LY.QP_ROWS // 2  # pairs a row of ``qp``
IK_PAIR0 = (LY.QP_IDX_OFF + IH * ID) // 2  # first pair of a row's raw index key
ROW_SLOTS = 32  # wave slots of a row's attention tasks: 24 q, 2 k, 2 v, 4 idle
A_PER, I_PER = HD // 32, ID // 32  # elements a lane: 8 (attention rows), 4 (index rows)

# The RoPE pair arithmetic of SGLang's kernels on gfx1250 (module docstring): (cos / sin
# rounded to bf16 first, "fma": fma(x1, c, -(x2 s)) / fma(x2, c, x1 s); "fmar": the
# same with the second product rounded to bf16, i.e. a bf16 multiply)
ATTN_ROPE = (False, "fma")
INDEX_ROPE = (True, "fmar")


# test hook points (``stage_qsa_prep(..., hook=)``: a timing build's callback; unused in a
# launch): a task's inputs have arrived / its outputs are issued
HK_IQ_IN, HK_IQ_OUT, HK_CK_IN, HK_CK_OUT, HK_Q_IN, HK_Q_OUT = range(6)


class PrepPlace(NamedTuple):
    """Where the prep tasks run (a tuning knob of the launch program; results do not
    depend on it). Host mirrors: ``index_task_cta``, ``row_task_cta``.

    * index task k (IQ(t, h): k = 4 t + h; CK(r): k = 4 S + r): wave ``k % idx_wpc`` of
      the CTA with task index ``k // idx_wpc`` of (``idx_base``, ``idx_mode``);
    * row t's q / k / v tasks: two CTAs on die ``t % 2``, die-local slots
      ``qkv_base + 2 (t // 2)`` and ``+ 1`` (wave slot u = 16 x CTA + wave: q head u < 24,
      k head u - 24, v head u - 26): where the row's attention tasks read them
      (``stages/qsa_attn.py`` keeps a row on die t % 2).
    """

    idx_base: int = 192
    idx_mode: str = "die"
    idx_wpc: int = 4
    qkv_base: int = 32


PLACE = PrepPlace()


def index_tasks(S: int, R: int, index: bool = True) -> int:
    return IH * S + R if index else 0


def index_task_cta(k: int, place: PrepPlace = PLACE):
    """(CTA, wave) of index task k."""
    return LY.task_cta(
        k // place.idx_wpc, place.idx_base, place.idx_mode
    ), k % place.idx_wpc


def row_task_cta(t: int, u: int, place: PrepPlace = PLACE):
    """(CTA, wave) of wave slot u (< 28) of row t's q / k / v tasks."""
    kc = 2 * (2 * (t // 2) + u // 16) + t % 2
    return LY.task_cta(kc, place.qkv_base, "spread"), u % 16


def check_place(place: PrepPlace, S: int, R: int, index: bool = True):
    """The two task families must not share a CTA (a wave runs one task)."""
    assert place.idx_wpc in (1, 2, 4, 8, 16), place
    n = index_tasks(S, R, index)
    assert (
        -(-n // place.idx_wpc) <= LY.GRID
        and place.qkv_base + 2 * ((S + 1) // 2) <= LY.DIE_CTAS
    ), (place, S)
    a = {index_task_cta(k, place)[0] for k in range(n)}
    b = {row_task_cta(t, u, place)[0] for t in range(S) for u in (0, 16)}
    assert not (a & b), (
        f"QSA prep: index and q/k/v tasks share CTAs {sorted(a & b)} ({place}, S={S})"
    )


# ---------------------------------------------------------------- traced helpers
def _xor(v, m):
    """Lane ``lane ^ m``'s value of an Int32 (m a power of two below 32): one DPP op inside
    a 16-lane row (``row_xmask``), the half exchange for 16."""
    if m == 16:
        return xshfl(v, 16)
    return fx.Int32(update_dpp_i32(v, v, 0x160 | m, 0xF, 0xF, False))


def _xorf(v, m):
    return _xor(v.bitcast(fx.Int32), m).bitcast(fx.Float32)


def _floats(words):
    """Packed bf16 pair words -> their fp32 values, in element order."""
    out = []
    for w in words:
        lo, hi = bf2_f32(w)
        out += [lo, hi]
    return out


def _bf_words(vals):
    """fp32 values -> bf16 pair words (nearest even), two values a word."""
    v = (
        fx.Vector.from_elements(list(vals), fx.Float32)
        .to(fx.BFloat16)
        .bitcast(fx.Int32)
    )
    return [v[i] for i in range(len(vals) // 2)]


def _bf(vals):
    """fp32 values rounded to bf16 (nearest even), as fp32."""
    return _floats(_bf_words(vals))


def _rope_axis(i):
    """(pair i reads axis 1, pair i reads axis 2) of the interleaved MRoPE sections
    [11, 11, 10]: axis 1 for i % 3 == 1, axis 2 for i % 3 == 2 and i < 30, else axis 0."""
    m3 = i % 3
    return m3 == 1, (m3 == 2) & (i < 3 * 10)


def _row_pos(c, t):
    """The three RoPE positions of row t (wave-uniform), from the launch tables."""
    return [uniform(fx.ptr_load(c.xi + (c.M.POS3 + a * c.S + t))) for a in range(3)]


def _cos_sin(c, pos, per):
    """(cos, sin) of this lane's ``per`` rotary pairs at positions ``pos`` (one a MRoPE
    axis), from SGLang's fp32 table [positions][cos 32 | sin 32]: lane l holds elements
    ``per l ..``, rotated pairs i = (per l) % 32 + j. Lanes whose elements are not
    rotated load the same rows (unused)."""
    r_cos = rsrc(c.gptr(LY.G_COS))
    i0 = (c.lane * per) % HALF
    cs, sn = [], []
    for j in range(per):
        i = i0 + j
        a1, a2 = _rope_axis(i)
        p = a1.select(pos[1], a2.select(pos[2], pos[0]))
        cs.append(
            fx.Float32(bo.buffer_load(r_cos, p * ROT + i, vec_width=1, dtype=T.f32))
        )
        sn.append(
            fx.Float32(
                bo.buffer_load(r_cos, p * ROT + HALF + i, vec_width=1, dtype=T.f32)
            )
        )
    return cs, sn


def _norm_w(w_addr, lane, per):
    """``1 + w`` of this lane's ``per`` elements of a bf16 Gemma norm weight."""
    v = fx.Vector(
        bo.buffer_load(rsrc(w_addr), lane * (per // 2), vec_width=per // 2, dtype=T.i32)
    )
    return [fx.Float32(1.0) + x for x in _floats([v[i] for i in range(per // 2)])]


def _ssq_index(c, xs):
    """Sum of the squares of a row of 128 (4 a lane) in SGLang's ``qsa_gemma_norm_row``
    order: group g = lanes (2 g, 2 g + 1) sums its 8 squares one after another, then the
    xor butterfly (8, 4, 2, 1) over the 16 groups. Squares of bf16 values are exact."""
    sq = [x * x for x in xs]
    e = ((sq[0] + sq[1]) + sq[2]) + sq[3]  # a group's first four (even lanes)
    s = _xorf(e, 1)
    for q in sq:  # odd lanes: the group's sum
        s = s + q
    for off in (16, 8, 4, 2):  # odd lanes pair with odd lanes
        s = s + _xorf(s, off)
    return ((c.lane & 1) != 0).select(s, _xorf(s, 1))


def _ssq_attn(c, xs):
    """Sum of the squares of a row of 256 (8 a lane) in the order of SGLang's Triton
    ``tl.sum`` (32 lanes x 4 warps, 2 elements a lane: a warp is 8 of our lanes, one of
    its 16-lane rows 4 of them): the two squares of a Triton lane; the xor butterfly
    (8, 4, 2, 1) inside a row = our lanes ^ 2, ^ 1, then inside a lane; the warp's two
    rows (^ 4); the warps' butterfly (2, 1) = ^ 16, ^ 8."""
    sq = [x * x for x in xs]
    u = [sq[2 * i] + sq[2 * i + 1] for i in range(A_PER // 2)]
    for off in (2, 1):
        u = [a + _xorf(a, off) for a in u]
    s = (u[0] + u[2]) + (u[1] + u[3])
    for off in (4, 16, 8):
        s = s + _xorf(s, off)
    return s


def _gemma(xs, wp1, ss, n):
    """``(x * rsq(ss / n + eps)) * (1 + w)`` of this lane's elements (not yet rounded)."""
    nf = hw_rsq(ss * (1.0 / n) + EPS)
    return [(x * nf) * w for x, w in zip(xs, wp1)]


def _rope(c, words, cs, sn, per, kind):
    """RoPE of this lane's elements. ``words``: the row's bf16 pair words after the norm;
    returns the row's final words (lanes past dim 63 keep theirs). The partner of a
    rotated element is lane ^ (lanes with rotated elements / 2); a lane of the first half
    computes x1 c - x2 s, of the second x2 c + x1 s: ``fma(own, c, -+ other s)``.
    ``kind`` = (cos / sin rounded to bf16, "fma" | "fmar")."""
    cs16, arith = kind
    nrot = ROT // per
    if cs16:
        cs, sn = _bf(cs), _bf(sn)
    own = _floats(words)
    oth = _floats([_xor(w, nrot // 2) for w in words])
    first = c.lane < nrot // 2
    t = [oth[j] * sn[j] for j in range(per)]
    if arith == "fmar":
        t = _bf(t)
    else:
        assert arith == "fma", arith
    rot = _bf_words(
        [fmath.fma(own[j], cs[j], first.select(-t[j], t[j])) for j in range(per)]
    )
    return [(c.lane < nrot).select(rot[i], words[i]) for i in range(per // 2)]


def _hook(c, hook, k):
    if hook is not None:
        hook(c, k)


def _put_words(c, mbx, pair0, words):
    for i in range(len(words)):
        c.put(mbx, pair0 + i, words[i])


def _sload32(addr):
    """The wave-uniform int32 at device address ``addr``, which nobody writes during the
    launch (a scalar load: it does not wait on the vector loads in flight)."""
    p = llvm.inttoptr(ir.Type.parse("!llvm.ptr<4>"), uniform64(addr).ir_value())
    return fx.Int32(llvm.load(T.i32, p, alignment=4, invariant=True))


def _loc(c, t):
    """``out_cache_loc[t]`` (int64, wave-uniform; a scalar load)."""
    return sload64(c.gptr(LY.G_LOC) + fx.Int64(t) * 8)


def _fp8_like_torch(w0, w1):
    """Four bf16 (two pair words) -> their E4M3 codes (a word) as torch and SGLang's store cast
    them: nearest even, a NaN of the value's sign past the FP8 range (|x| > 464), for inf and
    for NaN. The convert codes a NaN of either sign 0xFF, so the signs are the values' own."""
    code = fp8_pack4(*_floats([w0, w1]))
    sign = ((w0 >> 8) & 0x80) | ((w0 >> 16) & 0x8000)
    sign = sign | ((w1 << 8) & 0x800000) | (w1 & fx.Int32(-0x80000000))
    return (code & 0x7F7F7F7F) | sign


def _kv_cast(c, words):
    """This lane's 8 elements of a K / V row (bf16 pair words) -> (the words the KV cache
    stores, the cached values as bf16 pair words): an FP8 cache holds SGLang's cast of them."""
    if not c.key.kv_fp8:
        return words, words
    codes = [_fp8_like_torch(*words[i : i + 2]) for i in range(0, len(words), 2)]
    kept = fp8_bf16x8(*codes).bitcast(fx.Int32)
    return codes, [kept[i] for i in range(len(words))]


def _kv_store(c, layer, slot, t, kvh, words):
    """This lane's words of the KV row (pool ``slot``) of row t, head kvh: a 64-bit base
    (the pool may be past 4 GiB). As SGLang's ``store_cache``, a row whose
    ``out_cache_loc`` is 0 (the reserved padding slot: a graph's pad rows) is not
    stored."""
    loc = _loc(c, t)
    nb = LY.kv_bytes(c.key)
    base = c.ptr(layer, slot) + loc * (KVH * HD * nb) + fx.Int64(kvh * (HD * nb))
    bo.buffer_store(
        fx.Vector.from_elements(list(words), fx.Int32),
        c.rsrc_if(base, loc != fx.Int64(0), HD * nb),
        c.lane * len(words),
    )


# ---------------------------------------------------------------- attention q / k / v
def _attn_row(c, layer, t, pair0, w_addr, hook=None):
    """The final bf16 pair words (4 a lane) of an attention row of 256: elements ``2
    pair0 ..`` of row t of ``qp``, Gemma norm with the weight at ``w_addr``, RoPE."""
    cs, sn = _cos_sin(c, _row_pos(c, t), A_PER)
    wp1 = _norm_w(w_addr, c.lane, A_PER)
    qp = c.mb(layer, "qp")
    at = t * QP_PAIRS + pair0 + c.lane * 4
    got = c.poll([(qp, at, 2), (qp, at + 2, 2)])
    _hook(c, hook, HK_Q_IN)
    xs = _floats(got[0] + got[1])
    y = _bf_words(_gemma(xs, wp1, _ssq_attn(c, xs), HD))
    return _rope(c, y, cs, sn, A_PER, ATTN_ROPE)


def _q_task(c, layer, t, h, hook):
    words = _attn_row(c, layer, t, h * HD, c.ptr(layer, LY.P_QNORM), hook)
    _put_words(c, c.mb(layer, "q"), (t * QH + h) * (HD // 2) + c.lane * 4, words)
    _hook(c, hook, HK_Q_OUT)


def _k_task(c, layer, t, kvh):
    words = _attn_row(
        c,
        layer,
        t,
        LY.QP_K_OFF // 2 + kvh * (HD // 2),
        c.ptr(layer, LY.P_KNORM),
    )
    stored, words = _kv_cast(c, words)
    _put_words(
        c, c.mb(layer, "kvnew"), t * (KVH * HD) + kvh * (HD // 2) + c.lane * 4, words
    )
    _kv_store(c, layer, LY.P_KBUF, t, kvh, stored)


def _v_task(c, layer, t, kvh):
    qp = c.mb(layer, "qp")
    at = t * QP_PAIRS + LY.QP_V_OFF // 2 + kvh * (HD // 2) + c.lane * 4
    got = c.poll([(qp, at, 2), (qp, at + 2, 2)])
    stored, words = _kv_cast(c, got[0] + got[1])
    _put_words(
        c,
        c.mb(layer, "kvnew"),
        t * (KVH * HD) + (KVH + kvh) * (HD // 2) + c.lane * 4,
        words,
    )
    _kv_store(c, layer, LY.P_VBUF, t, kvh, stored)


# ---------------------------------------------------------------- indexer
def _index_q_task(c, layer, t, h, hook):
    cs, sn = _cos_sin(c, _row_pos(c, t), I_PER)
    wp1 = _norm_w(c.ptr(layer, LY.P_IQNORM), c.lane, I_PER)
    at = t * QP_PAIRS + LY.QP_IDX_OFF // 2 + h * (ID // 2) + c.lane * 2
    got = c.poll([(c.mb(layer, "qp"), at, 2)])
    _hook(c, hook, HK_IQ_IN)
    xs = _floats(got[0])
    y = _bf_words(_gemma(xs, wp1, _ssq_index(c, xs), ID))
    words = _rope(c, y, cs, sn, I_PER, INDEX_ROPE)
    _put_words(c, c.mb(layer, "qi"), (t * IH + h) * (ID // 2) + c.lane * 2, words)
    _hook(c, hook, HK_IQ_OUT)


def _pick(vals, sel):
    """``vals[sel]`` of a Python list (``sel`` wave-uniform); ``None`` entries are never
    selected."""
    out = None
    for k, v in enumerate(vals):
        if v is None:
            continue
        out = v if out is None else (sel == k).select(v, out)
    return out


def _rp_on(c, layer):
    """Whether this layer stores the rows' RoPE positions (Int32 0 / 1). A ring of at
    most L + 2 slots (SGLang's 4-slot ring): a row's position lands in the pending
    group's start slot, which the step's later QSA layers still read, so only the layer
    the host marks (``P_RP_STORE``) stores them. The 8-slot ring: every layer."""
    if c.key.ring <= c.L + 2:
        return (c.ptr(layer, LY.P_RP_STORE) != fx.Int64(0)).select(
            fx.Int32(1), fx.Int32(0)
        )
    return fx.Int32(1)


@flyc.jit
def _ring_stores(c, layer, r, req, p0, kw):
    """The raw index keys ``kw`` [L][2 words] of request r's rows -> the pending ring, and
    the rows' RoPE positions -> the position ring (int64 [slots][3])."""
    L, ring = c.L, c.key.ring
    r_ring = rsrc(c.ptr(layer, LY.P_RING))
    r_rp = rsrc(c.gptr(LY.G_ROPEPOS))
    rp_on = _rp_on(c, layer)
    for j in range_constexpr(L):
        slot = req * ring + ((p0 + j) & (ring - 1))
        bo.buffer_store(
            fx.Vector.from_elements(kw[j], fx.Int32),
            r_ring,
            slot * (ID // 2) + c.lane * 2,
        )
        pv = fx.ptr_load(c.xi + (c.M.POS3 + fx.min(c.lane, 2) * c.S + (r * L + j)))
        if (c.lane < 3) & (rp_on != 0):
            bo.buffer_store(
                fx.Vector.from_elements([pv, pv >> 31], fx.Int32),
                r_rp,
                (slot * 3 + c.lane) * 2,
            )


def _group_sum(kf, old, nr, L):
    """The four raw keys of the group a request completes, summed oldest first (this
    lane's elements): member g is position p0 - nr + g, ``nr`` = p0 % 4 of them before
    the batch (``old[d]``: position p0 - d, from the ring; ``kf[j]``: row j)."""
    acc = None
    for g in range(RATIO):
        cand = [
            old[n - g] if n > g else (kf[g - n] if g - n < L else None)
            for n in range(RATIO)
        ]
        m = [
            _pick([cd[e] if cd is not None else None for cd in cand], nr)
            for e in range(I_PER)
        ]
        acc = m if acc is None else [acc[e] + m[e] for e in range(I_PER)]
    return acc


def _compress(c, layer, r, hook):
    """Request r's index keys: (the compressed key's words, the rows' raw key words, the
    request's pool slot, first position, completing row)."""
    L, ring, lane = c.L, c.key.ring, c.lane
    p0 = uniform(fx.ptr_load(c.xi + (c.M.RQ_P0 + r)))
    req = uniform(fx.ptr_load(c.xi + (c.M.RQ_REQ + r)))
    tok0 = r * L
    nr = p0 & (RATIO - 1)  # members of the completing group before the batch
    jend = (RATIO - 1) - nr  # the row that completes it
    # ---- what does not depend on qp. First the group's RoPE position (the RoPE table
    # rows hang on it): the first member's, from the position ring when it is before the
    # batch. Ring loads are device scope (other waves store other slots in this launch).
    gslot = req * ring + ((p0 - nr) & (ring - 1))
    r_rp = rsrc(c.gptr(LY.G_ROPEPOS))
    gpos = []
    for a in range(3):
        pr = uniform(
            bo.buffer_load(
                r_rp,
                (gslot * 3 + a) * 2,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        pb = uniform(fx.ptr_load(c.xi + (c.M.POS3 + a * c.S + tok0)))
        gpos.append((nr == 0).select(pb, pr))
    cs, sn = _cos_sin(c, gpos, I_PER)
    # the older members (position p0 - d) and the norm weight
    r_ring = rsrc(c.ptr(layer, LY.P_RING))
    old = [None]
    for d in range(1, RATIO):
        slot = req * ring + ((p0 - d) & (ring - 1))
        v = fx.Vector(
            bo.buffer_load(
                r_ring,
                slot * (ID // 2) + lane * 2,
                vec_width=2,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        old.append(_floats([v[0], v[1]]))
    wp1 = _norm_w(c.ptr(layer, LY.P_IKNORM), lane, I_PER)
    # ---- the rows' raw index keys
    qp = c.mb(layer, "qp")
    kw = c.poll(
        [(qp, (tok0 + j) * QP_PAIRS + IK_PAIR0 + lane * 2, 2) for j in range(L)]
    )
    _hook(c, hook, HK_CK_IN)
    mean = _bf([a * 0.25 for a in _group_sum([_floats(w) for w in kw], old, nr, L)])
    y = _bf_words(_gemma(mean, wp1, _ssq_index(c, mean), ID))
    return _rope(c, y, cs, sn, I_PER, INDEX_ROPE), kw, req, p0, jend


@flyc.jit
def _compress_task(c, layer, r, hook):
    words, kw, req, p0, jend = _compress(c, layer, r, hook)
    if jend < c.L:  # the step completes a group of this request
        _put_words(
            c,
            c.mb(layer, "cnew"),
            r * (LY.cnew_slots(c.L) * (ID // 2)) + c.lane * 2,
            words,
        )
        if const_expr(hook is not None):
            hook(c, HK_CK_OUT)
        # SGLang's slot of the group: the completing row's KV slot // 4 (from
        # req_to_token: a scalar load, after the hand-off); a pad request's is the dump
        last_loc = _sload32(
            c.gptr(LY.G_RTT)
            + fx.Int64(req) * (c.key.rtt_stride * 4)
            + fx.Int64(p0 + jend) * 4
        )
        cslot = (req == 0).select(fx.Int32(0), last_loc >> 2)
        # a 64-bit base: the compressed cache of a large pool is past 4 GiB
        bo.buffer_store(
            fx.Vector.from_elements(words, fx.Int32),
            rsrc(c.ptr(layer, LY.P_COMP) + fx.Int64(cslot) * (ID * 2)),
            c.lane * 2,
        )
    _ring_stores(c, layer, r, req, p0, kw)


# ---------------------------------------------------------------- the stage
@flyc.jit
def stage_qsa_prep(c, layer, place=PLACE, index=True, hook=None):
    """The QSA prep of ``layer`` (module docstring). Inputs: ``qp``; the launch tables
    (``c.load_tables()``: POS3, RQ_P0, RQ_REQ); ``G_COS`` SGLang's fp32 RoPE table;
    ``G_LOC``, ``G_RTT``, ``G_ROPEPOS``; the layer's ``P_QNORM`` / ``P_KNORM`` /
    ``P_IQNORM`` / ``P_IKNORM`` (SGLang's bf16 Gemma weights), ``P_KBUF`` / ``P_VBUF`` /
    ``P_RING`` / ``P_COMP``. Outputs: ``qi``, ``cnew`` (slot 0 of a request: the group
    it completed), ``q``, ``kvnew`` and the pools. ``index=False``: no indexer (a draft
    decode that reuses the draft extend's selection). ``hook(c, k)``: a test's callback
    at the ``HK_*`` points (a timing build's stamps)."""
    S, R = c.S, c.R
    check_place(place, S, R, index)
    wave = c.wave
    if const_expr(index):
        n_iq = IH * S
        k = c.placed(place.idx_base, place.idx_mode) * place.idx_wpc + wave
        mine = wave < place.idx_wpc
        if mine & (k < n_iq):
            _index_q_task(c, layer, k >> 2, k & (IH - 1), hook)
        if mine & (k >= n_iq) & (k < n_iq + R):
            _compress_task(c, layer, k - n_iq, hook)
    kc = c.placed(place.qkv_base, "spread")
    i = kc >> 1  # the CTA's index on its die
    t = 2 * (i >> 1) + (kc & 1)
    u = (i & 1) * 16 + wave
    live = t < S
    if live & (u < QH):
        _q_task(c, layer, t, u, hook)
    if live & (u >= QH) & (u < QH + KVH):
        _k_task(c, layer, t, u - QH)
    if live & (u >= QH + KVH) & (u < QH + 2 * KVH):
        _v_task(c, layer, t, u - (QH + KVH))
