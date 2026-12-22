# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: B008, B023, E501, SIM102
"""The PLE block of the Qwen3.8-Flash-Next gfx1250 monokernel (layer index 1: the
start of verify launch 1, before that layer's attention-side mixer).

What SGLang computes (``srt/models/qwen4_exp.py`` ``Qwen4ExpPLELayer.forward``, target
verify with ``SGLANG_ENABLE_QWEN4_PLE_FUSION``; ``kernels/ops/elementwise/
qwen4_gate.py``, ``kernels/ops/mamba/qwen4_short_conv.py``), row t = request r = t // L,
draft position j = t % L, branch b of the 4 residual streams, bf(x) = x rounded to bf16::

    key[t]  = key_proj(emb[t])  bf16 [4][2560]      val[t] = value_proj(emb[t])  bf16 [2560]
    kn[t,b] = bf(key * rsqrt(mean_2560(key^2) + eps) * (1 + norm_key))     (per branch)
    qn[t,b] = bf(h   * rsqrt(mean_2560(h^2)   + eps) * (1 + norm_query))   h = the streams after layer 0
    g       = bf(bf(sum_c bf(kn * qn)) * 2560^-0.5)
    act     = bf(sigmoid(bf(bf(sqrt(bf(max(|g|, 1e-6)))) * sign(g))))
    gv[t,b] = bf(act * val[t])
    gvn     = bf(gv * rsqrt(mean_2560(gv^2) + eps) * (1 + norm_conv))
    seq_r   = [state[slot_r][c][0..8], gvn[r,0][c] .. gvn[r,L-1][c]]       (channel c of 10240)
    cv      = bf(sum_i w[c][i] * seq[j + 3 i])      the dilated depthwise conv (torch's: the 4
              taps in fp32, one rounding)
    out     = bf(gv + bf(cv * sigmoid(cv)))        (0 for an invalid request)
    h'      = bf(h + out)
    intermediate_conv_state[r][j][c][0..8] = seq[j + 1 .. j + 9]           (0 for an invalid request)

A request is valid when its state slot is not 0 and one of its ``out_cache_loc`` is not
0 (``_prepare_ple_batch``). The committed state ``short_conv_state[slot]`` is not
written.

``stage_ple_proj(c, layer)``
    [key; value] = [key_proj; value_proj] @ emb: 800 row tiles of two bf16 weights
    (65.5 MB: the block is bound by this stream), with the S rows of the global
    ``emb`` (launch 0's prelude) as WMMA columns. One round of 3 - 4 tiles a CTA, a
    wave = a fourth of the K of one tile (40 ``b128`` in flight). The weights are
    SGLang's row-major params in place (regular loads: each of the two loads of a K
    step touches the 16 rows' cache lines, the second touch joins the first) or
    tile-packed copies (``ProjTune.packed``: 512 contiguous bytes an instruction,
    the device's rate). The rows of emb are issued before the weights (loads return
    in issue order), and from the weights' issue to the WMMAs nothing waits for
    them: no lane condition (a change of the EXEC mask waits until the loads in
    flight are accepted), the weights' registers kept. The tile -> CTA map is by
    die: die d (128 CTAs) computes the key tiles of branches d and d + 2 and value
    tiles [80 d, 80 d + 80). Output: mailbox ``ple_kv`` bf16 [S][10240 key | 2560
    value].

``stage_ple_apply(c, layer, src)``
    Two task kinds, every one of a branch on the die of that branch's key tiles (die
    b % 2), so the only cross-die hand-off is half of the value tiles:

    * reducer (t, b): die b % 2, die slot ``RED_Q0 + t + S (b // 2)`` (4 S CTAs, on
      slots that hold 3 tiles of the projection, not 4). Waves 0..7 x 32 lanes x 10
      elements of the 2560. ONE poll for the lane's key and value pairs, then the
      three reductions (key and h sums of squares; the gate dot; the gated value's
      sum of squares; wave sums through LDS) -> ``act[t, b]`` and ``rc[t, b] =
      rsqrt(mean(gv^2) + eps)``, published as two f32 pairs (the private region
      ``PLE_SC``); the other 8 waves only meet them at the three LDS barriers.
      (``red="late4"``: 4 waves, one a SIMD, the value pairs issued early and
      waited for after the key reductions: written, not yet run on a GPU);
    * channels: every CTA owns 40 channels of one branch (branch ``die + 2 (slot //
      64)``, channels ``40 (slot % 64) ..``). Wave w = token t (two rounds at S = 32;
      a wave without a token skips the work), lanes 0..19 = the channel pairs. A lane
      issues its loads first (conv weight, norm_conv weight, the request's committed
      window, h, ``out_cache_loc``), then ONE poll for the token's two scalars and
      its value pair; gvn of its pair goes to LDS (the other tokens of the request
      need it: one LDS barrier), then the conv, the output, the window after the
      token (36 contiguous bytes a lane -> verify scratch) and h'.

    Outputs: mailbox ``ple_h`` bf16 [S][10240] (the source of layer 1's mixer) and
    ``ple_ssq`` f32 [S][4][64] (sum of squares of h' over the CTA's 40 channels);
    ``intermediate_conv_state`` rows r < R, positions j < L only.

``src`` is the residual-stream source of the block (``base``'s ``(kind, addr, ...)``):
in launch 1 the global ``h_in``. Pointers (the layer's row): P_PLE_W key_proj.weight bf16
[10240, 2560], P_PLE_WV value_proj.weight bf16 [2560, 2560] (both SGLang's params, in
place, or their ``pack_bf16_tiles`` copies), P_PLE_NK / NQ / NC the three norm weights bf16 [10240], P_PLE_CW conv1d.weight
bf16 [10240, 4], P_PLE_STATE bf16 [slots, 10240, 9], P_PLE_ISTATE bf16 [rows][L][10240,
9] with row stride ``key.ple_ist_row``; global row: G_PLE_EMB bf16 [S, 2560], G_LOC.
"""

from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from sgl_amd_mono.common.sync import _spin

from .. import layout as LY
from ..base import (
    CM_DEV,
    CM_NT,
    THREADS,
    WAVES,
    act_gemm,
    bf2_f32,
    bf16_pair,
    bf16_round,
    emit_bf_rows,
    fresh,
    h_words,
    pin,
    rsrc,
    sigmoid,
    stage_bf16,
    uniform,
)
from ..config import EPS, HC, HC_DIM, HIDDEN
from .prelude import membar

__all__ = [
    "P_PLE_WV",
    "ProjTune",
    "PLE_APPLY_POINT",
    "PLE_CPOLL_POINT",
    "PLE_ENTER",
    "PLE_ISSUED_POINT",
    "PLE_MMA_POINT",
    "PLE_PROJ_POINT",
    "PLE_RED_POINT",
    "PLE_RPOLL_POINT",
    "PLE_SC",
    "PLE_STAGED_POINT",
    "pack_bf16_tiles",
    "ple_proj_part",
    "ple_tile_cta",
    "stage_ple_apply",
    "stage_ple_proj",
]

# value_proj.weight of the PLE layer's pointer row. gfx950 packed [key; value] into one
# tile-ordered copy at P_PLE_W; gfx1250 reads SGLang's two params in place. The layout
# module owns the slot number; until it names it, slot 39 (what B2's packing fills)
P_PLE_WV = getattr(LY, "P_PLE_WV", 39)
# the reducers' (act, rc) pairs: f32 pairs 2 (4 t + b), + 1 of the layer's ``ilog``
# region, which a GDN layer (the PLE layer is one) never uses
PLE_SC = "ilog"
KEY_RG = HC_DIM // 16  # 640 key row tiles: 160 a branch
VAL_RG = HIDDEN // 16  # 160 value row tiles
BR_RG = HIDDEN // 16  # key tiles a branch
DIE_RG = 2 * BR_RG + VAL_RG // 2  # 400 tiles a die
PROJ_NTI = -(-DIE_RG // LY.DIE_CTAS)  # 4 tile slots a CTA
PROJ_KS = 4  # waves that split a tile's K: 4 tiles at once, one round
PROJ_STEPS = HIDDEN // 32 // PROJ_KS  # 20 WMMA steps = 40 b128 a wave
ROW_PAIRS = LY.PLE_ROWS // 2  # pairs a ``ple_kv`` row
RED_Q0 = DIE_RG - (PROJ_NTI - 1) * LY.DIE_CTAS  # 16: the die slots below hold 4 tiles
RED_WAVES = 8  # waves of a reducer CTA that work
RED_PAIRS = HIDDEN // 2 // (RED_WAVES * LY.LANES)  # 5 pairs (10 elements) a lane
EMB_NO = HIDDEN // 8  # 16-byte items (8 elements) of an emb row
EMB_HOLD = 8  # emb items a thread keeps in flight across the weights' issue
CH = LY.PLE_CH_PER_CTA  # 40 channels a CTA
CP = CH // 2  # 20 channel pairs: lanes 0..19
SLEN = LY.PLE_STATE_LEN  # 9
GATE_SCALE = HIDDEN**-0.5
# timeline stamps of a stamping build: the block is entered, the projection's pairs are
# issued, the CTA's reducer is done, its ple_h pairs are issued; inside the projection:
# emb is staged, the WMMAs are done (the epilogue starts)
PLE_ENTER, PLE_PROJ_POINT, PLE_RED_POINT, PLE_APPLY_POINT = 3, 4, 5, 6
PLE_STAGED_POINT, PLE_MMA_POINT, PLE_ISSUED_POINT = 7, 8, 9
# inside the apply stage: a reducer's poll is done (reducer CTAs), a channel wave's
# poll is done (every CTA)
PLE_RPOLL_POINT, PLE_CPOLL_POINT = 10, 11
assert LY.PLE_RG == KEY_RG + VAL_RG and LY.PLE_PARTS * CH == HIDDEN and HC == 4
assert 2 * LY.PLE_PARTS == LY.DIE_CTAS and CH % 4 == 0 and CP <= LY.LANES
assert EMB_NO % LY.LANES == 0 and 0 < RED_Q0 and RED_Q0 + 2 * LY.MAX_T <= LY.DIE_CTAS


def ple_tile_cta(rg: int) -> int:
    """The CTA that computes row tile ``rg`` of [key_proj; value_proj] (host mirror of
    the projection's map)."""
    if rg < KEY_RG:
        b, i = divmod(rg, BR_RG)
        die, j = b % 2, (b // 2) * BR_RG + i
    else:
        die, i = divmod(rg - KEY_RG, VAL_RG // 2)
        j = 2 * BR_RG + i
    return LY.slot_cta(die * LY.DIE_CTAS + j % LY.DIE_CTAS)


def _proj_rg_of(c):
    """``i -> row tile`` of this CTA's tile slot i: entry ``slot + 128 i`` of its die's
    list [key tiles of branch die | of branch die + 2 | value tiles 80 die ..]."""
    q = c.dslot & (LY.DIE_CTAS - 1)
    die = c.die

    def rg_of(i):
        j = q + i * LY.DIE_CTAS
        rg = (j < BR_RG).select(j, (j < 2 * BR_RG).select(j + BR_RG, j + 2 * BR_RG))
        rg = rg + die * (j < 2 * BR_RG).select(fx.Int32(BR_RG), fx.Int32(VAL_RG // 2))
        return (j < DIE_RG).select(rg, LY.PLE_RG + i)

    return rg_of


def _issue_emb(c, addr, ii):
    """The loads of rounds ``ii`` of the global ``emb`` rows at ``addr``: item q = the
    8 elements 8 (q % 320) .. of row q // 320 -> [(round, 4 words)]."""
    r = rsrc(addr)
    out = []
    for i in ii:
        q = fx.min(c.tid + i * THREADS, c.S * EMB_NO - 1)
        out.append((i, fx.Vector(bo.buffer_load(r, q * 4, vec_width=4, dtype=T.i32))))
    return out


@flyc.jit
def _store_emb(c, loaded, act):
    """Row items -> the LDS bf16 rows [S][2560] at ``act`` (the WMMA B operand). A
    round's 32 items of a wave lie inside one row, so a round is skipped by a
    wave-uniform branch: a lane condition would change the EXEC mask, which waits
    (``s_wait_xcnt``) until the weight loads in flight are accepted."""
    stride = LY.act_stride(HIDDEN)
    ps = fresh(c.tid0)  # the items' addresses are not kept from the issue to here
    for k in range_constexpr(len(loaded)):
        i, w = loaded[k]
        if c.wave + i * WAVES < c.S * (EMB_NO // LY.LANES):
            q = ps + i * THREADS
            fx.ptr_store(w, c.xi + (act + (q // EMB_NO) * stride + (q % EMB_NO) * 4))


def ple_proj_part(c, first, count, k, nk, nti=None):
    """``(nti, rg_of)`` of a part of the projection: row tiles [first, first + count)
    dealt over ``nk`` CTAs, this CTA being number ``k`` of them (wave-uniform; a CTA
    with k outside [0, nk) takes none). For a launch that runs the projection in pieces on the
    CTAs its stages leave idle (``stage_ple_proj(..., part=)``)."""
    nti = -(-count // nk) if nti is None else nti

    def rg_of(i):
        rg = first + k + i * nk
        return ((k >= 0) & (k < nk) & (rg < first + count)).select(rg, LY.PLE_RG + i)

    return nti, rg_of


class ProjTune(NamedTuple):
    """Build-time choices of the projection. ``packed``: P_PLE_W / P_PLE_WV point at
    tile-packed copies (``pack_bf16_tiles``: every load instruction reads 512
    contiguous bytes; the projection then streams at the device's rate) instead of
    SGLang's row-major params (where the two loads of a K step each touch the 16
    rows' cache lines: 0.4 of that rate nontemporal, 0.65 - 0.75 with regular loads,
    where the second touch can join the first).

    ``impl``: "tile" / "kpart" = the two shapes of this module's GEMM
    (``_proj_gemm``; default "tile"), "driver" = B1's ``act_gemm``. ``cm``: the
    weight loads' cache policy (default: nontemporal for packed, regular for
    row-major). Measured variants: ``window`` (K steps of weights a wave keeps in
    flight; 0 = all: fewer is slower), ``clamp`` (WMMA columns >= S read row S - 1
    instead of their own, unwritten LDS row), ``dry`` (no weight traffic),
    ``marks`` (the timeline marks inside the projection of a stamping build)."""

    packed: bool = False
    impl: str = "tile"
    cm: int = -1  # -1: by the layout
    window: int = 0
    clamp: bool = False
    dry: bool = False
    marks: bool = True

    def resolved(self):
        return self._replace(
            cm=self.cm if self.cm >= 0 else (CM_NT if self.packed else 0)
        )


def pack_bf16_tiles(w):
    """Host side: a row-major bf16 weight [N, K] (N % 16 == 0, K % 32 == 0) as tile-
    packed bytes: tile T (rows 16 T ..), K step s (K 32 s ..), load j (0 / 1), lane
    (m, h) -> the 16 bytes of row 16 T + m at K 32 s + 16 h + 8 j. A wave's load
    instruction then reads 512 contiguous bytes (``ProjTune.packed``)."""
    n, k = w.shape
    v = (
        w.contiguous().view(w.dtype).reshape(n // 16, 16, k // 32, 2, 2, 8)
    )  # T m s h j e
    return v.permute(0, 2, 4, 3, 1, 5).contiguous().reshape(-1)  # T s j h m e


def _bf16x16(lo, hi):
    """Two <4 x i32> -> the <16 x bf16> WMMA operand."""
    return fx.Vector.from_elements(
        [lo[e] for e in range(4)] + [hi[e] for e in range(4)], fx.Int32
    ).bitcast(fx.BFloat16)


def _wmma(a, b, acc):
    return fx.Vector(
        rocdl.wmma_f32_16x16x32_bf16_(
            T.vec(LY.ACC, T.f32), as_ir_value(a), as_ir_value(b), as_ir_value(acc)
        )
    )


def _tile_ks(nti):
    """Waves that split the K of a tile slot in the "tile" shape (a whole number of
    WMMA steps each, at most 48 ``b128`` in flight), or 0."""
    ks = WAVES // nti
    steps = HIDDEN // 32
    while ks > 1 and steps % ks:
        ks -= 1
    return ks if 2 * (steps // ks) <= 48 else 0


def _proj_gemm(c, layer, stage, nti, rg_of, tune):
    """The projection's own GEMM over the CTA's ``nti`` tile slots (one exchange slot
    a (tile, column tile)). Two shapes: "tile" = a wave holds one K part of ONE tile
    slot (``ks`` waves a tile: 20 steps a wave at 4 tiles; long runs along the rows,
    4 partials a row to sum); "kpart" = a wave holds K part ``wave`` of EVERY tile
    slot (5 steps of each: the B operand of a step is loaded once for all the tiles,
    16 partials a row). Every load is issued before the staging and the weights'
    registers are kept (``_keep``), so the staging runs under the stream; WMMA
    columns without a row read their own unwritten LDS rows."""
    S, nct = c.S, c.NCT
    assert nti * nct * LY.RED_SLOT <= c.M.W0, "one exchange slot a (tile, column tile)"
    ACT, stride = c.M.ACT, LY.act_stride(HIDDEN)
    tile_shape = tune.impl == "tile"
    ks = _tile_ks(nti) if tile_shape else WAVES
    assert ks > 0, nti
    steps = HIDDEN // 32 // ks
    # the tile slots of this wave and its first K step
    if tile_shape:
        slots = [c.wave // ks]  # traced: waves past the last slot hold nothing
        k0 = (c.wave % ks) * steps
    else:
        slots = list(range(nti))
        k0 = c.wave * steps
    key_addr, val_addr = c.ptr(layer, LY.P_PLE_W), c.ptr(layer, P_PLE_WV)
    tiles = []
    for i in slots:
        rg = rg_of(i)
        live = (rg < LY.PLE_RG) & (i < nti) if tile_shape else rg < LY.PLE_RG
        lo = rg < KEY_RG
        nbytes = lo.select(
            fx.Int32(KEY_RG * 16 * HIDDEN * 2), fx.Int32(VAL_RG * 16 * HIDDEN * 2)
        )
        if tune.dry:
            nbytes = fx.Int32(0)
        rw = rsrc(
            lo.select(key_addr, val_addr), fx.Int64(live.select(nbytes, fx.Int32(0)))
        )
        rl = live.select(lo.select(rg, rg - KEY_RG), fx.Int32(0))
        if tune.packed:
            base = fresh((rl * (HIDDEN // 32) + k0) * 256 + c.lane * 4) & 0x1FFFFFFF
        else:
            base = (
                fresh((rl * 16 + c.m) * (HIDDEN // 2) + c.h * 8 + k0 * 16) & 0x1FFFFFFF
            )
        tiles.append((rw, base))
    wstep, woff = (256, 128) if tune.packed else (16, 4)

    def issue(s):
        """This wave's K step s of its tiles: [(lo4, hi4)]."""
        out = []
        for rw, base in tiles:
            word = base + s * wstep
            out.append(
                (
                    fx.Vector(
                        bo.buffer_load(
                            rw, word, vec_width=4, dtype=T.i32, cache_modifier=tune.cm
                        )
                    ),
                    fx.Vector(
                        bo.buffer_load(
                            rw,
                            word + woff,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=tune.cm,
                        )
                    ),
                )
            )
        return out

    win = steps if tune.window <= 0 else min(tune.window, steps)
    held = {s: issue(s) for s in range(win)}
    membar()
    if tune.marks:
        c.stamp(PLE_ISSUED_POINT)
    stage()
    _keep(c, tiles)
    nt = len(tiles)
    acc = c.zero_acc(nt * nct)
    for s in range(steps):
        ws = held.pop(s)
        for ct in range(nct):
            row = c.tcol(ct) if tune.clamp else c.m + 16 * ct
            w0 = ACT + row * stride + (k0 + s) * 16 + c.h * 8
            bv = _bf16x16(
                fx.Vector(fx.ptr_load(c.xi + w0, result_type=c.v4i)),
                fx.Vector(fx.ptr_load(c.xi + (w0 + 4), result_type=c.v4i)),
            )
            for i in range(nt):
                acc[i * nct + ct] = _wmma(_bf16x16(*ws[i]), bv, acc[i * nct + ct])
        if s + win < steps:
            pin(acc)
            held[s + win] = issue(s + win)
    # the accumulators -> the exchange slot of their tile: [wave][lane][8] f32
    for i in range(nt):
        for ct in range(nct):
            fx.ptr_store(
                acc[i * nct + ct],
                c.red
                + (((slots[i] * nct + ct) * WAVES + c.wave) * LY.LANES + c.lane)
                * LY.ACC,
            )
    c.barrier()
    if tune.marks:
        c.stamp(PLE_MMA_POINT)
    _proj_emit(c, c.mb(layer, "ple_kv"), nti, rg_of, ks if tile_shape else 0)


@flyc.jit
def _keep(c, tiles):
    """A use that never runs (behind a wave-uniform branch) of the weights' descriptors
    and address registers: they are not redefined while the loads are in flight (a
    redefinition waits, with ``s_wait_xcnt``, until the loads are accepted: under the
    stream most of their flight), so the staging in front of the WMMAs runs under
    the stream."""
    if uniform(fresh(c.tid0)) < 0:
        vs = []
        for i in range_constexpr(len(tiles)):
            rw, base = tiles[i]
            vs.append(
                fx.Vector(bo.buffer_load(rw, base, vec_width=4, dtype=T.i32))[
                    0
                ].bitcast(fx.Float32)
            )
        pin(vs)


@flyc.jit
def _proj_emit(c, kvmb, nti, rg_of, ks):
    """Thread (tile slot i, row t, row pair p): the waves' partials of weight rows
    2 p, 2 p + 1 of the tile for row t, in K order -> the bf16 pair of ``ple_kv``.
    ``ks``: the tile's waves are [i ks, i ks + ks) ("tile" shape), or 0: all 16.
    8 S threads a tile: the first ``nti S / 4`` waves, the others skip."""
    S, nct = c.S, c.NCT
    npair = nti * 8 * S
    for q0 in range_constexpr(0, npair, THREADS):
        if c.wave * LY.LANES + q0 < npair:
            q = fx.min(c.tid + q0, npair - 1)
            ok = c.tid + q0 < npair
            i = q // (8 * S)
            t = (q % (8 * S)) // 8
            p = q % 8
            rg = rg_of(i)
            w0 = i * ks if ks else 0
            nw = ks if ks else WAVES
            v0 = c.red_rows(w0, nw, 2 * p, t, i, nct)
            v1 = c.red_rows(w0, nw, 2 * p + 1, t, i, nct)
            if ok & (rg < LY.PLE_RG):
                c.put_bf(kvmb, t * ROW_PAIRS + rg * 8 + p, v0, v1)


def stage_ple_proj(c, layer, emb=None, part=None, tune=None):
    """ple_kv[t] = [key_proj; value_proj] @ emb[t] (bf16 pairs), all rows.

    ``emb``: ("global", addr) = a plain bf16 buffer [S, 2560] written by an earlier
    launch (default: G_PLE_EMB, launch 0's prelude), or ("mb", addr) = a mailbox of
    this launch (``stage_prelude(emb_mb=)``). ``part``: ``ple_proj_part(...)``, the
    tile slots this call computes (default: all 800 tiles by die, module docstring).
    ``tune``: ``ProjTune`` (measured variants)."""
    assert c.plan[layer] == "gdn", "the PLE layer is a GDN layer"
    tune = (ProjTune() if tune is None else tune).resolved()
    c.stamp(PLE_ENTER)
    ACT = c.M.ACT
    emb = ("global", c.gptr(LY.G_PLE_EMB)) if emb is None else emb
    nti, rg_of = (PROJ_NTI, _proj_rg_of(c)) if part is None else part
    if emb[0] == "global":
        # loads return in issue order: the rows of emb are issued before the weights
        # (up to EMB_HOLD rounds stay in flight across the weights' issue, more are
        # stored first), so the staging does not wait for the weights
        ni = -(-c.S * EMB_NO // THREADS)
        pre = max(ni - EMB_HOLD, 0)
        for i0 in range(0, pre, EMB_HOLD):
            _store_emb(
                c, _issue_emb(c, emb[1], list(range(i0, min(i0 + EMB_HOLD, pre)))), ACT
            )
        held = _issue_emb(c, emb[1], list(range(pre, ni)))
        membar()

        def stage():
            _store_emb(c, held, ACT)
            c.barrier()
            if tune.marks:
                c.stamp(PLE_STAGED_POINT)

    else:
        assert emb[0] == "mb", emb[0]

        def stage():
            # small poll batches: the weights' 160 VGPRs are in flight
            stage_bf16(c, emb, HIDDEN, ACT, LY.act_stride(HIDDEN), batch=4)
            if tune.marks:
                c.stamp(PLE_STAGED_POINT)

    # this module's GEMM keeps one exchange slot a (tile, column tile): S <= 16 at 4
    # tiles; past that (and for "driver") B1's act_gemm, in rounds
    own = tune.impl in ("tile", "kpart") and nti * c.NCT * LY.RED_SLOT <= c.M.W0
    if own and (tune.impl == "kpart" or _tile_ks(nti) > 0):
        _proj_gemm(c, layer, stage, nti, rg_of, tune)
    else:
        assert not (tune.packed or tune.dry), (
            "the driver reads SGLang's params in place"
        )
        emit_rows = emit_bf_rows(c, c.mb(layer, "ple_kv"), ROW_PAIRS)

        def emit(e):
            if tune.marks:
                c.stamp(PLE_MMA_POINT)
            emit_rows(e)

        act_gemm(
            c,
            stage,
            [(c.ptr(layer, LY.P_PLE_W), KEY_RG), (c.ptr(layer, P_PLE_WV), VAL_RG)],
            nti,
            rg_of,
            emit,
            K=HIDDEN,
            ks=PROJ_KS,
            act=(ACT, LY.act_stride(HIDDEN)),
            cm=tune.cm,
            depth=PROJ_STEPS if tune.window <= 0 else tune.window,
        )
    c.stamp(PLE_PROJ_POINT)


def _rstd(tot):
    """rsqrt(mean_2560 + eps) of a sum of squares."""
    return fx.Float32(1.0) / fmath.sqrt(tot / float(HIDDEN) + EPS)


def _h_run(c, src, t, word, n):
    """``n`` (even) bf16 pair words from pair ``word`` of row t of the residual source
    -> [2 n f32]: plain loads for a global source, a poll for a mailbox."""
    kind, addr = src[0], src[1]
    if kind == "global":
        return _bfq_n(rsrc(addr), t * (HC_DIM // 2) + word, n)
    if kind == "mb":
        got = c.poll(
            [(addr, t * (HC_DIM // 2) + word + 2 * i, 2) for i in range(n // 2)]
        )
        ws = [w for g in got for w in g]
    else:
        ws = h_words(c, src, t, [word + i for i in range(n)])
    out = []
    for w in ws:
        out += list(bf2_f32(w))
    return out


def _kv_pairs(c, kv, pair, n):
    """``n`` consecutive pairs' value words from ``pair`` of the ``ple_kv`` source
    ``kv``: ("mb", addr) = this launch's mailbox (polled), ("done", addr) = pairs an
    earlier launch wrote (read as they are, device scope)."""
    if kv[0] == "mb":
        specs = [(kv[1], pair + 2 * i, 2) for i in range(n // 2)]
        if n % 2:
            specs.append((kv[1], pair + n - 1, 1))
        return [w for g in c.poll(specs) for w in g]
    assert kv[0] == "done", kv[0]
    r = rsrc(kv[1])
    out, i = [], 0
    while i < n:
        k = 2 if n - i >= 2 else 1
        v = bo.buffer_load(
            r, (pair + i) * 2, vec_width=2 * k, dtype=T.i32, cache_modifier=CM_DEV
        )
        out += [fx.Vector(v)[2 * e] for e in range(k)]
        i += k
    return out


def _kv_run(c, kv, pair, n):
    """``n`` consecutive bf16 pairs from ``pair`` of the ``ple_kv`` source -> [2 n f32]."""
    out = []
    for w in _kv_pairs(c, kv, pair, n):
        out += list(bf2_f32(w))
    return out


def _kv_runs(c, kv, runs):
    """``runs`` = [(first pair, n pairs)] of the ``ple_kv`` source -> [[2 n f32]], all
    of them in ONE poll (a second poll would cost another round trip of its loads)."""
    if kv[0] != "mb":
        return [_kv_run(c, kv, pair, n) for pair, n in runs]
    specs, cuts = [], []
    for pair, n in runs:
        k0 = len(specs)
        specs += [(kv[1], pair + 2 * i, 2) for i in range(n // 2)]
        if n % 2:
            specs.append((kv[1], pair + n - 1, 1))
        cuts.append((k0, len(specs)))
    got = c.poll(specs)
    out = []
    for k0, k1 in cuts:
        vals = []
        for g in got[k0:k1]:
            for w in g:
                vals += list(bf2_f32(w))
        out.append(vals)
    return out


def _sum_waves(c, at):
    """The RED_WAVES waves' partials at LDS ``at``, summed in wave order."""
    tot = None
    for i in range(RED_WAVES // 4):
        v = fx.Vector(fx.ptr_load(c.xs + (at + 4 * i), result_type=c.v4f))
        for e in range(4):
            tot = v[e] if tot is None else tot + v[e]
    return tot


@flyc.jit
def _ple_reduce(c, layer, src, kv, u):
    """Reducer task ``u`` of this die: (t, b) = (u % S, die + 2 (u // S)) -> the pairs
    (act[t, b], rc[t, b]) of ``PLE_SC``. Waves 0..7 take 10 elements a lane (a wave
    runs at its own pace: the path of a wave is what counts); the other waves only
    meet them at the three LDS barriers."""
    S = c.S
    RB = c.M.OUTS  # LDS: the waves' partials, [sum][wave]
    if c.wave < RED_WAVES:
        t = u % S
        b = c.die + 2 * (u // S)
        sc = c.mb(layer, PLE_SC)
        p0 = b * (HIDDEN // 2) + (c.wave * LY.LANES + c.lane) * RED_PAIRS
        n = 2 * RED_PAIRS
        one = fx.Float32(1.0)
        # loads that wait on nobody first: h and the two norm weights of the branch
        hv = _h_run(c, src, t, p0, RED_PAIRS)
        wk = _bfq_n(rsrc(c.ptr(layer, LY.P_PLE_NK)), p0, RED_PAIRS)
        wq = _bfq_n(rsrc(c.ptr(layer, LY.P_PLE_NQ)), p0, RED_PAIRS)
        # one poll for what the projection gives: the lane's key pairs (this die's
        # tiles) and its value pairs (both dies')
        key, val = _kv_runs(
            c,
            kv,
            [
                (t * ROW_PAIRS + p0, RED_PAIRS),
                (t * ROW_PAIRS + HC_DIM // 2 + (p0 - b * (HIDDEN // 2)), RED_PAIRS),
            ],
        )
        c.stamp(PLE_RPOLL_POINT)
        # ---- reduction 1: the sums of squares of key and h over the branch
        sk = key[0] * key[0]
        sh = hv[0] * hv[0]
        for e in range_constexpr(1, n):
            sk = fmath.fma(key[e], key[e], sk)
            sh = fmath.fma(hv[e], hv[e], sh)
        wsk, wsh = c.wave_sum(sk), c.wave_sum(sh)
        if c.lane == 0:
            fx.ptr_store(wsk, c.xs + (RB + c.wave))
            fx.ptr_store(wsh, c.xs + (RB + RED_WAVES + c.wave))
        c.barrier()
        rk = _rstd(_sum_waves(c, RB))
        rq = _rstd(_sum_waves(c, RB + RED_WAVES))
        # ---- reduction 2: the gate dot of the normalized key and query
        pr = fx.Float32(0.0)
        for e in range_constexpr(n):
            kn = bf16_round(key[e] * rk * (one + wk[e]))
            qn = bf16_round(hv[e] * rq * (one + wq[e]))
            pr = pr + bf16_round(kn * qn)
        wpr = c.wave_sum(pr)
        if c.lane == 0:
            fx.ptr_store(wpr, c.xs + (RB + 2 * RED_WAVES + c.wave))
        c.barrier()
        g = bf16_round(bf16_round(_sum_waves(c, RB + 2 * RED_WAVES)) * GATE_SCALE)
        mag = bf16_round(fx.max(fx.max(g, -g), fx.Float32(1.0e-6)))
        root = bf16_round(fmath.sqrt(mag))
        sgn = (g > 0.0).select(one, (g < 0.0).select(-one, fx.Float32(0.0)))
        act = bf16_round(sigmoid(bf16_round(root * sgn)))
        # ---- reduction 3: the gated value's sum of squares
        gv0 = bf16_round(act * val[0])
        sv = gv0 * gv0
        for e in range_constexpr(1, n):
            gv = bf16_round(act * val[e])
            sv = fmath.fma(gv, gv, sv)
        wsv = c.wave_sum(sv)
        if c.lane == 0:
            fx.ptr_store(wsv, c.xs + (RB + 3 * RED_WAVES + c.wave))
        c.barrier()
        rc = _rstd(_sum_waves(c, RB + 3 * RED_WAVES))
        if c.tid == 0:
            c.put(sc, (t * HC + b) * 2, act, split=False)
            c.put(sc, (t * HC + b) * 2 + 1, rc, split=False)
    else:
        c.barrier()
        c.barrier()
        c.barrier()


def _kv_late(c, kv, pair, n):
    """``n`` consecutive bf16 pairs from ``pair`` of the ``ple_kv`` source, issued NOW
    and waited for when the returned function is called (-> [2 n f32]): pairs that
    are not needed at once, and that arrive while the caller works (the other die's
    tiles come later than this die's), cost no poll round trip of their own."""
    if kv[0] != "mb":
        vals = _kv_run(c, kv, pair, n)
        return lambda: vals
    addr, tag = kv[1], c.tag
    specs = [(pair + 2 * i, 2) for i in range(n // 2)]
    if n % 2:
        specs.append((pair + n - 1, 1))

    def load_all():
        words = []
        for i0, k in specs:
            w = fx.Vector(
                bo.buffer_load(
                    rsrc(addr),
                    fx.Int32(i0) * 2,
                    vec_width=2 * k,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            words += [w[e] for e in range(2 * k)]
        return fx.Vector.from_elements(words, fx.Int32)

    def pending(v):
        bad = None
        for q in range_constexpr(n):
            bq = v[2 * q + 1] != tag
            bad = bq if bad is None else (bad | bq)
        return bad

    first = load_all()

    def finish():
        v = _spin(load_all, pending, first=first)
        out = []
        for q in range(n):
            out += list(bf2_f32(v[2 * q]))
        return out

    return finish


def _sum_waves_n(c, at, nw):
    """The ``nw`` waves' partials at LDS ``at``, summed in wave order."""
    tot = None
    for i in range(nw // 4):
        v = fx.Vector(fx.ptr_load(c.xs + (at + 4 * i), result_type=c.v4f))
        for e in range(4):
            tot = v[e] if tot is None else tot + v[e]
    return tot


@flyc.jit
def _ple_reduce_late(c, layer, src, kv, u, nw):
    """``_ple_reduce`` with the value pairs issued early and waited for after the key
    reductions (the other die's value tiles arrive after this die's key
    tiles), on waves 0..nw-1 (2560 / (32 nw) elements a lane; nw = 4: one wave a
    SIMD; every working wave repeats the scalar math). NOT YET RUN ON A GPU."""
    S = c.S
    RB = c.M.OUTS  # LDS: the waves' partials, [sum][wave]
    npair = HIDDEN // 2 // (nw * LY.LANES)  # bf16 pairs a lane
    if c.wave < nw:
        t = u % S
        b = c.die + 2 * (u // S)
        sc = c.mb(layer, PLE_SC)
        p0 = b * (HIDDEN // 2) + (c.wave * LY.LANES + c.lane) * npair
        n = 2 * npair
        one = fx.Float32(1.0)
        # loads that wait on nobody first: h and the two norm weights of the branch
        hv = _h_run(c, src, t, p0, npair)
        wk = _bfq_n(rsrc(c.ptr(layer, LY.P_PLE_NK)), p0, npair)
        wq = _bfq_n(rsrc(c.ptr(layer, LY.P_PLE_NQ)), p0, npair)
        # the lane's key pairs: this die's tiles (a same-die hand-off)
        key = _kv_run(c, kv, t * ROW_PAIRS + p0, npair)
        # its value pairs (both dies' tiles) are needed after the two key reductions:
        # issued now, waited for there
        val_of = _kv_late(
            c, kv, t * ROW_PAIRS + HC_DIM // 2 + (p0 - b * (HIDDEN // 2)), npair
        )
        c.stamp(PLE_RPOLL_POINT)
        # ---- reduction 1: the sums of squares of key and h over the branch
        sk = key[0] * key[0]
        sh = hv[0] * hv[0]
        for e in range_constexpr(1, n):
            sk = fmath.fma(key[e], key[e], sk)
            sh = fmath.fma(hv[e], hv[e], sh)
        wsk, wsh = c.wave_sum(sk), c.wave_sum(sh)
        if c.lane == 0:
            fx.ptr_store(wsk, c.xs + (RB + c.wave))
            fx.ptr_store(wsh, c.xs + (RB + nw + c.wave))
        c.barrier()
        rk = _rstd(_sum_waves_n(c, RB, nw))
        rq = _rstd(_sum_waves_n(c, RB + nw, nw))
        # ---- reduction 2: the gate dot of the normalized key and query
        pr = fx.Float32(0.0)
        for e in range_constexpr(n):
            kn = bf16_round(key[e] * rk * (one + wk[e]))
            qn = bf16_round(hv[e] * rq * (one + wq[e]))
            pr = pr + bf16_round(kn * qn)
        wpr = c.wave_sum(pr)
        if c.lane == 0:
            fx.ptr_store(wpr, c.xs + (RB + 2 * nw + c.wave))
        c.barrier()
        g = bf16_round(bf16_round(_sum_waves_n(c, RB + 2 * nw, nw)) * GATE_SCALE)
        mag = bf16_round(fx.max(fx.max(g, -g), fx.Float32(1.0e-6)))
        root = bf16_round(fmath.sqrt(mag))
        sgn = (g > 0.0).select(one, (g < 0.0).select(-one, fx.Float32(0.0)))
        act = bf16_round(sigmoid(bf16_round(root * sgn)))
        # ---- reduction 3: the gated value's sum of squares
        val = val_of()
        gv0 = bf16_round(act * val[0])
        sv = gv0 * gv0
        for e in range_constexpr(1, n):
            gv = bf16_round(act * val[e])
            sv = fmath.fma(gv, gv, sv)
        wsv = c.wave_sum(sv)
        if c.lane == 0:
            fx.ptr_store(wsv, c.xs + (RB + 3 * nw + c.wave))
        c.barrier()
        rc = _rstd(_sum_waves_n(c, RB + 3 * nw, nw))
        if c.tid == 0:
            c.put(sc, (t * HC + b) * 2, act, split=False)
            c.put(sc, (t * HC + b) * 2 + 1, rc, split=False)
    else:
        c.barrier()
        c.barrier()
        c.barrier()


def _h_pair(c, src, t, word, live, ok):
    """(f32, f32) of bf16 pair ``word`` of row t of the residual source: a plain load
    for a global source (nothing for a wave whose ``live`` is false), a poll for a
    mailbox."""
    kind, addr = src[0], src[1]
    if kind == "global":
        r = c.rsrc_if(addr, live, c.S * HC_DIM * 2)
        w = fx.Int32(
            bo.buffer_load(r, t * (HC_DIM // 2) + word, vec_width=1, dtype=T.i32)
        )
    elif kind == "mb":
        w = c.poll([(addr, t * (HC_DIM // 2) + word, 1, ok)])[0][0]
    else:
        w = h_words(c, src, t, [word])[0]
    return bf2_f32(w)


def _pick(j, seq, k, L):
    """``seq[j + k]`` for the wave-uniform position ``j`` in 0..L-1."""
    v = seq[k]
    for jj in range(1, L):
        v = (j == jj).select(seq[jj + k], v)
    return v


@flyc.jit
def stage_ple_apply(c, layer, src, kv=None, red="poll8"):
    """The gates, the gated value, its group norm and the dilated short conv of the
    S tokens -> ``ple_h`` / ``ple_ssq`` mailboxes and the verify scratch's windows
    (module docstring). Needs the launch prologue (LDS ``RQ_MS``). ``kv``: where the
    projections are: ("mb", addr) = this launch's ``ple_kv`` mailbox (default), or
    ("done", addr) = the ``ple_kv`` pairs an earlier launch wrote. ``red``: the
    reducer: "poll8" (the GPU-verified default: 8 waves, one poll for key and value),
    "late4" / "late8" (``_ple_reduce_late`` on 4 / 8 waves: not yet run on a GPU)."""
    assert c.plan[layer] == "gdn", "the PLE layer is a GDN layer"
    S = c.S
    kv = ("mb", c.mb(layer, "ple_kv")) if kv is None else kv
    q = c.dslot & (LY.DIE_CTAS - 1)
    # ---- the reducers of this die: die slots [RED_Q0, RED_Q0 + 2 S), which have one
    # tile less in the projection's default map than the slots below RED_Q0: their own
    # loads are back before the last key pair arrives
    u = q - RED_Q0
    assert red in ("poll8", "late4", "late8"), red
    if (u >= 0) & (u < 2 * S):
        if const_expr(red == "poll8"):
            _ple_reduce(c, layer, src, kv, u)
        else:
            _ple_reduce_late(c, layer, src, kv, u, int(red[4:]))
    c.stamp(PLE_RED_POINT)
    # ---- the channels: wave = token; a wave without a token only meets the others at
    # the LDS barrier
    if c.wave < min(S, WAVES):
        _ple_channels(c, layer, src, kv, q)
    else:
        c.barrier()
    c.stamp(PLE_APPLY_POINT)


@flyc.jit
def _ple_channels(c, layer, src, kv, q):
    """The 40 channels of this CTA (die slot ``q`` of its die), on the waves that have
    a token: lanes 0..19 = the channel pairs."""
    S, L = c.S, c.L
    sc = c.mb(layer, PLE_SC)
    b = c.die + 2 * (q // LY.PLE_PARTS)  # this CTA's branch
    part = q % LY.PLE_PARTS
    c0 = b * HIDDEN + part * CH  # its first channel, as a stream index
    pp = fx.min(c.lane, CP - 1)  # the lane's channel pair
    chp = c0 // 2 + pp  # ... as a pair of the streams
    lane_ok = c.lane < CP
    rounds = -(-S // WAVES)
    zero = fx.Float32(0.0)
    # LDS f32 [S][CH] each: the tokens' normalized gated values, their gated values
    GVN = c.M.ACT
    GV = GVN + S * CH

    # ---- loads that depend on no other stage, issued before any wait
    # [tap] of the pair's 2 channels, the pair's norm_conv weights
    cw = _bfq_n(rsrc(c.ptr(layer, LY.P_PLE_CW)), chp * 4, 4)
    wc = _bfq_n(rsrc(c.ptr(layer, LY.P_PLE_NC)), chp, 1)
    st_addr = c.ptr(layer, LY.P_PLE_STATE)
    ts, toks, rs, js, sts, hvs, valids = [], [], [], [], [], [], []
    for rnd in range_constexpr(rounds):
        # a second round (S > 16) may have waves without a token: empty descriptors
        live = c.wave + rnd * WAVES < S
        t = fx.min(c.wave + rnd * WAVES, S - 1)
        r = t // L
        slot = uniform(fx.ptr_load(c.xi + (c.M.RQ_MS + r)))
        r_st = c.rsrc_if(
            st_addr + fx.Int64(slot) * LY.PLE_STATE_SLOT_BYTES,
            live,
            LY.PLE_STATE_SLOT_BYTES,
        )
        st = _bfq_n(r_st, chp * SLEN, SLEN)  # 18 bf16: the two channels' windows
        r_loc = c.rsrc_if(c.gptr(LY.G_LOC), live, S * 8)
        nz = None
        for jj in range_constexpr(L):
            w = fx.Vector(
                bo.buffer_load(r_loc, (r * L + jj) * 2, vec_width=2, dtype=T.i32)
            )
            f = (w[0] | w[1]) != 0
            nz = f if nz is None else (nz | f)
        ts.append(t)
        toks.append(lane_ok & live)
        rs.append(r)
        js.append(t - r * L)
        sts.append(st)
        hvs.append(_h_pair(c, src, t, chp, live, lane_ok & live))
        valids.append((slot != 0) & nz)
    membar()

    # ---- gated value and its norm of the lane's pair, every token of the CTA: ONE
    # poll a lane for the token's two scalars (the last input to arrive) and the
    # lane's value pair. Lanes without work issue no poll at all.
    for rnd in range_constexpr(rounds):
        t, ok = ts[rnd], toks[rnd]
        if ok:
            vpair = t * ROW_PAIRS + HC_DIM // 2 + part * CP + pp
            if const_expr(kv[0] == "mb"):
                got = c.poll([(sc, (t * HC + b) * 2, 2), (kv[1], vpair, 1)])
                val = bf2_f32(got[1][0])
            else:
                got = c.poll([(sc, (t * HC + b) * 2, 2)])
                val = _kv_run(c, kv, vpair, 1)
            act = got[0][0].bitcast(fx.Float32)
            rc = got[0][1].bitcast(fx.Float32)
            for e in range_constexpr(2):
                gv = bf16_round(act * val[e])
                gvn = bf16_round(gv * rc * (fx.Float32(1.0) + wc[e]))
                fx.ptr_store(gv, c.xs + (GV + t * CH + 2 * pp + e))
                fx.ptr_store(gvn, c.xs + (GVN + t * CH + 2 * pp + e))
    c.stamp(PLE_CPOLL_POINT)
    c.barrier()

    # ---- the conv over the request's tokens, the output, the window after the token
    r_ist = rsrc(c.ptr(layer, LY.P_PLE_ISTATE))
    for rnd in range_constexpr(rounds):
        t, ok, r, j, valid = ts[rnd], toks[rnd], rs[rnd], js[rnd], valids[rnd]
        ph, snap = [], []
        for e in range_constexpr(2):
            seq = [sts[rnd][e * SLEN + k] for k in range(SLEN)] + [
                fx.ptr_load(c.xs + (GVN + (r * L + jj) * CH + 2 * pp + e))
                for jj in range(L)
            ]
            # torch's depthwise conv: the 4 taps summed in fp32 in tap order (each
            # product of two bf16 is exact), one rounding to bf16
            cv = cw[e * 4] * _pick(j, seq, 0, L)
            for i in range_constexpr(1, 4):
                cv = cv + cw[e * 4 + i] * _pick(j, seq, 3 * i, L)
            cv = bf16_round(cv)
            gv = fx.ptr_load(c.xs + (GV + t * CH + 2 * pp + e))
            out = bf16_round(gv + bf16_round(cv * sigmoid(cv)))
            out = valid.select(out, zero)
            ph.append(bf16_round(hvs[rnd][e] + out))
            snap += [valid.select(_pick(j, seq, 1 + k, L), zero) for k in range(SLEN)]
        if ok:
            c.put_bf(c.mb(layer, "ple_h"), t * (HC_DIM // 2) + chp, ph[0], ph[1])
            words = [
                bf16_pair(snap[2 * i], snap[2 * i + 1]).bitcast(fx.Int32)
                for i in range(SLEN)
            ]
            w0 = (r * c.key.ple_ist_row + j * (HC_DIM * SLEN)) // 2 + chp * SLEN
            bo.buffer_store(fx.Vector.from_elements(words[0:4], fx.Int32), r_ist, w0)
            bo.buffer_store(
                fx.Vector.from_elements(words[4:8], fx.Int32), r_ist, w0 + 4
            )
            bo.buffer_store(words[8], r_ist, w0 + 8)
        ss = c.wave_sum(ok.select(ph[0] * ph[0] + ph[1] * ph[1], zero))
        if (c.lane == 0) & (c.wave + rnd * WAVES < S):
            c.put(
                c.mb(layer, "ple_ssq"),
                (t * HC + b) * LY.PLE_PARTS + part,
                ss,
                split=False,
            )


def _bfq_n(r, word, n):
    """``n`` dwords of bf16 pairs from dword ``word`` of the buffer ``r``, as a list of
    2 n f32 (element order)."""
    out, i = [], 0
    while i < n:
        k = 4 if n - i >= 4 else (2 if n - i >= 2 else 1)
        v = bo.buffer_load(r, word + i, vec_width=k, dtype=T.i32)
        for x in [fx.Int32(v)] if k == 1 else [fx.Vector(v)[e] for e in range(k)]:
            out += list(bf2_f32(x))
        i += k
    return out
