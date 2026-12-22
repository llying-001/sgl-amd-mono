# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: B008, E501
"""The verify prelude of the Qwen3.8-Flash-Next gfx1250 monokernel (launch 0): the
PLE n-gram embedding of every verify row, for layer 1's PLE block, and the n-gram
context after every draft position.

What SGLang computes (``srt/models/qwen4_exp.py`` ``_prepare_ple_batch``,
``Qwen4ExpNGramEmbedding``, ``_commit_ple_batch``; ``kernels/ops/embeddings/
qwen4_ngram.py``), row t = request r = t // L, draft position j = t % L:

* the request is valid when its state slot is not 0 and one of its ``out_cache_loc``
  is not 0 (a CUDA graph's pad request is neither); an invalid request reads state
  slot 0 and its tokens count as EOS;
* the request's token window is ``[c0, c1, x_0 .. x_{L-1}]``: the committed n-gram
  context of its state slot (int64 [slots, 2]), then the step's tokens. Row (r, j)
  hashes ``(t0, t1, t2)`` = the window's entries j, j + 1, j + 2::

      p2    = EOS if t0 == EOS or t1 == EOS else t0
      mix2  = (t2 * m0) ^ (t1 * m1)            mix3 = mix2 ^ (p2 * m2)      (int64)
      id[h] = (mix2 if h < 8 else mix3) % vocab[h] + offset[h]              h = 0..15

* ``emb[t] = concat_h(bf16(table[id[h]]) * weight_scale)`` (bf16 [2560]): the table is
  FP8 E4M3 [320001536, 160] (51 GB, on the GPU), every byte exact in bf16; the product
  is rounded to bf16 (RNE);
* ``intermediate_context[r][j] = (window[j + 1], window[j + 2])`` = the context after
  position j (EOS, EOS for an invalid request): SGLang's accept step commits from it.

The stage: task t (``c.placed(base, mode)`` < S) is one CTA whose 16 waves are the 16
heads. A wave loads what its id depends on (the request's ``out_cache_loc``, 3 tokens,
the context of its slot and of slot 0, 3 multipliers, its head's vocab size and
offset: all issued at once, nothing waits on another stage), hashes, and lanes 0..19
load the head's 160-byte row (8 bytes a lane, nontemporal: one random read into the
table), convert the 8 codes to f32 (``v_cvt_scale_pk8_f32_fp8``, E8M0 scale 1.0: gfx950's
``cvt_scalef32_pk_bf16_fp8`` does not exist on gfx1250), scale, round and store 16 bytes
of ``emb`` (the global buffer at G_PLE_EMB: plain stores, the next launch reads it).
Thread 0 stores the context. No LDS, no barrier, no mailbox: the stage depends on the
launch prologue only (LDS ``RQ_MS``: the requests' state slots).

Pointers (global row): G_INPUT_IDS int64 [S]; G_LOC int64 [S]; G_NGRAM_CTX int64
[slots, 2]; G_NGRAM_META int64 [3 multipliers | 16 vocab sizes | 16 offsets];
G_NGRAM_W FP8 [rows, 160]; G_NGRAM_SCALE bf16 [1]; G_PLE_EMB bf16 [S, 2560] (written);
G_NGRAM_ICTX int64 [rows >= R][>= L][2] with row stride ``key.ictx_row`` (written: rows
r < R, positions j < L only).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from .. import layout as LY
from ..base import CM_NT, WAVES, bf16_pair, rsrc, uniform, uniform64

__all__ = ["PRELUDE_ENTER", "PRELUDE_POINT", "membar", "stage_prelude"]

NH = LY.NGRAM_HEADS  # 16: one wave a head
ROW_LANES = LY.NGRAM_DIM // 8  # 20 lanes x 8 codes = a head's 160-byte row
META_VOCAB, META_OFF = 3, 3 + NH  # int64 indices in the G_NGRAM_META table
E8M0_ONE = 0x7F7F7F7F  # scale 1.0 in every byte (v_cvt_scale_pk8 reads it cross-lane)
# timeline stamps (a stamping build): the stage is entered; the rows' stores are issued
PRELUDE_ENTER, PRELUDE_POINT = 3, 4
assert NH == WAVES and LY.NGRAM_DIM % 8 == 0 and LY.HEADS_PER_NGRAM * 2 == NH


def membar():
    """A compiler memory barrier (an empty side-effecting asm that clobbers memory):
    the loads issued before it in program order are not sunk below it and later ones
    are not hoisted above it. Costs no instruction."""
    llvm.InlineAsmOp(None, [], "", "~{memory}", has_side_effects=True)


def _ld64(r, i):
    """int64 element ``i`` of the buffer ``r`` (two dwords)."""
    w = fx.Vector(bo.buffer_load(r, i * 2, vec_width=2, dtype=T.i32))
    return (fx.Int64(w[1]) << 32) | fx.Int64(fx.Uint32(w[0]))


def _words64(v):
    """(low, high) dwords of an int64."""
    return [fx.Int32(v), fx.Int32(v >> 32)]


@flyc.jit
def stage_prelude(c, base=LY.PRELUDE_CTA0, mode="bid", ids_out=None, emb_mb=None):
    """Task t < S on CTA ``layout.task_cta(t, base, mode)``: emb[t] -> G_PLE_EMB, the
    n-gram context after (r, j) -> G_NGRAM_ICTX. Needs the launch prologue
    (``c.load_tables()``). ``emb_mb``: a mailbox address (bf16 pairs [S][1280]) that
    also receives emb as tagged pairs, for a consumer in the same launch (a PLE
    projection run inside launch 0). ``ids_out`` (tests): address of an int64 [S, 16]
    buffer that receives the n-gram ids."""
    S, L = c.S, c.L
    c.stamp(PRELUDE_ENTER)
    t = c.placed(base, mode)
    if t < S:
        r = t // L
        j = t - r * L
        hd = c.wave
        eos = fx.Int64(c.key.eos_token_id)
        slot = uniform(fx.ptr_load(c.xi + (c.M.RQ_MS + r)))
        # ---- everything the id depends on, issued at once
        r_loc = rsrc(c.gptr(LY.G_LOC))
        locs = [
            fx.Vector(bo.buffer_load(r_loc, (r * L + jj) * 2, vec_width=2, dtype=T.i32))
            for jj in range(L)
        ]
        r_ids = rsrc(c.gptr(LY.G_INPUT_IDS))
        # x_{j-2}, x_{j-1}, x_j where they are tokens of the step
        toks = [_ld64(r_ids, r * L + fx.max(j - d, fx.Int32(0))) for d in (2, 1, 0)]
        ctx_addr = c.gptr(LY.G_NGRAM_CTX)
        r_c0 = rsrc(ctx_addr)
        r_cs = rsrc(ctx_addr + fx.Int64(slot) * 16)
        ctx_s = [_ld64(r_cs, 0), _ld64(r_cs, 1)]
        ctx_0 = [_ld64(r_c0, 0), _ld64(r_c0, 1)]
        r_meta = rsrc(c.gptr(LY.G_NGRAM_META))
        mult = [_ld64(r_meta, i) for i in range(3)]
        vsz = _ld64(r_meta, META_VOCAB + hd)
        off = _ld64(r_meta, META_OFF + hd)
        scale = fx.Float32(
            fx.BFloat16(
                bo.buffer_load(
                    rsrc(c.gptr(LY.G_NGRAM_SCALE)), 0, vec_width=1, dtype=T.bf16
                )
            )
        )
        membar()
        # ---- the request's validity, its window at (j, j + 1, j + 2)
        nz = (locs[0][0] | locs[0][1]) != 0
        for jj in range_constexpr(1, L):
            nz = nz | ((locs[jj][0] | locs[jj][1]) != 0)
        valid = (slot != 0) & nz
        ctx = [valid.select(ctx_s[i], ctx_0[i]) for i in range(2)]
        win = []
        for i in range_constexpr(3):
            d = 2 - i  # window entry j + i is x_{j-d}
            tok = valid.select(toks[i], eos)
            hist = (j - d == -1).select(ctx[1], ctx[0])
            win.append((j - d >= 0).select(tok, hist))
        t0, t1, t2 = win
        # ---- the head's id (SGLang's _qwen4_ngram_hash_kernel)
        p2 = ((t0 == eos) | (t1 == eos)).select(eos, t0)
        mix2 = (t2 * mult[0]) ^ (t1 * mult[1])
        mix3 = mix2 ^ (p2 * mult[2])
        mixed = (hd < LY.HEADS_PER_NGRAM).select(mix2, mix3)
        nid = fx.Int64(fx.Uint64(mixed) % fx.Uint64(vsz)) + off
        # ---- the head's row: 8 codes a lane -> f32 (exact) -> x scale -> bf16
        row = c.gptr(LY.G_NGRAM_W) + uniform64(nid) * LY.NGRAM_DIM
        codes = fx.Vector(
            bo.buffer_load(
                rsrc(row),
                fx.min(c.lane, ROW_LANES - 1) * 2,
                vec_width=2,
                dtype=T.i32,
                cache_modifier=CM_NT,
            )
        )
        f = fx.Vector(
            rocdl.cvt_scale_pk8_f32_fp8(
                T.vec(8, T.f32), as_ir_value(codes), as_ir_value(fx.Int32(E8M0_ONE)), 0
            )
        )
        words = [
            bf16_pair(f[2 * i] * scale, f[2 * i + 1] * scale).bitcast(fx.Int32)
            for i in range(4)
        ]
        if c.lane < ROW_LANES:
            bo.buffer_store(
                fx.Vector.from_elements(words, fx.Int32),
                rsrc(c.gptr(LY.G_PLE_EMB)),
                (t * NH + hd) * (LY.NGRAM_DIM // 2) + c.lane * 4,
            )
            if const_expr(emb_mb is not None):
                # 4 pairs a lane, 20 lanes: 160 B a store instruction
                for i in range_constexpr(4):
                    c.put(
                        emb_mb,
                        (t * NH + hd) * (LY.NGRAM_DIM // 2) + c.lane * 4 + i,
                        words[i],
                        split=False,
                    )
        # ---- the context after position j
        if c.tid == 0:
            a1 = valid.select(t1, eos)
            a2 = valid.select(t2, eos)
            bo.buffer_store(
                fx.Vector.from_elements(_words64(a1) + _words64(a2), fx.Int32),
                rsrc(c.gptr(LY.G_NGRAM_ICTX)),
                r * (2 * c.key.ictx_row) + j * 4,
            )
        if const_expr(ids_out is not None):
            if c.lane == 0:
                bo.buffer_store(
                    fx.Vector.from_elements(_words64(nid), fx.Int32),
                    rsrc(ids_out),
                    (t * NH + hd) * 2,
                )
        c.stamp(PRELUDE_POINT)
