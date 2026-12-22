# SPDX-License-Identifier: Apache-2.0
"""Probe (package S2): what a chained WMMA step and an LDS instruction cost a wave on
MI455. aiter's W8A8 GEMM chains a tile's K / 128 chunks through the WMMA's C operand
(``stages/proj.py``), and the activation operand of every chunk comes from the LDS:
the projection stages' critical path holds 20 (K = 2560) or 12 (a K part of 6144)
such steps.

Every CTA runs, on some of its waves (the others wait; waves w and w + 4 share a
SIMD), segments of ``N`` steps between timeline marks of thread 0:

* ``dep``: N ``v_wmma_f32_16x16x128_fp8_fp8`` chained through C, register operands;
* ``m4``: the same N WMMAs dealt over 4 independent accumulators;
* ``lds16``: the chain with the activation operand read from the LDS before every
  WMMA, a new K chunk every step: four ``ds_load_b128`` by all 32 lanes (lane
  (m, h) reads row slot m: 16 rows);
* ``lds4``: the same with the rows clamped to row 3 (``base.bcol8`` at S = 4: 13
  lanes of a half read one address);
* ``pack4`` / ``pack8``: the operand of S <= 4 / 8 rows from one / two
  ``ds_load_b128`` and 12 / 8 DPP row shifts (``proj._act_operand``);
* ``ld``: N x 4 ``ds_load_b128`` alone; ``ldm``: the same by the 8 lanes of 4 rows
  only (a lane-masked branch); ``ld32``: N x 4 ``ds_load_b32``;
* ``st32`` / ``st128``: N x 4 ``ds_store_b32`` / ``ds_store_b128``;
* ``dpp``: N x 12 DPP row shifts;
* 16 LDS-only barriers (all waves).

Run on one GPU:  python3 test/kernels/qwen38_gfx1250/s2/probe_wmma.py
"""

import sys

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
from sgl_amd_mono.qwen38_flash_next.gfx1250.base import fresh
from sgl_amd_mono.qwen38_flash_next.gfx1250.config import MonoBuild
from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import StageHost, build_stage_kernel
from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import proj as P

TICK_NS = 1e9 / 99.85e6
N = 64
ONE = 0x38383838  # four E4M3 codes of 1.0
# (segment, what its number counts, how many of them a step holds)
SEGS = [
    ("dep", "a WMMA", 1),
    ("m4", "a WMMA", 1),
    ("lds16", "a step", 1),
    ("lds4", "a step", 1),
    ("pack4", "a step", 1),
    ("pack8", "a step", 1),
    ("ld", "a b128 load", 4),
    ("ldm", "a b128 load", 4),
    ("ld32", "a b32 load", 4),
    ("st32", "a b32 store", 4),
    ("st128", "a b128 store", 4),
    ("dpp", "a DPP shift", 12),
]
T0 = 3  # the first segment's start mark


def _wmma(a, b, acc):
    return fx.Vector(
        rocdl.wmma_f32_16x16x128_fp8_fp8(
            T.vec(8, T.f32), a, b, acc, reuseA=False, reuseB=False
        )
    )


def _pin(v):
    """A side-effecting use: the value is computed where it is written."""
    llvm.InlineAsmOp(None, [as_ir_value(v)], "", "v", has_side_effects=True)


@flyc.jit
def _loads(c, col, k, on, masked, prev):
    """The four ``ds_load_b128`` of chunk ``k`` at ``col``; ``masked``: by the lanes
    ``on`` alone (the others keep ``prev``)."""
    v = prev
    if const_expr(masked):
        if on:
            P._fence()
            v = [
                fx.Vector(fx.ptr_load(c.xi + (col + k * 32 + q * 8), result_type=c.v4i))
                for q in range(4)
            ]
    else:
        v = [
            fx.Vector(fx.ptr_load(c.xi + (col + k * 32 + q * 8), result_type=c.v4i))
            for q in range(4)
        ]
    return v


def build(step: int, limit: int):
    @flyc.jit
    def body(c):
        v4i = c.v4i
        zero = fx.Vector.filled(8, 0.0, fx.Float32)
        z4 = fx.Vector.filled(4, 0, fx.Int32)
        # rows for the LDS segments: 64 B a lane, all ones
        for q in range_constexpr(4):
            fx.ptr_store(
                fx.Vector.filled(4, ONE, fx.Int32),
                c.xi + (c.M.ACT + c.tid * 16 + q * 4),
            )
        c.barrier()
        if (c.wave % step == 0) & (c.wave < limit):
            # opaque operands: words LLVM cannot fold
            seed = fresh(fx.Int32(ONE))
            a = fx.Vector.from_elements([seed] * 16, fx.Int32)
            b = fx.Vector.from_elements([seed] * 16, fx.Int32)
            stride = LY.act_stride8(2560)
            act = (c.M.ACT, stride)
            c.stamp(T0)
            acc = zero
            for _ in range_constexpr(N):
                acc = _wmma(a, b, acc)
            fx.ptr_store(acc, c.red + c.tid * 8)
            c.stamp(T0 + 1)
            accs = [zero] * 4
            for i in range_constexpr(N):
                accs[i % 4] = _wmma(a, b, accs[i % 4])
            tot = accs[0]
            for j in range_constexpr(1, 4):
                tot = fx.Vector.from_elements(
                    [tot[e] + accs[j][e] for e in range(8)], fx.Float32
                )
            fx.ptr_store(tot, c.red + c.tid * 8)
            c.stamp(T0 + 2)
            for si in range_constexpr(2):
                # the row slot of this lane's column: its own, or clamped as at S = 4
                row = [c.m, fx.min(c.m, 3)][si]
                col = c.M.ACT + row * stride + c.h * 4
                acc = zero
                for k in range_constexpr(N):
                    bb = fx.Vector.from_elements(
                        [
                            fx.Vector(
                                fx.ptr_load(
                                    c.xi + (col + k * 32 + q * 8), result_type=v4i
                                )
                            )[e]
                            for q in range(4)
                            for e in range(4)
                        ],
                        fx.Int32,
                    )
                    acc = _wmma(a, bb, acc)
                fx.ptr_store(acc, c.red + c.tid * 8)
                c.stamp(T0 + 3 + si)
            for si in range_constexpr(2):
                acc = zero
                for k in range_constexpr(N):
                    bb = P._act_operand(c, act, k * 128, 0, (4, 8)[si])
                    acc = _wmma(a, bb, acc)
                fx.ptr_store(acc, c.red + c.tid * 8)
                c.stamp(T0 + 5 + si)
            col = c.M.ACT + c.m * stride + c.h * 4
            for si in range_constexpr(2):
                v = [z4] * 4
                for k in range_constexpr(N):
                    v = _loads(c, col, k, c.m < 4, si == 1, v)
                    for q in range_constexpr(4):
                        _pin(v[q])
                c.stamp(T0 + 7 + si)
            for k in range_constexpr(N):
                for q in range_constexpr(4):
                    _pin(fx.ptr_load(c.xi + (col + k * 32 + q * 8)))
            c.stamp(T0 + 9)
            for k in range_constexpr(N):
                for q in range_constexpr(4):
                    fx.ptr_store(seed, c.xi + (c.M.ACT + c.lane + (k * 4 + q) * 32))
            c.stamp(T0 + 10)
            s4 = fx.Vector.from_elements([seed] * 4, fx.Int32)
            for k in range_constexpr(N):
                for q in range_constexpr(4):
                    fx.ptr_store(s4, c.xi + (c.M.ACT + (c.lane + (k * 4 + q) * 32) * 4))
            c.stamp(T0 + 11)
            x = seed
            for k in range_constexpr(N * 12):
                x = P._row_shl(x, 4 * (1 + k % 3))
            fx.ptr_store(x, c.xi + (c.M.ACT + c.tid))
            c.stamp(T0 + 12)
            c.stamp(T0 + 13)
        c.barrier()
        c.stamp(T0 + 14)
        for _ in range_constexpr(16):
            c.barrier()
        c.stamp(T0 + 15)

    return build_stage_kernel(
        MonoBuild(plan="gdn", nreq=1, ntok=4),
        body,
        name=f"probe_wmma_s{step}_l{limit}",
        stamps=True,
    )


# (waves that run, step between them, first wave past them)
MODES = [
    ("1 wave", 1, 1),
    ("4 waves, a SIMD each", 1, 4),
    ("4 waves of one SIMD", 4, 16),
    ("8 waves, 2 a SIMD", 1, 8),
    ("16 waves, 4 a SIMD", 1, 16),
]


def main():
    ns = len(SEGS)
    for what, step, limit in MODES:
        host = StageHost(MonoBuild(plan="gdn", nreq=1, ntok=4), stamps=True)
        launch = build(step, limit)
        rows = []
        for _ in range(8):
            host.run(launch)
            assert host.error_words() == [0, 0, 0]
            tl = host.timeline.double() * TICK_NS
            seg = [tl[:, T0 + 1 + i] - tl[:, T0 + i] for i in range(ns + 1)]
            seg.append(tl[:, T0 + 15] - tl[:, T0 + 14])
            rows.append(torch.stack([s.median() for s in seg]))
            host.next_step()
        med = torch.stack(rows[2:]).median(0).values
        empty = float(med[ns])
        out = [
            f"{SEGS[i][0]} {(float(med[i]) - empty) / (N * SEGS[i][2]):5.2f} ns {SEGS[i][1]}"
            for i in range(ns)
        ]
        print(
            f"WMMA_PROBE {what}, N={N}: "
            + "; ".join(out)
            + f"; mark {empty:.0f} ns; 16 LDS barriers {float(med[ns + 1]) - empty:.0f} ns"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
