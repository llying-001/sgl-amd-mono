# SPDX-License-Identifier: Apache-2.0
"""Micro-measurements that size the radix select (one MI455, 256 x 512 grid, every CTA
running the same code): what a VALU instruction, an LDS atomic add, an LDS barrier and
an LDS load / store cost a wave when 1, 4 or all 16 waves of a CTA work.

    run.sh gpu "micro" -- python3 test/kernels/qwen38_gfx1250/s7/micro.py

Each variant: thread 0 of every CTA stamps the clock, all (active) waves run the
section ``REPS`` times, an LDS barrier, stamp. Reported: ns a repetition (median over
the CTAs), minus the empty loop."""

import sys

import s7_common as C
import torch

REPS = 64


def build(kind, waves_on=16):
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import const_expr, range_constexpr

    from sgl_amd_mono.common.ops import fresh, wave_incl_scan
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    @flyc.jit
    def body(c):
        xi = c.xi
        base = c.M.W0
        on = c.wave < waves_on
        # private pseudo-random per-lane values
        x = fresh(c.tid * 2654435761 + c.bid * 40503)
        if c.tid < 256:
            for q in range_constexpr(4):
                fx.ptr_store(fx.Int32(0), xi + (base + c.tid + 256 * q))
        c.barrier()
        c.stamp(10)
        acc = fx.Int32(0)
        i = fx.Int32(0)
        while i < REPS:
            if on:
                if const_expr(const_kind == "valu"):  # 16 dependent VALU ops
                    for _ in range_constexpr(4):
                        x = x ^ (x << 13)
                        x = x ^ fx.shrui(x, 17)
                        x = x ^ (x << 5)
                        x = x + 1
                if const_expr(
                    const_kind == "atomic"
                ):  # one LDS atomic a lane, spread over 256 bins
                    x = x * 1664525 + 1013904223
                    fx.atomic_add(
                        xi + (base + (fx.shrui(x, 24))),
                        fx.Int32(1),
                        syncscope="workgroup",
                    )
                if const_expr(const_kind == "atomic_hot"):  # ... all lanes on 2 bins
                    x = x * 1664525 + 1013904223
                    fx.atomic_add(
                        xi + (base + (fx.shrui(x, 31))),
                        fx.Int32(1),
                        syncscope="workgroup",
                    )
                if const_expr(const_kind == "atomic_priv"):  # ... a histogram a wave
                    x = x * 1664525 + 1013904223
                    fx.atomic_add(
                        xi + (base + 256 + c.wave * 256 + (fx.shrui(x, 24))),
                        fx.Int32(1),
                        syncscope="workgroup",
                    )
                if const_expr(const_kind == "atomic_sparse"):  # a lane in 8 takes part
                    x = x * 1664525 + 1013904223
                    if (fx.shrui(x, 8) & 7) == 0:
                        fx.atomic_add(
                            xi + (base + (fx.shrui(x, 24))),
                            fx.Int32(1),
                            syncscope="workgroup",
                        )
                if const_expr(
                    const_kind == "valu_ind4"
                ):  # the same 28 ops on 4 independent values, interleaved
                    ys = [x, x + 1, x + 2, x + 3]
                    for _ in range_constexpr(4):
                        ys = [y ^ (y << 13) for y in ys]
                        ys = [y ^ fx.shrui(y, 17) for y in ys]
                        ys = [y ^ (y << 5) for y in ys]
                        ys = [y + 1 for y in ys]
                    x = ys[0] ^ ys[1] ^ ys[2] ^ ys[3]
                if const_expr(
                    const_kind == "cmpsel16"
                ):  # 16 independent compare + select + add
                    t = fx.Int32(0)
                    for j in range_constexpr(16):
                        t = t + ((x + j * 977) > (c.tid * 131)).select(
                            fx.Int32(1), fx.Int32(0)
                        )
                    x = x + t
                if const_expr(const_kind == "scan"):  # a wave inclusive scan
                    x = x + wave_incl_scan(x & 1, c.lane)
                if const_expr(const_kind == "reduce"):  # a wave min
                    x = x + fx.Int32(
                        fx.coop.warp_reduce(x, fx.ReductionOp.MIN, width=32)
                    )
                if const_expr(
                    const_kind == "atomic_val"
                ):  # an atomic without a branch: add 0 or 1
                    x = x * 1664525 + 1013904223
                    fx.atomic_add(
                        xi + (base + (fx.shrui(x, 24))),
                        fx.shrui(x, 8) & 1,
                        syncscope="workgroup",
                    )
                if const_expr(
                    const_kind == "lds_st_if"
                ):  # a masked LDS store (a lane in 8)
                    x = x * 1664525 + 1013904223
                    if (fx.shrui(x, 8) & 7) == 0:
                        fx.ptr_store(x, xi + (base + 8192 + c.tid))
                if const_expr(
                    const_kind == "lds_rw"
                ):  # a plain store and a load a lane (own word)
                    fx.ptr_store(x, xi + (base + 8192 + c.tid))
                    x = x + fx.ptr_load(xi + (base + 8192 + c.tid))
                if const_expr(const_kind == "lds_ld4"):  # four 16-byte loads a lane
                    for q in range_constexpr(4):
                        v = fx.Vector(
                            fx.ptr_load(
                                xi + (base + 8192 + ((c.tid * 4 + q * 512) & 8191)),
                                result_type=c.v4i,
                            )
                        )
                        x = x + v[0]
            if const_expr(const_kind == "barrier_all"):
                c.barrier()
            acc = acc + x
            i = i + 1
        c.barrier()
        c.stamp(11)
        if c.tid == 0:
            fx.ptr_store(acc, xi + base)

    const_kind = kind
    key = C.make_key(1, 4)
    return build_stage_kernel(
        key, body, name=f"s7micro_{kind}_{waves_on}", prologue=False, stamps=True
    ), key


def main():
    kinds = sys.argv[1:] or [
        "empty",
        "valu",
        "atomic",
        "atomic_hot",
        "atomic_priv",
        "atomic_sparse",
        "lds_rw",
        "lds_ld4",
        "barrier_all",
    ]
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import StageHost

    base = {}
    for waves_on in (16, 4, 1):
        for kind in kinds:
            launch, key = build(kind, waves_on)
            host = StageHost(key, stamps=True)
            host.run(launch)
            host.next_step()
            graph = host.capture(launch, before=lambda: host.timeline.zero_())
            meds = []
            for _ in range(10):
                graph.replay()
                torch.cuda.synchronize()
                tl = host.timeline.cpu()
                d = (tl[:, 11] - tl[:, 10]).float() * 10.0 / REPS  # ns a repetition
                meds.append(float(d.median()))
            meds.sort()
            ns = meds[len(meds) // 2]
            if kind == "empty":
                base[waves_on] = ns
            print(
                f"MICRO waves_on={waves_on:2d} {kind:14s} {ns:8.1f} ns/rep  (net {ns - base.get(waves_on, 0.0):8.1f})",
                flush=True,
            )


if __name__ == "__main__":
    main()
