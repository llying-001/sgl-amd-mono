# SPDX-License-Identifier: Apache-2.0
"""What a WMMA costs a wave on MI455 (the manual has no cycle table): a kernel of 256 CTAs x 512 threads in
which ``NW`` waves of every CTA each run ``N`` WMMAs on register operands (no memory traffic) as ``NA``
interleaved accumulator chains, timed with the in-kernel clock.

    python3 -m s4.bench_wmma            GPU: the table (ns a WMMA by op, active waves, chains, arbiter stall)
    python3 -m s4.bench_wmma cc         CPU: compile every variant
"""

import json
import sys

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, rocdl
from flydsl.expr.typing import Int32, Int64

from sgl_amd_mono.common.ops import clock, rsrc, uniform, wmma_bf16
from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.moe_gu import _touch, wmma_a8w4

N = 240  # WMMAs a wave


@flyc.jit
def _stamp(tid, wave, bid, stamps, i: int):
    r = rsrc(stamps + fx.Int64(bid * 16 + wave) * 16)
    if tid % 32 == 0:
        now = clock()
        bo.buffer_store(fx.Int32(now), r, 2 * i)
        bo.buffer_store(fx.Int32(now >> 32), r, 2 * i + 1)


def _operands(op, x, seed, na):
    """Per chain its own A operand (identical chains would be merged by the compiler)."""
    if op == "a8w4":
        a = [
            fx.Vector.from_elements([x + i + 17 * k for i in range(8)], fx.Int32)
            for k in range(na)
        ]
        b = fx.Vector.from_elements([x * 3 + i for i in range(16)], fx.Int32)
        return a, b, fx.Int32(0x7F7F7F7F) + (seed & 0)
    a = [
        fx.Vector.from_elements(
            [(x + i + 17 * k) & 0x3F803F80 for i in range(8)], fx.Int32
        ).bitcast(fx.BFloat16)
        for k in range(na)
    ]
    b = fx.Vector.from_elements([(x * 3 + i) & 0x3F803F80 for i in range(8)], fx.Int32)
    return a, b.bitcast(fx.BFloat16), None


def _chain(op, na, a, b, sc):
    accs = [fx.Vector.filled(8, 0.0, fx.Float32) for _ in range(na)]
    for i in range(N):
        k = i % na
        accs[k] = (
            wmma_a8w4(a[k], b, accs[k], sc, sc, 0, 0)
            if op == "a8w4"
            else wmma_bf16(a[k], b, accs[k])
        )
        if k == na - 1:
            rocdl.sched_barrier(0)  # keep the chains interleaved as written
    for k in range(na):
        _touch([accs[k][e].bitcast(fx.Int32) for e in range(8)])


@flyc.jit
def _body(
    tid, wave, bid, stamps, seed, op: str, nw: int, na: int, spread: int, nostall: int
):
    lane = tid % 32
    active = (wave % spread == 0) & (wave // spread < nw)
    if active:
        if const_expr(nostall):
            rocdl.disable_xdl_arb_stall()
        a, b, sc = _operands(op, seed + lane, seed, na)
        _stamp(tid, wave, bid, stamps, 0)
        _chain(op, na, a, b, sc)
        _stamp(tid, wave, bid, stamps, 1)


def build(op, nw, na, spread=1, nostall=0):
    @flyc.kernel(
        name=f"q38s4_wmma_{op}_w{nw}_a{na}_s{spread}_n{nostall}",
        known_block_size=[512, 1, 1],
    )
    def kern(stamps: Int64, seed: Int32):
        tid = fx.thread_idx.x
        _body(
            tid,
            uniform(tid // 32),
            fx.block_idx.x,
            stamps,
            seed,
            op,
            nw,
            na,
            spread,
            nostall,
        )

    @flyc.jit
    def launch(stamps: Int64, seed: Int32, stream: fx.Stream = fx.Stream(None)):
        kern(stamps, seed).launch(grid=(256,), block=(512,), stream=stream)

    return launch


VARIANTS = (
    [("a8w4", nw, na, 1, 0) for nw in (1, 2, 4, 8, 16) for na in (1, 2, 4)]
    + [
        ("a8w4", nw, na, 4, 0) for nw in (1, 2, 4) for na in (1, 2)
    ]  # one wave in four: waves 0, 4, 8, 12
    + [("a8w4", nw, na, 1, 1) for nw in (1, 4, 16) for na in (1, 2, 4)]
    + [("bf16", nw, na, 1, 0) for nw in (1, 4, 16) for na in (1, 2)]
)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "cc":
        for v in VARIANTS:
            flyc.compile(build(*v), 0, 0, fx.Stream(None), compile_only=True)
            print("compiled", v, flush=True)
        return
    dev = torch.device("cuda")
    stamps = torch.zeros(256, 16, 2, dtype=torch.int64, device=dev)
    for v in VARIANTS:
        launch = build(*v)
        args = (stamps.data_ptr(), 3)
        cf = flyc.compile(launch, *args, torch.cuda.current_stream())
        cf(*args, torch.cuda.current_stream())
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cf(*args, torch.cuda.current_stream())
        ns = []
        for _ in range(12):
            stamps.zero_()
            g.replay()
            torch.cuda.synchronize()
            st = stamps.cpu().double()
            d = (st[:, :, 1] - st[:, :, 0])[st[:, :, 0] != 0] / 99.85 * 1000.0 / N
            ns.append(d.median().item())
        ns.sort()
        print(json.dumps({"op": v[0], "waves": v[1], "chains": v[2], "wave_step": v[3], "no_arb_stall": v[4],
                          "ns_per_wmma": round(ns[len(ns) // 2], 2), "min": round(ns[0], 2)}), flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
