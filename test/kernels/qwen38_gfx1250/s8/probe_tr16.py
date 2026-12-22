# SPDX-License-Identifier: Apache-2.0
"""S8 probe: ``global_load_tr16_b128`` / ``ds_load_tr16_b128`` on gfx1250 (MI455, wave32).

The QSA attention's P V product needs V^T as the WMMA B operand (K = token, N = dim) while
SGLang's KV pool is token-major ``[slot][head][256]`` bf16. The transposing loads take 16
bytes (8 bf16) a lane from a per-lane address and hand every lane a column of the 16 x 16
tile. This probe measures, on hardware:

1. the permutation: lane l loads memory element ``8 l + j`` (its own 16 B run); which
   (lane, element) does each memory element land in;
2. the addressing that gives "lane (n, h) holds column n of rows 8 h .. 8 h + 7" when the
   16 rows live at 16 unrelated addresses (a gather of KV rows);
3. the same for the LDS form;
4. a P V WMMA whose B operand is two transposed tiles, against float64.

    run.sh gpu tr16 "tr16 probe" -- python3 test/kernels/qwen38_gfx1250/s8/probe_tr16.py
    run.sh cpu tr16cc -- python3 test/kernels/qwen38_gfx1250/s8/probe_tr16.py --compile-only
"""

import os
import sys

os.environ.setdefault("SGLANG_AMD_MONO_BLOCKS", "256")

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import rocdl as rocdl_raw
from flydsl.expr import rocdl
from flydsl.expr.typing import Int64, T, as_ir_value

WAVE, THREADS = 32, 512
WAVES = THREADS // WAVE
LDS_WORDS = 8192
STREAM = fx.Stream(None)


def rsrc(addr, nbytes=None):
    return bo.create_buffer_resource_from_addr(addr, num_records_bytes=nbytes)


def ldw(r, i, n=1):
    v = bo.buffer_load(r, i, vec_width=n, dtype=T.i32)
    return fx.Int32(v) if n == 1 else fx.Vector(v)


def tr16_global(addr):
    """``global_load_tr16_b128`` at the per-lane 64-bit address ``addr``: 4 dwords a lane."""
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import llvm

    p = llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), fx.Int64(addr).ir_value())
    return fx.Vector(
        rocdl_raw.global_load_tr_b128(T.vec(8, T.bf16), p), (8,), fx.BFloat16
    )


def tr16_lds(p):
    return fx.Vector(
        rocdl_raw.ds_load_tr16_b128(T.vec(8, T.bf16), p.llvm_ptr), (8,), fx.BFloat16
    )


def cat2(a, b):
    a = fx.Vector(a)
    return a.shuffle(fx.Vector(b), list(range(2 * len(a))))


def lds_barrier():
    rocdl.s_wait_dscnt(0)
    rocdl.s_barrier_signal(-1)
    rocdl.s_barrier_wait(-1)


TESTS = os.environ.get("TR16_TESTS", "abc")


def build():
    @fx.struct
    class Lds:
        mem: fx.Array[fx.Int32, LDS_WORDS, 16]

    @flyc.kernel(name="s8_probe_tr16", known_block_size=[THREADS, 1, 1])
    def kern(pmem: Int64, poff: Int64, pa: Int64, pout: Int64):
        lds = fx.SharedAllocator().allocate(Lds).peek()
        xi = lds.mem.ptr
        tid = fx.thread_idx.x
        lane = tid % WAVE
        ro, rf, rm, ra = rsrc(pout), rsrc(poff), rsrc(pmem), rsrc(pa)
        # ---- (a) global transposed load at a per-lane byte offset
        if "a" in TESTS:
            off0 = ldw(rf, tid)
            g = tr16_global(pmem + fx.Int64(off0)).bitcast(fx.Int32)
            for e in range(4):
                bo.buffer_store(g[e], ro, tid * 4 + e)
        # ---- (b) the LDS form: memory words [0, LDS_WORDS) -> LDS, then a per-lane LDS byte offset
        for i in range(LDS_WORDS // THREADS):
            w = tid + i * THREADS
            fx.ptr_store(ldw(rm, w), xi + w)
        lds_barrier()
        if "b" in TESTS:
            off1 = ldw(rf, THREADS + tid)
            gl = tr16_lds(xi + off1 // 4).bitcast(fx.Int32)
            for e in range(4):
                bo.buffer_store(gl[e], ro, (THREADS + tid) * 4 + e)
        # ---- (c) O = P V: A = P [16 rows][32 K] bf16 row-major (ISA layout: V0-3 K 8 h .., V4-7 K 16 + 8 h ..),
        #      B = two transposed 16 x 16 tiles of V rows at per-lane offsets (K 0..15, then 16..31)
        if "c" in TESTS:
            m, h = lane % 16, lane // 16
            a_lo = ldw(ra, (m * 32 + 8 * h) // 2, 4)
            a_hi = ldw(ra, (m * 32 + 16 + 8 * h) // 2, 4)
            a = cat2(a_lo, a_hi).bitcast(fx.BFloat16)
            b0 = tr16_global(pmem + fx.Int64(ldw(rf, 2 * THREADS + tid)))
            b1 = tr16_global(pmem + fx.Int64(ldw(rf, 3 * THREADS + tid)))
            b = cat2(b0, b1)
            d = fx.Vector(
                rocdl.wmma_f32_16x16x32_bf16_(
                    T.vec(8, T.f32),
                    as_ir_value(a),
                    as_ir_value(b),
                    as_ir_value(fx.Vector.filled(8, 0.0, fx.Float32)),
                )
            )
            for e in range(8):
                bo.buffer_store(d[e], ro, 2 * THREADS * 4 + tid * 8 + e)

    @flyc.jit
    def launch(
        pmem: Int64, poff: Int64, pa: Int64, pout: Int64, stream: fx.Stream = STREAM
    ):
        kern(pmem, poff, pa, pout).launch(grid=(1,), block=(THREADS,), stream=stream)

    return launch


def row_of(lane):
    """The tile row (0..15) lane ``lane`` addresses, and its first element (0 or 8): measured, the load
    transposes 8 x 8 inside every group of 8 lanes (out[8 g + i][j] = in[8 g + j][i])."""
    return (lane // 16) * 8 + lane % 8, ((lane % 16) // 8) * 8


def main():
    if "--compile-only" in sys.argv:
        os.environ["COMPILE_ONLY"] = "1"
        build()(0, 0, 0, 0)
        print("compiled", flush=True)
        return
    import torch

    dev = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(7)
    NEL = 1 << 16
    ids = torch.arange(NEL, dtype=torch.int32) & 0xFFFF
    mem_u16 = ids.to(torch.int16)  # element i holds i (as u16)
    # slack behind the addressed window (TR16_PAD=0: none, to see whether a load reaches past its 16 B)
    PAD = int(os.environ.get("TR16_PAD", str(1 << 20)))
    mem = torch.cat([mem_u16, torch.zeros(PAD, dtype=torch.int16)]).to(dev)
    tl = torch.arange(THREADS)
    lane, wave = tl % WAVE, tl // WAVE
    offs = torch.zeros(4, THREADS, dtype=torch.int32)
    # (a) wave 0: lane l at elements 8 l ..; other waves: a random permutation of 16 B runs a wave
    base_el = torch.zeros(THREADS, dtype=torch.int64)
    for w in range(WAVES):
        perm = torch.arange(WAVE) if w == 0 else torch.randperm(WAVE, generator=g)
        base_el[w * WAVE : (w + 1) * WAVE] = 4096 * w + 8 * perm
    offs[0] = (base_el * 2).to(torch.int32)
    # (b) LDS: lane l at LDS elements 8 (l + 3 w) .. (inside the first LDS_WORDS words)
    lds_el = 8 * (lane + 3 * wave)
    offs[1] = (lds_el * 2).to(torch.int32)
    # (c) two tiles of 16 V rows at random row addresses (row = 256 elements here), columns d0 ..
    vrows = torch.randint(0, NEL // 256, (WAVES, 2, 16), generator=g)
    d0 = torch.randint(0, 15, (WAVES,), generator=g) * 16
    vmem = (torch.randn(NEL, generator=g) * 0.5).to(torch.bfloat16)
    rr = torch.tensor([row_of(int(x))[0] for x in lane])
    cc = torch.tensor([row_of(int(x))[1] for x in lane])
    for j in range(2):
        el = vrows[wave, j, rr] * 256 + d0[wave] + cc
        offs[2 + j] = (el * 2).to(torch.int32)
    p = torch.rand(WAVES, 16, 32, generator=g).to(torch.bfloat16)
    out = torch.zeros(2 * THREADS * 4 + THREADS * 8, dtype=torch.int32, device=dev)
    launch = build()
    fails = 0

    def check(name, ok, **info):
        nonlocal fails
        fails += 0 if ok else 1
        print(
            f"[{'PASS' if ok else 'FAIL'}] {name} "
            + " ".join(f"{k}={v}" for k, v in info.items()),
            flush=True,
        )

    # run 1: id memory (tests a, b); run 2: random bf16 memory (test c)
    offs_d, p_d = (
        offs.to(dev),
        torch.cat([p.view(-1), torch.zeros(4096, dtype=torch.bfloat16)]).to(dev),
    )
    if os.environ.get("TR16_SMALL"):  # every wave: lane l at elements 8 l ..
        base_el = (8 * lane).to(torch.int64) + 0 * base_el
        offs[0] = (base_el * 2).to(torch.int32)
        offs_d = offs.to(dev)
    if os.environ.get(
        "TR16_END"
    ):  # every wave's window ends at the last byte of the memory
        base_el = NEL - 8 * WAVE + 8 * (lane.to(torch.int64) ^ wave.to(torch.int64))
        offs[0] = (base_el * 2).to(torch.int32)
        offs_d = offs.to(dev)
    print(
        "mem",
        hex(mem.data_ptr()),
        "offs",
        hex(offs_d.data_ptr()),
        "p",
        hex(p_d.data_ptr()),
        "out",
        hex(out.data_ptr()),
        flush=True,
    )
    launch(mem.data_ptr(), offs_d.data_ptr(), p_d.data_ptr(), out.data_ptr())
    torch.cuda.synchronize()
    print(
        "raw wave 0 lanes 0..3:",
        out.cpu()[:16].view(torch.int16).view(4, 8).tolist(),
        flush=True,
    )
    o = out.cpu()
    ga = o[: THREADS * 4].view(torch.int16).view(THREADS, 8).to(torch.int64) & 0xFFFF
    gb = (
        o[THREADS * 4 : 2 * THREADS * 4]
        .view(torch.int16)
        .view(THREADS, 8)
        .to(torch.int64)
        & 0xFFFF
    )
    # source of every output element: memory element id -> (source lane = the lane that addressed it, element j)
    src_lane = torch.full((THREADS, 8), -1, dtype=torch.int64)
    src_j = torch.full((THREADS, 8), -1, dtype=torch.int64)
    for w in range(WAVES):
        sl = slice(w * WAVE, (w + 1) * WAVE)
        wb = int(base_el[sl].min()) // 4096 * 4096
        rel = ga[sl] - wb  # element offset inside the wave's window
        be = base_el[sl] - wb  # lane -> its run's first element
        lut = torch.full((8 * WAVE,), -1, dtype=torch.int64)
        for ln in range(WAVE):
            lut[be[ln] : be[ln] + 8] = ln
        okr = (rel >= 0) & (rel < 8 * WAVE)
        relc = rel.clamp(0, 8 * WAVE - 1)
        src_lane[sl] = torch.where(okr, lut[relc], torch.full_like(relc, -1))
        src_j[sl] = torch.where(okr, relc % 8, torch.full_like(relc, -1))
    w0 = slice(0, WAVE)
    print("wave 0: out[lane][j] = (source lane, source element)")
    for ln in range(WAVE):
        print(
            f"  lane {ln:2d}: "
            + " ".join(
                f"({int(src_lane[ln, j]):2d},{int(src_j[ln, j])})" for j in range(8)
            )
        )
    # out lane (n, h), element j = memory row 8 h + j, column n, where the lane addressing row r at first
    # element c (0 or 8) is lane 16 (r // 8) + c + r % 8 (``row_of``)
    exp_lane = torch.zeros(WAVE, 8, dtype=torch.int64)
    exp_j = torch.zeros(WAVE, 8, dtype=torch.int64)
    for ln in range(WAVE):
        n, h = ln % 16, ln // 16
        for j in range(8):
            r, c = 8 * h + j, n
            exp_lane[ln, j] = 16 * (r // 8) + (c // 8) * 8 + r % 8
            exp_j[ln, j] = c % 8
    ok = True
    for w in range(WAVES):
        sl = slice(w * WAVE, (w + 1) * WAVE)
        ok &= bool((src_lane[sl] == exp_lane).all() and (src_j[sl] == exp_j).all())
    check(
        "global tr16 permutation = row/column hypothesis (all waves, permuted addresses)",
        ok,
    )
    # (b) LDS form: the same permutation
    lsrc = gb - (8 * 3 * wave)[:, None]
    okb = bool(
        ((lsrc // 8) == exp_lane.repeat(WAVES, 1)).all()
        and ((lsrc % 8) == exp_j.repeat(WAVES, 1)).all()
    )
    check("lds tr16 permutation = the global one", okb)
    # (c) P V with transposed V tiles
    vmem_d = torch.cat([vmem, torch.zeros(PAD, dtype=torch.bfloat16)]).to(dev)
    launch(vmem_d.data_ptr(), offs_d.data_ptr(), p_d.data_ptr(), out.data_ptr())
    torch.cuda.synchronize()
    d = out.cpu()[2 * THREADS * 4 :].view(torch.float32).view(WAVES, WAVE, 8)
    v = vmem.view(NEL // 256, 256).double()
    worst = 0.0
    for w in range(WAVES):
        vt = torch.cat([v[vrows[w, 0]], v[vrows[w, 1]]])[
            :, int(d0[w]) : int(d0[w]) + 16
        ]  # [32 K][16 N]
        ref = p[0].double() @ vt  # [16 M][16 N] (every wave reads P tile 0)
        got = torch.zeros(16, 16, dtype=torch.float64)
        for ln in range(WAVE):
            for e in range(8):
                got[e + 8 * (ln // 16), ln % 16] = d[w, ln, e]
        worst = max(worst, float((got - ref).abs().max() / ref.abs().max()))
    check(
        "P V with B = two global tr16 tiles of scattered V rows",
        worst < 2e-6,
        max_rel=f"{worst:.3g}",
    )
    print(f"== probe_tr16: {fails} failed", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
