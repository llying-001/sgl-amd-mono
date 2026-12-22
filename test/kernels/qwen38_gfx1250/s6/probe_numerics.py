# SPDX-License-Identifier: Apache-2.0
"""Which fp32 arithmetic SGLang's QSA prep kernels run on gfx1250, found by comparing
their outputs bit for bit with candidate orders (``ref.py``); and what FlyDSL's LLVM
makes of the expressions the stage uses (contraction, v_rsq_f32, bf16 rounding).

    run.sh gpu "numerics probe" -- python3 test/kernels/qwen38_gfx1250/s6/probe_numerics.py [parts]

parts: expr index attn (default all). Prints one line a finding; nothing is asserted."""

import itertools
import sys
import traceback

import ref as R
import torch

DEV = torch.device("cuda")


def report(tag, a, b):
    n, ulp, dabs = R.diff_stats(a, b)
    print(
        f"RESULT {tag}: {n} of {a.numel()} differ, max {ulp:.2f} bf16 ulp, max abs {dabs:.3e}",
        flush=True,
    )
    return n


def cmp32(tag, got, want):
    ne = got.view(torch.int32) != want.view(torch.int32)
    print(
        f"RESULT {tag}: {int(ne.sum())} of {got.numel()} fp32 values differ", flush=True
    )
    return int(ne.sum())


# ---------------------------------------------------------------- FlyDSL expressions
def build_expr():
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr import math as fmath
    from flydsl.expr import range_constexpr
    from flydsl.expr.typing import T

    from sgl_amd_mono.common.ops import bf16_round, hw_rsq, xshfl
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.base import rsrc
    from sgl_amd_mono.qwen38_flash_next.gfx1250.config import MonoBuild
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    @flyc.jit
    def body(c):
        src = rsrc(c.gptr(LY.G_TEST0), G * TH * 4 * 4)
        dst = rsrc(c.gptr(LY.G_TEST1), G * TH * NO * 4)
        i = c.bid * TH + c.tid
        v = fx.Vector(bo.buffer_load(src, i * 4, vec_width=4, dtype=T.f32))
        a, b, cc, d = v[0], v[1], v[2], v[3]
        pa = fmath.absf(a) + 1e-3
        outs = [
            a * b + cc,  # 0: contracted?
            a * b - cc * d,  # 1
            (a * b) * (fx.Float32(1.0) + cc),  # 2
            hw_rsq(pa),  # 3
            fmath.fma(a, b, cc),  # 4
            bf16_round(a),  # 5
            pa * (1.0 / 128) + 1e-6,  # 6
            fmath.fma(a, b, -(cc * d)),  # 7
            xshfl(a, 1),  # 8
            xshfl(a, 2),  # 9
            xshfl(a, 4),  # 10
            xshfl(a, 8),  # 11
            xshfl(a, 16),  # 12
            cc + a * a,  # 13
            (a + b) * 0.25,  # 14
            hw_rsq(pa * (1.0 / 256) + 1e-6),  # 15
        ]
        for j in range_constexpr(NO):
            bo.buffer_store(outs[j], dst, i * NO + j)

    key = MonoBuild(plan="qsa", nreq=1, ntok=4)
    return build_stage_kernel(key, body, name="s6_expr"), key, LY


G, TH, NO = 256, 512, 16


def part_expr():
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import StageHost

    launch, key, LY = build_expr()
    host = StageHost(key)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(G * TH, 4, generator=g) * torch.exp2(
        torch.randint(-6, 7, (G * TH, 4), generator=g).float()
    )
    x = x.to(DEV)
    out = torch.zeros(G * TH, NO, dtype=torch.float32, device=DEV)
    host.set_ptr(host.n_layers, LY.G_TEST0, x)
    host.set_ptr(host.n_layers, LY.G_TEST1, out)
    host.run(launch)
    print("EXPR error words", host.error_words(), flush=True)
    a, b, c, d = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
    pa = a.abs() + 1e-3
    eps = torch.tensor(1e-6, dtype=torch.float32, device=DEV)
    cmp32("expr a*b+c vs plain", out[:, 0], a * b + c)
    cmp32("expr a*b+c vs fma", out[:, 0], R.fma32(a, b, c))
    cmp32("expr a*b-c*d vs plain", out[:, 1], a * b - c * d)
    cmp32("expr a*b-c*d vs fma(a,b,-(c*d))", out[:, 1], R.fma32(a, b, -(c * d)))
    cmp32("expr a*b-c*d vs fma(-c,d,a*b)", out[:, 1], R.fma32(-c, d, a * b))
    cmp32("expr (a*b)*(1+c) vs plain", out[:, 2], (a * b) * (1.0 + c))
    cmp32("expr hw_rsq vs torch.rsqrt(gpu)", out[:, 3], torch.rsqrt(pa))
    cmp32("expr hw_rsq vs cpu 1/sqrt", out[:, 3], (1.0 / torch.sqrt(pa.cpu())).to(DEV))
    cmp32(
        "expr hw_rsq vs f64 rsqrt rounded", out[:, 3], torch.rsqrt(pa.double()).float()
    )
    cmp32("expr fmath.fma vs fma32", out[:, 4], R.fma32(a, b, c))
    cmp32("expr bf16_round vs torch", out[:, 5], R.bf(a))
    cmp32("expr pa/128+eps vs plain", out[:, 6], pa * (1.0 / 128) + eps)
    cmp32("expr pa/128+eps vs torch div", out[:, 6], pa / 128.0 + eps)
    cmp32("expr fma(a,b,-(c*d)) vs fma32", out[:, 7], R.fma32(a, b, -(c * d)))
    xa = a.view(G * 16, 32)
    for j, off in zip(range(8, 13), (1, 2, 4, 8, 16)):
        idx = torch.arange(32, device=DEV) ^ off
        cmp32(f"expr xshfl {off}", out[:, j].reshape(G * 16, 32), xa[:, idx])
    cmp32("expr c+a*a vs plain", out[:, 13], c + a * a)
    cmp32("expr c+a*a vs fma", out[:, 13], R.fma32(a, a, c))
    cmp32("expr (a+b)*0.25", out[:, 14], (a + b) * 0.25)
    cmp32("expr hw_rsq(pa/256+eps) vs torch", out[:, 15], torch.rsqrt(pa / 256.0 + eps))


# ---------------------------------------------------------------- SGLang's index kernels
def part_index():
    c = R.make_case(4, 4, [4096 + 5, 77, 1000 + 2, 12 * 4], DEV, seed=3, mrope=True)
    sg = R.prep_sglang(c)
    rf = R.prep_ref(c)
    print("META state_slots", sg["meta"]["state_slots"].tolist(), flush=True)
    print("META ring_locs", sg["meta"]["ring_locs"].tolist(), flush=True)
    print("META write_locs", sg["meta"]["write_locs"].tolist(), flush=True)
    print(
        "PLAN",
        [
            (r["t"], r["slot"], r["group"]["cslot"] if r["group"] else None)
            for r in R.row_plan(c)
        ],
        flush=True,
    )
    report("index q (qi) ref vs SGLang", rf["qi"], sg["qi"])
    report("cnew ref vs SGLang", rf["cnew"], sg["cnew"])
    print("RESULT cnew_ok", rf["cnew_ok"].tolist(), sg["cnew_ok"].tolist(), flush=True)
    dm = R.dump_masks(c)
    for name in ("ring", "rope_pos", "comp"):
        a, b = rf["pools"][name][~dm[name]], sg["pools"][name][~dm[name]]
        ne = R.bits(a) != R.bits(b)
        print(
            f"RESULT pool {name} ref vs SGLang: {int(ne.sum())} of {a.numel()} differ",
            flush=True,
        )
        ch = R.bits(sg["pools"][name]) != R.bits(getattr(c, name))
        rows = ch.reshape(ch.shape[0], -1).any(dim=1).nonzero().flatten().tolist()
        print(f"INFO pool {name}: rows SGLang changed {rows[:40]}", flush=True)
    # a larger sample of index rows for the norm / RoPE arithmetic
    big = R.make_case(
        8, 4, [64 * i + 3 for i in range(8)], DEV, seed=5, mrope=True, cos_sin=c.cos_sin
    )
    for trial in range(8):
        big.qp = (torch.randn_like(big.qp, dtype=torch.float32) * (0.1 + trial)).to(
            R.BF
        )
        sg = R.prep_sglang(big)
        rf = R.prep_ref(big)
        report(f"index q trial {trial}", rf["qi"], sg["qi"])
        report(f"cnew trial {trial}", rf["cnew"], sg["cnew"])


# ---------------------------------------------------------------- SGLang's attention q / k
def part_attn():
    c = R.make_case(
        8, 4, [4096 + 5 + 64 * i for i in range(8)], DEV, seed=7, mrope=True
    )
    (qn, kn), (q, k) = R.sglang_qk(c)
    S = c.S
    x = c.qp.to(R.F32)
    qx = x[:, : R.QP_K_OFF].reshape(S, R.QH, 2 * R.HD)[..., : R.HD]
    kx = x[:, R.QP_K_OFF : R.QP_V_OFF].reshape(S, R.KVH, R.HD)
    pos3 = c.pos3.t().contiguous()
    cands = [("tri", tpw, nw, inter) for tpw, nw in ((32, 4), (64, 4), (32, 8), (64, 2), (16, 16), (32, 2), (64, 1), (32, 1), (16, 8), (16, 4))
             for inter in ("bfly", "seq") if R.HD % (tpw * nw) == 0 and tpw * nw <= R.HD]  # fmt: skip
    cands.append(("index",))
    best = None
    for kind in cands:
        qy = R.gemma(qx, c.qn, R.ssq_attn(qx, kind))
        ky = R.gemma(kx, c.kn, R.ssq_attn(kx, kind))
        nq = report(f"attn norm q {kind}", qy.to(R.BF), qn)
        nk = report(f"attn norm k {kind}", ky.to(R.BF), kn)
        if best is None or nq + nk < best[0]:
            best = (nq + nk, kind)
    print("RESULT attn norm best", best, flush=True)
    # the sums themselves: how far apart are the candidate orders (fp32 ulps)
    s0 = R.ssq_attn(qx, best[1])
    for kind in cands[:4]:
        s1 = R.ssq_attn(qx, kind)
        print(
            f"INFO ssq {kind} vs best: {int((s0 != s1).sum())} of {s0.numel()} differ",
            flush=True,
        )
    # RoPE on SGLang's own normed rows (isolates the RoPE arithmetic)
    for kind in ("fma", "fma2", "plain"):
        report(
            f"attn rope q {kind}",
            R.rope_attn(qn.to(R.F32), pos3, c.cos_sin, kind).to(R.BF),
            q,
        )
        report(
            f"attn rope k {kind}",
            R.rope_attn(kn.to(R.F32), pos3, c.cos_sin, kind).to(R.BF),
            k,
        )
    # text-only positions (three equal axes) as well
    c2 = R.make_case(2, 4, [100000, 31], DEV, seed=9, mrope=False)
    (qn2, kn2), (q2, k2) = R.sglang_qk(c2)
    for kind in ("fma", "fma2", "plain"):
        report(
            f"attn rope text q {kind}",
            R.rope_attn(qn2.to(R.F32), c2.pos3.t().contiguous(), c2.cos_sin, kind).to(
                R.BF
            ),
            q2,
        )


# ---------------------------------------------------------------- round 2: larger samples
def part_rsq():
    """Is ``tl.rsqrt`` / ``torch.rsqrt`` the device's v_rsq_f32 (FlyDSL ``hw_rsq``)?"""
    import s6_common as C

    hw = C.HwRsq()
    g = torch.Generator().manual_seed(11)
    x = (torch.rand(1 << 18, generator=g) * 8 + 1e-3) * torch.exp2(
        torch.randint(-12, 13, (1 << 18,), generator=g).float()
    )
    x = x.to(DEV)
    a = hw(x)
    cmp32("rsq hw vs triton tl.rsqrt", a, C.triton_rsqrt(x))
    cmp32("rsq hw vs torch.rsqrt", a, torch.rsqrt(x))
    cmp32(
        "rsq torch.rsqrt vs f64 rounded",
        torch.rsqrt(x),
        torch.rsqrt(x.double()).float(),
    )
    d = (a.view(torch.int32) - torch.rsqrt(x.double()).float().view(torch.int32)).abs()
    print("INFO rsq hw vs correctly rounded: max ulp", int(d.max()), flush=True)
    return hw


def _index_inputs(n, seed, dev=DEV, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    qk = (
        (
            torch.randn(n, 640, generator=g)
            * scale
            * (0.25 + 4.0 * torch.rand(n, 1, generator=g))
        )
        .to(R.BF)
        .to(dev)
    )
    pos3 = torch.randint(0, 120000, (3, n), generator=g).to(dev)
    w = (torch.randn(128, generator=g) * 0.3).to(R.BF).to(dev)
    return qk, pos3, w


def part_index2():
    """SGLang's index kernels on many rows against the RoPE / mean variants."""
    import s6_common as C
    from sglang.kernels.ops.attention.qsa_indexer import (
        qsa_index_k_compress_store,
        qsa_index_q_norm_rope_store,
    )

    R.RSQ = C.HwRsq()
    cos_sin = R.make_cos_sin(131072, DEV)
    ax = torch.tensor(R.axis_map(), dtype=torch.int32, device=DEV)
    n = 8192
    qk, pos3, w = _index_inputs(n, 21)
    ring = torch.zeros(n + 8, 128, dtype=R.BF, device=DEV)
    rp = torch.zeros(n + 8, 3, dtype=torch.int64, device=DEV)
    loc = torch.arange(n, device=DEV, dtype=torch.int64)
    qi = qsa_index_q_norm_rope_store(
        qk,
        pos3,
        cos_sin,
        ax,
        w,
        loc,
        ring,
        rp,
        4,
        64,
        R.EPS,
        True,
        q_heads_padded=8,
        out_dtype=R.BF,
    )[:, :4]
    torch.cuda.synchronize()
    print("RESULT q_prep ring == raw keys:", bool((R.bits(ring[:n]) == R.bits(qk[:, 512:])).all()),
          "rope_pos == positions:", bool((rp[:n] == pos3.t()).all()), flush=True)  # fmt: skip
    x = qk[:, :512].to(R.F32).reshape(n * 4, 128)
    y = R.gemma(x, w, R.ssq_index(x))
    ref_pass = y[:, 64:].to(R.BF)
    report(
        "index q dims 64..127 (norm only), hw rsq",
        ref_pass,
        qi.reshape(n * 4, 128)[:, 64:],
    )
    R.RSQ = None
    y2 = R.gemma(x, w, R.ssq_index(x))
    report(
        "index q dims 64..127 (norm only), torch rsqrt",
        y2[:, 64:].to(R.BF),
        qi.reshape(n * 4, 128)[:, 64:],
    )
    R.RSQ = C.HwRsq()
    p4 = pos3.t().contiguous().repeat_interleave(4, dim=0)
    for cs16 in (True, False):
        for arith in ("fmar", "round", "plain", "fma", "fma2"):
            o = R.rope_index(y, p4, cos_sin, (cs16, arith))
            report(
                f"index q rope dims 0..63 cs16={cs16} {arith}",
                o[:, :64].to(R.BF),
                qi.reshape(n * 4, 128)[:, :64],
            )
    # ---- compress: groups of 4 ring rows
    ng = 8192
    g = torch.Generator().manual_seed(23)
    keys = (
        (
            torch.randn(4 * ng, 128, generator=g)
            * (0.25 + 4.0 * torch.rand(4 * ng, 1, generator=g))
        )
        .to(R.BF)
        .to(DEV)
    )
    rpos = torch.randint(0, 120000, (4 * ng, 3), generator=g).to(DEV)
    glocs = torch.arange(4 * ng, device=DEV, dtype=torch.int32).reshape(ng, 4)
    wl = torch.arange(ng, device=DEV, dtype=torch.int32)
    comp = torch.zeros(ng, 128, dtype=R.BF, device=DEV)
    wk = (torch.randn(128, generator=g) * 0.3).to(R.BF).to(DEV)
    qsa_index_k_compress_store(
        keys, glocs, rpos, cos_sin, ax, wk, wl, comp, 4, 64, R.EPS, True
    )
    torch.cuda.synchronize()
    mem = keys.to(R.F32).reshape(ng, 4, 128)
    gp = rpos[0::4]
    for mean in ("round", "raw"):
        for cs16 in (True, False):
            for arith in ("fmar", "round", "plain", "fma"):
                o = R.compress_ref(mem, wk, gp, cos_sin, (cs16, arith), mean).to(R.BF)
                a = report(
                    f"compress mean={mean} cs16={cs16} {arith} dims 0..63",
                    o[:, :64],
                    comp[:, :64],
                )
                b = report(
                    f"compress mean={mean} cs16={cs16} {arith} dims 64..",
                    o[:, 64:],
                    comp[:, 64:],
                )
                _ = a, b


def part_attn2():
    """SGLang's Triton q / k norm and MRoPE on many rows against sum orders and rsq."""
    import s6_common as C

    hw = C.HwRsq()
    n = 4096
    g = torch.Generator().manual_seed(31)
    q_gate = (
        (
            torch.randn(n, 24 * 512, generator=g)
            * (0.25 + 4.0 * torch.rand(n, 1, generator=g))
        )
        .to(R.BF)
        .to(DEV)
    )
    k_in = (
        (
            torch.randn(n, 512, generator=g)
            * (0.25 + 4.0 * torch.rand(n, 1, generator=g))
        )
        .to(R.BF)
        .to(DEV)
    )
    qw = (torch.randn(256, generator=g) * 0.3).to(R.BF).to(DEV)
    kw = (torch.randn(256, generator=g) * 0.3).to(R.BF).to(DEV)
    from sglang.kernels.ops.attention.rotary_triton import triton_mrope_fused
    from sglang.srt.layers.qk_norm import fused_qk_gemma_rmsnorm_with_gate

    qf, kf, gate = fused_qk_gemma_rmsnorm_with_gate(
        q_gate, k_in, qw, kw, R.EPS, 256, 24
    )
    torch.cuda.synchronize()
    qn, kn = qf.view(n, 24, 256).clone(), kf.view(n, 2, 256).clone()
    print(
        "RESULT gate copy exact:",
        bool(
            (
                R.bits(gate.view(n, 24, 256))
                == R.bits(q_gate.view(n, 24, 512)[..., 256:])
            ).all()
        ),
        flush=True,
    )
    qx = q_gate.to(R.F32).view(n, 24, 512)[..., :256]
    cands = [("tri", tpw, nw, inter) for tpw, nw in ((32, 4), (64, 4), (32, 8), (64, 2), (16, 16), (64, 1), (32, 2))
             for inter in ("bfly", "seq")] + [("index",), ("triton",)]  # fmt: skip
    cands = cands[-1:] + cands[:2] + cands[-2:-1]
    kx = k_in.to(R.F32).view(n, 2, 256)
    R.RSQ = hw
    report(
        "attn norm k rsq=hw ('triton',)",
        R.gemma(kx, kw, R.ssq_attn(kx, ("triton",))).to(R.BF),
        kn,
    )
    for rname, rfun in (("hw", hw), ("torch", None)):
        R.RSQ = rfun
        for kind in cands:
            qy = R.gemma(qx, qw, R.ssq_attn(qx, kind))
            report(f"attn norm q rsq={rname} {kind}", qy.to(R.BF), qn)
    R.RSQ = hw
    cos_sin = R.make_cos_sin(131072, DEV)
    pos = torch.randint(0, 120000, (3, n), generator=g).to(DEV)
    q, k = qf.view(n, -1), kf.view(n, -1)
    triton_mrope_fused(
        q, k, cos_sin, pos, list(R.SECTION), 256, 64, True, False, True, None
    )
    torch.cuda.synchronize()
    p3 = pos.t().contiguous()
    for kind in ("fma", "fma2", "plain"):
        report(
            f"attn rope q {kind}",
            R.rope_attn(qn.to(R.F32), p3, cos_sin, kind).to(R.BF),
            q.view(n, 24, 256),
        )
        report(
            f"attn rope k {kind}",
            R.rope_attn(kn.to(R.F32), p3, cos_sin, kind).to(R.BF),
            k.view(n, 2, 256),
        )


def main():
    if "--cc" in sys.argv:
        import flydsl.compiler as flyc
        import flydsl.expr as fx

        launch, _, _ = build_expr()
        flyc.compile(launch, 0, 0, 0, 0, 0, 0, fx.Stream(None), compile_only=True)
        print("COMPILED expr", flush=True)
        return
    if "--cc2" in sys.argv:
        import flydsl.compiler as flyc
        import flydsl.expr as fx
        import s6_common as C

        flyc.compile(
            C.HwRsq.build()[0], 0, 0, 0, 0, 0, 0, fx.Stream(None), compile_only=True
        )
        print("COMPILED rsq", flush=True)
        return
    parts = sys.argv[1:] or ["expr", "index", "attn"]
    p = torch.cuda.get_device_properties(0)
    print("DEVICE", p.gcnArchName, p.multi_processor_count, flush=True)
    for name in parts:
        print(f"==== part {name}", flush=True)
        try:
            {
                "expr": part_expr,
                "index": part_index,
                "attn": part_attn,
                "rsq": part_rsq,
                "index2": part_index2,
                "attn2": part_attn2,
            }[name]()
        except Exception:
            traceback.print_exc()
            print(f"RESULT part {name} FAILED", flush=True)
    _ = itertools


if __name__ == "__main__":
    main()
