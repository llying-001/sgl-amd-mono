# SPDX-License-Identifier: Apache-2.0
"""Private helpers of the S6 (QSA prep) stage tests: the ``v_rsq_f32`` oracle, the
stage kernel through B1's harness, the host side of a step (pointer table, mailbox
publish / read) and the in-kernel producer / observers used for timing.

Nothing here is imported by the package; run through ``run.sh`` (PYTHONPATH has
``test/kernels/qwen38_gfx1250/s6``)."""

import torch

G, TH = 256, 512


def ly():
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    return LY


# ---------------------------------------------------------------- v_rsq_f32 oracle
class HwRsq:
    """``v_rsq_f32`` of fp32 tensors on the device (a 256 x 512 harness launch a chunk of
    131072 values): the reference's stand-in for ``rsqrtf`` / ``tl.rsqrt``."""

    @staticmethod
    def build():
        import flydsl.compiler as flyc
        from aiter.ops.flydsl.kernels import buffer_ops as bo
        from flydsl.expr.typing import T

        from sgl_amd_mono.common.ops import hw_rsq
        from sgl_amd_mono.qwen38_flash_next.gfx1250.base import rsrc
        from sgl_amd_mono.qwen38_flash_next.gfx1250.config import MonoBuild
        from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

        LY = ly()

        @flyc.jit
        def body(c):
            src = rsrc(c.gptr(LY.G_TEST0), G * TH * 4)
            dst = rsrc(c.gptr(LY.G_TEST1), G * TH * 4)
            i = c.bid * TH + c.tid
            x = bo.buffer_load(src, i, vec_width=1, dtype=T.f32)
            bo.buffer_store(hw_rsq(x), dst, i)

        key = MonoBuild(plan="qsa", nreq=1, ntok=4)
        return build_stage_kernel(key, body, name="s6_rsq"), key

    def __init__(self):
        from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import StageHost

        LY = ly()
        self.launch, key = self.build()
        self.host = StageHost(key)
        dev = self.host.dev
        self.x = torch.ones(G * TH, dtype=torch.float32, device=dev)
        self.y = torch.zeros(G * TH, dtype=torch.float32, device=dev)
        self.host.set_ptr(self.host.n_layers, LY.G_TEST0, self.x)
        self.host.set_ptr(self.host.n_layers, LY.G_TEST1, self.y)

    def __call__(self, v):
        flat = v.reshape(-1).to(self.x.device, torch.float32)
        out = torch.empty_like(flat)
        n = G * TH
        for i in range(0, flat.numel(), n):
            part = flat[i : i + n]
            self.x[: part.numel()] = part
            self.host.run(self.launch)
            out[i : i + part.numel()] = self.y[: part.numel()]
        assert self.host.error_words() == [0, 0, 0]
        return out.reshape(v.shape).to(v.device)


def triton_rsqrt(v):
    """``tl.rsqrt`` of an fp32 tensor (what SGLang's Triton norm kernels call)."""
    import triton
    import triton.language as tl

    @triton.jit
    def _k(x_ptr, o_ptr, n, B: tl.constexpr):
        offs = tl.program_id(0) * B + tl.arange(0, B)
        m = offs < n
        x = tl.load(x_ptr + offs, mask=m, other=1.0)
        tl.store(o_ptr + offs, tl.rsqrt(x), mask=m)

    flat = v.reshape(-1).contiguous()
    out = torch.empty_like(flat)
    _k[(-(-flat.numel() // 256),)](flat, out, flat.numel(), B=256)
    return out.reshape(v.shape)


# ---------------------------------------------------------------- the stage kernel
def prep_mod():
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import qsa_prep

    return qsa_prep


def make_key(R, L, rtt_stride, ring=8, seq_p0=True, mrope=True, kv_fp8=False):
    """The build key of a QSA launch of R x L rows on pools of these strides. ``mrope``:
    the positions are [3, S] (else 1-D text positions: the three axes read one row)."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250.config import MonoBuild

    return MonoBuild(
        plan="qsa",
        nreq=R,
        ntok=L,
        rtt_stride=rtt_stride,
        pos_stride=R * L if mrope else 0,
        seq_p0=seq_p0,
        ring=ring,
        kv_fp8=kv_fp8,
    )


_KERNELS = {}


def build(key, place=None, index=True, stamps=False, tag=""):
    """The harness launcher of a launch that runs the launch prologue and ``stage_qsa_prep``."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    P = prep_mod()
    place = place or P.PLACE
    cfg = (key, tuple(place), index, stamps, tag)
    if cfg not in _KERNELS:
        name = f"s6prep_i{int(index)}p{'_'.join(str(x) for x in place)}{tag}"
        _KERNELS[cfg] = build_stage_kernel(
            key,
            lambda c: P.stage_qsa_prep(c, 0, place, index),
            name=name,
            prologue=True,
            stamps=stamps,
        )
    return _KERNELS[cfg]


class PrepHost:
    """The host side of prep steps on a ``ref.Case``: the pointer table over the case's
    own tensors (the kernel writes the case's pools in place), publish of ``qp``, read
    of the four output mailboxes."""

    def __init__(
        self,
        case,
        place=None,
        index=None,
        seq_p0=True,
        stamps=False,
        launch=None,
        pos1d=False,
    ):
        from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import StageHost

        LY = ly()
        self.case, c = case, case
        self.index = case.index if index is None else index
        # ``pos1d``: 1-D text positions (the forward of a request without images passes
        # them): the three axes read one row
        mrope = not pos1d
        self.pos = c.pos3[0].contiguous() if pos1d else c.pos3
        if pos1d:
            assert bool((c.pos3 == c.pos3[:1]).all()), "1-D positions need equal axes"
        self.key = make_key(
            c.R, c.L, c.rtt.stride(0), ring=c.ring_n, seq_p0=seq_p0, mrope=mrope,
            kv_fp8=c.kv_fp8,
        )  # fmt: skip
        self.launch = launch or build(self.key, place, self.index, stamps)
        self.host = h = StageHost(self.key, stamps=stamps)
        dev = h.dev
        self.mamba = torch.zeros(c.rtt.shape[0] + 1, dtype=torch.int32, device=dev)
        for slot, t in (
            (LY.P_QNORM, c.qn), (LY.P_KNORM, c.kn), (LY.P_IQNORM, c.iqn), (LY.P_IKNORM, c.ikn),
            (LY.P_KBUF, c.kbuf), (LY.P_VBUF, c.vbuf), (LY.P_RING, c.ring), (LY.P_COMP, c.comp),
        ):  # fmt: skip
            h.set_ptr(0, slot, t)
        h.ptab[0 * LY.N_PTR + LY.P_RP_STORE] = 1
        g = h.n_layers
        for slot, t in (
            (LY.G_POS, self.pos), (LY.G_LOC, c.loc), (LY.G_REQ, c.req), (LY.G_SEQ, c.seq),
            (LY.G_RTT, c.rtt), (LY.G_COS, c.cos_sin), (LY.G_ROPEPOS, c.rope_pos),
            (LY.G_MAMBA_MAP, self.mamba),
        ):  # fmt: skip
            h.set_ptr(g, slot, t)

    def publish(self, tag=None):
        self.host.publish(0, "qp", self.case.qp, tag=tag)

    def outputs(self):
        """The mailboxes after a launch: every pair the stage must write is checked for
        the launch's tag; ``cnew_ok`` [R] says whether a request's slot 0 was written."""
        h, c = self.host, self.case
        S, R = c.S, c.R
        out = {
            "q": h.read(0, "q").view(S, 24, 256).clone(),
            "kvnew": h.read(0, "kvnew").view(S, 1024).clone(),
        }
        if self.index:
            out["qi"] = h.read(0, "qi").view(S, 4, 128).clone()
            cn = ly().cnew_slots(c.L)
            w = h.written(0, "cnew").view(R, cn, 64)
            assert not bool(w[:, 1:].any()), "cnew: pairs past slot 0 written"
            ok = w[:, 0].all(dim=1)
            assert bool((w[:, 0].any(dim=1) == ok).all()), "cnew: a slot partly written"
            out["cnew"] = h.read(0, "cnew", check=False).view(R, cn, 128)[:, 0].clone()
            out["cnew"][~ok] = 0
            out["cnew_ok"] = ok
        else:
            assert not bool(h.written(0, "qi").any()) and not bool(
                h.written(0, "cnew").any()
            )
        return out

    def step(self):
        """Publish ``qp``, launch, read; the step is moved on."""
        self.publish()
        self.host.run(self.launch)
        assert self.host.error_words() == [0, 0, 0], self.host.error_words()
        out = self.outputs()
        self.host.next_step()
        return out


# ---------------------------------------------------------------- timing build
# timeline points (the harness stamps 0..2)
TL_T0, TL_QI, TL_CNEW, TL_Q, TL_KV = 3, 4, 5, 6, 7
TL_HOOK = 8  # + the stage's HK_* point (thread 0 of a CTA: the tasks of its wave 0)
PROD_MAX = 56  # producer CTAs of the q / k / v part of ``qp`` in a timing build
OBS_QI = (0, 128)  # die slots of the qi observers (die 0, die 1)
OBS_CN = (1, 129)  # die slots of the cnew observers
COND_SLOT = 2  # die slot of the conductor (publishes the producers' start time)
OBS_ROW_BASE = (
    16  # "spread" base of the per-row q / kvnew observers (row t on die t % 2)
)
IDX_ROW_PAIRS = 320  # pairs of a row's index part (4 x 128 index q + 128 index k)


def timing_geom(S):
    """(pairs a row's q / k / v part, pairs a main producer thread publishes, main
    producer CTAs, pairs an index producer thread publishes, index producer CTAs) of a
    timing build."""
    LY = ly()
    main_row = LY.QP_ROWS // 2 - IDX_ROW_PAIRS
    per = -(-S * main_row // (TH * PROD_MAX))
    peri = -(-S * IDX_ROW_PAIRS // (TH * 10))
    return (
        main_row,
        per,
        -(-S * main_row // (TH * per)),
        peri,
        -(-S * IDX_ROW_PAIRS // (TH * peri)),
    )


def timing_ctas(S, R, place, index, prod, pidx):
    """Host mirror of a timing build's roles: dict of CTA lists."""
    LY, P = ly(), prep_mod()
    _, per, nprod, _, nidx = timing_geom(S)
    roles = {
        "prod": [LY.task_cta(k, *prod) for k in range(nprod)],
        "prod_idx": [LY.task_cta(k, *pidx) for k in range(nidx)],
        "obs_qi": [LY.slot_cta(s) for s in OBS_QI],
        "obs_cn": [LY.slot_cta(s) for s in OBS_CN],
        "cond": [LY.slot_cta(COND_SLOT)],
        "obs_row": [LY.task_cta(t, OBS_ROW_BASE, "spread") for t in range(S)],
        "prep_idx": sorted(
            {P.index_task_cta(k, place)[0] for k in range(P.index_tasks(S, R, index))}
        ),
        "prep_row": sorted(
            {P.row_task_cta(t, u, place)[0] for t in range(S) for u in (0, 16)}
        ),
    }
    seen = {}
    for name, ctas in roles.items():
        for b in ctas:
            assert b not in seen, f"timing build: CTA {b} is both {seen[b]} and {name}"
            seen[b] = name
    return roles


def build_timing(
    key,
    place=None,
    index=True,
    delay_ticks=3000,
    prod=(96, "spread"),
    pidx=(218, "die"),
    tag="",
):
    """A launch that measures the stage inside one launch. A conductor CTA publishes a
    start time ``delay_ticks`` after its entry; at that tick (wave 0 of each producer
    CTA watches the clock, the CTA's other waves wait for it at an LDS barrier) the
    producer CTAs publish ``qp`` from the words at G_TEST0 and stamp TL_T0: the index
    part of every row (320 pairs a row) by the ``pidx`` producers (default die 1, where
    S2 computes the index tiles), the q / gate / k / v part by the ``prod`` producers
    (default both dies). The stage runs. Observer CTAs wait for every pair of ``qi`` /
    ``cnew`` (one observer a die) and of each row's ``q`` / ``kvnew`` (on the row's die)
    and stamp TL_QI / TL_CNEW / TL_Q / TL_KV."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr import const_expr, range_constexpr, rocdl
    from flydsl.expr.typing import T

    from sgl_amd_mono.common.ops import clock, rsrc
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    LY, P = ly(), prep_mod()
    place = place or P.PLACE
    cfg = (
        "timing",
        key,
        tuple(place),
        index,
        delay_ticks,
        tuple(prod),
        tuple(pidx),
        tag,
    )
    if cfg in _KERNELS:
        return _KERNELS[cfg]
    S, R, L = key.nreq * key.ntok, key.nreq, key.ntok
    QPP = LY.QP_ROWS // 2
    MAIN, PER, NPROD, PERI, NIDX = timing_geom(S)
    CN = LY.cnew_slots(L)
    timing_ctas(S, R, place, index, prod, pidx)

    @flyc.jit
    def conductor(c):
        if c.dslot == COND_SLOT:
            if c.tid == 0:
                t = clock() + fx.Int64(delay_ticks)
                c.put(c.mb(0, "sel"), 0, fx.Int32(t), split=False)
                c.put(c.mb(0, "sel"), 1, fx.Int32(t >> 32), split=False)

    @flyc.jit
    def publish_at(c, gs, oks):
        """Pairs ``gs`` of ``qp`` (this lane's, where ``oks``) := the words at G_TEST0,
        at the conductor's tick."""
        src = rsrc(c.gptr(LY.G_TEST0))
        vals = [fx.Int32(bo.buffer_load(src, g, vec_width=1, dtype=T.i32)) for g in gs]
        got = c.poll([(c.mb(0, "sel"), 0, 2)])
        t_go = (fx.Int64(got[0][1]) << 32) | fx.Int64(fx.Uint32(got[0][0]))
        if c.wave == 0:
            while fx.Int32(clock() - t_go) < 0:
                rocdl.s_sleep(1)
        c.barrier()
        c.stamp(TL_T0)
        qp = c.mb(0, "qp")
        for i in range_constexpr(len(gs)):
            if oks[i]:
                c.put(qp, gs[i], vals[i])

    @flyc.jit
    def producers(c):
        kp = c.placed(*prod)
        if kp < NPROD:  # q / gate / k / v part: element m of the rows' main pairs
            ms = [(kp * PER + i) * TH + c.tid for i in range(PER)]
            mc = [fx.min(m, S * MAIN - 1) for m in ms]
            publish_at(
                c,
                [(m // MAIN) * QPP + m % MAIN for m in mc],
                [m < S * MAIN for m in ms],
            )
        ki = c.placed(*pidx)
        if ki < NIDX:  # the index part of every row
            ms = [(ki * PERI + i) * TH + c.tid for i in range(PERI)]
            mc = [fx.min(m, S * IDX_ROW_PAIRS - 1) for m in ms]
            publish_at(
                c,
                [(m // IDX_ROW_PAIRS) * QPP + MAIN + m % IDX_ROW_PAIRS for m in mc],
                [m < S * IDX_ROW_PAIRS for m in ms],
            )

    @flyc.jit
    def observers(c):
        if const_expr(index):
            if (c.dslot == OBS_QI[0]) | (c.dslot == OBS_QI[1]):
                nw = 256 * S
                niw = -(-nw // TH)
                qs = [fx.min(c.tid + i * TH, nw - 1) for i in range(niw)]
                c.poll([(c.mb(0, "qi"), q, 1) for q in qs], batch=niw)
                c.barrier()
                c.stamp(TL_QI)
            if (c.dslot == OBS_CN[0]) | (c.dslot == OBS_CN[1]):
                ok = c.tid < 64 * R
                i = fx.min(c.tid, 64 * R - 1)
                c.poll([(c.mb(0, "cnew"), (i >> 6) * (CN * 64) + (i & 63), 1, ok)])
                c.barrier()
                c.stamp(TL_CNEW)
        t = c.placed(OBS_ROW_BASE, "spread")
        if t < S:
            cps = [c.tid + i * TH for i in range(3)]
            c.poll([(c.mb(0, "q"), t * 3072 + 2 * cp, 2) for cp in cps])
            c.barrier()
            c.stamp(TL_Q)
            c.poll([(c.mb(0, "kvnew"), t * 512 + c.tid, 1)])
            c.barrier()
            c.stamp(TL_KV)

    def hook(c, k):
        c.stamp(TL_HOOK + k)

    def body(c):
        conductor(c)
        producers(c)
        P.stage_qsa_prep(c, 0, place, index, hook)
        observers(c)

    name = (
        f"s6time_i{int(index)}p{'_'.join(str(x) for x in place)}d{delay_ticks}"
        f"b{prod[0]}{prod[1]}i{pidx[0]}{pidx[1]}{tag}"
    )
    _KERNELS[cfg] = build_stage_kernel(
        key, flyc.jit(body), name=name, prologue=True, stamps=True
    )
    return _KERNELS[cfg]


class TimingHost(PrepHost):
    """A timing build on a case: ``qp`` is published in-kernel by the producer CTAs (its
    words come from G_TEST0), the observers' stamps land in the timeline."""

    def __init__(
        self,
        case,
        place=None,
        delay_ticks=3000,
        prod=(96, "spread"),
        pidx=(218, "die"),
        tag="",
    ):
        P = prep_mod()
        self.place = place or P.PLACE
        mrope = case.pos3.dim() == 2
        key = make_key(
            case.R,
            case.L,
            case.rtt.stride(0),
            ring=case.ring_n,
            seq_p0=True,
            mrope=mrope,
        )
        launch = build_timing(key, self.place, case.index, delay_ticks, prod, pidx, tag)
        super().__init__(case, place=self.place, stamps=True, launch=launch)
        self.words = case.qp.contiguous().view(torch.int32).reshape(-1).clone()
        self.host.set_ptr(self.host.n_layers, ly().G_TEST0, self.words)
        self.roles = timing_ctas(case.S, case.R, self.place, case.index, prod, pidx)
        self.graph = None

    def eager(self):
        self.host.run(self.launch)
        assert self.host.error_words() == [0, 0, 0], self.host.error_words()
        out = self.outputs()
        self.host.next_step()
        return out

    def warm(self, seconds=1.5):
        """Replay for ``seconds``: an MI455 that sat idle for a few seconds (imports,
        compiles) runs its first launches slower."""
        import time

        if self.graph is None:
            self.graph = self.host.capture(self.launch)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            for _ in range(200):
                self.graph.replay()
            torch.cuda.synchronize()

    def replay(self):
        """One graph replay -> latencies in us: ``qi`` / ``cnew`` (observer on die 0,
        die 1) from the tick the last index producer published; ``q`` / ``kvnew`` [rows]
        from the last producer's; ``spread``: how far apart the producers' stamps are."""
        if self.graph is None:
            self.graph = self.host.capture(self.launch)
        self.graph.replay()
        torch.cuda.synchronize()
        assert self.host.error_words() == [0, 0, 0], self.host.error_words()
        tl = self.host.timeline.cpu()
        us = 1e6 / 99.85e6
        ti = tl[self.roles["prod_idx"], TL_T0]
        ta = torch.cat([ti, tl[self.roles["prod"], TL_T0]])
        t_idx, t_all = int(ti.max()), int(ta.max())
        res = {"spread": (int(ta.max()) - int(ta.min())) * us}
        if self.case.index:
            res["qi"] = tuple(
                (int(tl[b, TL_QI]) - t_idx) * us for b in self.roles["obs_qi"]
            )
            res["cnew"] = tuple(
                (int(tl[b, TL_CNEW]) - t_idx) * us for b in self.roles["obs_cn"]
            )
        res["q"] = [(int(tl[b, TL_Q]) - t_all) * us for b in self.roles["obs_row"]]
        res["kvnew"] = [(int(tl[b, TL_KV]) - t_all) * us for b in self.roles["obs_row"]]
        # the stage's own stamps (the tasks of wave 0 of their CTAs): inputs arrived /
        # outputs issued, from the same ticks
        P = prep_mod()
        c = self.case
        n_iq = P.IH * c.S
        wave0 = [
            k
            for k in range(P.index_tasks(c.S, c.R, c.index))
            if P.index_task_cta(k, self.place)[1] == 0
        ]
        iq = [P.index_task_cta(k, self.place)[0] for k in wave0 if k < n_iq]
        ck = [P.index_task_cta(k, self.place)[0] for k in wave0 if k >= n_iq]
        qc = [P.row_task_cta(t, u, self.place)[0] for t in range(c.S) for u in (0, 16)]
        for name, ctas, t0, pts in (
            ("iq", iq, t_idx, (P.HK_IQ_IN, P.HK_IQ_OUT)),
            ("ck", ck, t_idx, (P.HK_CK_IN, P.HK_CK_OUT)),
            ("qt", qc, t_all, (P.HK_Q_IN, P.HK_Q_OUT)),
        ):
            if ctas:
                res[name + "_in"] = max(int(tl[b, TL_HOOK + pts[0]]) for b in ctas) - t0
                res[name + "_out"] = (
                    max(int(tl[b, TL_HOOK + pts[1]]) for b in ctas) - t0
                )
                res[name + "_in"] *= us
                res[name + "_out"] *= us
        return res


# ---------------------------------------------------------------- graph replay
def capture_step(ph):
    """A CUDA graph of one prep step of ``ph`` (a ``PrepHost``): [publish ``qp`` from the
    case's tensor with the device-side tag; the launch; copies of the output regions and
    of the tag; step += 1]. Returns (graph, snapshot dict)."""
    h = ph.host
    names = ("q", "kvnew", "qi", "cnew") if ph.index else ("q", "kvnew")
    snap = {n: torch.zeros_like(h.region(0, n)) for n in names}
    snap["tag"] = torch.zeros(1, dtype=torch.int32, device=h.dev)

    def before():
        ph.publish(tag=h.tag_dev())

    def after():
        for n in names:
            snap[n].copy_(h.region(0, n))
        snap["tag"].copy_(h.tag_dev())

    return h.capture(ph.launch, before=before, after=after), snap


def snapshot_outputs(ph, snap):
    """The outputs of a replayed step from its region snapshots (tags checked)."""
    c = ph.case
    S, R = c.S, c.R
    tag = int(snap["tag"])

    def vals(name, must=True):
        reg = snap[name]
        ok = reg[:, 1] == tag
        if must:
            assert bool(ok.all()), (
                f"{name}: {int((~ok).sum())} pairs not written in the replay"
            )
        return reg[:, 0].contiguous().view(torch.bfloat16), ok

    out = {
        "q": vals("q")[0].view(S, 24, 256).clone(),
        "kvnew": vals("kvnew")[0].view(S, 1024).clone(),
    }
    if ph.index:
        out["qi"] = vals("qi")[0].view(S, 4, 128).clone()
        cn = ly().cnew_slots(c.L)
        v, ok = vals("cnew", must=False)
        w = ok.view(R, cn, 64)
        assert not bool(w[:, 1:].any())
        okr = w[:, 0].all(dim=1)
        out["cnew"] = v.view(R, cn, 128)[:, 0].clone()
        out["cnew"][~okr] = 0
        out["cnew_ok"] = okr
    return out


# ---------------------------------------------------------------- asm statistics
def asm_stats(launch):
    """Compile ``launch`` (no launch) and return (stats dict, disassembly) of its code
    object: code bytes, instructions, VGPRs / SGPRs, spills, LDS bytes. None without the
    LLVM tools of the ROCm image."""
    import os
    import re
    import subprocess
    import tempfile

    import flydsl.compiler as flyc
    import flydsl.expr as fx

    bins = [
        os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "lib/llvm/bin"),
        "/opt/rocm/lib/llvm/bin",
    ]
    llvm = next(
        (b for b in bins if os.path.exists(os.path.join(b, "llvm-readelf"))), None
    )
    if llvm is None:
        return None
    cf = flyc.compile(launch, 0, 0, 0, 0, 0, 0, fx.Stream(None), compile_only=True)
    (elf,) = list(cf.binaries().values())
    with tempfile.NamedTemporaryFile(suffix=".elf") as f:
        f.write(elf)
        f.flush()
        notes = subprocess.run(
            [f"{llvm}/llvm-readelf", "--notes", "-s", f.name],
            capture_output=True,
            text=True,
        ).stdout
        asm = subprocess.run(
            [f"{llvm}/llvm-objdump", "-d", "--mcpu=gfx1250", f.name],
            capture_output=True,
            text=True,
        ).stdout

    def field(name):
        m = re.search(rf"\.{name}:\s+(\S+)", notes)
        return int(m.group(1)) if m and m.group(1).isdigit() else None

    name = re.search(r"\.name:\s+(\S+)", notes)
    size = (
        re.search(
            rf"\s(\d+)\s+FUNC\s+GLOBAL\s+\S+\s+\d+\s+{re.escape(name.group(1))}\s",
            notes,
        )
        if name
        else None
    )
    ops = [
        ln.split("//")[0].split()[0]
        for ln in asm.splitlines()
        if "//" in ln and ln.split("//")[0].split()
    ]
    return {
        "code_bytes": int(size.group(1)) if size else None,
        "instructions": len(ops),
        "vgpr_count": field("vgpr_count"),
        "sgpr_count": field("sgpr_count"),
        "vgpr_spill": field("vgpr_spill_count"),
        "sgpr_spill": field("sgpr_spill_count"),
        "lds_bytes": field("group_segment_fixed_size"),
        "private_segment_bytes": field("private_segment_fixed_size"),
    }, asm
