# SPDX-License-Identifier: Apache-2.0
"""Private helpers of the S7 (QSA indexer) stage tests: inputs in SGLang's layouts,
the reference (SGLang's own scoring and top-k ops plus a float64 model), the stage
kernels through B1's harness, and the in-kernel producer / observer used for timing.

Nothing here is imported by the package; run through ``run.sh`` (PYTHONPATH has
``test/kernels/qwen38_gfx1250``)."""

import math
import os

import torch

RTT_STRIDE = 262144 + 64  # req_to_token row (int32 elements), as the server's
NREQ_SLOTS = 12  # request pool slots of the test (slot 0 is SGLang's padding slot)
MTP_WIDTH = 2051 + 4  # SGLang's shared draft index row: 2048 + 3 tail, + steps + 1
TL_T0, TL_T1 = 10, 11  # timeline points of the timing build
TL_P0 = 12  # ... of its hand-off probes (12..15)


def producer_cta(S, place=None):
    """The CTA that publishes qi / cnew in a timing build: a task CTA of die 0 that holds
    no task (the prep stage's CTAs take no scoring item in a real launch either)."""
    Q = qi_mod()
    return Q.task_cta(0, Q.task_ctas(S, place or Q.PLACE) - 4)


def ly():
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    return LY


# S7_IMPL=next: the tests and the bench run ``s7/qsa_index_next.py`` (the next select, not
# yet run on a GPU) instead of the stage file; its kernels carry another name
IMPL = os.environ.get("S7_IMPL", "")
assert IMPL in ("", "next"), IMPL
IMPL_TAG = "n" if IMPL == "next" else ""


def qi_mod():
    if IMPL == "next":
        import qsa_index_next

        return qsa_index_next
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import qsa_index

    return qsa_index


def make_key(R, L, capture=False, seq_p0=True):
    from sgl_amd_mono.qwen38_flash_next.gfx1250.config import MonoBuild

    return MonoBuild(
        plan="qsa",
        nreq=R,
        ntok=L,
        rtt_stride=RTT_STRIDE,
        pos_stride=0,
        seq_p0=seq_p0 and not capture,
        first_src="mtp" if capture else "global",
        mtp_index_stride=MTP_WIDTH if capture else 0,
    )


# ---------------------------------------------------------------- kernels
_KERNELS = {}


def build(R, L, stages=("scores", "select", "merge"), capture=False, timing=False, place=None,
          probe=False, delay_ticks=1500, seq_p0=True, tag="", profile=False):  # fmt: skip
    """The launcher of a launch that runs the given indexer stages (and, with ``timing``,
    a producer CTA that publishes qi / cnew ``delay_ticks`` after entry and one observer
    CTA a row that waits for the whole ``sel`` list; ``probe``: hand-off probe CTAs)."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr import const_expr, range_constexpr, rocdl
    from flydsl.expr.typing import T

    from sgl_amd_mono.common.ops import clock, rsrc
    from sgl_amd_mono.common.plan import THREADS
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    LY, Q = ly(), qi_mod()
    place = place or Q.PLACE
    cfg = (
        R,
        L,
        tuple(stages),
        capture,
        timing,
        tuple(place),
        probe,
        profile,
        delay_ticks,
        seq_p0,
        tag,
    )
    if cfg in _KERNELS:
        return _KERNELS[cfg]
    S = R * L
    CN = LY.cnew_slots(L)
    cap = Q.task_ctas(S, place)
    prod_cta = producer_cta(S, place)

    @flyc.jit
    def producer(c):
        """Stand-in of the prep stage: qi [S][256] words from G_TEST0, the in-batch keys
        [R][64] words from G_TEST1, published once every CTA sits in its polls."""
        if c.bid == prod_cta:
            NW = 256 * S
            niw = -(-NW // THREADS)
            src = rsrc(c.gptr(LY.G_TEST0))
            qs = [fx.min(c.tid + i * THREADS, NW - 1) for i in range(niw)]
            vals = [
                fx.Int32(bo.buffer_load(src, q, vec_width=1, dtype=T.i32)) for q in qs
            ]
            kn = fx.Int32(
                bo.buffer_load(
                    rsrc(c.gptr(LY.G_TEST1)),
                    fx.min(c.tid, 64 * R - 1),
                    vec_width=1,
                    dtype=T.i32,
                )
            )
            t0 = clock()
            while fx.Int32(clock() - t0) < delay_ticks:
                rocdl.s_sleep(4)
            c.barrier()
            c.stamp(TL_T0)
            qi = c.mb(0, "qi")
            for i in range_constexpr(niw):
                if c.tid + i * THREADS < NW:
                    c.put(qi, qs[i], vals[i])
            if c.tid < 64 * R:
                c.put(c.mb(0, "cnew"), (c.tid >> 6) * (CN * 64) + (c.tid & 63), kn)

    @flyc.jit
    def observer(c):
        """Row t's consumer stand-in, on row t's die (task index ``cap - 1 - t // 2``):
        the count and a thread's own (block, loc) pair in one wait, as the sparse
        attention reads them (timing builds select 512 blocks a row)."""
        d = c.die
        q = fx.Int32(LY.DIE_CTAS - 1) - (c.dslot & (LY.DIE_CTAS - 1))
        o = fx.Int32(cap - 1) - q
        t = o * 2 + d
        if (o >= 0) & (t < S):
            sel = c.mb(0, "sel") + fx.Int64(t) * (LY.SEL_STRIDE * 8)
            c.poll([(sel, 1024, 1), (sel, c.tid * 2, 2)])
            c.barrier()
            c.stamp(TL_T1)

    @flyc.jit
    def probes(c):
        """Hand-off probes on task CTAs cap - 8 .. cap - 5 of die 0 (they run before
        the stages): when one thread sees the first / the last committed block's logit
        of row 0, when 512 threads have one pair each of the row's first segment."""
        d = c.die
        q = fx.Int32(LY.DIE_CTAS - 1) - (c.dslot & (LY.DIE_CTAS - 1))
        k = q - (cap - 8)
        ilog = c.mb(0, "ilog")
        p0 = fx.Int32(
            bo.buffer_load(rsrc(c.gptr(LY.G_SEQ)), 0, vec_width=1, dtype=T.i32)
        )
        last = fx.max((p0 >> 2) - 1, fx.Int32(0))
        if (d == 0) & (k == 0):
            if c.tid == 0:
                c.poll([(ilog, 0, 1)])
            c.barrier()
            c.stamp(TL_P0)
        if (d == 0) & (k == 1):
            if c.tid == 0:
                c.poll([(ilog, last, 1)])
            c.barrier()
            c.stamp(TL_P0 + 1)
        if (d == 0) & (k == 2):
            c.poll([(ilog, fx.min(c.tid * 16 + 15, last), 1)])
            c.barrier()
            c.stamp(TL_P0 + 2)
        if (d == 0) & (k == 3):
            c.poll([(ilog, fx.min(c.tid * 16 + 2 * e, last - 1), 2) for e in range(8)])
            c.barrier()
            c.stamp(TL_P0 + 3)

    def body(c):
        Q.PROFILE = profile  # (read while the stages are traced)
        if const_expr(timing):
            producer(c)
            c.fresh()
        if const_expr(probe):
            probes(c)
            c.fresh()
        if const_expr("scores" in stages):
            Q.stage_qsa_scores(c, 0, place)
            c.fresh()
        if const_expr("select" in stages):
            Q.stage_qsa_select(c, 0, place)
            c.fresh()
        if const_expr("merge" in stages):
            Q.stage_qsa_merge_select(c, 0, place)
            c.fresh()
        if const_expr(capture):
            Q.stage_qsa_capture_mtp(c, 0, place)
            c.fresh()
        if const_expr(timing):
            observer(c)

    name = (
        "s7_"
        + "".join(s[0] for s in stages)
        + ("c" if capture else "")
        + ("t" if timing else "")
        + ("b" if probe else "")
        + ("f" if profile else "")
        + IMPL_TAG
        + tag
    )
    key = make_key(R, L, capture, seq_p0)
    launch = build_stage_kernel(key, body, name=name, prologue=True, stamps=timing)
    _KERNELS[cfg] = (launch, key)
    return launch, key


# ---------------------------------------------------------------- inputs
class Case:
    """One launch's inputs in SGLang's layouts, and the host side of the launch.

    ``p0s``: first-row position of each request (its committed length); ``reqs``: request
    pool slots (0 = a padded request). The compressed-key cache of the layer holds random
    bf16 keys at ``req_to_token``-derived slots (random page order); the slot of the block
    a request completes inside the batch holds garbage and its key is in ``knew``.
    ``ties``: draw the keys from that many distinct vectors (exact score ties)."""

    def __init__(
        self,
        R,
        L,
        p0s,
        reqs=None,
        seed=0,
        ties=0,
        capture=False,
        stamps=False,
        seq_p0=True,
        key=None,
    ):
        from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import StageHost

        LY = ly()
        assert len(p0s) == R
        self.R, self.L, self.S = R, L, R * L
        self.p0s = list(p0s)
        self.reqs = list(reqs) if reqs is not None else list(range(1, R + 1))
        self.key = key or make_key(R, L, capture, seq_p0)
        self.host = StageHost(self.key, stamps=stamps)
        dev = self.host.dev
        self.dev = dev
        g = torch.Generator().manual_seed(seed)
        S = self.S
        # ---- request tables
        self.pos = torch.tensor(
            [p + j for p in self.p0s for j in range(L)], dtype=torch.int64, device=dev
        )
        self.req_t = torch.tensor(self.reqs, dtype=torch.int64, device=dev)
        self.seq = torch.tensor(self.p0s, dtype=torch.int64, device=dev)
        self.mamba = torch.zeros(NREQ_SLOTS + 1, dtype=torch.int32, device=dev)
        self.ids = torch.zeros(S, dtype=torch.int64, device=dev)
        # ---- page-aligned req_to_token rows (random page order, disjoint per request)
        npages = [(p + L + 63) // 64 for p in self.p0s]
        total_pages = sum(npages) + 1
        perm = (
            torch.randperm(total_pages - 1, generator=g) + 1
        )  # page 0 is never allocated
        rtt = torch.zeros(NREQ_SLOTS, RTT_STRIDE, dtype=torch.int32)
        self.pages, o = [], 0
        tok = torch.arange(64, dtype=torch.int32)
        for r in range(R):
            pg = perm[o : o + npages[r]].to(torch.int32)
            o += npages[r]
            self.pages.append(pg)
            if self.reqs[r] > 0:
                rtt[self.reqs[r], : npages[r] * 64] = (
                    pg[:, None] * 64 + tok[None, :]
                ).reshape(-1)
        self.rtt_cpu = rtt
        self.rtt = rtt.to(dev)
        # ---- compressed keys: [slots][1][128] bf16, slot = token slot // 4
        nslots = total_pages * 16
        comp = (torch.randn(nslots, 1, 128, generator=g) * 0.5).to(torch.bfloat16)
        self.nb_row = [LY_row_blocks(self.p0s[t // L], t % L) for t in range(S)]
        self.gfirst = [p // 4 for p in self.p0s]
        self.nball = [(p + L) // 4 for p in self.p0s]
        self.slots = []  # per request: compressed slot of block b
        for r in range(R):
            b = torch.arange(self.nball[r] + 16)
            pg = torch.cat([self.pages[r], self.pages[r][-1:].repeat(2)])
            rq = self.reqs[r]
            sl = (
                (pg[(b // 16).clamp(max=len(pg) - 1)].long() * 16 + b % 16)
                if rq > 0
                else b % 16
            )
            self.slots.append(sl)
        if ties:
            pool = (torch.randn(ties, 128, generator=g) * 0.5).to(torch.bfloat16)
            for r in range(R):
                idx = torch.randint(0, ties, (self.nball[r] + 16,), generator=g)
                comp[self.slots[r], 0] = pool[idx]
        # the true keys of every block a row can see, and the in-batch key
        self.keys = [comp[self.slots[r][: self.nball[r]], 0].clone() for r in range(R)]
        self.knew = torch.zeros(R, 128, dtype=torch.bfloat16)
        for r in range(R):
            if self.nball[r] > self.gfirst[r]:
                self.knew[r] = self.keys[r][self.gfirst[r]]
                # the cache slot is stale while the batch runs (prep stores it concurrently)
                comp[self.slots[r][self.gfirst[r]], 0] = (
                    torch.randn(128, generator=g) * 3
                ).to(torch.bfloat16)
        self.comp_cpu = comp
        self.comp = comp.to(dev)
        self.q = (torch.randn(S, 4, 128, generator=g) * 0.5).to(torch.bfloat16)
        # ---- pointer table
        h = self.host
        G = h.n_layers
        h.set_ptr(G, LY.G_POS, self.pos)
        h.set_ptr(G, LY.G_REQ, self.req_t)
        h.set_ptr(G, LY.G_SEQ, self.seq)
        h.set_ptr(G, LY.G_MAMBA_MAP, self.mamba)
        h.set_ptr(G, LY.G_RTT, self.rtt)
        h.set_ptr(G, LY.G_INPUT_IDS, self.ids)
        h.set_ptr(0, LY.P_COMP, self.comp)
        # staging of the timing build's producer
        self.q_stage = self.q.to(dev).contiguous().view(torch.int32).reshape(-1).clone()
        self.k_stage = (
            self.knew.to(dev).contiguous().view(torch.int32).reshape(-1).clone()
        )
        h.set_ptr(G, LY.G_TEST0, self.q_stage)
        h.set_ptr(G, LY.G_TEST1, self.k_stage)
        if capture:
            self.mtp_idx = torch.zeros(
                1, NREQ_SLOTS + 1, MTP_WIDTH, dtype=torch.int32, device=dev
            )
            self.mtp_len = torch.ones(1, NREQ_SLOTS + 1, dtype=torch.int32, device=dev)
            self.accept = torch.ones(R, dtype=torch.int32, device=dev)
            h.set_ptr(G, LY.G_MTP_INDICES, self.mtp_idx)
            h.set_ptr(G, LY.G_MTP_CAPTURED_LEN, self.mtp_len)
            h.set_ptr(G, LY.G_MTP_ACCEPT, self.accept)

    # ---- publish the stage inputs (host side; ``tag``: a device tensor inside a graph)
    def publish_prep(self, tag=None):
        LY = ly()
        h = self.host
        h.publish(0, "qi", self.q_stage.view(torch.bfloat16), tag=tag)
        CN = LY.cnew_slots(self.L)
        for r in range(self.R):
            if self.nball[r] > self.gfirst[r]:
                h.publish(
                    0,
                    "cnew",
                    self.k_stage.view(torch.bfloat16)[r * 128 : (r + 1) * 128],
                    pair0=r * CN * 64,
                    tag=tag,
                )

    def publish_ilog(self, logits, tag=None):
        """``logits``: list (row) of float32 [nb_t] tensors (rows that select by score),
        and the scoring CTAs' done flags the select tasks wait for."""
        LY = ly()
        publish_score_flags(self.host, self.R, tag)
        for t, lg in enumerate(logits):
            if lg is not None and lg.numel():
                self.host.publish(
                    0, "ilog", lg.to(torch.float32), pair0=t * LY.MAX_BLOCKS, tag=tag
                )

    # ---- references
    def ref_logits64(self):
        """float64 [nb_t] logits of every row (the formula on the bf16 values)."""
        L = self.L
        scale = float(torch.tensor(math.sqrt(128.0), dtype=torch.float32))
        out = []
        for t in range(self.S):
            r, nb = t // L, self.nb_row[t]
            k = self.keys[r][:nb].double()
            q = self.q[t].double()
            out.append(torch.relu(k @ q.T).sum(-1) / scale)
        return out

    def sglang_logits(self):
        """SGLang's own scoring (Triton ``triton_qsa_mqa_decode`` on gfx1250) on the
        same cache with the in-batch keys in place: float32 [S, max_blocks]."""
        from sglang.srt.layers.attention.qsa.mqa import qsa_mqa_decode

        L = self.L
        cache = self.comp_cpu.clone()
        for r in range(self.R):
            if self.nball[r] > self.gfirst[r]:
                cache[self.slots[r][self.gfirst[r]], 0] = self.knew[r]
        cache = cache.to(self.dev).reshape(-1, 16, 1, 128)
        max_pages = max(len(p) for p in self.pages)
        table = torch.zeros(self.S, max_pages, dtype=torch.int32)
        for t in range(self.S):
            pg = self.pages[t // L]
            if self.reqs[t // L] > 0:
                table[t, : len(pg)] = pg
        lens = torch.tensor(self.nb_row, dtype=torch.int32, device=self.dev)
        return qsa_mqa_decode(
            self.q.to(self.dev), cache, table.to(self.dev), lens, max_pages * 16,
            min_scored_len=512, rows_per_request=L, num_query_heads=4,
        )  # fmt: skip

    def sglang_topk(self, logits):
        """SGLang's top-512 (aiter's stable FlyDSL radix select on gfx1250) of float32
        [S, width] logits: int32 [S, 512], -1 padded."""
        from sglang.srt.layers.attention.qsa.kernel import qsa_decode_topk

        lens = torch.tensor(self.nb_row, dtype=torch.int32, device=self.dev)
        return qsa_decode_topk(logits.contiguous(), lens, 512)

    def loc_of(self, t, blocks):
        """KV location of the first token of ``blocks`` (a long tensor) of row t."""
        rq = self.reqs[t // self.L]
        return self.rtt_cpu[rq][(blocks.long() * 4)]

    # ---- read the stage outputs
    def read_ilog(self, t, check=True):
        LY = ly()
        nb = self.nb_row[t]
        return self.host.read(
            0, "ilog", pairs=nb, pair0=t * LY.MAX_BLOCKS, check=check
        ).cpu()

    def read_sel(self, t):
        """(count, blocks [count], locs [count]) of row t; every read pair's tag checked."""
        LY = ly()
        base = t * LY.SEL_STRIDE
        n = int(self.host.read(0, "sel", pairs=1, pair0=base + 1024)[0])
        if n == 0:
            return (
                0,
                torch.zeros(0, dtype=torch.int32),
                torch.zeros(0, dtype=torch.int32),
            )
        v = self.host.read(0, "sel", pairs=2 * n, pair0=base).cpu().view(n, 2)
        return n, v[:, 0], v[:, 1]

    def run(self, launch, sync=True):
        self.host.run(launch, sync=sync)
        if sync:
            assert self.host.error_words() == [0, 0, 0], self.host.error_words()


def publish_score_flags(host, R, tag=None):
    """The done flags of the scoring stage (``cand_k`` pairs 0 .. 255; the next
    implementation's select tasks wait for them), for a launch whose logits the host
    publishes."""
    Q = qi_mod()
    if hasattr(Q, "NFLAG"):
        flags = torch.ones(Q.NFLAG, dtype=torch.int32, device=host.dev)
        host.publish(0, "cand_k", flags, tag=tag)


def LY_row_blocks(p0, j):
    return (p0 + j + 1) // 4


def stable_topk(logit_bits_f32, k=512):
    """The reference selection on the host: the k largest in aiter's order (-0.0 < +0.0,
    NaN largest), ties to the smallest index; returns sorted block indices."""
    x = logit_bits_f32.detach().cpu().contiguous()
    bits = x.view(torch.int32).long()
    o = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    o = torch.where((bits & 0x7FFFFFFF) > 0x7F800000, torch.full_like(o, 0x7FFFFFFF), o)
    n = o.numel()
    if n <= k:
        return torch.arange(n)
    order = torch.argsort(-o, stable=True)  # descending key, ascending index among ties
    return torch.sort(order[:k]).values
