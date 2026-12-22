# SPDX-License-Identifier: Apache-2.0
"""Reference of the QSA prep (``stage_qsa_prep``) as OUR SGLang computes it on gfx1250.

Two implementations of one step over explicit tensors (a ``Case``):

* ``prep_ref``: torch, every rounding and every sum order written out. It is the bit-level
  model of the kernel's arithmetic.
* ``prep_sglang``: SGLang's own ops on the same tensors, in the order its verify graph
  runs them: ``fused_qk_gemma_rmsnorm_with_gate`` (Triton) -> ``triton_mrope_fused``
  (Triton) -> KV store; the graph metadata kernel (``_qsa_graph_row_metadata_kernel``:
  ring slots, group members, write locations) -> ``qsa_index_q_norm_rope_store`` (JIT) ->
  ``qsa_index_k_compress_store`` (JIT).

``test_stage_qsa_prep.py`` proves ``prep_ref`` against ``prep_sglang`` and the kernel
against both. The arithmetic was read off the code SGLang's kernels compile to on gfx1250
(the hipcc object of ``qsa_indexer.cuh`` and Triton's ``.amdgcn`` of the norm / RoPE
kernels) and confirmed bit for bit on 2 M to 25 M elements (``probe_numerics.py``;
fp32 unless noted, ``bf`` = round to bf16, nearest even):

* Gemma norm of a row x of n: ``bf((x * rsq(ss / n + 1e-6)) * (1 + w))``, ``rsq`` the
  device's ``v_rsq_f32`` (``rsqrtf`` and ``tl.rsqrt`` are ``__ocml_rsqrt_f32`` =
  ``llvm.amdgcn.rsq``; torch.rsqrt is NOT: it rounds correctly, v_rsq_f32 is one ulp
  off for one input in nine), ``ss`` the sum of the exact squares in the kernel's order:
    - index rows (n = 128, ``qsa_gemma_norm_row``): 16 sequential sums of 8 consecutive
      elements, then the xor butterfly (8, 4, 2, 1) over the 16;
    - attention rows (n = 256, Triton ``tl.sum``, layout sizePerThread 2 x 32 lanes x 4
      warps): the two squares of a lane; in each 16-lane row of a warp the butterfly
      (8, 4, 2, 1); the warp's two rows; the butterfly (2, 1) over the four warps.
* RoPE of the first 64 dims, pair i = (d, d + 32), position of the pair's MRoPE axis,
  cos / sin from the fp32 table:
    - attention rows (Triton, FP fusion on): ``bf(fma(x1, c, -(x2 s)))``,
      ``bf(fma(x2, c, x1 s))`` with the fp32 c, s;
    - index rows (hipcc: ``v_pk_mul_bf16`` + ``v_fma_mixlo/hi_bf16``): ``c = bf(cos)``,
      ``s = bf(sin)``; ``bf(fma(x1, c, -bf(x2 s)))``, ``bf(fma(x2, c, bf(x1 s)))``: the
      source's rounding of the first product is contracted away by the compiler.
* Compressed key of a group: ``m = bf((((k0 + k1) + k2) + k3) * 0.25)`` of the raw keys,
  oldest first; index norm of m with ``k_layernorm``; index RoPE at the RoPE position
  stored for the group's first member.
"""

from dataclasses import dataclass, field

import torch

QH, KVH, HD = 24, 2, 256
IH, ID = 4, 128
ROT, HALF = 64, 32
RATIO = 4
EPS = 1e-6
SECTION = (11, 11, 10)
QP_ROWS = QH * 2 * HD + 2 * KVH * HD + (IH + 1) * ID  # 13952
QP_K_OFF = QH * 2 * HD
QP_V_OFF = QP_K_OFF + KVH * HD
QP_IDX_OFF = QP_V_OFF + KVH * HD
F32, BF, FP8 = torch.float32, torch.bfloat16, torch.float8_e4m3fn

# the arithmetic of SGLang's kernels (module docstring); ``probe_numerics.py`` tries the others
ATTN_SUM = ("triton",)  # see ``ssq_attn``
ATTN_ROPE = "fma"
INDEX_ROPE = (True, "fmar")  # (cos / sin rounded to bf16, pair arithmetic)
COMP_MEAN = "round"  # the group mean the norm multiplies: rounded to bf16 ("round") or not ("raw")


def axis_map():
    """MRoPE axis of rotary pair i (interleaved sections [11, 11, 10])."""
    ax = [0] * HALF
    for a in (1, 2):
        for lane in range(a, min(3 * SECTION[a], HALF), 3):
            ax[lane] = a
    return ax


def bf(x):
    """fp32 -> bf16 (nearest even) -> fp32."""
    return x.to(BF).to(F32)


def fma32(a, b, c):
    """``a * b + c`` of fp32 tensors rounded once (v_fma_f32): the product is exact in
    fp64; the sum is rounded to odd there, so the final rounding to fp32 is the only one."""
    p = a.double() * b.double()
    c = c.double()
    s = p + c
    bb = s - p
    err = (p - (s - bb)) + (c - bb)
    si = s.view(torch.int64)
    need = (err != 0) & ((si & 1) == 0)
    step = torch.where((err > 0) == (s > 0), 1, -1)
    si = torch.where(need, si + step, si)
    return si.view(torch.float64).to(F32)


RSQ = None  # the v_rsq_f32 oracle (a callable on fp32 tensors), set by the test; None: torch.rsqrt


def rsq(x):
    """``v_rsq_f32`` of x (what ``rsqrtf`` / ``tl.rsqrt`` compile to on the device:
    ``__ocml_rsqrt_f32`` = ``llvm.amdgcn.rsq``). torch.rsqrt is not it (torch rounds
    correctly; v_rsq_f32 is off by one ulp for one input in nine)."""
    if RSQ is not None:
        return RSQ(x)
    return torch.rsqrt(x)


def _butterfly(v, offs):
    n = v.shape[-1]
    idx = torch.arange(n, device=v.device)
    for off in offs:
        v = v + v[..., idx ^ off]
    return v[..., 0]


def ssq_index(x):
    """Sum of squares of [.., 128] in the order of SGLang's ``qsa_gemma_norm_row``."""
    g = (x * x).reshape(*x.shape[:-1], 16, 8)
    s = g[..., 0]
    for i in range(1, 8):
        s = s + g[..., i]
    return _butterfly(s, (8, 4, 2, 1))


def ssq_tri(x, tpw, nw, inter="bfly"):
    """Sum of squares of [.., n] as a Triton ``tl.sum`` reduces it: ``nw`` warps of
    ``tpw`` lanes, a lane holds n / (tpw nw) consecutive elements (summed in order),
    the xor butterfly inside a warp, then over the warps."""
    n = x.shape[-1]
    ept = n // (tpw * nw)
    g = (x * x).reshape(*x.shape[:-1], nw, tpw, ept)
    s = g[..., 0]
    for i in range(1, ept):
        s = s + g[..., i]
    offs, o = [], tpw // 2
    while o >= 1:
        offs.append(o)
        o //= 2
    w = _butterfly(s, offs)
    if inter == "seq":
        t = w[..., 0]
        for i in range(1, nw):
            t = t + w[..., i]
        return t
    offs, o = [], nw // 2
    while o >= 1:
        offs.append(o)
        o //= 2
    return _butterfly(w, offs)


def ssq_attn(x, kind=None):
    """Sum of squares of [.., 256] in the order of SGLang's Triton norm kernel (``kind``
    ("triton",), the default), or of a candidate order (the probe's)."""
    kind = kind or ATTN_SUM
    if kind[0] == "triton":
        g = (x * x).reshape(
            *x.shape[:-1], 4, 2, 16, 2
        )  # warp, 16-lane row, lane, element
        r = _butterfly(g[..., 0] + g[..., 1], (8, 4, 2, 1))
        return _butterfly(r[..., 0] + r[..., 1], (2, 1))
    if kind[0] == "tri":
        return ssq_tri(x, kind[1], kind[2], *(kind[3:]))
    if kind[0] == "index":  # 32 sequential sums of 8, butterfly
        g = (x * x).reshape(*x.shape[:-1], 32, 8)
        s = g[..., 0]
        for i in range(1, 8):
            s = s + g[..., i]
        return _butterfly(s, (16, 8, 4, 2, 1))
    raise ValueError(kind)


def gemma(x, w, ss):
    """bf((x * rsq(ss / n + eps)) * (1 + w)) of rows [.., n] with their sums ``ss``."""
    n = x.shape[-1]
    nf = rsq(
        (ss / float(n) + torch.tensor(EPS, dtype=F32, device=x.device)).contiguous()
    )
    return bf((x * nf[..., None]) * (1.0 + w.to(F32)))


def _rope(x1, x2, c, s, kind):
    """The two halves of a rotated pair, before the final rounding."""
    if kind == "fma":  # fma(x1, c, -(x2 s)), fma(x2, c, x1 s)
        return fma32(x1, c, -(x2 * s)), fma32(x2, c, x1 * s)
    if kind == "fma2":  # the other product fused
        return fma32(-x2, s, x1 * c), fma32(x1, s, x2 * c)
    if kind == "plain":
        return x1 * c - x2 * s, x2 * c + x1 * s
    if kind == "round":  # every product rounded to bf16 first
        return bf(x1 * c) - bf(x2 * s), bf(x2 * c) + bf(x1 * s)
    if (
        kind == "fmar"
    ):  # the second product rounded to bf16 (a bf16 multiply), the first fused
        return fma32(x1, c, -bf(x2 * s)), fma32(x2, c, bf(x1 * s))
    raise ValueError(kind)


def rope_index(y, pos3, cos_sin, kind=None):
    """Index RoPE of rows y [n, 128] at positions pos3 [n, 3]. ``kind`` = (cos / sin
    rounded to bf16 first, the pair arithmetic of ``_rope``)."""
    cs16, arith = kind or INDEX_ROPE
    ax = torch.tensor(axis_map(), device=y.device)
    i = torch.arange(HALF, device=y.device)
    p = pos3.long()[:, ax]  # [n, 32]
    c = cos_sin[p, i]
    s = cos_sin[p, HALF + i]
    if cs16:
        c, s = bf(c), bf(s)
    o1, o2 = _rope(y[:, :HALF], y[:, HALF:ROT], c, s, arith)
    return torch.cat([bf(o1), bf(o2), y[:, ROT:]], dim=1)


def rope_attn(y, pos3, cos_sin, kind=None):
    """Attention RoPE of rows y [n, heads, 256] at positions pos3 [n, 3]."""
    kind = kind or ATTN_ROPE
    ax = torch.tensor(axis_map(), device=y.device)
    i = torch.arange(HALF, device=y.device)
    p = pos3.long()[:, ax]
    c = cos_sin[p, i][:, None, :].expand(-1, y.shape[1], -1)
    s = cos_sin[p, HALF + i][:, None, :].expand(-1, y.shape[1], -1)
    o1, o2 = _rope(y[..., :HALF], y[..., HALF:ROT], c, s, kind)
    return torch.cat([bf(o1), bf(o2), y[..., ROT:]], dim=-1)


# ---------------------------------------------------------------- a step's tensors
@dataclass
class Case:
    """One prep step of R requests x L rows on SGLang-shaped pools (all on one device).

    ``pos3`` [3, S] int64: the RoPE positions the forward passes (MRoPE's three axes);
    ``seq`` [R] int64: ``seq_lens`` = each request's first sequence position; ``req``
    [R] int64 request pool slots (0 = a pad request: seq 1, positions 0, loc 0); ``loc``
    [S] int64 ``out_cache_loc``. Pools: ``kbuf`` / ``vbuf`` [slots, 2, 256] bf16 or FP8, ``ring``
    [req_slots * ring_n, 1, 128] bf16, ``rope_pos`` [req_slots * ring_n, 3] int64, ``comp``
    [cap, 1, 128] bf16, ``rtt`` [req_slots, width] int32."""

    R: int
    L: int
    qp: torch.Tensor
    pos3: torch.Tensor
    seq: torch.Tensor
    req: torch.Tensor
    loc: torch.Tensor
    qn: torch.Tensor
    kn: torch.Tensor
    iqn: torch.Tensor
    ikn: torch.Tensor
    cos_sin: torch.Tensor
    kbuf: torch.Tensor
    vbuf: torch.Tensor
    ring: torch.Tensor
    rope_pos: torch.Tensor
    comp: torch.Tensor
    rtt: torch.Tensor
    ring_n: int = 8
    npad: int = 0
    index: bool = True
    note: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def S(self):
        return self.R * self.L

    def pools(self):
        return dict(
            kbuf=self.kbuf,
            vbuf=self.vbuf,
            ring=self.ring,
            rope_pos=self.rope_pos,
            comp=self.comp,
        )

    @property
    def kv_fp8(self):
        return self.kbuf.dtype == FP8

    def clone_pools(self):
        """Copies of the pools; an FP8 one as its bytes (torch indexes no FP8 tensor)."""
        return {
            k: (v.view(torch.uint8) if v.dtype == FP8 else v).clone()
            for k, v in self.pools().items()
        }


def make_cos_sin(max_pos, device):
    """SGLang's ``RotaryEmbedding._compute_cos_sin_cache`` (fp32 on HIP): base 1e7, 64 dims."""
    inv_freq = 1.0 / (1e7 ** (torch.arange(0, ROT, 2, dtype=torch.float) / ROT))
    t = torch.arange(max_pos, dtype=torch.float)
    freqs = torch.einsum("i,j -> ij", t, inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(device)


def make_case(R, L, seqs, device, *, seed=0, npad=0, mrope=False, ring_n=8, req_slots=12,
              kv_pages=None, page=64, max_pos=None, cos_sin=None, index=True, scale=1.0, note="", kv_fp8=False):  # fmt: skip
    """A random step: request r (pool slot ``req_slots - 1 - r``: not the batch row) starts
    at sequence position ``seqs[r]``; its tokens sit in SGLang-style pages of 64 KV slots
    (page 0 is never allocated: KV slot 0 and compressed slot 0 are the dumps). The last
    ``npad`` requests are graph padding (pool slot 0, seq 1, positions 0, loc 0). ``mrope``:
    RoPE positions with three different axes, unrelated to the sequence positions."""
    g = torch.Generator().manual_seed(seed)
    S = R * L
    seqs = list(seqs)
    assert len(seqs) == R
    width = max(max(seqs) + L + 8, 64)
    width = (width + page - 1) // page * page
    npages = width // page
    kv_pages = kv_pages or (R * npages + 2)
    slots = kv_pages * page
    max_pos = max_pos or (max(seqs) + L + 4096)

    def rnd(*shape, s=1.0):
        return (torch.randn(*shape, generator=g) * s).to(BF)

    qp = rnd(S, QP_ROWS, s=scale)
    # per-row scale spread, as activations have
    qp = (qp.to(F32) * (0.25 + 4.0 * torch.rand(S, 1, generator=g))).to(BF)
    req = torch.zeros(R, dtype=torch.int64)
    seq = torch.ones(R, dtype=torch.int64)
    loc = torch.zeros(S, dtype=torch.int64)
    pos3 = torch.zeros(3, S, dtype=torch.int64)
    rtt = torch.zeros(req_slots, width, dtype=torch.int32)
    perm = torch.randperm(kv_pages - 1, generator=g) + 1  # pages 1.. (page 0 reserved)
    for r in range(R - npad):
        req[r] = req_slots - 1 - r
        seq[r] = seqs[r]
        pages = perm[r * npages : (r + 1) * npages]
        row = (pages[:, None] * page + torch.arange(page)[None, :]).reshape(-1)
        rtt[req[r]] = row.to(torch.int32)
        for j in range(L):
            t = r * L + j
            p = seqs[r] + j
            loc[t] = int(row[p])
            if mrope:
                pos3[:, t] = torch.randint(0, max_pos, (3,), generator=g)
            else:
                pos3[:, t] = p
    c = Case(
        R=R, L=L, qp=qp, pos3=pos3, seq=seq, req=req, loc=loc,
        qn=rnd(HD, s=0.3), kn=rnd(HD, s=0.3), iqn=rnd(ID, s=0.3), ikn=rnd(ID, s=0.3),
        cos_sin=None,
        kbuf=rnd(slots, KVH, HD), vbuf=rnd(slots, KVH, HD),
        ring=rnd(req_slots * ring_n, 1, ID),
        rope_pos=torch.randint(0, max_pos, (req_slots * ring_n, 3), generator=g),
        comp=rnd(slots // RATIO, 1, ID),
        rtt=rtt, ring_n=ring_n, npad=npad, index=index, note=note,
    )  # fmt: skip
    for k, v in list(c.__dict__.items()):
        if isinstance(v, torch.Tensor):
            setattr(c, k, v.to(device))
    c.cos_sin = cos_sin if cos_sin is not None else make_cos_sin(max_pos, device)
    if kv_fp8:
        c.kbuf, c.vbuf = c.kbuf.to(FP8), c.vbuf.to(FP8)
    return c


# ---------------------------------------------------------------- the reference
def row_plan(c: Case):
    """Per row t = (r, j): sequence position, ring slot, and for the row that completes a
    group (``(pos + 1) % 4 == 0``) the group's compressed slot and members."""
    rows = []
    for r in range(c.R):
        p0, req = int(c.seq[r]), int(c.req[r])
        for j in range(c.L):
            pos = p0 + j
            row = dict(
                t=r * c.L + j,
                r=r,
                j=j,
                pos=pos,
                req=req,
                slot=req * c.ring_n + pos % c.ring_n,
                group=None,
            )
            if (pos + 1) % RATIO == 0:
                mem = []
                for g in range(RATIO):
                    pm = pos - (RATIO - 1) + g
                    mem.append(
                        ("batch", r * c.L + pm - p0)
                        if pm >= p0
                        else ("ring", req * c.ring_n + pm % c.ring_n)
                    )
                cslot = int(c.rtt[req, pos]) // RATIO if req != 0 else 0
                row["group"] = dict(members=mem, cslot=cslot, cn=r)
            rows.append(row)
    return rows


def compress_ref(members, w, gp, cos_sin, index_rope=None, comp_mean=None):
    """The compressed key of groups: ``members`` [n, 4, 128] fp32 raw keys (oldest
    first), ``gp`` [n, 3] the RoPE position of each group's first member."""
    acc = members[:, 0]
    for g in range(1, RATIO):
        acc = acc + members[:, g]
    raw = acc * 0.25
    m = bf(raw)
    ss = ssq_index(m)
    y = gemma(m if (comp_mean or COMP_MEAN) == "round" else raw, w, ss)
    return rope_index(y, gp, cos_sin, index_rope)


def prep_ref(c: Case, attn_sum=None, attn_rope=None, index_rope=None, comp_mean=None):
    """The step's outputs and the pools after it (the case's pools are not modified):
    q [S, 24, 256], kvnew [S, 1024] (k 2 x 256 | v 2 x 256), qi [S, 4, 128], cnew
    [R, 128] with ``cnew_ok`` [R] (the request completed a group), and ``pools``.
    Pad requests (pool slot 0) are computed like any other; their state lands in the
    dump slots."""
    S, dev = c.S, c.qp.device
    x = c.qp.to(F32)
    pos3 = c.pos3.t().contiguous()  # [S, 3]
    out = {}
    pools = c.clone_pools()
    # ---- attention q / k
    qg = x[:, :QP_K_OFF].reshape(S, QH, 2 * HD)
    qx = qg[..., :HD]
    kx = x[:, QP_K_OFF:QP_V_OFF].reshape(S, KVH, HD)
    qy = gemma(qx, c.qn, ssq_attn(qx, attn_sum))
    ky = gemma(kx, c.kn, ssq_attn(kx, attn_sum))
    q = rope_attn(qy, pos3, c.cos_sin, attn_rope)
    k = rope_attn(ky, pos3, c.cos_sin, attn_rope)
    v = c.qp[:, QP_V_OFF:QP_IDX_OFF].reshape(S, KVH, HD)
    out["q"] = q.to(BF)
    k = k.to(BF)
    kept_k, kept_v = k, v  # what the cache holds of the rows
    if c.kv_fp8:
        kept_k, kept_v = k.to(FP8), v.to(FP8)
        k, v = kept_k.to(BF), kept_v.to(BF)
        kept_k, kept_v = kept_k.view(torch.uint8), kept_v.view(torch.uint8)
    out["kvnew"] = torch.cat([k.reshape(S, -1), v.reshape(S, -1)], dim=1)
    for t in range(S):  # SGLang's store_cache skips the reserved slot 0 (pad rows)
        if int(c.loc[t]) != 0:
            pools["kbuf"][int(c.loc[t])] = kept_k[t]
            pools["vbuf"][int(c.loc[t])] = kept_v[t]
    if not c.index:
        out["pools"] = pools
        return out
    # ---- indexer
    iqx = x[:, QP_IDX_OFF : QP_IDX_OFF + IH * ID].reshape(S * IH, ID)
    iqy = gemma(iqx, c.iqn, ssq_index(iqx))
    qi = rope_index(iqy, pos3.repeat_interleave(IH, dim=0), c.cos_sin, index_rope)
    out["qi"] = qi.reshape(S, IH, ID).to(BF)
    ik_bf = c.qp[:, QP_IDX_OFF + IH * ID :]  # raw index keys [S, 128] bf16
    ik = ik_bf.to(F32)
    plan = row_plan(c)
    ring0, rp0 = c.ring, c.rope_pos  # the pools before the step (older members)
    cnew = torch.zeros(c.R, ID, dtype=BF, device=dev)
    cnew_ok = torch.zeros(c.R, dtype=torch.bool, device=dev)
    for row in plan:
        t, slot = row["t"], row["slot"]
        pools["ring"][slot, 0] = ik_bf[t]
        pools["rope_pos"][slot] = pos3[t]
    for row in plan:
        grp = row["group"]
        if grp is None:
            continue
        mem = torch.stack(
            [
                ik[i] if kind == "batch" else ring0[i, 0].to(F32)
                for kind, i in grp["members"]
            ]
        )
        kind, i = grp["members"][0]
        gp = pos3[i] if kind == "batch" else rp0[i]
        ck = compress_ref(
            mem[None], c.ikn, gp[None, :], c.cos_sin, index_rope, comp_mean
        )[0].to(BF)
        cnew[grp["cn"]] = ck
        cnew_ok[grp["cn"]] = True
        pools["comp"][grp["cslot"], 0] = ck
    out["cnew"], out["cnew_ok"], out["pools"] = cnew, cnew_ok, pools
    return out


# ---------------------------------------------------------------- SGLang's own ops
def sglang_metadata(c: Case):
    """SGLang's verify graph metadata (``_qsa_graph_row_metadata_kernel``, MODE 1) for the
    step: per row the pending-ring slot, the four members' ring slots and the compressed
    write location (0 for rows that do not complete a group)."""
    from sglang.srt.layers.attention.qsa.graph_metadata import (
        _qsa_graph_row_metadata_kernel,
    )

    S, dev = c.S, c.qp.device
    i32 = dict(dtype=torch.int32, device=dev)
    row_seq, row_req, row_prefix = (torch.zeros(S, **i32) for _ in range(3))
    comp_lens, write_locs, logical = (torch.zeros(S, **i32) for _ in range(3))
    state_slots = torch.zeros(S, dtype=torch.int64, device=dev)
    ring_locs = torch.zeros(S, RATIO, **i32)
    max_pages = max(1, c.rtt.shape[1] // 64)
    page_table = torch.zeros(S, max_pages, **i32)
    _qsa_graph_row_metadata_kernel[(S, -(-max_pages // 128))](
        row_seq, row_req, comp_lens, write_locs, page_table, logical, state_slots, ring_locs,
        c.rtt, c.rtt.stride(0), max_pages,
        RATIO=RATIO, RING=c.ring_n, FULL_PAGE=64, PAGE_BLOCK=128,
        seq_lens_ptr=c.seq, req_pool_ptr=c.req, row_prefix_lens_ptr=row_prefix,
        bs=c.R, num_padding=c.npad, extend_len=c.L, seq_offset=0, MODE=1, num_warps=1,
    )  # fmt: skip
    return dict(
        state_slots=state_slots,
        ring_locs=ring_locs,
        write_locs=write_locs,
        logical=logical,
        row_seq=row_seq,
    )


def sglang_qk(c: Case):
    """SGLang's attention q / k of the step: (after the norm, after the RoPE), each
    (q [S, 24, 256], k [S, 2, 256]) bf16."""
    from sglang.kernels.ops.attention.rotary_triton import triton_mrope_fused
    from sglang.srt.layers.qk_norm import fused_qk_gemma_rmsnorm_with_gate

    S = c.S
    q_gate = c.qp[:, :QP_K_OFF]
    k_in = c.qp[:, QP_K_OFF:QP_V_OFF]
    qf, kf, _gate = fused_qk_gemma_rmsnorm_with_gate(
        q_gate, k_in, c.qn, c.kn, EPS, HD, QH
    )
    qn, kn = qf.view(S, QH, HD).clone(), kf.view(S, KVH, HD).clone()
    q, k = qf.view(S, -1), kf.view(S, -1)
    triton_mrope_fused(
        q, k, c.cos_sin, c.pos3, list(SECTION), HD, ROT, True, False, True, None
    )
    return (qn, kn), (q.view(S, QH, HD), k.view(S, KVH, HD))


def prep_sglang(c: Case):
    """The step through SGLang's own ops (verify graph order). Returns the outputs and
    the pools after it, plus ``meta`` (SGLang's row metadata)."""
    from sglang.kernels.ops.attention.qsa_indexer import (
        qsa_index_k_compress_store,
        qsa_index_q_norm_rope_store,
    )

    S, dev = c.S, c.qp.device
    out = {}
    pools = c.clone_pools()
    _, (q, k) = sglang_qk(c)
    v = c.qp[:, QP_V_OFF:QP_IDX_OFF].reshape(S, KVH, HD)
    out["q"] = q
    kc, vc = pools["kbuf"], pools["vbuf"]
    if c.kv_fp8:
        # MHATokenToKVPool.set_kv_buffer -> _fp8_store_kv; the attention reads this step's
        # rows back from the cache (the pad rows', which it skips, are never read)
        from sglang.srt.mem_cache.memory_pool import _fp8_store_kv

        _fp8_store_kv(k, v, kc.view(FP8), vc.view(FP8), c.loc)
        kr, vr = (
            torch.where((c.loc != 0)[:, None, None], p[c.loc], x.to(FP8).view(torch.uint8))
            for p, x in ((kc, k), (vc, v))
        )  # fmt: skip
        k, v = kr.view(FP8).to(BF), vr.view(FP8).to(BF)
    else:
        # MHATokenToKVPool.set_kv_buffer -> _set_kv_buffer_impl on HIP (bf16 pool)
        from sglang.kernels.ops.kvcache.kvcache import store_cache

        store_cache(
            k.reshape(S, -1).contiguous(), v.reshape(S, -1).contiguous(),
            kc.view(kc.shape[0], -1), vc.view(vc.shape[0], -1), c.loc,
            row_bytes=KVH * HD * 2, v_row_bytes=KVH * HD * 2, size_limit=kc.shape[0],
        )  # fmt: skip
    out["kvnew"] = torch.cat([k.reshape(S, -1), v.reshape(S, -1)], dim=1)
    torch.cuda.synchronize()
    if not c.index:
        out["pools"] = pools
        return out
    meta = sglang_metadata(c)
    ax = torch.tensor(axis_map(), dtype=torch.int32, device=dev)
    qk = c.qp[:, QP_IDX_OFF:].contiguous()
    ring2d = pools["ring"].view(pools["ring"].shape[0], -1)
    qi = qsa_index_q_norm_rope_store(
        qk, c.pos3, c.cos_sin, ax, c.iqn, meta["state_slots"], ring2d, pools["rope_pos"],
        IH, ROT, EPS, True, q_heads_padded=8, out_dtype=BF,
    )  # fmt: skip
    out["qi"] = qi[:, :IH].contiguous()
    qsa_index_k_compress_store(
        ring2d, meta["ring_locs"], pools["rope_pos"], c.cos_sin, ax, c.ikn,
        meta["write_locs"], pools["comp"].view(pools["comp"].shape[0], -1),
        RATIO, ROT, EPS, True,
    )  # fmt: skip
    torch.cuda.synchronize()
    # the key each request's completing row wrote (what the scoring reads from cnew)
    cnew = torch.zeros(c.R, ID, dtype=BF, device=dev)
    cnew_ok = torch.zeros(c.R, dtype=torch.bool, device=dev)
    wl = meta["write_locs"].tolist()
    for t in range(S):
        if wl[t] != 0:
            cnew[t // c.L] = pools["comp"][wl[t], 0]
            cnew_ok[t // c.L] = True
    out["cnew"], out["cnew_ok"], out["pools"], out["meta"] = cnew, cnew_ok, pools, meta
    return out


# ---------------------------------------------------------------- comparison
def dump_masks(c: Case):
    """Bool masks of the dump slots per pool: ring rows [0, ring_n) and compressed slot 0
    (SGLang's inert slots: pad rows and non-boundary rows race on them). KV slot 0 is
    never written."""
    m = {}
    for name in ("kbuf", "vbuf", "comp"):
        b = torch.zeros(getattr(c, name).shape[0], dtype=torch.bool, device=c.qp.device)
        b[0] = name == "comp"
        m[name] = b
    for name in ("ring", "rope_pos"):
        b = torch.zeros(getattr(c, name).shape[0], dtype=torch.bool, device=c.qp.device)
        b[: c.ring_n] = True
        m[name] = b
    return m


def bits(x):
    if x.dtype == BF:
        return x.contiguous().view(torch.int16)
    if x.dtype == F32:
        return x.contiguous().view(torch.int32)
    return x


def diff_stats(a, b):
    """(elements that differ, largest difference in bf16 ulps of the larger magnitude,
    largest absolute difference) of two bf16 tensors."""
    a, b = a.contiguous(), b.contiguous()
    ne = bits(a) != bits(b)
    n = int(ne.sum())
    if n == 0:
        return 0, 0.0, 0.0
    af, bfl = a.to(F32)[ne], b.to(F32)[ne]
    mag = torch.maximum(af.abs(), bfl.abs()).clamp_min(1e-30)
    ulp = torch.exp2(torch.floor(torch.log2(mag)) - 7)
    d = (af - bfl).abs()
    return n, float((d / ulp).max()), float(d.max())
