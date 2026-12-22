# SPDX-License-Identifier: Apache-2.0
"""S8 fixtures: a QSA sparse-attention step on pools of SGLang's shapes, and its references.

``make_case`` builds, for R requests (+ pad requests) of L rows: the layer's K / V pools
(bf16 ``[slots, 2, 256]``, optionally past 4 GiB with the requests' pages at the far end),
``req_to_token``, the rows' top-512 selections (block, KV slot of its first token; the rows
of a request share most blocks, each keeps its own, in arbitrary order), the normed /
roped q rows, the output-gate logits, and this step's K / V rows (``kvnew``).

References of ``og = bf16(bf16(o) * sigmoid(gate))``:

* ``ref_exact``: float64, the exact softmax over the row's tokens of SGLang's scaled bf16
  query (no rounding of p or o), with ``A = sum p |v| / sum p``, the scale of the rounding
  bound;
* ``ref_chunked``: the kernel's arithmetic in float64 sums: p = bf16(2^(s - m)) with m the
  max of the kernel's chunks (64 block tokens in selection order, this step's tokens and
  the tail as the local chunk), o = sum p v / sum p;
* ``ref_sglang``: SGLang's own ops on the same pools
  (``sparse_gqa_decode_splitk_triton`` over ``expand_qsa_block_indices``, then
  ``fused_sigmoid_mul``), with this step's rows stored in the pool first as SGLang does.

``kv_fp8``: the pools are FP8 E4M3 (SGLang's cast, ``MHATokenToKVPool.set_kv_buffer``), and
``kvnew`` holds the values the cache keeps of this step's rows, as the prep stage leaves it.
"""

from types import SimpleNamespace

import torch

QH, KVH, HD, HPK = 24, 2, 256, 12
BLOCKS, RATIO = 512, 4
QP_ROWS = 24 * 512 + 512 + 512 + 640
SEL_STRIDE = 1026
RTT_STRIDE = 262144 + 64
LOG2E_F32 = 1.4426950408
BF16, FP8 = torch.bfloat16, torch.float8_e4m3fn


def rows_of(pool, slots):
    """Rows ``slots`` of a K / V pool as bf16 (an FP8 pool's values are exact in bf16)."""
    if pool.dtype != FP8:
        return pool[slots]
    return pool.view(torch.uint8)[slots].view(FP8).to(BF16)


def put_rows(pool, slots, rows):
    """``pool[slots] = rows``, cast to the pool's dtype."""
    if pool.dtype != FP8:
        pool[slots] = rows
    else:
        pool.view(torch.uint8)[slots] = rows.to(FP8).view(torch.uint8)


def pool_sum(pool):
    """A checksum of a pool's bytes."""
    ints = {1: torch.uint8, 2: torch.int16}[pool.element_size()]
    return pool.view(ints).sum(dtype=torch.int64)


def gen(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def make_case(
    contexts,
    L=4,
    pads=0,
    seed=0,
    big=False,
    share=0.94,
    qscale=1.0,
    dev="cuda",
    sorted_sel=False,
    kv_fp8=False,
):
    """``contexts``: committed length of each real request (its rows sit at positions
    P .. P + L - 1); ``pads`` pad requests follow (request slot 0, position 0, a sequence
    of 1, KV slot 0, as SGLang pads a graph batch). ``big``: pools of 4.6 GiB each, the
    requests' pages at both ends. ``share``: fraction of a request's selected blocks all
    its rows share (contexts of more than 512 blocks)."""
    g = gen(seed)
    R = len(contexts)
    RT = R + pads
    S = RT * L
    need = sum((c + L + 63) // 64 for c in contexts) + 8
    nslot = (4_500_000 if big else max(need * 64 * 2, 4096)) // 64 * 64
    npage = nslot // 64
    kbuf = torch.zeros(nslot, KVH, HD, dtype=torch.bfloat16, device=dev)
    vbuf = torch.zeros(nslot, KVH, HD, dtype=torch.bfloat16, device=dev)
    # slot 0 (and its page) is SGLang's pad slot: stale finite content
    kbuf[:64] = torch.randn(64, KVH, HD, generator=g).to(torch.bfloat16)
    vbuf[:64] = torch.randn(64, KVH, HD, generator=g).to(torch.bfloat16)
    nreq = 2 * R + 4
    rtt = torch.zeros(nreq, RTT_STRIDE, dtype=torch.int32)
    reqs = [2 * r + 3 for r in range(R)] + [0] * pads
    p0 = list(contexts) + [1] * pads
    # pages: a random half from the pool's far end, the rest from its start (past page 0)
    perm_lo = torch.randperm(min(npage // 2, 200000) - 1, generator=g) + 1
    perm_hi = npage - 1 - torch.randperm(min(npage // 2, 200000), generator=g)
    used_lo = used_hi = 0
    for r, ctx in enumerate(contexts):
        n = (ctx + L + 63) // 64
        hi = torch.rand(n, generator=g) < 0.5
        pages = torch.empty(n, dtype=torch.int64)
        nh = int(hi.sum())
        pages[hi] = perm_hi[used_hi : used_hi + nh]
        pages[~hi] = perm_lo[used_lo : used_lo + n - nh]
        used_hi, used_lo = used_hi + nh, used_lo + n - nh
        pos = torch.arange(n * 64)
        rtt[reqs[r], : n * 64] = (pages[pos // 64] * 64 + pos % 64).to(torch.int32)
        slots = rtt[reqs[r], :ctx].long().to(dev)
        for lo_ in range(0, ctx, 1 << 16):  # committed tokens
            sl = slots[lo_ : lo_ + (1 << 16)]
            kbuf[sl] = (
                torch.randn(sl.numel(), KVH, HD, generator=g).to(torch.bfloat16).to(dev)
            )
            vbuf[sl] = (
                torch.randn(sl.numel(), KVH, HD, generator=g).to(torch.bfloat16).to(dev)
            )
    # rows
    row_req = torch.tensor([reqs[t // L] for t in range(S)])
    pos0 = torch.tensor([p0[t // L] for t in range(S)])
    pos = pos0 + torch.arange(S) % L
    seq = pos + 1
    # selections: blocks < seq // 4; up to 512, a request's rows sharing ``share`` of them
    blocks = torch.full((S, BLOCKS), -1, dtype=torch.int32)
    nsel = torch.zeros(S, dtype=torch.int32)
    for rq in range(RT):
        nb0 = int(seq[rq * L]) // 4
        common = (
            torch.randperm(max(nb0, 1), generator=g)[: int(BLOCKS * share)]
            if nb0 > BLOCKS
            else None
        )
        for j in range(L):
            t = rq * L + j
            nb = int(seq[t]) // 4
            if nb <= BLOCKS:
                sel = torch.arange(nb)
            else:
                rest = torch.randperm(nb, generator=g)
                rest = rest[~torch.isin(rest, common)][: BLOCKS - common.numel()]
                sel = torch.cat([common, rest])
                b0 = int(pos0[t]) // 4  # the block that holds this step's first token
                if b0 < nb and j % 2 == 1 and not bool((sel == b0).any()):
                    sel[int(torch.randint(0, BLOCKS, (1,), generator=g))] = b0
                sel = (
                    sel.sort().values
                    if sorted_sel
                    else sel[torch.randperm(BLOCKS, generator=g)]
                )
            nsel[t] = sel.numel()
            blocks[t, : sel.numel()] = sel.to(torch.int32)
    locs = torch.zeros(S, BLOCKS, dtype=torch.int32)
    for t in range(S):
        n = int(nsel[t])
        locs[t, :n] = rtt[int(row_req[t]), blocks[t, :n].long() * 4]
    q = (torch.randn(S, QH, HD, generator=g) * qscale).to(torch.bfloat16)
    gate = (torch.randn(S, QH, HD, generator=g) * 2.0).to(torch.bfloat16)
    knew = torch.randn(S, KVH, HD, generator=g).to(torch.bfloat16)
    vnew = torch.randn(S, KVH, HD, generator=g).to(torch.bfloat16)
    if kv_fp8:
        kbuf, vbuf = kbuf.to(FP8), vbuf.to(FP8)
        knew, vnew = (x.to(FP8).to(BF16) for x in (knew, vnew))
    # out_cache_loc: a real row's slot from its request's table; pads write slot 0
    out_loc = torch.tensor(
        [
            int(rtt[int(row_req[t]), int(pos[t])]) if row_req[t] > 0 else 0
            for t in range(S)
        ]
    )
    return SimpleNamespace(
        mode="blocks", R=RT, L=L, S=S, real_rows=R * L, pads=pads, contexts=list(contexts), dev=dev,
        kbuf=kbuf, vbuf=vbuf, rtt=rtt.to(dev), reqs=torch.tensor(reqs), p0=torch.tensor(p0),
        row_req=row_req, pos0=pos0, pos=pos, seq=seq, blocks=blocks, nsel=nsel, locs=locs,
        q=q, gate=gate, knew=knew, vnew=vnew, out_loc=out_loc, nslot=nslot, kv_fp8=kv_fp8,
    )  # fmt: skip


MTP_WIDTH, MTP_TAIL = (
    2051,
    4,
)  # SGLang's shared draft selection: frozen entries, drafted positions
MTP_STRIDE = MTP_WIDTH + MTP_TAIL


def make_decode_case(caps, drafted, seed=0, big=False, qscale=1.0, dev="cuda", kv_fp8=False):  # fmt: skip
    """A draft decode step under SGLang's MTP index sharing: request r's selection was captured
    by the draft extend at sequence length ``caps[r]`` (kept as 2051 token indices, valid ones
    first, in ``mtp_indices[request]``), ``drafted[r]`` (0..3) positions were drafted since, and
    its one row sits at position ``caps[r] + drafted[r]``. No ``sel``; the row's own K / V are in
    ``kvnew``, the earlier drafted positions in the pool."""
    g = gen(seed)
    R = len(caps)
    cs = make_case(
        [c + d for c, d in zip(caps, drafted)],
        L=1,
        seed=seed,
        big=big,
        qscale=qscale,
        dev=dev,
        kv_fp8=kv_fp8,
    )
    nreq = cs.rtt.shape[0]
    idx = torch.zeros(nreq, MTP_STRIDE, dtype=torch.int32)
    cap_len = torch.ones(nreq, dtype=torch.int32)
    for r in range(R):
        cap = caps[r]
        nb = cap // 4
        blk = (
            torch.arange(nb)
            if nb <= BLOCKS
            else torch.randperm(nb, generator=g)[:BLOCKS]
        )
        tok = (blk[:, None] * 4 + torch.arange(4)[None, :]).reshape(-1)
        tok = torch.cat([tok, torch.arange(nb * 4, cap)])
        row = torch.full((MTP_WIDTH,), -1, dtype=torch.int32)
        row[: tok.numel()] = tok.to(torch.int32)
        idx[int(cs.reqs[r]), :MTP_WIDTH] = row
        cap_len[int(cs.reqs[r])] = cap
    cs.mode, cs.caps, cs.mtp_idx, cs.mtp_cap = (
        "list",
        list(caps),
        idx.to(dev),
        cap_len.to(dev),
    )
    cs.blocks, cs.nsel, cs.locs = None, torch.zeros(cs.S, dtype=torch.int32), None
    return cs


def _list_tokens(cs, t):
    """(frozen entries [2051], drafted positions) of decode row t."""
    req, pos = int(cs.row_req[t]), int(cs.pos[t])
    cap = int(cs.mtp_cap[req])
    return cs.mtp_idx[req, :MTP_WIDTH].cpu().long(), torch.arange(
        cap, min(cap + MTP_TAIL, pos + 1)
    )


def row_tokens(cs, t):
    """The row's tokens as the kernel chunks them: (positions [n], chunk id [n]) with chunks
    0..31 the 64-token groups of the selection's block tokens below the request's first
    verify position, and chunk 32 the local tokens (this step's selected block tokens and
    the tail)."""
    pos0, pos, seq = int(cs.pos0[t]), int(cs.pos[t]), int(cs.seq[t])
    if (
        cs.mode == "list"
    ):  # the frozen list's first 2048 entries in chunks of 64, the rest local
        frozen, drafted = _list_tokens(cs, t)
        slot = torch.arange(MTP_WIDTH)
        ok = (frozen >= 0) & (frozen < seq)
        reg = ok & (slot < 2048) & (frozen < pos0)
        loc = ok & (slot >= 2048)
        toks = torch.cat([frozen[reg], frozen[loc], drafted])
        chunks = torch.cat(
            [slot[reg] // 64, torch.full((int(loc.sum()) + drafted.numel(),), 32)]
        )
        return toks, chunks
    n = int(cs.nsel[t])
    tok = (cs.blocks[t, :n].long()[:, None] * 4 + torch.arange(4)[None, :]).reshape(-1)
    chunk = torch.arange(tok.numel()) // 64
    assert bool((tok < seq).all())
    local = tok >= pos0
    tail = torch.arange((seq // 4) * 4, pos + 1)
    toks = torch.cat([tok[~local], tok[local], tail])
    chunks = torch.cat(
        [chunk[~local], torch.full((int(local.sum()) + tail.numel(),), 32)]
    )
    assert toks.unique().numel() == toks.numel()
    return toks, chunks


def row_kv(cs, t, toks):
    """K, V rows [n, 2, 256] (bf16) of row t's tokens: this step's from kvnew, the rest from the pool."""
    pos0, L = int(cs.pos0[t]), cs.L
    inb = toks >= pos0
    slots = cs.rtt[
        int(cs.row_req[t]), toks.clamp(max=pos0 - 1 if pos0 > 0 else 0).to(cs.dev)
    ].long()
    k, v = rows_of(cs.kbuf, slots).cpu(), rows_of(cs.vbuf, slots).cpu()
    nr = (t // L) * L + (toks[inb] - pos0)
    k[inb], v[inb] = cs.knew[nr], cs.vnew[nr]
    return k, v


def scaled_q(q):
    """SGLang's split kernel: (q * scale) * 1.4426950408 in fp32, then bf16."""
    return (q.float() * 0.0625 * torch.tensor(LOG2E_F32, dtype=torch.float32)).to(
        torch.bfloat16
    )


def exact_row(q, k, v, chunks=None):
    """One row's attention output over its tokens, float64: ``q`` [24, 256] (normed + roped
    bf16), ``k`` / ``v`` [n, 2, 256] bf16 -> (o exact [24, 256], A = sum p |v| / sum p, and with
    ``chunks`` [n] (chunk id of every token) the kernel's chunked o: p = bf16(2^(s - m_chunk)))."""
    qs = scaled_q(q).double()
    o_ex = torch.zeros(QH, HD, dtype=torch.float64)
    a_ex = torch.zeros(QH, HD, dtype=torch.float64)
    o_ch = torch.zeros(QH, HD, dtype=torch.float64)
    for kvh in range(KVH):
        kk, vv = k[:, kvh].double(), v[:, kvh].double()
        s = qs[kvh * HPK : (kvh + 1) * HPK] @ kk.T  # [12, n] log2 domain
        top = s.max(dim=1, keepdim=True).values
        p = torch.exp2(s - top)
        l = p.sum(1, keepdim=True)
        o_ex[kvh * HPK : (kvh + 1) * HPK] = (p @ vv) / l
        a_ex[kvh * HPK : (kvh + 1) * HPK] = (p @ vv.abs()) / l
        if chunks is None:
            continue
        # the kernel's chunks: fp32 scores, chunk max, bf16 p
        s32 = s.float()
        osum = torch.zeros(HPK, HD, dtype=torch.float64)
        lsum = torch.zeros(HPK, 1, dtype=torch.float64)
        top32 = s32.max(dim=1, keepdim=True).values.double()
        for c_ in chunks.unique():
            sel = chunks == c_
            sc = s32[:, sel]
            mc = sc.max(dim=1, keepdim=True).values
            pc = torch.exp2(sc - mc)
            w = torch.exp2(mc.double() - top32)
            osum += w * (pc.to(torch.bfloat16).double() @ vv[sel])
            lsum += w * pc.double().sum(1, keepdim=True)
        o_ch[kvh * HPK : (kvh + 1) * HPK] = osum / lsum
    return o_ex, a_ex, o_ch


def _refs_row(cs, t):
    toks, chunks = row_tokens(cs, t)
    k, v = row_kv(cs, t, toks)
    return exact_row(cs.q[t], k, v, chunks)


def refs(cs):
    """(og_exact [S, 24, 256] f64, bound scale sigmoid(gate) * A, og_chunked (rounded as the
    kernel: bf16(bf16(o) * sigmoid)), o_exact)."""
    sig = torch.sigmoid(cs.gate.double())
    oe, ae, oc = [], [], []
    for t in range(cs.S):
        a, b, c = _refs_row(cs, t)
        oe.append(a), ae.append(b), oc.append(c)
    oe, ae, oc = torch.stack(oe), torch.stack(ae), torch.stack(oc)
    og_ch = (oc.to(torch.bfloat16).double() * sig).to(torch.bfloat16)
    return oe * sig, sig * ae, og_ch, oe


def ref_sglang(cs):
    """SGLang's split-K sparse decode + output gate on the real rows ([real_rows, 24, 256]
    bf16): this step's K / V rows are stored at ``out_cache_loc`` first (and removed after)."""
    from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
    from sglang.srt.layers.attention.qsa.kernel import expand_qsa_block_indices
    from sglang.srt.layers.attention.qsa.sparse_attn import (
        sparse_gqa_decode_splitk_triton,
    )

    n, dev = cs.real_rows, cs.dev
    loc = cs.out_loc[:n].to(dev)
    keep_k, keep_v = rows_of(cs.kbuf, loc).clone(), rows_of(cs.vbuf, loc).clone()
    put_rows(cs.kbuf, loc, cs.knew[:n].to(dev))
    put_rows(cs.vbuf, loc, cs.vnew[:n].to(dev))
    if cs.mode == "list":
        # QSAMTPSharedSparseIndices.lookup: the frozen selection, then the drafted positions right
        # after its valid entries
        idx = torch.full((n, MTP_STRIDE), -1, dtype=torch.int32)
        for t in range(n):
            frozen, drafted = _list_tokens(cs, t)
            idx[t, :MTP_WIDTH] = frozen.to(torch.int32)
            fc = int((frozen >= 0).sum())
            idx[t, fc : fc + drafted.numel()] = drafted.to(torch.int32)
        idx = idx.to(dev)
    else:
        idx = expand_qsa_block_indices(
            cs.blocks[:n].to(dev),
            cs.pos[:n].to(dev),
            cs.seq[:n].to(dev),
            RATIO,
            BLOCKS * RATIO,
        )
    out = sparse_gqa_decode_splitk_triton(
        cs.q[:n].to(dev).contiguous(), cs.kbuf, cs.vbuf, cs.rtt, cs.row_req[:n].to(dev),
        idx.to(torch.int32).contiguous(), cs.seq[:n].to(dev).to(torch.int32), 1.0 / 16.0,
    )  # fmt: skip
    out = fused_sigmoid_mul(out.reshape(n, -1), cs.gate[:n].to(dev), inplace=True)
    torch.cuda.synchronize()
    put_rows(cs.kbuf, loc, keep_k)
    put_rows(cs.vbuf, loc, keep_v)
    return out.reshape(n, QH, HD).cpu()


def poison_new_slots(cs):
    """NaN in the pool rows of this step's tokens (the real rows' out_cache_loc): the kernel
    must take them from kvnew."""
    loc = cs.out_loc[: cs.real_rows].to(cs.dev)
    nan = torch.full((loc.numel(), KVH, HD), float("nan"), dtype=BF16, device=cs.dev)
    put_rows(cs.kbuf, loc, nan)
    put_rows(cs.vbuf, loc, nan)


# ---------------------------------------------------------------- mailbox images
def sel_image(cs):
    """int32 [S, SEL_STRIDE] value words of the ``sel`` region and bool [S, SEL_STRIDE]:
    which pairs the select stage writes (the count and the slots below it)."""
    img = torch.zeros(cs.S, SEL_STRIDE, dtype=torch.int32)
    img[:, 0 : 2 * BLOCKS : 2] = cs.blocks
    img[:, 1 : 2 * BLOCKS : 2] = cs.locs
    img[:, 2 * BLOCKS] = cs.nsel
    wr = torch.zeros(cs.S, SEL_STRIDE, dtype=torch.bool)
    slot = torch.arange(BLOCKS)[None, :] < cs.nsel[:, None]
    wr[:, 0 : 2 * BLOCKS : 2] = slot
    wr[:, 1 : 2 * BLOCKS : 2] = slot
    wr[:, 2 * BLOCKS] = True
    return img, wr


def qp_image(cs):
    """bf16 [S, QP_ROWS]: the projection mailbox with the gate logits of head h at h * 512 + 256."""
    qp = torch.zeros(cs.S, QP_ROWS, dtype=torch.bfloat16)
    qp[:, : QH * 512].view(cs.S, QH, 512)[:, :, HD:] = cs.gate
    return qp


def kvnew_image(cs):
    """bf16 [S, 1024]: K [2][256] then V [2][256] of every row."""
    return torch.cat([cs.knew.reshape(cs.S, -1), cs.vnew.reshape(cs.S, -1)], dim=1)


# ---------------------------------------------------------------- the stages' hand-off
NEG = -3.0e38


def expected_part(cs):
    """What ``stage_qsa_attn`` publishes: P [S, 32, 24, 64] bf16 (0 where a token slot is not
    attended in its chunk), m [S, 32, 24] and l [S, 32, 24] fp32 (m = NEG, l = 0: an empty
    chunk), from fp32 torch scores (another sum order than the kernel's WMMA)."""
    S = cs.S
    P = torch.zeros(S, 32, QH, 64, dtype=torch.bfloat16)
    M = torch.full((S, 32, QH), NEG, dtype=torch.float32)
    Ls = torch.zeros(S, 32, QH, dtype=torch.float32)
    for t in range(S):
        n, pos0 = int(cs.nsel[t]), int(cs.pos0[t])
        if n == 0:
            continue
        tok = (cs.blocks[t, :n].long()[:, None] * 4 + torch.arange(4)[None, :]).reshape(
            -1
        )
        ok = tok < pos0
        slots = cs.rtt[
            int(cs.row_req[t]), tok.clamp(max=max(pos0 - 1, 0)).to(cs.dev)
        ].long()
        k = rows_of(cs.kbuf, slots).cpu().float()  # [n4, 2, 256]
        qs = scaled_q(cs.q[t]).float()
        for kvh in range(KVH):
            s = qs[kvh * HPK : (kvh + 1) * HPK] @ k[:, kvh].T  # [12, n4]
            s[:, ~ok] = float("-inf")
            for c_ in range((tok.numel() + 63) // 64):
                sc = s[:, c_ * 64 : (c_ + 1) * 64]
                mc = sc.max(dim=1).values
                live = mc > float("-inf")
                pc = torch.exp2(
                    sc - torch.where(live, mc, torch.zeros_like(mc))[:, None]
                )
                P[t, c_, kvh * HPK : (kvh + 1) * HPK, : sc.shape[1]] = pc.to(
                    torch.bfloat16
                )
                M[t, c_, kvh * HPK : (kvh + 1) * HPK] = torch.where(
                    live, mc, torch.full_like(mc, NEG)
                )
                Ls[t, c_, kvh * HPK : (kvh + 1) * HPK] = pc.sum(1)
    return P, M, Ls


P_WORDS = (
    32 * QH * 32
)  # a row's P words of the ``part`` region (``qsa_attn``'s private layout)
PART_ROW = P_WORDS + 32 * QH * 4


def part_image(cs, P, M, Ls, tag):
    """The ``part`` region's int32 words [S * PART_ROW] of (P, m, l) as ``stage_qsa_attn``
    leaves them: a row's plain P words, then its (m, tag, l, tag) pairs."""
    S = cs.S
    pw = P.reshape(S, -1).view(torch.int32)  # [S, P_WORDS]
    ml = (
        torch.stack([M, Ls], dim=-1).reshape(S, -1, 1).view(torch.int32)
    )  # [S, 32 * 24 * 2, 1]
    ml = torch.cat([ml, torch.full_like(ml, tag)], dim=2).reshape(S, -1)
    return torch.cat([pw, ml], dim=1).reshape(-1)


def part_parse(cs, words):
    """(P [S, 32, 24, 64] bf16, ml [S, 32, 24, 2] fp32, tags [S, 32, 24, 2]) of the region's words."""
    S = cs.S
    w = words[: S * PART_ROW].view(S, PART_ROW)
    P = w[:, :P_WORDS].contiguous().view(torch.bfloat16).view(S, 32, QH, 64)
    ml = w[:, P_WORDS:].contiguous().view(S, 32, QH, 2, 2)
    return P, ml[..., 0].contiguous().view(torch.float32), ml[..., 1]
