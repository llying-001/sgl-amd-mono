# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next gfx1250 QSA indexer stages on one MI455 (256 CTAs x 512 threads):
``stage_qsa_scores``, ``stage_qsa_select`` / ``stage_qsa_merge_select`` and
``stage_qsa_capture_mtp`` (``gfx1250/stages/qsa_index.py``), each alone through the
stage harness and chained in one launch, against SGLang's own ops:

* scores: a float64 model of SGLang's formula on the same bf16 values (relative error
  to the largest logit <= 1e-6, the BF16 GEMM tolerance), and SGLang's Triton kernel
  ``triton_qsa_mqa_decode`` for reference; rows of at most 512 blocks are not scored;
* selection: the index set of ``qsa_decode_topk`` (aiter's stable FlyDSL radix top-k:
  ties to the smallest block) on the same logits, for random, tie-heavy and degenerate
  logits, one and several 8192-block segments, rows of at most 512 blocks, padded
  requests and two requests of different lengths, S = 4 and 8, up to the longest
  context;
* the chained launch: its selection is the exact stable top-512 of its own logits, it
  is what SGLang's top-k returns on those logits, and it differs from SGLang's
  end-to-end selection only by blocks whose reference logits tie the threshold within
  the scoring tolerance;
* the MTP capture against ``QSAMTPSharedSparseIndices`` fed with SGLang's expansion;
* B2's oracle (SGLang's recorded verify and draft-extend forwards of the tiny
  checkpoint): scores, selection and the captured draft indices on SGLang's own
  inputs, eager and in graph replays on changing data;
* eager against CUDA graph replay; latency inside a graph replay (printed).
"""

import os
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.version.hip
        and "gfx125" in torch.cuda.get_device_properties(0).gcnArchName
    ),
    reason="needs a gfx1250 GPU",
)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "s7"))

TOL = 1e-6  # BF16 GEMM against float64, relative to the largest |logit| of the row


def _c():
    import s7_common

    return s7_common


def _radix_topk_on():
    from sglang.srt.layers.attention.qsa.kernel import _hip_radix_topk_enabled

    return _hip_radix_topk_enabled()


# ---------------------------------------------------------------- scores
SCORE_CASES = [
    # (R, L, first positions, request slots)
    (1, 4, [32000], None),  # one segment
    (1, 4, [100000], None),  # in-batch group completes at row 3
    (1, 4, [100001], None),  # ... row 2
    (1, 4, [100002], None),  # ... row 1
    (1, 4, [100003], None),  # ... row 0
    (1, 4, [200000], None),
    (1, 4, [262140], None),  # the longest context: 65536 blocks, 4096 tiles
    (1, 4, [2049], None),  # rows 0, 1 have 512 blocks (not scored), rows 2, 3 have 513
    (1, 4, [1000], None),  # nothing to score
    (2, 4, [100002, 9001], None),  # two requests of different lengths
    (2, 4, [200001, 300], None),  # one of them selects without scoring
    (2, 4, [150000, 1], [3, 0]),  # a padded request (pool slot 0)
    (3, 4, [100003, 2050, 65001], None),
    (4, 4, [100002, 9001, 300, 2049], None),  # S = 16
    (
        8,
        4,
        [200001, 30000, 9001, 2049, 300, 65000, 1, 150003],
        [1, 2, 3, 4, 5, 6, 0, 7],
    ),
]


@pytest.mark.parametrize("R,L,p0s,reqs", SCORE_CASES)
def test_scores_match_the_reference(R, L, p0s, reqs):
    C = _c()
    launch, key = C.build(R, L, stages=("scores",))
    cs = C.Case(R, L, p0s, reqs=reqs, seed=len(p0s) + p0s[0], key=key)
    cs.publish_prep()
    cs.run(launch)
    ref = cs.ref_logits64()
    LY = C.ly()
    written = cs.host.written(0, "ilog").view(cs.S, LY.MAX_BLOCKS).cpu()
    sg = cs.sglang_logits().cpu()
    for t in range(cs.S):
        nb = cs.nb_row[t]
        if nb <= 512:
            assert not written[t].any(), f"row {t} ({nb} blocks) must not be scored"
            continue
        assert written[t, :nb].all() and not written[t, nb:].any(), f"row {t}"
        got = cs.read_ilog(t)
        scale = ref[t].abs().max().item()
        err = (got.double() - ref[t]).abs().max().item() / scale
        assert err <= TOL, f"row {t}: rel err {err:.2e}"
        # SGLang's kernel is held to the same model: both are bf16 GEMMs of it
        err_sg = (sg[t, :nb].double() - ref[t]).abs().max().item() / scale
        assert err_sg <= TOL, f"row {t}: SGLang's kernel is {err_sg:.2e} off the model"


# ---------------------------------------------------------------- select
def _logits(kind, n, g):
    if kind == "normal":
        return torch.randn(n, generator=g).abs()
    if kind == "relu":  # most blocks score exactly 0
        x = torch.randn(n, generator=g).clamp(min=0)
        return x * (torch.rand(n, generator=g) < 0.02)
    if kind == "ties":  # 23 distinct values
        return torch.randn(23, generator=g).abs()[
            torch.randint(0, 23, (n,), generator=g)
        ]
    if kind == "equal":
        return torch.full((n,), 0.75)
    if (
        kind == "signed"
    ):  # both signs and both zeros (never SGLang's scores; aiter's order)
        x = torch.randn(n, generator=g) * torch.exp(
            torch.rand(n, generator=g) * 40 - 20
        )
        x[torch.rand(n, generator=g) < 0.1] = 0.0
        x[torch.rand(n, generator=g) < 0.1] = -0.0
        return x
    if kind == "ramp":  # ascending: the winners are the last blocks
        return torch.arange(n, dtype=torch.float32) * 1e-3
    raise ValueError(kind)


SELECT_CASES = [
    (1, 4, [1000], None, "normal"),  # at most 512 blocks: every block, no score read
    (1, 4, [2049], None, "normal"),  # 512 / 513 blocks
    (1, 4, [30000], None, "normal"),  # one segment
    (1, 4, [30001], None, "ties"),
    (1, 4, [30002], None, "relu"),
    (1, 4, [30003], None, "equal"),
    (1, 4, [30000], None, "signed"),
    (1, 4, [32765], None, "normal"),  # 8191 .. 8192 blocks: one segment, full
    (1, 4, [32769], None, "ties"),  # 8192 / 8193: the second segment holds one block
    (1, 4, [34000], None, "normal"),  # second segment of at most 512 blocks
    (1, 4, [36000], None, "ties"),  # second segment of more than 512 blocks
    (1, 4, [100000], None, "normal"),
    (1, 4, [100001], None, "ties"),
    (1, 4, [100002], None, "relu"),
    (1, 4, [100003], None, "equal"),
    (1, 4, [100000], None, "ramp"),
    (1, 4, [200000], None, "normal"),
    (1, 4, [200002], None, "ties"),
    (1, 4, [262140], None, "normal"),  # 65536 blocks: 8 segments
    (1, 4, [262141], None, "relu"),
    (2, 4, [100002, 9001], None, "normal"),
    (2, 4, [200001, 300], None, "ties"),
    (2, 4, [150000, 1], [3, 0], "normal"),  # a padded request
    (2, 4, [262140, 262139], None, "ties"),  # 64 select tasks, 8 merges
    (3, 4, [100003, 2050, 65001], None, "ties"),
    (4, 4, [100002, 9001, 300, 2049], None, "ties"),  # S = 16: tasks share scoring CTAs
    (4, 4, [262140, 200000, 36000, 32769], None, "normal"),
    (
        8,
        4,
        [200001, 30000, 9001, 2049, 300, 65000, 1, 150003],
        [1, 2, 3, 4, 5, 6, 0, 7],
        "ties",
    ),
    (
        8,
        4,
        [262140] * 8,
        None,
        "normal",
    ),  # S = 32, every row 8 segments: 256 select tasks
]


def _check_selection(cs, t, want_blocks, what):
    n, blk, loc = cs.read_sel(t)
    nb = cs.nb_row[t]
    assert n == min(nb, 512), f"{what} row {t}: count {n}"
    assert torch.equal(blk.long(), want_blocks.long()), f"{what} row {t}: blocks differ"
    assert torch.equal(loc.long(), cs.loc_of(t, blk).long()), (
        f"{what} row {t}: KV locations"
    )


@pytest.mark.parametrize("R,L,p0s,reqs,kind", SELECT_CASES)
def test_selection_is_sglangs_index_set(R, L, p0s, reqs, kind):
    C = _c()
    assert _radix_topk_on(), "SGLang's radix top-k (the reference) is off"
    launch, key = C.build(R, L, stages=("select", "merge"))
    cs = C.Case(R, L, p0s, reqs=reqs, seed=7 + p0s[0], key=key)
    g = torch.Generator().manual_seed(p0s[0])
    logits = [_logits(kind, nb, g).float() for nb in cs.nb_row]
    # rows of at most 512 blocks: their scores are never published (nor read)
    cs.publish_ilog([lg if lg.numel() > 512 else None for lg in logits])
    cs.run(launch)
    width = max(max(cs.nb_row), 512)
    padded = torch.full((cs.S, width), float("nan"))
    for t, lg in enumerate(logits):
        padded[t, : lg.numel()] = lg
    sg = cs.sglang_topk(padded.to(cs.dev)).cpu()
    for t in range(cs.S):
        nb = cs.nb_row[t]
        ref = C.stable_topk(logits[t])
        sgl = torch.sort(sg[t][sg[t] >= 0].long()).values
        assert torch.equal(sgl, ref), (
            f"row {t}: SGLang's top-k is not the stable top-k (test bug)"
        )
        # the selection is the same set; this kernel also publishes it in block order
        _check_selection(cs, t, ref, kind)
        if nb <= C.qi_mod().SEG:  # one segment: no candidates
            assert not cs.host.written(0, "cand_bl").view(cs.S, -1)[t].any(), f"row {t}"


# ---------------------------------------------------------------- scores + select + merge
PIPE_CASES = [
    (1, 4, [1000], None, 0),
    (1, 4, [2049], None, 0),
    (1, 4, [30000], None, 0),
    (1, 4, [100000], None, 0),
    (1, 4, [100001], None, 41),  # keys drawn from 41 vectors: exact score ties
    (1, 4, [200003], None, 0),
    (1, 4, [200002], None, 29),
    (1, 4, [262140], None, 0),
    (2, 4, [100002, 9001], None, 0),
    (2, 4, [200001, 300], None, 33),
    (2, 4, [150000, 1], [3, 0], 0),
    (3, 4, [100003, 2050, 65001], None, 0),
    (4, 4, [100002, 9001, 300, 2049], None, 0),
    (4, 4, [262140, 200000, 36000, 32769], None, 37),
    (
        8,
        4,
        [200001, 30000, 9001, 2049, 300, 65000, 1, 150003],
        [1, 2, 3, 4, 5, 6, 0, 7],
        0,
    ),
]


@pytest.mark.parametrize("R,L,p0s,reqs,ties", PIPE_CASES)
def test_chained_launch_selects_like_sglang(R, L, p0s, reqs, ties):
    C = _c()
    assert _radix_topk_on(), "SGLang's radix top-k (the reference) is off"
    launch, key = C.build(R, L)
    cs = C.Case(R, L, p0s, reqs=reqs, seed=3 + p0s[0], ties=ties, key=key)
    cs.publish_prep()
    cs.run(launch)
    ref = cs.ref_logits64()
    sg_logits = cs.sglang_logits()
    sg_sel = cs.sglang_topk(sg_logits).cpu()
    width = max(max(cs.nb_row), 512)
    own = torch.full((cs.S, width), float("nan"))
    got = {}
    for t in range(cs.S):
        nb = cs.nb_row[t]
        if nb > 512:
            got[t] = cs.read_ilog(t)
            own[t, :nb] = got[t]
    sg_on_own = cs.sglang_topk(own.to(cs.dev)).cpu()
    for t in range(cs.S):
        nb = cs.nb_row[t]
        n, blk, loc = cs.read_sel(t)
        if nb <= 512:
            _check_selection(cs, t, torch.arange(nb), "all")
            continue
        scale = ref[t].abs().max().item()
        assert (got[t].double() - ref[t]).abs().max().item() / scale <= TOL
        # exact on its own logits, and what SGLang's top-k returns for them
        _check_selection(cs, t, C.stable_topk(got[t]), "own")
        assert torch.equal(torch.sort(sg_on_own[t].long()).values, blk.long()), (
            f"row {t}"
        )
        # against SGLang end to end: only blocks that tie the threshold within the
        # scoring tolerance may differ (two bf16 GEMMs sum in different orders)
        sgl = torch.sort(sg_sel[t].long()).values
        a, b = set(blk.tolist()), set(sgl.tolist())
        if a != b:
            thr = torch.sort(ref[t], descending=True).values[511].item()
            for x in a ^ b:
                assert abs(ref[t][x].item() - thr) <= 4 * TOL * scale, (
                    f"row {t}: block {x} is not a near tie"
                )
        if ties:
            assert a == b, f"row {t}: exact ties must select SGLang's set"


# ---------------------------------------------------------------- graph replay
def test_graph_replay_matches_eager():
    C = _c()
    R, L = 2, 4
    launch, key = C.build(R, L)
    cs = C.Case(R, L, [100002, 40001], seed=11, key=key)
    cs.publish_prep()
    cs.run(launch)
    eager = [cs.read_sel(t) for t in range(cs.S)]
    eager_ilog = [cs.read_ilog(t) for t in range(cs.S)]
    cs.host.next_step()
    graph = cs.host.capture(
        launch, before=lambda: cs.publish_prep(tag=cs.host.tag_dev())
    )
    for rep in range(3):
        graph.replay()
        torch.cuda.synchronize()
        assert cs.host.error_words() == [0, 0, 0]
        # the graph moved the step on: read with the tag of the replayed step
        cs.host.epoch[0] -= 1
        for t in range(cs.S):
            n, blk, loc = cs.read_sel(t)
            assert (
                n == eager[t][0]
                and torch.equal(blk, eager[t][1])
                and torch.equal(loc, eager[t][2])
            ), (rep, t)
            assert torch.equal(cs.read_ilog(t), eager_ilog[t]), (rep, t)
        cs.host.epoch[0] += 1
        if rep == 0:
            # new index q for the next replays: the graph reads the staging buffer
            g = torch.Generator().manual_seed(99)
            q2 = (torch.randn(cs.S, 4, 128, generator=g) * 0.5).to(torch.bfloat16)
            cs.q = q2
            cs.q_stage.copy_(q2.to(cs.dev).view(torch.int32).reshape(-1))
            graph.replay()
            torch.cuda.synchronize()
            cs.host.epoch[0] -= 1
            ref = cs.ref_logits64()
            for t in range(cs.S):
                got = cs.read_ilog(t)
                assert (got.double() - ref[t]).abs().max().item() / ref[
                    t
                ].abs().max().item() <= TOL
                n, blk, loc = cs.read_sel(t)
                assert torch.equal(blk.long(), C.stable_topk(got))
                eager[t] = (n, blk, loc)
                eager_ilog[t] = got
            cs.host.epoch[0] += 1


# ---------------------------------------------------------------- MTP capture
@pytest.mark.parametrize(
    "R,p0s,reqs,accept",
    [
        (1, [100000], None, [4]),
        (1, [100001], None, [1]),
        (1, [1002], None, [3]),  # fewer than 512 blocks: the tail follows the blocks
        (2, [30003, 2049], None, [2, 4]),
        (2, [150000, 1], [5, 0], [3, 1]),  # a padded request is skipped
        (4, [100002, 9001, 300, 2049], None, [4, 1, 2, 3]),
        (
            8,
            [200001, 30000, 9001, 2049, 300, 65000, 1, 150003],
            [1, 2, 3, 4, 5, 6, 0, 7],
            [1, 2, 3, 4, 4, 3, 2, 1],
        ),
    ],
)
def test_capture_writes_sglangs_shared_indices(R, p0s, reqs, accept):
    from sglang.srt.layers.attention.qsa.kernel import torch_expand_qsa_block_indices
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
        QSAMTPSharedSparseIndices,
    )

    C = _c()
    L = 4
    launch, key = C.build(R, L, capture=True)
    cs = C.Case(R, L, p0s, reqs=reqs, seed=5 + p0s[0], capture=True, key=key)
    cs.accept.copy_(torch.tensor(accept, dtype=torch.int32))
    cs.mtp_idx.fill_(7)
    cs.mtp_len.fill_(1)
    cs.publish_prep()
    cs.run(launch)
    # SGLang: expand the anchor rows' blocks, capture, then look the rows up as the two
    # draft decode steps do
    state = QSAMTPSharedSparseIndices(
        layer_ids=[0],
        num_requests=C.NREQ_SLOTS,
        token_topk=2051,
        tail_width=4,
        device=cs.dev,
    )
    assert tuple(state.indices.shape) == tuple(cs.mtp_idx.shape)
    rows, slots, lens = [], [], []
    for r in range(R):
        if cs.reqs[r] == 0:
            continue
        t = r * L + accept[r] - 1
        n, blk, _ = cs.read_sel(t)
        b = torch.full((512,), -1, dtype=torch.int32)
        b[:n] = blk
        rows.append(b)
        slots.append(cs.reqs[r])
        lens.append(p0s[r] + accept[r])
    pos = torch.tensor([x - 1 for x in lens])
    tok = torch_expand_qsa_block_indices(
        torch.stack(rows).to(cs.dev),
        pos.to(cs.dev),
        torch.tensor(lens).to(cs.dev),
        4,
        2048,
    )
    state.capture(
        tok, torch.tensor(slots, device=cs.dev), torch.tensor(lens, device=cs.dev), 0
    )
    for i, slot in enumerate(slots):
        assert torch.equal(cs.mtp_idx[0, slot, :2051], state.indices[0, slot, :2051]), (
            f"slot {slot}"
        )
        assert int(cs.mtp_len[0, slot]) == lens[i]
        assert bool((cs.mtp_idx[0, slot, 2051:] == 7).all()), (
            "the decode tail slots are SGLang's"
        )
    # untouched slots (padding slot 0 included)
    others = [s for s in range(C.NREQ_SLOTS + 1) if s not in slots]
    assert bool((cs.mtp_idx[0, others] == 7).all()) and bool(
        (cs.mtp_len[0, others] == 1).all()
    )
    # the draft decode steps' lookups agree (they read only these buffers)
    ours = QSAMTPSharedSparseIndices(
        layer_ids=[0],
        num_requests=C.NREQ_SLOTS,
        token_topk=2051,
        tail_width=4,
        device=cs.dev,
    )
    ours.indices.copy_(cs.mtp_idx)
    ours.captured_len.copy_(cs.mtp_len)
    state.indices[0, :, 2051:] = 7
    for step in (0, 1):
        cur = torch.tensor([x + step for x in lens], device=cs.dev)
        sl = torch.tensor(slots, device=cs.dev)
        assert torch.equal(ours.lookup(sl, cur, 0), state.lookup(sl, cur, 0))


# ---------------------------------------------------------------- B2's oracle
# SGLang's own recorded forwards (``qwen38_gfx1250.fixtures``: a verify and a draft
# extend of the tiny checkpoint, six consecutive speculative steps each): the stage
# inputs are SGLang's bits (``qi``, ``cnew``, its pools and tables), the outputs are
# compared with what SGLang computed. r1: one request at 32.8 K (two segments and a
# merge); r2: 32.8 K + 9 K (S = 8, one of them single-segment); r1s: 70 tokens (no
# scoring); r1_100k: 100 K (four segments).
ORACLE = ["r1", "r2", "r1s", "r1_100k", "r3", "r4"]
_BODIES = {}


def _oracle_body(which):
    if not _BODIES:
        Q = _c().qi_mod()

        def chain(c):
            Q.stage_qsa_scores(c, 0)
            c.fresh()
            Q.stage_qsa_select(c, 0)
            c.fresh()
            Q.stage_qsa_merge_select(c, 0)

        def select(c):
            Q.stage_qsa_select(c, 0)
            c.fresh()
            Q.stage_qsa_merge_select(c, 0)

        def extend(c):
            chain(c)
            c.fresh()
            Q.stage_qsa_capture_mtp(c, 0)

        _BODIES.update(chain=chain, select=select, extend=extend)
    return _BODIES[which]


def _oracle_launch(bench, which, stamps=False):
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    return build_stage_kernel(
        bench.key,
        _oracle_body(which),
        name="s7_" + which + _c().IMPL_TAG,
        prologue=True,
        stamps=stamps,
    )


def _oracle_bench(step, stamps=False):
    from qwen38_gfx1250.mailbox_host import StageBench

    # the tiny checkpoint's QSA layer is layer 3; a draft step has its one layer
    return StageBench(step, 3, stamps=stamps)


def _oracle_cnew(bench):
    """The ``cnew`` region as the prep stage publishes it: bf16 [R][CN][128], request
    r's slots = the compressed keys its rows complete, in position order. SGLang's
    write plan lists the completed groups of the whole batch first (entry e = the e-th
    row that ends a group); B2's region value cuts the plan into R runs of L entries,
    which is the same for one request only, so the bench's value is rebuilt here."""
    b = bench.batch
    e = bench.regions["cnew"]
    locs = bench.t["qsa"]["write_locs"].long()
    comp = bench.post[bench.P + "comp"]
    owners = ((b.positions.long() + 1) % 4 == 0).nonzero().flatten().tolist()
    val, used = torch.zeros_like(e.value), [0] * b.R
    for k, row in enumerate(owners):
        r = row // b.L
        assert int(locs[k]) != 0
        val[r, used[r]] = comp[locs[k]].reshape(-1)
        used[r] += 1
    assert not bool(locs[len(owners) :].any())
    e.value.copy_(val)


def _oracle_rows(bench):
    b = bench.batch
    return ((b.positions + 1) // 4).tolist(), b.row_requests().tolist()


def _oracle_sel(bench, reg=None, tag=None, exact=True):
    """The ``sel`` region (or a copy of it) against SGLang's selection: count, the
    block set, the KV location of every block. -> rows whose set differs (allowed
    only when ``exact`` is False: the caller checks that they are near ties)."""
    LY = _c().ly()
    nbs, reqs = _oracle_rows(bench)
    want = bench.regions["sel"].value.cpu()
    reg = bench.host.region(0, "sel") if reg is None else reg
    reg = reg.view(len(nbs), LY.SEL_STRIDE, 2).cpu()
    tag = bench.host.tag() if tag is None else tag
    rtt = bench.pools["req_to_token"].cpu()
    differ = []
    for t, nb in enumerate(nbs):
        n = int(reg[t, 1024, 0])
        assert int(reg[t, 1024, 1]) == tag, f"row {t}: count not written"
        assert n == min(nb, 512), f"row {t}: count {n} of {nb} blocks"
        assert bool((reg[t, : 2 * n, 1] == tag).all()), f"row {t}: stale pair"
        blk, loc = reg[t, 0 : 2 * n : 2, 0].long(), reg[t, 1 : 2 * n : 2, 0].long()
        assert torch.equal(loc, rtt[reqs[t]][blk * 4].long()), f"row {t}: KV locations"
        w = want[t][want[t] >= 0].long()
        if nb <= 512:  # in order
            assert torch.equal(blk, torch.arange(nb)), f"row {t}: all blocks in order"
            assert torch.equal(w, blk), f"row {t}: the oracle (test bug)"
        elif not torch.equal(torch.sort(blk).values, torch.sort(w).values):
            assert not exact, f"row {t}: the set differs from SGLang's"
            differ.append((t, blk, w))
    return differ


def _oracle_near_ties(bench, differ):
    """Rows of a chained launch that select another set than SGLang: only blocks
    whose SGLang score ties the 512th within the scoring tolerance may differ."""
    ilog = bench.t["qsa"]["ilog"].cpu().double()
    nbs, _ = _oracle_rows(bench)
    for t, blk, w in differ:
        a, b = set(blk.tolist()), set(w.tolist())
        lg = ilog[t, : nbs[t]]
        thr, scale = lg[w].min().item(), lg.abs().max().item()
        for x in a ^ b:
            assert abs(lg[x].item() - thr) <= 4 * TOL * scale, (
                f"row {t}: block {x} is not a near tie"
            )


def _oracle_scores(bench, reg=None, tag=None):
    """``ilog`` against SGLang's scores (the Triton kernel's float32): rows of at most
    512 blocks are not scored; the others within the BF16 GEMM tolerance."""
    LY = _c().ly()
    nbs, _ = _oracle_rows(bench)
    want = bench.t["qsa"]["ilog"].cpu()
    reg = bench.host.region(0, "ilog") if reg is None else reg
    reg = reg.view(len(nbs), LY.MAX_BLOCKS, 2).cpu()
    tag = bench.host.tag() if tag is None else tag
    worst = 0.0
    for t, nb in enumerate(nbs):
        written = reg[t, :, 1] == tag
        if nb <= 512:
            assert not bool(written.any()), f"row {t} ({nb} blocks) must not be scored"
            continue
        assert bool(written[:nb].all()) and not bool(written[nb:].any()), f"row {t}"
        got = reg[t, :nb, 0].contiguous().view(torch.float32).double()
        w = want[t, :nb].double()
        err = ((got - w).abs().max() / w.abs().max()).item()
        # two fp32 GEMMs of the same bf16 values: each within TOL / 2 of float64
        assert err <= TOL, f"row {t}: rel err {err:.2e} to SGLang's scores"
        worst = max(worst, err)
    return worst


def _oracle_capture(bench):
    names = ["D.mtp_indices", "D.mtp_len"]
    bad = bench.compare_pools(names)
    assert not bad, [str(r) for r in bad]
    return names


def _oracle_untouched(bench, written=()):
    others = [n for n in bench.pools if n not in written]
    assert not bench.untouched(others), bench.untouched(others)


@pytest.mark.parametrize("name", ORACLE)
@pytest.mark.parametrize("kind", ["verify", "draft_extend"])
def test_oracle_eager(name, kind):
    from qwen38_gfx1250.conftest import load_fixture

    fx = load_fixture(name)
    same = rows = 0
    worst = 0.0
    for step in fx.steps(kind):
        # scores + select + merge (+ capture) on SGLang's qi / cnew
        bench = _oracle_bench(step)
        launch = _oracle_launch(bench, "extend" if kind == "draft_extend" else "chain")
        _oracle_cnew(bench)
        bench.publish("qi", "cnew")
        bench.run(launch)
        worst = max(worst, _oracle_scores(bench))
        rep = bench.compare("ilog")
        assert rep.ok, str(rep)
        differ = _oracle_sel(bench, exact=False)
        _oracle_near_ties(bench, differ)
        rows += bench.batch.n
        same += bench.batch.n - len(differ)
        written = ()
        if kind == "draft_extend" and not differ:
            written = _oracle_capture(bench)
        elif kind == "draft_extend":
            written = ["D.mtp_indices", "D.mtp_len"]
        _oracle_untouched(bench, written)
        # select + merge alone on SGLang's own scores: exactly SGLang's set
        bench = _oracle_bench(step)
        launch = _oracle_launch(bench, "select")
        bench.publish("ilog")
        _c().publish_score_flags(bench.host, bench.batch.R)
        bench.run(launch)
        _oracle_sel(bench)
        assert bench.compare("sel").ok, str(bench.compare("sel"))
        _oracle_untouched(bench)
    print(
        f"\n{name} {kind}: {rows} rows of {len(fx.steps(kind))} steps, {same} select "
        f"SGLang's set end to end (the rest: near ties); worst score error {worst:.1e}"
    )


@pytest.mark.parametrize("name", ORACLE)
@pytest.mark.parametrize("kind", ["verify", "draft_extend"])
def test_oracle_graph_replay(name, kind):
    from qwen38_gfx1250.conftest import load_fixture

    LY = _c().ly()
    fx = load_fixture(name)
    steps = fx.steps(kind)
    bench = _oracle_bench(steps[0])
    launch = _oracle_launch(bench, "extend" if kind == "draft_extend" else "chain")
    _oracle_cnew(bench)
    bench.publish("qi", "cnew")
    bench.run(launch)  # eager once: nothing may compile inside a capture
    bench.host.next_step()
    step0 = bench.host.step
    graph, copies = bench.capture(
        launch, inputs=("qi", "cnew"), outputs=("ilog", "sel")
    )
    for i, step in enumerate(steps[:4]):
        bench.switch(step)  # new data at the same addresses
        _oracle_cnew(bench)
        graph.replay()
        torch.cuda.synchronize()
        assert bench.host.error_words() == [0, 0, 0]
        tag = LY.launch_tag(step0 + i, 0)
        _oracle_scores(bench, copies["ilog"], tag)
        differ = _oracle_sel(bench, copies["sel"], tag, exact=False)
        _oracle_near_ties(bench, differ)
        if kind == "draft_extend" and not differ:
            _oracle_capture(bench)


@pytest.mark.parametrize("name", ["r1", "r1_100k"])
def test_oracle_time_in_replay(name, record_property):
    """B2's stage time (first CTA in -> last CTA done, inputs already published)
    of scores + select + merge on a recorded verify, inside a graph replay."""
    from qwen38_gfx1250.conftest import load_fixture

    fx = load_fixture(name)
    bench = _oracle_bench(fx.step("verify", 0), stamps=True)
    launch = _oracle_launch(bench, "chain", stamps=True)
    _oracle_cnew(bench)
    bench.publish("qi", "cnew")
    bench.run(launch)
    bench.host.next_step()
    graph, _ = bench.capture(launch, inputs=("qi", "cnew"))
    stage = bench.stage_us(graph)
    record_property("stage_us", stage)
    nb = _oracle_rows(bench)[0]
    print(
        f"\n{name}: {nb[-1]} blocks: scores + select + merge {stage:.2f} us in a graph "
        f"replay (first CTA in -> last CTA done; budget 3 + 5 us)"
    )
    assert bench.host.error_words() == [0, 0, 0]


# ---------------------------------------------------------------- latency
@pytest.mark.parametrize("p0", [100000, 200000])
def test_latency_in_graph_replay(p0):
    """Critical-path latency at R = 1 inside a CUDA graph replay, from the in-kernel
    clock: a producer CTA publishes qi / cnew once every CTA waits (T0), one observer
    CTA a row waits for its whole ``sel`` list (T1). Budget: scores 3 us + select 5 us."""
    import bench

    C = _c()
    Q = C.qi_mod()
    R, L = 1, 4
    launch, key = C.build(R, L, timing=True)
    cs = C.Case(R, L, [p0], seed=1, stamps=True, key=key)
    cs.run(launch)
    for t in range(cs.S):
        n, blk, _ = cs.read_sel(t)
        assert torch.equal(blk.long(), C.stable_topk(cs.read_ilog(t)))
    cs.host.next_step()
    graph = cs.host.capture(launch, before=lambda: cs.host.timeline.zero_())
    res, _ = bench.latency(cs, graph, Q.PLACE, 40)
    tot, sc = sorted(x[0] for x in res), sorted(x[2] for x in res)
    med, med_sc = tot[len(tot) // 2], sc[len(sc) // 2]
    print(
        f"\nS7 latency p0={p0}: qi -> sel median {med:.2f} us (min {tot[0]:.2f}, p90 {tot[int(len(tot) * 0.9)]:.2f}); "
        f"qi -> logits stored median {med_sc:.2f} us; budget 3 + 5 us"
    )
    assert med < 40.0, "an order of magnitude past the budget: something waits"
