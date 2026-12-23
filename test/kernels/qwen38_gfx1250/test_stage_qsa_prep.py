# SPDX-License-Identifier: Apache-2.0
"""``stage_qsa_prep`` of the Qwen3.8-Flash-Next gfx1250 monokernel on one MI455.

The stage alone in B1's harness (256 CTAs x 512 threads), against three references:

* **B2's oracle** (the acceptance test, ``test_oracle_*``): forwards SGLang itself ran
  on the tiny model (``fixtures``: target verify, draft extend, draft decode of R = 1
  and R = 2, six consecutive speculative steps each); ``qp`` is published with
  SGLang's bits, and ``qi`` / ``cnew`` / ``q`` / ``kvnew`` and the pools the stage writes
  (K, V, the index-key ring, the RoPE positions, the compressed keys) must be SGLang's
  bits, with every other pool untouched; eager and CUDA graph replay over the recorded
  steps;
* ``s6/ref.py``'s ``prep_ref``: a torch model of the arithmetic, on random SGLang-shaped
  pools (``make_case``): the cases a recording does not have (MRoPE positions unrelated
  to the sequence positions, pad requests, S = 16 / 32, one-row steps with the indexer,
  every group phase);
* ``prep_sglang``: SGLang's own ops on those cases, in the order of its verify graph
  (``fused_qk_gemma_rmsnorm_with_gate`` -> ``triton_mrope_fused`` -> ``store_cache``;
  the graph metadata kernel -> ``qsa_index_q_norm_rope_store`` ->
  ``qsa_index_k_compress_store``).

Everything is compared bit for bit (SGLang's dump slots aside: ring rows [0, 8) and
compressed slot 0, where its pad and non-boundary rows race), and no other pool row may
change (KV slot 0 included: SGLang's store skips it). ``kv8``: an FP8 K / V cache, whose
bytes are those of SGLang's store and whose kept values are ``kvnew`` (every bf16 value goes
through the V path once). Also: the latency inside a graph
replay against the 4 us budget, and register / spill / code-size statistics.

    test/kernels/qwen38_gfx1250/s6/run.sh gpu "s6 tests" -- \\
        python3 -m pytest -q -s -p no:cacheprovider test/kernels/qwen38_gfx1250/test_stage_qsa_prep.py
"""

import os
import statistics
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "s6"))

gpu = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.version.hip
        and "gfx125" in torch.cuda.get_device_properties(0).gcnArchName
    ),
    reason="needs a gfx1250 GPU",
)

BUDGET_US = 4.0  # the QSA index prep on the critical path at R = 1
OUTS = ("q", "kvnew", "qi", "cnew")
POOLS = ("kbuf", "vbuf", "ring", "rope_pos", "comp")


@pytest.fixture(scope="module")
def env():
    import ref as R
    import s6_common as C

    dev = torch.device("cuda")
    R.RSQ = C.HwRsq()  # the device's v_rsq_f32 (torch.rsqrt is not it)
    yield R, C, dev, R.make_cos_sin(140000, dev)
    R.RSQ = None


# (name, R, L, first sequence positions, make_case keywords)
CASES = [
    ("s4_inside", 1, 4, [4096], {}),  # p0 % 4 == 0: the four rows are the group
    ("s4_straddle1", 1, 4, [4097], dict(mrope=True)),  # one older member from the ring
    ("s4_straddle2", 1, 4, [100002], dict(mrope=True)),
    ("s4_straddle3", 1, 4, [8191], {}),
    ("s4_start", 1, 4, [1], dict(mrope=True)),  # a sequence's first group
    ("s8_two_requests", 2, 4, [4096 + 5, 77], dict(mrope=True)),
    ("s8_text", 2, 4, [64, 131073], {}),
    ("s8_pad", 2, 4, [1234, 1], dict(npad=1, mrope=True)),
    ("s12_three_phases", 3, 4, [4097, 100002, 79], dict(mrope=True)),
    ("s16_pad2", 4, 4, [900, 33, 1, 1], dict(npad=2)),
    ("s32", 8, 4, [64 * i + 3 + i for i in range(8)], dict(mrope=True)),
    ("draft_group", 2, 1, [4099, 515], dict(mrope=True)),  # one row completes a group
    ("draft_group4", 4, 1, [4099, 515, 1026, 71], dict(mrope=True)),
    ("draft_no_group", 2, 1, [4096, 514], {}),  # no group completes
    ("draft_no_indexer", 2, 1, [4099, 514], dict(index=False)),
    # an FP8 K / V cache (--kv-cache-dtype fp8_e4m3)
    ("s4_kv8", 1, 4, [4097], dict(mrope=True, kv_fp8=True)),
    ("s8_pad_kv8", 2, 4, [1234, 1], dict(npad=1, kv_fp8=True)),
    ("s32_kv8", 8, 4, [64 * i + 3 + i for i in range(8)], dict(kv_fp8=True)),
    ("draft_no_indexer_kv8", 2, 1, [4099, 514], dict(index=False, kv_fp8=True)),
]


def test_task_map():
    """Host mirrors of the task placement (no GPU): every task has one (CTA, wave), the
    index tasks and the rows' q / k / v tasks never share a CTA, a row sits on die
    t % 2, and the kernel's decode of (die slot, wave) finds the same task."""
    pytest.importorskip("flydsl")
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import qsa_prep as P

    for place in (
        P.PLACE,
        P.PLACE._replace(idx_wpc=16),
        P.PLACE._replace(idx_base=40, idx_wpc=1),
    ):
        for nreq in (1, 2, 3, 4, 8):
            S = 4 * nreq
            if place.idx_base == 40 and nreq > 2:
                with pytest.raises(AssertionError):
                    P.check_place(place, S, nreq)
                continue
            P.check_place(place, S, nreq)
            seen = {}
            for k in range(P.index_tasks(S, nreq)):
                bid, wave = P.index_task_cta(k, place)
                assert (bid, wave) not in seen and wave < place.idx_wpc
                seen[(bid, wave)] = ("idx", k)
                # the kernel: k = placed(idx_base, idx_mode) * wpc + wave
                assert (
                    LY.cta_task(bid, place.idx_base, place.idx_mode) * place.idx_wpc
                    + wave
                    == k
                )
            for t in range(S):
                for u in range(P.QH + 2 * P.KVH):
                    bid, wave = P.row_task_cta(t, u, place)
                    assert (bid, wave) not in seen and LY.die_of(bid) == t % 2
                    seen[(bid, wave)] = ("row", t, u)
                    # the kernel: kc = placed(qkv_base, "spread"); i = kc >> 1
                    kc = LY.cta_task(bid, place.qkv_base, "spread")
                    i = kc >> 1
                    assert (2 * (i >> 1) + (kc & 1), (i & 1) * 16 + wave) == (t, u)
            assert len(seen) == 32 * S + nreq


def _case(env, name):
    R, C, dev, cos_sin = env
    for i, (n, nreq, L, seqs, kw) in enumerate(CASES):
        if n == name:
            return R.make_case(nreq, L, seqs, dev, seed=100 + i, cos_sin=cos_sin, **kw)
    raise KeyError(name)


def _rows_changed(R, a, b):
    ne = R.bits(a) != R.bits(b)
    return set(ne.reshape(ne.shape[0], -1).any(dim=1).nonzero().flatten().tolist())


def _own_rows(R, c):
    own = {k: set() for k in POOLS}
    for row in R.row_plan(c):
        loc = int(c.loc[row["t"]])
        if loc != 0:  # SGLang's store skips the reserved KV slot 0 (a pad row's)
            own["kbuf"].add(loc)
            own["vbuf"].add(loc)
        if c.index:
            own["ring"].add(row["slot"])
            own["rope_pos"].add(row["slot"])
            if row["group"] is not None:
                own["comp"].add(row["group"]["cslot"])
    dump = {
        "kbuf": set(),
        "vbuf": set(),
        "comp": {0},
        "ring": set(range(c.ring_n)),
        "rope_pos": set(range(c.ring_n)),
    }
    return own, dump


def _same(R, a, b, what):
    n, ulp, dabs = (
        R.diff_stats(a, b) if a.dtype == R.BF else (int((a != b).sum()), 0.0, 0.0)
    )
    assert n == 0, (
        f"{what}: {n} of {a.numel()} differ (max {ulp:.1f} bf16 ulp, abs {dabs:.2e})"
    )


def _check_step(R, c, got, before, after, want, sg, tag):
    """A step's outputs and pools against the reference and SGLang's ops."""
    real = c.R - c.npad
    for name in OUTS:
        if name not in want:
            assert name not in got
            continue
        _same(R, got[name], want[name], f"{tag}: {name} vs the reference")
        if sg is not None:
            n = (
                real if name == "cnew" else len(got[name])
            )  # a pad request's key is its own business
            _same(R, got[name][:n], sg[name][:n], f"{tag}: {name} vs SGLang")
    if "cnew_ok" in want:
        assert got["cnew_ok"].tolist() == want["cnew_ok"].tolist(), tag
        if sg is not None:
            assert got["cnew_ok"][:real].tolist() == sg["cnew_ok"][:real].tolist(), tag
    own, dump = _own_rows(R, c)
    for name in POOLS:
        keep = torch.ones(
            after[name].shape[0], dtype=torch.bool, device=after[name].device
        )
        keep[sorted(dump[name])] = False
        _same(
            R,
            after[name][keep],
            want["pools"][name][keep],
            f"{tag}: pool {name} vs the reference",
        )
        if sg is not None:
            _same(
                R,
                after[name][keep],
                sg["pools"][name][keep],
                f"{tag}: pool {name} vs SGLang",
            )
        stray = _rows_changed(R, after[name], before[name]) - own[name] - dump[name]
        assert not stray, (
            f"{tag}: pool {name}: rows {sorted(stray)[:8]} are not this step's"
        )
        if real == c.R:
            assert not (
                _rows_changed(R, after[name], before[name]) & dump[name] - own[name]
            ), f"{tag}: {name}: a dump row written without a pad row"


# ---------------------------------------------------------------- B2's oracle
ORACLE_LAYER = 3  # the tiny model's QSA layer (a draft step has its one layer)
ORACLE_STEPS = {
    "verify": (0, 1, 2, 3),
    "draft_extend": (0, 1, 2),
    "draft_decode": (0, 1, 5),
}


def _oracle_bench(C, step, stamps=False):
    """(bench, launch, output regions, pools the stage writes) of a recorded forward."""
    from qwen38_gfx1250.mailbox_host import StageBench

    bench = StageBench(step, ORACLE_LAYER, stamps=stamps)
    # a draft decode that reuses the draft extend's selection runs no indexer
    index = "qi" in bench.regions
    assert index == (not (step.kind == "draft_decode" and bench.key.mtp_index_stride))
    launch = C.build(bench.key, index=index, stamps=stamps)
    outs = ("qi", "cnew", "q", "kvnew") if index else ("q", "kvnew")
    state = [bench.P + "k", bench.P + "v"]
    if index:
        state += [
            bench.P + "ring",
            bench.P + "comp",
            "D.rope_pos" if bench.draft else "rope_pos",
        ]
    return bench, launch, outs, state


def _oracle_cnew(bench):
    """The oracle's ``cnew`` with every completed group in its own request's slots:
    ``Expect`` bf16 [R, cnew_slots, 128] (the layout's region; ``qsa_index`` polls slot 0
    of request r). The values are the oracle's: SGLang's write plan of the step
    (``write_locs``: the completed groups first, in row order, over the whole batch) and
    the rows of SGLang's compressed cache after the forward. B2's own ``regions["cnew"]``
    reads the plan as [R, L] and so gives request 0 the groups of every request: it is
    this one for R = 1 only."""
    from qwen38_gfx1250 import reference as REF

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    b = bench.batch
    comp = bench.post[bench.P + "comp"]
    plan = bench.t["qsa"]["write_locs"].long()
    val = torch.zeros(b.R, LY.cnew_slots(b.L), 128, dtype=torch.bfloat16, device=comp.device)  # fmt: skip
    mask = torch.zeros(val.shape, dtype=torch.bool, device=comp.device)
    # the rows that complete a group, a request a line
    ends = ((b.positions.long() + 1) % 4 == 0).view(b.R, b.L)
    entry = 0
    for r in range(b.R):
        for k in range(int(ends[r].sum())):
            val[r, k] = comp[plan[entry]].reshape(-1)
            mask[r, k] = True
            entry += 1
    assert entry == int((plan != 0).sum()), (entry, plan.tolist())
    return REF.Expect(val, "ulp", 1.0, mask=mask, note="completed groups by request")


def _oracle_reports(bench, outs, copies=None, step=None):
    """Every output against the oracle: the regions as the launch left them, or the
    ``copies`` a graph replay of step ``step`` made."""
    from qwen38_gfx1250 import mailbox_host as MH

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    def oracle(o):
        if copies is None:
            return bench.compare(o)
        return bench.compare_copy(o, copies[o], step)

    reps = []
    for o in outs:
        if o != "cnew":
            reps.append(oracle(o))
            continue
        e = _oracle_cnew(bench)
        if copies is None:
            got, written = MH.decode(o, bench.host.region(0, o), bench.host.tag(0), e)
        else:
            got, written = MH.decode(o, copies[o], LY.launch_tag(step, 0), e)
        reps.append(MH.compare(got, e, written, f"cnew by request ({bench.step.kind} #{bench.step.index})"))  # fmt: skip
        if bench.batch.R == 1:
            reps.append(oracle(o))  # B2's region: the same thing for one request
    return reps


def _oracle_check(bench, reports, state):
    for rep in reports:
        assert rep.exact and rep.total, str(rep)  # SGLang's bits
    bad = bench.compare_pools(state)
    assert not bad, [str(r) for r in bad]
    moved = bench.untouched([n for n in bench.pools if n not in state])
    assert not moved, moved


kv_dtypes = pytest.mark.parametrize("kv_fp8", [False, True], ids=["bf16", "kv8"])


@gpu
@kv_dtypes
@pytest.mark.parametrize("kind", ["verify", "draft_extend", "draft_decode"])
@pytest.mark.parametrize(
    "name", ["r1", "r2", "r1s", "r3", "r4"], ids=["S4", "S8", "S4short", "S12", "S16"]
)
def test_oracle_eager(env, fixture_of, name, kind, kv_fp8):
    """The stage on forwards SGLang ran: every output and state write is SGLang's."""
    R, C, dev, _ = env
    fx = fixture_of(name, kv_fp8)
    phases = []
    for index in ORACLE_STEPS[kind]:
        step = fx.step(kind, index)
        b = step.batch
        bench, launch, outs, state = _oracle_bench(C, step)
        bench.publish("qp")
        bench.run(launch)
        _oracle_check(bench, _oracle_reports(bench, outs), state)
        if "qi" not in outs:
            assert not bool(
                bench.host.written(0, "qi").any() | bench.host.written(0, "cnew").any()
            )
        phases.append([int(p) % 4 for p in b.positions[:: b.L]])
    print(f"\n{name} {kind}: first positions % 4 of the steps: {phases}")


@gpu
@kv_dtypes
@pytest.mark.parametrize("kind", ["verify", "draft_extend", "draft_decode"])
@pytest.mark.parametrize(
    "name", ["r1", "r2", "r3", "r4"], ids=["S4", "S8", "S12", "S16"]
)
def test_oracle_graph_replay(env, fixture_of, name, kind, kv_fp8):
    """A captured graph replayed over consecutive recorded steps (the pools, the batch
    and ``qp`` change in place between replays)."""
    R, C, dev, _ = env
    fx = fixture_of(name, kv_fp8)
    steps = fx.steps(kind)
    bench, launch, outs, state = _oracle_bench(C, steps[0])
    bench.publish("qp")
    bench.run(launch)  # eager once: nothing may compile inside a capture
    bench.host.next_step()
    step0 = bench.host.step
    graph, copies = bench.capture(launch, inputs=("qp",), outputs=outs)
    for i, step in enumerate(steps[:5]):
        bench.switch(step)
        graph.replay()
        torch.cuda.synchronize()
        assert bench.host.error_words() == [0, 0, 0]
        _oracle_check(bench, _oracle_reports(bench, outs, copies, step0 + i), state)


@gpu
@pytest.mark.parametrize("name", ["r1", "r2"], ids=["S4", "S8"])
def test_oracle_stage_time(env, fixture_of, name):
    """B2's stage time: ``qp`` published before the launch, first CTA's entry to the
    last CTA's end of a launch that runs the prologue and the stage (reported; the
    latency on the critical path is ``test_latency_in_graph_replay``)."""
    R, C, dev, _ = env
    fx = fixture_of(name)
    bench, launch, outs, state = _oracle_bench(C, fx.step("verify", 0), stamps=True)
    bench.publish("qp")
    bench.run(launch)
    bench.host.next_step()
    graph, _ = bench.capture(launch, inputs=("qp",))
    for _ in range(2000):  # warm the device up
        graph.replay()
    torch.cuda.synchronize()
    stage = bench.stage_us(graph)
    print(
        f"\n{name}: S = {bench.host.S}: prologue + stage {stage:.2f} us in a graph replay, qp already there"
    )
    assert bench.host.error_words() == [0, 0, 0]


@gpu
def test_reference_is_sglangs(env):
    """The torch model equals SGLang's kernels bit for bit on many random rows: the
    attention q / k norm and RoPE (Triton), the index q norm + RoPE + ring store and the
    group compression (JIT)."""
    R, C, dev, cos_sin = env
    from sglang.kernels.ops.attention.qsa_indexer import (
        qsa_index_k_compress_store,
        qsa_index_q_norm_rope_store,
    )

    g = torch.Generator().manual_seed(7)
    # ---- whole steps (SGLang's graph metadata decides the slots)
    for i, (nreq, seqs, kw) in enumerate(
        [
            (8, [4096 + 5 + 67 * j for j in range(8)], dict(mrope=True)),
            (8, [3 + 64 * j + j for j in range(8)], {}),
        ]
    ):
        c = R.make_case(nreq, 4, seqs, dev, seed=40 + i, cos_sin=cos_sin, **kw)
        want, sg = R.prep_ref(c), R.prep_sglang(c)
        for name in OUTS:
            _same(R, want[name], sg[name], f"step {i}: {name}")
        dm = R.dump_masks(c)
        for name in POOLS:
            _same(
                R,
                want["pools"][name][~dm[name]],
                sg["pools"][name][~dm[name]],
                f"step {i}: pool {name}",
            )
        # SGLang's plan is the reference's: ring slot req * 8 + pos % 8, one group a request
        plan = R.row_plan(c)
        assert sg["meta"]["state_slots"].tolist() == [r["slot"] for r in plan]
        assert sg["meta"]["write_locs"].tolist() == [
            r["group"]["cslot"] if r["group"] else 0 for r in plan
        ]
    # ---- many rows of each kernel
    n = 2048
    c = R.make_case(1, 4, [4096], dev, seed=50, cos_sin=cos_sin)
    c.R, c.L = n, 1  # n independent rows through the attention ops
    c.qp = (
        (
            torch.randn(n, R.QP_ROWS, generator=g)
            * (0.25 + 4.0 * torch.rand(n, 1, generator=g))
        )
        .to(R.BF)
        .to(dev)
    )
    c.pos3 = torch.randint(0, 130000, (3, n), generator=g).to(dev)
    (qn, kn), (q, k) = R.sglang_qk(c)
    x = c.qp.to(R.F32)
    qx = x[:, : R.QP_K_OFF].reshape(n, R.QH, 2 * R.HD)[..., : R.HD]
    kx = x[:, R.QP_K_OFF : R.QP_V_OFF].reshape(n, R.KVH, R.HD)
    p3 = c.pos3.t().contiguous()
    qy, ky = R.gemma(qx, c.qn, R.ssq_attn(qx)), R.gemma(kx, c.kn, R.ssq_attn(kx))
    _same(R, qy.to(R.BF), qn, "attention q norm")
    _same(R, ky.to(R.BF), kn, "attention k norm")
    _same(R, R.rope_attn(qy, p3, cos_sin).to(R.BF), q, "attention q RoPE")
    _same(R, R.rope_attn(ky, p3, cos_sin).to(R.BF), k, "attention k RoPE")
    ax = torch.tensor(R.axis_map(), dtype=torch.int32, device=dev)
    n = 8192
    qk = (
        (
            torch.randn(n, 640, generator=g)
            * (0.25 + 4.0 * torch.rand(n, 1, generator=g))
        )
        .to(R.BF)
        .to(dev)
    )
    pos3 = torch.randint(0, 130000, (3, n), generator=g).to(dev)
    ring = torch.zeros(n, 128, dtype=R.BF, device=dev)
    rp = torch.zeros(n, 3, dtype=torch.int64, device=dev)
    qi = qsa_index_q_norm_rope_store(
        qk, pos3, cos_sin, ax, c.iqn, torch.arange(n, device=dev), ring, rp, 4, 64, R.EPS, True,
        q_heads_padded=8, out_dtype=R.BF,
    )[:, :4]  # fmt: skip
    torch.cuda.synchronize()
    xi = qk[:, :512].to(R.F32).reshape(n * 4, 128)
    ref_qi = R.rope_index(
        R.gemma(xi, c.iqn, R.ssq_index(xi)),
        pos3.t().contiguous().repeat_interleave(4, dim=0),
        cos_sin,
    )
    _same(R, ref_qi.to(R.BF), qi.reshape(n * 4, 128), "index q")
    assert bool((R.bits(ring) == R.bits(qk[:, 512:])).all()) and bool(
        (rp == pos3.t()).all()
    )
    keys = (
        (
            torch.randn(4 * n, 128, generator=g)
            * (0.25 + 4.0 * torch.rand(4 * n, 1, generator=g))
        )
        .to(R.BF)
        .to(dev)
    )
    rpos = torch.randint(0, 130000, (4 * n, 3), generator=g).to(dev)
    comp = torch.zeros(n, 128, dtype=R.BF, device=dev)
    qsa_index_k_compress_store(
        keys, torch.arange(4 * n, device=dev, dtype=torch.int32).reshape(n, 4), rpos, cos_sin, ax, c.ikn,
        torch.arange(n, device=dev, dtype=torch.int32), comp, 4, 64, R.EPS, True,
    )  # fmt: skip
    torch.cuda.synchronize()
    ref_c = R.compress_ref(
        keys.to(R.F32).reshape(n, 4, 128), c.ikn, rpos[0::4], cos_sin
    )
    _same(R, ref_c.to(R.BF), comp, "compressed keys")


@gpu
@pytest.mark.parametrize("name", [c[0] for c in CASES])
def test_stage(env, name):
    """One eager step: outputs and state against the reference and SGLang's ops."""
    R, C, dev, _ = env
    c = _case(env, name)
    before = c.clone_pools()
    want = R.prep_ref(c)
    sg = R.prep_sglang(c)
    ph = C.PrepHost(c)
    got = ph.step()
    _check_step(R, c, got, before, c.clone_pools(), want, sg, name)


@gpu
def test_every_value_is_kept_as_sglangs_fp8_cache_keeps_it(env):
    """All 65536 bf16 values as V: the stored bytes are SGLang's (a NaN of the value's sign
    past the FP8 range), ``kvnew`` the values they stand for."""
    R, C, dev, _ = env
    from sglang.srt.mem_cache.memory_pool import _fp8_store_kv

    c = _case(env, "s32_kv8")
    ph, S, n = C.PrepHost(c), c.S, c.S * R.KVH * R.HD
    values = torch.arange(-32768, 32768, dtype=torch.int32, device=dev)
    values = values.to(torch.int16).view(R.BF)
    k = torch.zeros(S, R.KVH, R.HD, dtype=R.BF, device=dev)
    for i in range(0, values.numel(), n):
        v = values[i : i + n].view(S, R.KVH, R.HD)
        c.qp[:, R.QP_V_OFF : R.QP_IDX_OFF] = v.reshape(S, -1)
        got = ph.step()["kvnew"][:, R.KVH * R.HD :]
        want = torch.zeros(c.vbuf.shape, dtype=R.FP8, device=dev)
        _fp8_store_kv(k, v, torch.zeros_like(want), want, c.loc)
        want = want.view(torch.uint8)[c.loc]
        assert torch.equal(c.vbuf.view(torch.uint8)[c.loc], want), i
        kept = want.view(R.FP8).to(R.BF).reshape(S, -1)
        assert torch.equal(got.isnan(), kept.isnan()), i
        assert torch.equal(got.nan_to_num(7.0), kept.nan_to_num(7.0)), i


@gpu
def test_stage_text_positions_1d(env):
    """1-D text positions (``pos_stride`` 0: the three MRoPE axes read one row), as the
    forward of a request without images passes them."""
    R, C, dev, _ = env
    # seq_p0 False: a draft launch, whose first sequence position is its first row's position
    for seq_p0 in (True, False):
        c = _case(env, "s8_text")
        before, want, sg = c.clone_pools(), R.prep_ref(c), R.prep_sglang(c)
        got = C.PrepHost(c, pos1d=True, seq_p0=seq_p0).step()
        _check_step(
            R,
            c,
            got,
            before,
            c.clone_pools(),
            want,
            sg,
            f"1-D positions, seq_p0 {seq_p0}",
        )


@gpu
def test_stage_ring4(env):
    """gfx950's 4-slot ring build (SGLang before sgl-project/sglang#47051; OUR SGLang has
    8 slots, so this is checked against the model only): the older members and the
    group's RoPE position are read before the batch's rows overwrite their slots."""
    R, C, dev, cos_sin = env
    for seqs in ([4097, 78], [4099, 8192]):
        c = R.make_case(
            2,
            4,
            seqs,
            dev,
            seed=70 + seqs[0] % 7,
            cos_sin=cos_sin,
            ring_n=4,
            mrope=True,
        )
        before, want = c.clone_pools(), R.prep_ref(c)
        got = C.PrepHost(c).step()
        _check_step(R, c, got, before, c.clone_pools(), want, None, f"ring 4 {seqs}")


@gpu
def test_stage_other_placement(env):
    """The results do not depend on where the tasks run."""
    R, C, dev, _ = env
    P = C.prep_mod()
    for place in (
        P.PLACE._replace(idx_base=40, idx_wpc=16),
        P.PLACE._replace(idx_base=7, idx_mode="bid", idx_wpc=1, qkv_base=100),
    ):
        c = _case(env, "s8_two_requests")
        before, want = c.clone_pools(), R.prep_ref(c)
        got = C.PrepHost(c, place=place).step()
        _check_step(
            R, c, got, before, c.clone_pools(), want, None, f"place {tuple(place)}"
        )


@gpu
@pytest.mark.parametrize("name", ["s4_straddle2", "s8_pad", "draft_group", "s8_pad_kv8"])  # fmt: skip
def test_stage_graph_replay(env, name):
    """Under CUDA graph replay, with new ``qp`` and new ring contents every replay."""
    R, C, dev, _ = env
    c = _case(env, name)
    ph = C.PrepHost(c)
    b0, w0 = c.clone_pools(), R.prep_ref(c)
    _check_step(
        R, c, ph.step(), b0, c.clone_pools(), w0, None, f"{name} eager"
    )  # compiles
    graph, snap = C.capture_step(ph)
    g = torch.Generator().manual_seed(5)
    for i in range(3):
        c.qp.copy_((torch.randn(c.qp.shape, generator=g) * (0.5 + i)).to(R.BF))
        c.ring.copy_(torch.randn(c.ring.shape, generator=g).to(R.BF))
        before = c.clone_pools()
        want = R.prep_ref(c)
        sg = R.prep_sglang(c)
        graph.replay()
        torch.cuda.synchronize()
        assert ph.host.error_words() == [0, 0, 0]
        got = C.snapshot_outputs(ph, snap)
        _check_step(R, c, got, before, c.clone_pools(), want, sg, f"{name} replay {i}")


@gpu
@pytest.mark.parametrize("nreq", [1, 2])
def test_latency_in_graph_replay(env, nreq):
    """Microseconds from the tick ``qp`` is published (by producer CTAs inside the
    launch: the index part on die 1, as S2 computes it, the rest on both dies) to the
    arrival of the last pair of each output at an observer CTA (``qi`` / ``cnew``: one
    on each die; ``q`` / ``kvnew``: on the row's die), in CUDA graph replays. ``qi``
    and ``cnew`` are the critical path: 4 us budget at R = 1."""
    R, C, dev, cos_sin = env
    c = R.make_case(
        nreq,
        4,
        [100001 + 777 * i for i in range(nreq)],
        dev,
        seed=60 + nreq,
        cos_sin=cos_sin,
    )
    th = C.TimingHost(c)
    want = R.prep_ref(c)
    got = th.eager()
    for name in OUTS:
        _same(R, got[name], want[name], f"timing build: {name}")
    th.warm()  # the device's first launches after an idle spell are slower
    rows = [th.replay() for _ in range(30)]
    med = statistics.median
    qi = [med([r["qi"][d] for r in rows]) for d in range(2)]
    cn = [med([r["cnew"][d] for r in rows]) for d in range(2)]
    q = med([max(r["q"]) for r in rows])
    kv = med([max(r["kvnew"]) for r in rows])
    print(
        f"\nS6 latency R={nreq} (us, median of 30 replays; observers on die 0 / die 1): "
        f"qi {qi[0]:.2f} / {qi[1]:.2f}, cnew {cn[0]:.2f} / {cn[1]:.2f}, q {q:.2f}, kvnew {kv:.2f}"
    )
    if nreq == 1:
        assert max(qi + cn) <= BUDGET_US, (qi, cn)
    assert max(q, kv) <= 2 * BUDGET_US, (q, kv)


@gpu
def test_asm_statistics(env):
    """No spills, far below 256 VGPRs, no barrier and no full load drain in the stage."""
    R, C, dev, _ = env
    for nreq, L, index in ((1, 4, True), (2, 4, True), (8, 4, True), (1, 1, False)):
        key = C.make_key(nreq, L, 262144 + 64)
        got = C.asm_stats(C.build(key, index=index))
        if got is None:
            pytest.skip("no llvm-readelf / llvm-objdump in this environment")
        st, asm = got
        print(f"\nS6 asm R={nreq} L={L} index={index}: {st}")
        assert (
            st["vgpr_count"] <= 128 and st["vgpr_spill"] == 0 and st["sgpr_spill"] == 0
        ), st
        # the only barriers are the launch prologue's two (harness: c.load_tables)
        assert asm.count("s_barrier_wait") == 2, asm.count("s_barrier_wait")
        # every hand-off store is a half-wave 8-byte store at device scope
        puts = [
            ln
            for ln in asm.splitlines()
            if "buffer_store" in ln and "SCOPE_DEV" in ln and "b32" not in ln
        ]
        assert puts and all("buffer_store_b64" in ln for ln in puts)
