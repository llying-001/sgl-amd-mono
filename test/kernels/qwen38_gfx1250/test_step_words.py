# SPDX-License-Identifier: Apache-2.0
"""The launches as serving builds them: each workgroup reads the step from its own word and
moves it on (``MonoBuild.steps``), an MTP launch takes the addresses of its hidden states and
token ids as arguments (``mtp_args``). Against the same launch with the host's step and the
table's addresses, bit for bit: eager, replayed on changing inputs with nothing between two
replays, and with inputs that a graph makes itself.
"""

import pytest
import torch
from qwen38_gfx1250.conftest import load_fixture, needs_gpu
from qwen38_gfx1250.mailbox_host import StageBench
from qwen38_gfx1250.test_launch import KV_CASES, KV_IDS, _build

REPLAYS = 3000
NAMES = ["r1", "r2", "r3", "r4"]
DRAFTS = [c for c in KV_CASES if c[0] != "verify"]
DRAFT_IDS = [i for c, i in zip(KV_CASES, KV_IDS) if c[0] != "verify"]


def _own(step, layer, **changes):
    """A bench of ``step`` whose launch is built and called as the runner does."""
    draft = step.kind != "verify"
    bench = StageBench(
        step, layer, **{"steps": "own_end", "mtp_args": draft, **changes}
    )
    if draft:
        _read_at(bench, bench.batch.hidden_states, bench.batch.input_ids)
    return bench


def _read_at(bench, hidden, ids):
    """The bench's launches read these tensors."""
    host, b = bench.host, (hidden, ids)
    host.args = lambda launch_id=0: (
        b[0].data_ptr(), host.h_out.data_ptr(), host.ptab.data_ptr(),
        host.scratch.data_ptr(), host.epoch.data_ptr(), b[1].data_ptr(),
    )  # fmt: skip


def _out(bench):
    """Everything the launch writes for others, as bytes."""
    ts = [bench.host.h_out, bench.x_buf, *(bench.pools[k] for k in bench.writes)]
    return [t.contiguous().view(torch.uint8).clone() for t in ts]


def _same(a, b):
    return [torch.equal(x, y) for x, y in zip(a, b, strict=True)]


def _words(bench):
    """The guard block's step, and each workgroup's (their distinct values)."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    own = bench.host.epoch[LY.EPOCH_OWN : LY.EPOCH_WORDS]
    return int(bench.host.epoch[0]), own.unique().tolist()


def _capture(bench, launch, before=None):
    """A graph of the launch and nothing else (``before()`` in front)."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        if before is not None:
            before()
        bench.host.run(launch, sync=False)
    return graph


@needs_gpu
@pytest.mark.parametrize("case", KV_CASES, ids=KV_IDS)
@pytest.mark.parametrize("name", NAMES)
def test_the_serving_build_keeps_the_bits(name, case):
    kind, layer, kv_fp8 = case
    step = load_fixture(name, kv_fp8=kv_fp8).step(kind)
    host = StageBench(step, layer)
    host.run(_build(host))
    own = _own(step, layer)
    launch = _build(own)
    own.run(launch)
    assert all(_same(_out(own), _out(host)))
    assert _words(own) == (1, [1])


@needs_gpu
@pytest.mark.parametrize("name", NAMES)
def test_a_launch_inside_a_step_leaves_the_step(name):
    bench = _own(load_fixture(name).step("verify"), 0, steps="own")
    bench.run(_build(bench))
    assert _words(bench) == (0, [0])


@needs_gpu
@pytest.mark.parametrize("case", KV_CASES, ids=KV_IDS)
@pytest.mark.parametrize("name", NAMES)
def test_replays_with_nothing_between_them_keep_their_bits(name, case):
    """A workgroup that read another's step, or one moved on too early, would take a pair of
    the replay before for this one's: other bits, as the inputs change every time."""
    from qwen38_gfx1250.fixtures import _BATCH_TENSORS, _storages

    kind, layer, kv_fp8 = case
    steps = load_fixture(name, kv_fp8=kv_fp8).steps(kind)[:4]
    want, launch = [], None
    for step in steps:
        bench = StageBench(step, layer)
        launch = launch or _build(bench)
        bench.run(launch)
        want.append(bench.host.h_out.clone())
    bench = _own(steps[0], layer)
    launch = _build(bench)
    bench.run(launch)
    graph = _capture(bench, launch)

    def inputs():
        batch = [getattr(bench.batch, f) for f in _BATCH_TENSORS]
        own = [bench.host.h_in, bench.hin_ssq] + ([] if bench.draft else [bench.emb_buf])  # fmt: skip
        return [t for t in batch if t is not None] + own + list(_storages(bench.pools))

    saved = []
    for step in steps:
        bench.switch(step)
        saved.append([t.clone() for t in inputs()])
    bad = torch.zeros(len(steps), dtype=torch.int64, device="cuda")
    for i in range(REPLAYS):
        k = (i * 7 + i // 5) % len(steps)
        for t, v in zip(inputs(), saved[k]):
            t.copy_(v)
        graph.replay()
        same = (bench.host.h_out.view(torch.int16) == want[k].view(torch.int16)).all()
        bad[k] += ~same
    # back to back on the same inputs: only the step differs
    k = (REPLAYS * 7 + REPLAYS // 5) % len(steps)
    for t, v in zip(inputs(), saved[k]):
        t.copy_(v)
    for _ in range(200):
        graph.replay()
    assert torch.equal(bench.host.h_out.view(torch.int16), want[k].view(torch.int16))
    assert bench.host.error_words() == [0, 0, 0]
    assert not bool(bad.any()), f"replays with other bits, by step: {bad.tolist()} of {REPLAYS}"  # fmt: skip
    n = 1 + REPLAYS + 200
    assert _words(bench) == (n, [n])


@needs_gpu
@pytest.mark.parametrize("case", DRAFTS, ids=DRAFT_IDS)
@pytest.mark.parametrize("name", NAMES)
def test_a_draft_launch_reads_inputs_its_graph_makes(name, case):
    """As in serving: the token ids and hidden states are outputs of operations captured in
    front of the launch, at addresses the warmup did not see."""
    kind, layer, kv_fp8 = case
    step = load_fixture(name, kv_fp8=kv_fp8).step(kind)
    host = StageBench(step, layer)
    host.run(_build(host))
    bench = _own(step, layer)
    launch, b = _build(bench), bench.batch
    bench.run(launch)
    source = b.hidden_states.clone(), b.input_ids.clone()
    b.hidden_states.zero_(), b.input_ids.zero_()  # what the pointer table names
    made = []

    def before():
        made.extend((source[0] + 0, source[1] + 0))
        _read_at(bench, *made)

    graph = _capture(bench, launch, before)
    assert made[0].data_ptr() != b.hidden_states.data_ptr()
    for _ in range(3):
        bench.host.h_out.zero_(), bench.x_buf.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(bench.host.h_out.view(torch.int16), host.host.h_out.view(torch.int16))  # fmt: skip
        assert torch.equal(bench.x_buf.view(torch.int16), host.x_buf.view(torch.int16))
    assert bench.host.error_words() == [0, 0, 0] and _words(bench) == (4, [4])
