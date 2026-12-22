# SPDX-License-Identifier: Apache-2.0
"""The template of a stage test: copy it as ``test_stage_<name>.py``.

    fixture step -> StageBench -> publish the stage's inputs -> launch the stage
    alone (B1's harness) -> read its outputs -> compare with the oracle,

for S = 4 (``r1``: one request) and S = 8 (``r2``: two requests), eager and under
CUDA graph replay (with the step moving on and the data changing between
replays), plus the stage's time inside a graph replay.

The stage launched here is B1's worked example ``stage_example_proj`` (the GDN
input projection: ``a.mixx`` -> ``ip``, the packed FP8 in_proj read in place), so
the template is a real test: SGLang's own weights of the tiny model, SGLang's
mix output of a recorded verify, and ``ip`` bit-identical to what SGLang's
forward computed. Replace the marked lines with your stage.

Run (one GPU through gpulock; ``run.sh`` mounts the fixtures):

    test/kernels/qwen38_gfx1250/run.sh gpu "stage template" -- \\
        python3 -m pytest -q -s test/kernels/qwen38_gfx1250/test_stage_template.py
"""

import pytest
import torch
from qwen38_gfx1250.conftest import load_fixture, needs_gpu
from qwen38_gfx1250.mailbox_host import StageBench

# >>> your stage: its function, the layer it runs on, its regions, its budget
LAYER = 0  # a GDN layer of the target (3: the QSA layer; a draft step has layer 0)
STEP_KIND = "verify"  # or "draft_extend" / "draft_decode"
INPUTS = ("a.mixx",)  # regions the stage polls: published from the oracle
OUTPUTS = ("ip",)  # regions it writes: compared with the oracle
STATE = ()  # pools it writes (default: none here; e.g. ("L0.issm", "L0.iconv"))
BUDGET_US = 3.0


def stage_body(c):
    from qwen38_gfx1250.test_base_examples import stage_example_proj

    stage_example_proj(c, 0)  # the bench's launch has one layer: layer 0


# <<<


def _build(bench, stamps=False):
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    return build_stage_kernel(bench.key, stage_body, name="template", stamps=stamps)


def _check(bench, reports):
    for rep in reports:
        # the region's own acceptance (reference.Expect); a stage built to be
        # bit-identical to SGLang asserts rep.exact
        assert rep.ok, str(rep)
    # state: the pools the stage writes hold SGLang's bits, and nothing else moved
    assert not bench.compare_pools(STATE), [str(r) for r in bench.compare_pools(STATE)]
    others = [n for n in bench.pools if n not in STATE]
    assert not bench.untouched(others), bench.untouched(others)


@needs_gpu
@pytest.mark.parametrize("name", ["r1", "r2"], ids=["S4", "S8"])
def test_stage_eager(name):
    fx = load_fixture(name)
    for index in range(3):  # three recorded steps: different group phases
        bench = StageBench(fx.step(STEP_KIND, index), LAYER)
        launch = _build(bench)
        bench.publish(*INPUTS)
        bench.run(launch)  # asserts the guard's error words
        reports = [bench.compare(out) for out in OUTPUTS]
        _check(bench, reports)
        assert all(r.exact for r in reports), [
            str(r) for r in reports
        ]  # FP8 GEMM: bitwise


@needs_gpu
@pytest.mark.parametrize("name", ["r1", "r2"], ids=["S4", "S8"])
def test_stage_graph_replay(name):
    fx = load_fixture(name)
    steps = fx.steps(STEP_KIND)
    bench = StageBench(steps[0], LAYER)
    launch = _build(bench)
    bench.publish(*INPUTS)
    bench.run(launch)  # eager once: nothing may compile inside a capture
    bench.host.next_step()  # a (step, launch) is launched once
    step0 = bench.host.step
    graph, copies = bench.capture(launch, inputs=INPUTS, outputs=OUTPUTS)
    for i, step in enumerate(steps[:4]):
        bench.switch(step)  # new data at the same addresses
        graph.replay()
        torch.cuda.synchronize()
        assert bench.host.error_words() == [0, 0, 0]
        reports = [bench.compare_copy(out, copies[out], step0 + i) for out in OUTPUTS]
        _check(bench, reports)
        assert all(r.exact for r in reports), [str(r) for r in reports]


@needs_gpu
@pytest.mark.parametrize("name", ["r1", "r2"], ids=["S4", "S8"])
def test_stage_time_in_replay(name, record_property):
    fx = load_fixture(name)
    bench = StageBench(fx.step(STEP_KIND, 0), LAYER, stamps=True)
    launch = _build(bench, stamps=True)
    bench.publish(*INPUTS)
    bench.run(launch)
    bench.host.next_step()
    graph, _ = bench.capture(launch, inputs=INPUTS)
    stage = bench.stage_us(graph)  # the launch's own clock: first enter -> last done
    wall = bench.replay_us(graph)  # publish + launch + sync, for reference
    record_property("stage_us", stage)
    print(f"\n{name}: S = {bench.host.S}: stage {stage:.2f} us in a graph replay "
          f"(budget {BUDGET_US} us), whole replay {wall:.1f} us wall")  # fmt: skip
    assert bench.host.error_words() == [0, 0, 0]
    # a template does not fail on time; a stage test reports it against its budget
