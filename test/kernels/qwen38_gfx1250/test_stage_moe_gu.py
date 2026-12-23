"""Stage ``stage_gate_up`` of the Qwen3.8-Flash-Next gfx1250 launch (work package S4) on one MI455 against
aiter's gfx1250 fused-MoE stage-1 kernel (``mxfp4_tdm_fp8_t64x256x128_*_K2560_e513_act1_q1r4``, run
through ``aiter.fused_moe`` exactly as SGLang's runner calls it, on the real checkpoint's layer-0 experts
in SGLang's post-load layout; ``s4/ref.py``): every record of the ``mid`` hand-off (the MXFP8 codes of
``silu(g) * u`` and their E8M0 block scales of every routed (row, expert) pair) bit for bit, launched
alone (x and SGLang's logits from the host) and as the MoE front half (router -> route -> gate/up from x
alone), eagerly and from a CUDA graph replay; and the stage latency inside a graph replay.
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

pytestmark = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.version.hip
        and "gfx1250" in torch.cuda.get_device_properties(0).gcnArchName
    ),
    reason="needs a gfx1250 GPU",
)
ROWS = (4, 8, 12, 16)  # 16: more than 8 block tasks a CTA (two task rounds)


@pytest.mark.parametrize("S", ROWS)
@pytest.mark.parametrize("graph", (False, True))
def test_gate_up_bit_identical_aiter_stage1(S, graph):
    from s4 import checks

    res = checks.check_gu(S, case="gu", graph=graph)
    print(res)
    assert res["ok"], res


@pytest.mark.parametrize("S", ROWS)
@pytest.mark.parametrize("graph", (False, True))
def test_front_half(S, graph):
    from s4 import checks

    res = checks.check_gu(S, case="front", graph=graph)
    print(res)
    assert res["ok"], res


@pytest.mark.parametrize("S", ROWS)
def test_latency_in_graph_replay(S):
    from s4 import checks

    # front half: x is published inside the launch, the times count from it; gate/up alone: from entry
    for case, var in (("front", checks.FEED), ("gu", ())):
        res = checks.check_time(S, case=case, var=var)
        print(res)
        assert res["ok"], res
