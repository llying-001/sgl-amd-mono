# SPDX-License-Identifier: Apache-2.0
"""The MoE stages of the Qwen3.8-Flash-Next gfx1250 launch chained in one launch (``s5/block.py``), where the down
stage computes on the weights gate/up issued: the per-(row, expert) down outputs against aiter's stage-2 kernel
bit for bit, and every output against the launch whose down stage issues its own weights, at the usual, the
smallest and the largest numbers of experts (S = 12 and 16: with a second gate/up round)."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

pytest.importorskip("flydsl")
from sgl_amd_mono.common.arch import GFX1250  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (GFX1250 and torch.cuda.is_available()), reason="needs an MI455"
)
if GFX1250:
    from s5 import block, checks, fixture, reference  # noqa: E402

CASES = [
    (S, ns)
    for S, slots in (
        (4, (11, 30, 41)),
        (8, (11, 54, 81)),
        (12, (11, 75, 102, 103, 121)),
        (16, (11, 93, 102, 103, 110, 161)),
    )
    for ns in slots
]


@pytest.fixture(scope="module")
def weights():
    real = os.path.exists(os.path.join(fixture.MODEL, "model.safetensors.index.json"))
    return fixture.real_moe(0) if real else fixture.random_moe(0)


@pytest.fixture(scope="module")
def blocks(weights):
    """S -> (buffers, launch, launch whose down stage issues its own weights)."""
    made = {}

    def get(S):
        if S not in made:
            made.clear()  # one set of buffers at a time
            made[S] = (block.Block(S, weights), *(block.build(S, a) for a in (1, 0)))
        return made[S]

    return get


@pytest.mark.parametrize("S,ns", CASES)
def test_block_on_the_weights_gate_up_issued(weights, blocks, S, ns):
    b, ahead, alone = blocks(S)
    cs = block.case(weights, S, ns)
    x, _, ids, w, _, _ = cs
    b.set_case(cs)
    b.run(alone)
    want, ok, _ = b.read()
    assert all(ok.values()), ok
    for replay in range(3):
        b.run(ahead)
        got, ok, down = b.read()
        assert all(ok.values()), ok
        bad = {k: int((got[k] != want[k]).sum()) for k in want}
        assert not any(bad.values()), (replay, bad)
    ref = reference.moe_reference(weights, x, ids, w, b.dev)
    bad = int((checks.bits(down) != checks.bits(ref["down"])).sum())
    assert bad == 0, f"{bad} of {down.numel()} differ from aiter's stage-2 kernel"
