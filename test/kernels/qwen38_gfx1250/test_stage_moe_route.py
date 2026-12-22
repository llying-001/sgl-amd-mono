"""Stages ``stage_router`` and ``route`` of the Qwen3.8-Flash-Next gfx1250 launch (work package S4), each
launched alone on one MI455 against what stock SGLang computes on this GPU for the real checkpoint's
layer-0 tensors (``s4/ref.py``):

* router: the f32 logits (512 experts + the shared expert's gate) of the in-place BF16 WMMA GEMM
  against the float64 product (relative error <= 1e-6 of the largest logit), and the MXFP8 rows every CTA
  stages for the experts against the codes / scales aiter's route-quant kernel produced (bit for bit);
* route: the LDS route tables of every CTA (top-10 ids in rank order, renormalized weights, shared gate,
  union slots, per-slot row ranks) against SGLang's ``fused_topk`` +
  ``fused_append_shared_experts_with_weights`` on the same BF16 logits, including tie cases.
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

gfx1250 = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.version.hip
        and "gfx1250" in torch.cuda.get_device_properties(0).gcnArchName
    ),
    reason="needs a gfx1250 GPU",
)
ROWS = (4, 8, 16)  # 16: more than 8 block tasks a CTA (two task rounds)


def test_sort_network_sorts():
    """The 16-input compare-exchange network of ``topk_row`` sorts (0-1 principle, every input), and the
    pruned network leaves the ten largest, in order, in the first ten positions."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.moe_route import (
        sort_pairs,
        top_pairs,
    )

    def run(pairs):
        v = ((torch.arange(1 << 16).unsqueeze(1) >> torch.arange(16)) & 1).clone()
        for a, b in pairs:
            hi, lo = torch.maximum(v[:, a], v[:, b]), torch.minimum(v[:, a], v[:, b])
            v[:, a], v[:, b] = hi, lo
        return v

    full = run(sort_pairs(16))
    assert len(sort_pairs(16)) == 63
    assert bool((full[:, :-1] >= full[:, 1:]).all())
    pruned = top_pairs(16, 10)
    assert len(pruned) < 63
    assert torch.equal(run(pruned)[:, :10], full[:, :10])


def test_route_tables_host_layout():
    """``route_tables_host`` builds the documented LDS image."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.moe_route import (
        RouteLayout,
        route_tables_host,
    )

    S = 4
    gen = torch.Generator().manual_seed(5)
    ids = torch.stack([torch.randperm(512, generator=gen)[:10] for _ in range(S)])
    ids[1, :4] = ids[0, :4]  # shared routes
    w = torch.rand(S, 10, generator=gen)
    w = w / w.sum(-1, keepdim=True)
    g = torch.rand(S, generator=gen)
    L = RouteLayout(S)
    assert (L.NSV, L.SHG, L.TOPI, L.TOPW, L.SLOT_E, L.SLOT_OF, L.PRK, L.words) == (
        0,
        16,
        48,
        112,
        176,
        704,
        1232,
        1273,
    )
    img = route_tables_host(ids, w, g)
    assert img.numel() == L.words
    union = sorted(set(ids.reshape(-1).tolist()))
    ns = int(img[L.NSV])
    assert ns == len(union) + 1
    assert img[L.SLOT_E : L.SLOT_E + ns].tolist() == union + [512]
    prk = img[L.PRK :].view(torch.int8).view(L.NS_MAX, L.PRK_STRIDE)
    for t in range(S):
        for r in range(10):
            sl = int(img[L.SLOT_OF + int(ids[t, r])])
            assert int(img[L.SLOT_E + sl]) == int(ids[t, r]) and int(prk[sl, t]) == r
        assert int(prk[ns - 1, t]) == 10 and int(img[L.TOPI + 16 * t + 10]) == 512
    assert int((prk >= 0).sum()) == 11 * S
    assert torch.equal(
        img.view(torch.float32)[L.TOPW : L.TOPW + 16 * S].view(S, 16)[:, 10], g
    )


@gfx1250
@pytest.mark.parametrize("S", ROWS)
def test_router_logits(S):
    from s4 import checks

    res = checks.check_router(S)
    print(res)
    assert res["ok"], res


@gfx1250
@pytest.mark.parametrize("S", ROWS)
def test_route_tables_equal_sglang(S):
    from s4 import checks

    res = checks.check_route(S)
    print(res)
    assert res["ok"], res


@gfx1250
@pytest.mark.parametrize("S", ROWS)
def test_route_ties(S):
    from s4 import checks

    for res in checks.check_route_ties(S):
        print(res)
        assert res["ok"], res
