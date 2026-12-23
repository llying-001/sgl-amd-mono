# SPDX-License-Identifier: Apache-2.0
"""in_proj's early reads for the GDN core (``gdn_core.core_ahead``, the switch
``SGLANG_AMD_MONO_STATE_EARLY``).

CPU: the pieces its threads load are the bytes the CTA's core unit loads when it starts, no more
and no fewer; the switch covers launches of 5 to 16 rows and names another build; the launch gives
``in_proj`` the placement of the core behind it.

GPU: in_proj and the core in one launch, with and without the reads, are SGLang's bits, eager and
in graph replays on changing steps.

    PKG=ew test/kernels/qwen38_gfx1250/run.sh gpu "early state" -- \\
        python3 -m pytest -q -p no:cacheprovider test/kernels/qwen38_gfx1250/test_core_ahead.py
"""

from functools import partial

import pytest
import torch

pytest.importorskip("flydsl")

from sgl_amd_mono.qwen38_flash_next.gfx1250 import kernel as K
from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
from sgl_amd_mono.qwen38_flash_next.gfx1250.config import MonoBuild
from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import gdn_core as G
from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import proj as P

from .conftest import needs_gpu


# ---------------------------------------------------------------- CPU
def _pieces(n, kh, hv):
    """(state, taps, windows): the i32 words ``core_ahead``'s ``n`` threads load, those past the end of
    a descriptor left out, as the hardware does."""
    rounds = -(-G.STATE_PIECES // G.AHEAD_THREADS)
    state = [(i + j * n) * G.PIECE for i in range(n) for j in range(rounds)]
    taps = [G.ahead_conv(i, G.GDN_DK * G.TAP_WORDS, kh, hv) for i in range(n)]
    wins = [G.ahead_conv(i, G.GDN_DK * G.WIN_BYTES // 4, kh, hv) for i in range(n)]
    ends = (
        G.STATE_PIECES * G.PIECE,
        G.GDN_CONV_DIM * G.TAP_WORDS,
        G.GDN_CONV_DIM * G.WIN_BYTES // 4,
    )
    return [
        [w + e for w in at if w * 4 + 16 <= end * 4 for e in range(G.PIECE)]
        for at, end in zip((state, taps, wins), ends)
    ]


@pytest.mark.parametrize("n", [192, 256])  # 6 staging waves with five tiles, else 8
def test_the_pieces_are_what_the_unit_reads(n):
    assert n >= G.AHEAD_THREADS
    for hv in range(G.GDN_HV):
        kh = hv // G.GQA
        state, taps, wins = _pieces(n, kh, hv)
        # the row waves: 128 rows of 64 words, from the value head's first row on
        assert sorted(state) == list(range(G.GDN_DV * G.GDN_DK // 2))
        # the conv waves: 4 bf16 taps and 3 bf16 of window a channel, of q, k and v
        first = (kh * G.GDN_DK, G.GDN_KEY_DIM + kh * G.GDN_DK)
        first += (2 * G.GDN_KEY_DIM + hv * G.GDN_DV,)
        chans = [c + x for c in first for x in range(128)]
        assert sorted(taps) == sorted(c * 2 + x for c in chans for x in range(2))
        assert sorted(wins) == sorted(
            {(c * 3 + x) // 2 for c in chans for x in range(3)}
        )


def test_the_switch(monkeypatch):
    for ranked in (False, True):
        monkeypatch.setattr(LY, "DOWN_RANKED", ranked)
        monkeypatch.setattr(LY, "STATE_EARLY", False)
        off = LY.build_switches()
        assert not any(LY.state_early(T) for T in range(1, 33))
        monkeypatch.setattr(LY, "STATE_EARLY", True)
        assert [T for T in range(1, 33) if LY.state_early(T)] == list(range(5, 17))
        assert LY.build_switches() != off and LY.build_switches()[: len(off)] == off


@pytest.mark.parametrize("R", [1, 2, 3, 4])
def test_in_proj_reads_for_the_core_behind_it(monkeypatch, R):
    class Names:  # as in kernel.launch_marks
        S, h_in = 4 * R, 0
        load_tables = mb = gptr = staticmethod(lambda *_: 0)

    Names.R = R
    key = MonoBuild(plan="gdn,gdn,gdn,qsa", nreq=R, ntok=4)
    for on in (False, True):
        monkeypatch.setattr(LY, "STATE_EARLY", on)
        steps = {
            name: (args, kw) for name, _, args, kw, *_ in K.launch_steps(Names(), key)
        }
        for li in range(3):
            ahead = steps[f"{li}.in_proj"][1].get("ahead")
            assert (ahead is not None) is (on and R > 1)
            if ahead is not None:
                assert ahead.args == (li, steps[f"{li}.core"][1])


# ---------------------------------------------------------------- GPU
@needs_gpu
@pytest.mark.parametrize("early", [False, True], ids=["off", "early"])
@pytest.mark.parametrize("name", ["r2", "r3", "r4"])
def test_in_proj_and_core_are_sglangs_bits(fixture_of, name, early):
    from qwen38_gfx1250.mailbox_host import StageBench
    from qwen38_gfx1250.test_stage_gdn_core import ORACLE_OUT, _oracle_check

    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    steps = fixture_of(name).steps("verify")
    bench = StageBench(steps[0], 0)
    at = K.launch_place("gdn", bench.host.S, bench.key.nreq)
    core = {"base": at.core, "mode": at.core_mode}
    ip = {"place": at.in_proj, "late": at.ip_late}
    if early:
        ip["ahead"] = partial(K._core_ahead, 0, core)

    def body(c):
        P.stage_in_proj(c, 0, **ip)
        c.barrier()
        c.fresh()
        G.stage_core(c, 0, **core)

    launch = build_stage_kernel(
        bench.key, body, name=f"ip_core_{int(early)}", prologue=True
    )
    given, out = ("a.mixx",), ("ip",) + ORACLE_OUT
    bench.publish(*given)
    bench.run(launch)
    _oracle_check(bench, [bench.compare(o) for o in out])
    bench.host.next_step()
    step0 = bench.host.step
    graph, copies = bench.capture(launch, inputs=given, outputs=out)
    for i, step in enumerate(steps[:4]):
        bench.switch(step)
        graph.replay()
        torch.cuda.synchronize()
        assert bench.host.error_words() == [0, 0, 0]
        _oracle_check(bench, [bench.compare_copy(o, copies[o], step0 + i) for o in out])
