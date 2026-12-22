# SPDX-License-Identifier: Apache-2.0
"""Latency of the ``stage_down`` launch inside a CUDA graph replay, from the kernel's own clock marks.

A replay = (device ops) the input pairs' tags set to the step's launch tag (optionally the weight pointers
moved to the next copy of a pool, or a 1 GiB read-modify-write), the launch, the step moved on: every replay
runs on fresh tags, so the combine really waits for this replay's partials. Marks (thread 0 of every CTA,
99.85 MHz clock): the harness's entry, ``TL_START`` (the stage starts; in all CTAs at once in a ``sync_start``
build), then the stage's TL0 + 1 first task's weights issued (accepted by the memory pipeline), + 3 down tasks
published, + 4 combine inputs polled, + 5 combine published (CTAs with a combine tile)."""

import torch

from s5 import shim
from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import moe_down as md

TICK_US = 1e6 / 99.85e6
MARKS = ("entry", "start", "fed", "issued", "staged", "down", "cmb_in", "done")
_COLS = (shim.TL_ENTER, shim.TL_START, shim.TL_FED) + tuple(
    md.TL0 + i for i in (1, 2, 3, 4, 5)
)
END_MARKS = shim.END_MARKS


def replay_graph(hz, flush=None):
    """A CUDA graph of one step: fresh tags for the inputs, (cold weights,) the launch, the next step."""

    def before():
        hz.retag_inputs()
        if flush is not None:
            flush.add_(1)
        if hz.copies > 1:
            hz.rotate()

    g = hz.h.capture(hz.launch, launch_ids=(shim.LAUNCH_ID,), before=before)
    if hz.copies > 1:
        hz.copy -= 1  # the capture records the pointer update, it does not run it
    return g


def marks(hz):
    """The last launch's marks in us from the first CTA's stage start: float64 [256, len(MARKS)] (nan: not
    marked)."""
    tl = hz.timeline()[:, list(_COLS)].double()
    rel = (tl - tl[:, 1].min()) * TICK_US
    rel[tl == 0] = float("nan")
    return rel


def _same(a, b):
    def raw(x):
        return x.view(torch.int16) if x.dtype == torch.bfloat16 else x

    return all(
        torch.equal(raw(a[k]), raw(b[k]))
        for k in ("down", "h2", "h2ssq", "h_out", "hout_ssq")
    )


def _q(x, q):
    x = x[~torch.isnan(x)]
    return float(torch.quantile(x, q)) if x.numel() else float("nan")


def measure(hz, ref, injp, iters=30, flush_gib=0, dump=None):
    """Graph replays of a case: outputs identical to the eager launch's, and the timeline: for each mark the
    median over the replays of its [median, 90 %, last] CTA, in us from the first CTA's stage start.
    ``stream_tb_s``: the weight bytes over the time from the stage's start to the last CTA's down rows (the
    whole stream incl. the issue and the WMMAs: a lower bound of the rate the weights arrived at)."""
    hz.next_step()
    hz.clear_outputs()
    hz.write_inputs(
        ref["ids"], ref["w"], ref["mid_codes"], ref["mid_scales"], ref["h1"], injp
    )
    hz.run()
    assert hz.errors() == [0, 0, 0], (
        f"a wait of the eager launch passed its deadline: {hz.errors()}"
    )
    eager = hz.read()
    hz.next_step()
    flush = (
        torch.zeros(flush_gib << 30, dtype=torch.int8, device=hz.dev)
        if flush_gib
        else None
    )
    g = replay_graph(hz, flush)
    same, wall, rows = True, [], []
    for _ in range(iters):
        hz.clear_outputs()
        hz.rewind()
        tag = hz.tag()  # the replay's launch runs on the current step, then moves it on
        s, e = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        hz.copy += 1 if hz.copies > 1 else 0
        wall.append(s.elapsed_time(e) * 1000.0)
        out = hz.read(tag)
        same = same and _same(out, eager)
        same = (
            same and out["down_tags_ok"] and out["h2_tags_ok"] and out["h2ssq_tags_ok"]
        )
        rows.append(marks(hz))
    if dump:
        torch.save(torch.stack(rows), dump)
    ns = len(hz.slots)
    nbytes = md.task_slots(ns, hz.S) * md.SR * md.TASK_BYTES
    m = torch.stack(rows)  # [iters, 256, marks]
    # replays whose CTAs did not all start together (a synchronized start that straddled a boundary) are
    # left out when some did
    spread = torch.tensor([_q(m[i, :, 1], 1.0) for i in range(m.shape[0])])
    keep = spread < 0.5
    mk = m[keep] if keep.any() else m
    res = {
        "replay_identical_to_eager": bool(same),
        "errors": hz.errors(),
        "slots": ns,
        "weight_mb": round(nbytes / 1e6, 2),
        "flush_gib": flush_gib,
        "weight_copies": hz.copies,
        "graph_replay_wall_us": round(float(torch.tensor(wall).median()), 1),
        "replays_in_sync": int(keep.sum()),
        "start_spread": round(float(spread.median()), 3),
    }

    def stat(i, ref=None):
        per = []
        for r in range(mk.shape[0]):
            x = mk[r, :, i] - (0.0 if ref is None else _q(mk[r, :, ref], 1.0))
            per.append([_q(x, q) for q in (0.5, 0.9, 1.0)])
        return [round(float(v), 2) for v in torch.tensor(per).nanmedian(0).values]

    for i, name in enumerate(MARKS):
        if i != 1 and not torch.isnan(mk[:, :, i]).all():
            res[name] = stat(i)
    if hz.feed:  # the stage's critical path: from the last CTA's feed
        res["after_feed"] = {
            MARKS[i]: stat(i, 2)
            for i in (4, 5, 6, 7)
            if not torch.isnan(mk[:, :, i]).all()
        }
    bw = torch.tensor(
        [nbytes / (_q(mk[r, :, 5], 1.0) * 1e-6) / 1e12 for r in range(mk.shape[0])]
    )
    res["stream_tb_s"] = round(float(bw.nanmedian()), 2)
    return res
