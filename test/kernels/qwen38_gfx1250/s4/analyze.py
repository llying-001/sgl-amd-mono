# SPDX-License-Identifier: Apache-2.0
"""Print the timelines ``checks.check_time`` saved (``$S4_OUT/stamps_*.pt``): per point the spread over
the CTAs, the time between consecutive points, and the chain phase by die / pair position.

    python3 -m s4.analyze [substring of the file names ...]
"""

import glob
import os
import sys

import torch

from .checks import POINTS, TASK_BYTES

OUT = os.environ.get("S4_OUT", "/s4/out")


def pct(x, qs=(0.0, 0.1, 0.5, 0.9, 1.0)):
    x = x[~torch.isnan(x)]
    if x.numel() == 0:
        return None
    return [round(torch.quantile(x.double(), q).item(), 2) for q in qs]


def show(path):
    d = torch.load(path)
    us, res = d["us"].double(), d["res"]
    med = us.nanmedian(0).values  # [CTA, STAMPS]: median over the replays
    print(
        f"== {os.path.basename(path)}  ns={res['ns']} MB={res['expert_MB']} host={res['host_replay_us']}"
    )
    prev = None
    for name, i in POINTS:
        p = pct(med[:, i])
        if p is None:
            continue
        line = f"  {name:10s} min {p[0]:7.2f} p10 {p[1]:7.2f} p50 {p[2]:7.2f} p90 {p[3]:7.2f} max {p[4]:7.2f}"
        if prev is not None:
            dd = pct(med[:, i] - med[:, prev])
            if dd is not None:
                line += f"   | since prev: p50 {dd[2]:6.2f} max {dd[4]:6.2f}"
        print(line)
        prev = i
    if not torch.isnan(med[:, 10]).all():
        dur = med[:, 11] - med[:, 10]
        bid = torch.arange(256)
        xcd = bid & 7
        die = ((xcd >= 1) & (xcd <= 4)).long()
        for dv in (0, 1):
            p = pct(dur[die == dv])
            print(f"  chain us, die {dv}: p10 {p[1]} p50 {p[2]} p90 {p[3]} max {p[4]}"
                  f"  -> {TASK_BYTES / 1e3 / p[2]:.1f} GB/s a wave")  # fmt: skip
        print(
            "  chain us by XCD (p50):",
            [round(dur[xcd == x].nanmedian().item(), 2) for x in range(8)],
        )


if __name__ == "__main__":
    pats = sys.argv[1:] or [""]
    for f in sorted(glob.glob(f"{OUT}/stamps_*.pt")):
        if any(p in f for p in pats):
            show(f)
