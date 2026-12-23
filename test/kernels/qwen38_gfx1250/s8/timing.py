# SPDX-License-Identifier: Apache-2.0
"""S8 stage latency inside a CUDA graph replay, from the in-kernel 100 MHz clock.

The launch is [attn][merge] with a go gate: every CTA stages what does not depend on the
selection (q rows, local K / V, gates), then waits for a pair CTA 0 publishes 30 us after
its entry: the stand-in for ``sel`` arriving last, as in a launch. Latency = the last merge
task's end stamp (its og pairs are issued) - CTA 0's stamp at the publish.

    timing.py "ctx=100000" "ctx=100000,100000" ["...;n=30;big=0;go=1"]
"""

import os
import sys

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)  # run as a script: ``from s8 import ..``


import json
import sys

import torch
from s8 import build as B
from s8 import fixture as F
from s8 import runner as RN

from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import TL_DONE, TL_ENTER
from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import qsa_attn as QA

POINTS = {
    "att_go": QA.TL_ATT, "att_scores": QA.TL_ATT + 2, "att_max": QA.TL_ATT + 3, "att_p": QA.TL_ATT + 4, "att_end": QA.TL_ATT + 1,
    "mrg_go": QA.TL_MRG, "mrg_v": QA.TL_MRG + 1, "mrg_ml": QA.TL_MRG + 2, "mrg_p": QA.TL_MRG + 3, "mrg_part": QA.TL_MRG + 5,
    "mrg_met": QA.TL_MRG + 6, "mrg_og": QA.TL_MRG + 7, "mrg_end": QA.TL_MRG + 4,
}  # fmt: skip


def stats(x):
    x = x.double()
    return [
        round(float(x.min()), 2),
        round(float(x.median()), 2),
        round(float(x.max()), 2),
    ]


def main():
    for a in sys.argv[1:]:
        kw = dict(x.split("=") for x in a.split(";"))
        ctx = [int(x) for x in kw["ctx"].split(",")]
        L, n, go = int(kw.get("L", 4)), int(kw.get("n", 30)), bool(int(kw.get("go", 1)))
        reuse = "drafted" in kw
        if reuse:
            L = 1
            cs = F.make_decode_case(
                ctx,
                [int(x) for x in kw["drafted"].split(",")],
                seed=int(kw.get("seed", 0)),
            )
        else:
            cs = F.make_case(ctx, L=L, pads=int(kw.get("pads", 0)), seed=int(kw.get("seed", 0)), big=bool(int(kw.get("big", 0))),
                             share=float(kw.get("share", 0.94)))  # fmt: skip
        ref = F.refs(cs)
        F.poison_new_slots(cs)
        b = RN.Bound(cs, stamps=True)
        h = b.host
        which = kw.get("which", "both")
        detail = bool(int(kw.get("detail", 0)))
        fused = bool(int(kw["fused"])) if "fused" in kw else None
        launch = B.build(
            cs.R,
            L,
            stamps=True,
            go=go,
            which=which,
            reuse=reuse,
            detail=detail,
            fused=fused,
        )
        tag = b.run(launch)  # eager: compiles, checks
        if which == "both":
            og, amax = b.outputs(tag)
            RN.check(cs, og, amax, ref, None, label=a)
        tl = h.timeline
        # cold=1: every replay first streams 1 GiB of unrelated memory, so the K / V rows come from
        # HBM as in a real step (47 other layers run between two launches of a QSA layer); the
        # default replays find them in L2
        junk = (
            torch.zeros(1 << 28, dtype=torch.float32, device="cuda")
            if int(kw.get("cold", 0))
            else None
        )
        graph = h.capture(
            launch,
            before=lambda: (
                tl.zero_(),
                junk.add_(1.0) if junk is not None else None,
                b.publish(tag=h.tag_dev()),
            ),
            after=b.collect,
        )
        att = torch.tensor(
            [QA.attn_task_cta(cs.S, t, c) for t in range(cs.S) for c in range(32)]
        )
        mrg = torch.tensor(
            [QA.merge_task_cta(cs.S, t, p) for t in range(cs.S) for p in range(32)]
        )
        total, whole, per, per2 = (
            [],
            [],
            {k: [] for k in POINTS},
            {k: [] for k in POINTS},
        )
        for i in range(n + 3):
            step = h.step
            graph.replay()
            torch.cuda.synchronize()
            if which == "both":
                og2, _ = b.outputs(LY.launch_tag(step, 0))
                assert torch.equal(og2, og), (
                    f"replay {i}: og differs from the eager launch"
                )
            t = tl.cpu()
            if i < 3:
                continue
            t0 = int(t[0, B.TL_GO_PUT]) if go else int(t[:, TL_ENTER].min())
            last = (
                t[mrg, QA.TL_MRG + 4].max()
                if which != "attn"
                else t[att, QA.TL_ATT + 1].max()
            )
            total.append((int(last) - t0) / 100.0)
            whole.append((int(t[:, TL_DONE].max()) - int(t[:, TL_ENTER].min())) / 100.0)
            for k, pt in POINTS.items():
                rows = att if k.startswith("att") else mrg
                per[k].append((t[rows, pt] - t0).double() / 100.0)
                per2[k].append(
                    (t[rows, min(pt + B.TL_W2, LY.TL_POINTS - 1)] - t0).double() / 100.0
                )
        line = {
            "case": a, "S": cs.S, "go": go, "replays": n,
            "sel_to_og_us[min,med,max]": stats(torch.tensor(total)),
            "launch_us[min,med,max]": stats(torch.tensor(whole)),
        }  # fmt: skip
        print(json.dumps(line), flush=True)
        if not detail:
            cs = b = graph = junk = None
            torch.cuda.empty_cache()
            continue
        print(
            "   point: first / median / last task, us after the go publish (median over replays): wave 0 | wave 7 (attn), 15 (merge)"
        )
        for k in POINTS:
            x, y = torch.stack(per[k]), torch.stack(per2[k])  # [n, tasks]
            f = lambda z: (
                f"{float(z.min(1).values.median()):6.2f} {float(z.median(1).values.median()):6.2f} {float(z.max(1).values.median()):6.2f}"
            )  # noqa: E731
            print(f"   {k:11s} {f(x)}  | {f(y)}", flush=True)
        cs = b = graph = junk = None
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
