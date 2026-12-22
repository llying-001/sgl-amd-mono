# SPDX-License-Identifier: Apache-2.0
"""Run S8 cases by hand (development):

    try_case.py "ctx=100000,8131;pads=1;big=1;seed=0;sgl=1;qscale=1" ...

Every case: eager launch against the exact / chunked / SGLang references."""

import os
import sys

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)  # run as a script: ``from s8 import ..``


import json
import sys
import time

import torch

from s8 import build as B
from s8 import fixture as F
from s8 import runner as RN


def main():
    launches = {}
    for a in sys.argv[1:]:
        kw = dict(x.split("=") for x in a.split(";"))
        ctx = [int(x) for x in kw["ctx"].split(",")]
        L, pads, big = (
            int(kw.get("L", 4)),
            int(kw.get("pads", 0)),
            bool(int(kw.get("big", 0))),
        )
        t0 = time.time()
        reuse = "drafted" in kw
        if reuse:  # "ctx=<capture lengths>;drafted=<0..3 per request>": a draft decode that reuses the selection
            L = 1
            cs = F.make_decode_case(ctx, [int(x) for x in kw["drafted"].split(",")], seed=int(kw.get("seed", 0)), big=big,
                                    qscale=float(kw.get("qscale", 1.0)))  # fmt: skip
        else:
            cs = F.make_case(
                ctx,
                L=L,
                pads=pads,
                seed=int(kw.get("seed", 0)),
                big=big,
                qscale=float(kw.get("qscale", 1.0)),
            )
        ref = F.refs(cs)
        sgl = F.ref_sglang(cs) if int(kw.get("sgl", 1)) else None
        F.poison_new_slots(cs)
        b = RN.Bound(cs)
        fused = bool(int(kw["fused"])) if "fused" in kw else None
        lk = (cs.R, L, reuse, fused)
        if lk not in launches:
            launches[lk] = B.build(cs.R, L, reuse=reuse, fused=fused)
        tag = b.run(launches[lk])
        try:
            og, amax = b.outputs(tag)
            res = RN.check(cs, og, amax, ref, sgl, label=a)
            res = {k: round(v, 5) for k, v in res.items()}
            print(
                json.dumps(
                    {
                        "case": a,
                        "S": cs.S,
                        "nsel": cs.nsel.tolist(),
                        "seconds": round(time.time() - t0, 1),
                        "ok": True,
                        **res,
                    }
                ),
                flush=True,
            )
        except AssertionError as e:
            print(
                json.dumps({"case": a, "S": cs.S, "ok": False, "error": str(e)[:300]}),
                flush=True,
            )
        cs = b = None
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
