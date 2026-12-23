# SPDX-License-Identifier: Apache-2.0
"""Latency runs of the ``stage_down`` launch (GPU, one process, several builds):

    python3 -m s5.bench [--kind real] [--iters 20] [--sizes 4 8] [--dump TAG] config [config ...]

A config is ``<sync 0|1><marks a|e|x>[c<copies>][l<us>][f<us>][d<name>][V]``, e.g. ``1a`` = synchronized start, all
marks (``e``: start / down / done only, ``x``: start / done only); ``1ec24`` = synchronized start, the launch's weights rotate through 24 copies (a
replay streams weights last read 24 replays ago: cold, as in the model, where a step reads 12 GB between two
uses of a layer's experts); ``l``: the stage starts that many us after the boundary; ``f``: ``mid`` is
published inside the launch that many us after the boundary; ``d<name>``: a timing diagnostic that leaves a
part of the stage out (``shim.build``; ``ok`` is then false); a trailing ``V``: the shared expert as one S-row
task slot (``moe_down.VSHARED`` off). One JSON line a (size, config); the
replays' outputs are checked against the reference."""

import argparse
import json
import os
import re
import traceback

import torch
from s5 import checks, fixture, shim, timing
from s5.run_down import REF, case_inputs

from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import moe_down as md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--kind", default="real")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--sizes", type=int, nargs="+", default=[4, 8])
    ap.add_argument(
        "--dump", default="", help="tag: save the raw marks to $S5_SCRATCH/logs"
    )
    args = ap.parse_args()
    F = fixture.real_moe(0) if args.kind == "real" else fixture.random_moe(0)
    for S in args.sizes:
        ref = torch.load(os.path.join(REF, f"{args.kind}_S{S}.pt"))
        injp = case_inputs(ref)
        for cfg in args.configs:
            try:
                m = re.fullmatch(
                    r"([01])([aex])(?:c(\d+))?(?:l([\d.]+))?(?:f([\d.]+))?(?:d([a-z0-9]+))?(V)?",
                    cfg,
                )
                sync, marks, copies = m[1] == "1", m[2], int(m[3] or 1)
                # a trailing V: the shared expert as one S-row slot
                md.VSHARED = m[7] is None
                hz = shim.Harness(
                    S,
                    deadline_s=1.0,
                    sync_start=sync,
                    marks={"e": shim.END_MARKS, "x": shim.DONE_MARKS}.get(marks),
                    lead_us=float(m[4] or 0),
                    feed_us=float(m[5] or 0),
                    diag=m[6],
                )
                hz.set_weights(F, copies)
                dump = (
                    os.path.join(
                        os.path.dirname(REF), "logs", f"marks_{args.dump}_S{S}_{cfg}.pt"
                    )
                    if args.dump
                    else None
                )
                tm = timing.measure(hz, ref, injp, args.iters, 0, dump)
                # the last replay's outputs (its step has moved on: the tag is the previous step's)
                r = checks.compare(hz.read(hz.tag() - shim.LY.LAUNCH_SLOTS), ref, injp)
                ok = (
                    r["tags_ok"]
                    and r["down_mismatch"] == 0
                    and r["h2_vs_sglang_max_ulp"] <= 1
                    and r["ssq_bit_equal"]
                    and r["global_equal"]
                )
                print(json.dumps({"S": S, "cfg": cfg, "ok": ok, **tm}), flush=True)
                del hz
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                err = traceback.format_exc()[-1500:]
                print(json.dumps({"S": S, "cfg": cfg, "exception": err}), flush=True)


if __name__ == "__main__":
    main()
