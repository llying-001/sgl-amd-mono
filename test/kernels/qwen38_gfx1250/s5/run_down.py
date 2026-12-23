# SPDX-License-Identifier: Apache-2.0
"""Development driver of the ``stage_down`` launch (GPU; the pytest file runs the same checks):

    python3 -m s5.run_down [--kind real] [--time] [--sync-start] S [S ...]

Per S: the reference case ``$S5_SCRATCH/ref/<kind>_S<S>.pt`` (``s5.make_reference``) through the launch, eager
and as a CUDA graph replay; prints the comparisons and, with ``--time``, the in-kernel timeline."""

import argparse
import json
import os
import traceback

import torch
from s5 import checks, fixture, reference, shim, timing

from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import moe_down as md

REF = os.path.join(os.environ.get("S5_SCRATCH", "/scratch"), "ref")


def case_inputs(ref, seed=None):
    """The ``m.injp`` image [K, S, 4] of a reference case: in the gate slot the gate of the logits SGLang's
    kernel was run with, or (``seed``) random gates in (0, 2)."""
    if seed is None:
        return checks.injp_image(reference.gate_host(ref["logits"]))
    g = torch.Generator().manual_seed(seed)
    return checks.injp_image(
        2.0 * torch.rand(ref["x"].shape[0], md.HC, generator=g), seed
    )


def unit_gate(ref):
    """The image whose gate is exactly 1: with h1 = 0 the streams are the routed sum."""
    return checks.injp_image(torch.ones(ref["x"].shape[0], md.HC))


def run_case(hz, ref, injp, h1=None):
    hz.next_step()  # a (step, launch) runs once: every case gets its own tag
    hz.clear_outputs()
    hz.write_inputs(
        ref["ids"],
        ref["w"],
        ref["mid_codes"],
        ref["mid_scales"],
        ref["h1"] if h1 is None else h1,
        injp,
    )
    hz.run()
    return hz.read()


def diagnose(hz, out, ref):
    """Where a failing launch differs (printed only then)."""
    S, tag = hz.S, hz.tag()
    info = {"tag": tag}
    for name in hz.n_out:
        t = hz.pairs(name)[:, 1].cpu()
        info[f"{name}_stale"] = int((t != tag).sum())
        info[f"{name}_tags"] = t.unique().tolist()[:6]
    d = checks.bits(out["down"]) != checks.bits(ref["down"])  # [S, 11, 2560]
    info["down_mismatch_by_pair"] = d.sum(-1).tolist()
    info["down_mismatch_by_superrow"] = (
        d.view(S, shim.NPAIR, md.SR, 32).sum((0, 1, 3)).tolist()
    )
    bad = d.nonzero()[:4].tolist()
    info["first"] = [
        (i, float(out["down"][tuple(i)]), float(ref["down"][tuple(i)])) for i in bad
    ]
    info["marks_set"] = (hz.timeline() != 0).sum(0).tolist()
    print(json.dumps({"diagnose": info}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sizes", type=int, nargs="+")
    ap.add_argument("--kind", default="real")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--sync-start", action="store_true")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--marks", default="all", choices=("all", "ends"))
    ap.add_argument(
        "--quick", action="store_true", help="skip the extra correctness cases"
    )
    args = ap.parse_args()
    F = fixture.real_moe(0) if args.kind == "real" else fixture.random_moe(0)
    for S in args.sizes:
        try:
            ref = torch.load(os.path.join(REF, f"{args.kind}_S{S}.pt"))
            hz = shim.Harness(
                S,
                sync_start=args.sync_start,
                marks=timing.END_MARKS if args.marks == "ends" else None,
            )
            hz.set_weights(F)
            injp = case_inputs(ref)
            out = run_case(hz, ref, injp)
            res = {
                "S": S,
                "slots": len(hz.slots),
                "errors": hz.errors(),
                **checks.compare(out, ref, injp),
            }
            print(json.dumps(res), flush=True)
            if res["down_mismatch"] or not res["tags_ok"] or any(res["errors"]):
                diagnose(hz, out, ref)
            if not args.quick:
                # the routed sum alone: h1 = 0, gate = 1
                out0 = run_case(hz, ref, unit_gate(ref), torch.zeros_like(ref["h1"]))
                probe = {
                    "S": S,
                    "y_probe_mismatch": checks.y_probe(out0, ref),
                    "errors": hz.errors(),
                }
                print(json.dumps(probe), flush=True)
                # other gates (host model only)
                injp2 = case_inputs(ref, 7)
                r2 = checks.compare(run_case(hz, ref, injp2), ref, injp2)
                keep = {
                    k: v
                    for k, v in r2.items()
                    if k.startswith("h2") or k.startswith("ssq")
                }
                print(json.dumps({"S": S, "gates": keep}), flush=True)
            if args.time:
                tm = timing.measure(hz, ref, injp, args.iters)
                print(
                    json.dumps(
                        {"S": S, "sync": args.sync_start, "marks": args.marks, **tm}
                    ),
                    flush=True,
                )
        except Exception:  # noqa: BLE001
            print(
                json.dumps({"S": S, "exception": traceback.format_exc()[-1500:]}),
                flush=True,
            )


if __name__ == "__main__":
    main()
