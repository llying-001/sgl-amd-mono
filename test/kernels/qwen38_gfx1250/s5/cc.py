# SPDX-License-Identifier: Apache-2.0
"""Compile the ``stage_down`` launch without a GPU and print its register / code-size numbers:

    python3 -m s5.cc [--stop] [--stamps] [--out DIR] S [S ...]      (CPU container, FLYDSL_GPU_ARCH=gfx1250)

Writes DIR/<name>.{elf,s,json} (default ``$S5_SCRATCH/asm``). ``--stop``: the serving build of the guard;
without ``--stamps`` the launch has no timeline marks (the numbers of a real launch's stage)."""

import argparse
import inspect
import json
import os
import re
import subprocess
import time

LLVM_BIN = os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "lib/llvm/bin")


def stats(compiled, tag, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for _module, elf in sorted(compiled.binaries().items()):
        base = os.path.join(out_dir, tag)
        with open(base + ".elf", "wb") as f:
            f.write(elf)
        notes = subprocess.run(
            [f"{LLVM_BIN}/llvm-readelf", "--notes", "-s", base + ".elf"],
            capture_output=True,
            text=True,
        ).stdout
        asm = subprocess.run(
            [f"{LLVM_BIN}/llvm-objdump", "-d", "--mcpu=gfx1250", base + ".elf"],
            capture_output=True,
            text=True,
        ).stdout
        with open(base + ".s", "w") as f:
            f.write(asm)

        def field(name):
            m = re.search(rf"\.{name}:\s+(\S+)", notes)
            return (
                int(m.group(1))
                if m and m.group(1).isdigit()
                else (m.group(1) if m else None)
            )

        name = field("name")
        size = re.search(
            rf"\s(\d+)\s+FUNC\s+GLOBAL\s+\S+\s+\d+\s+{re.escape(str(name))}\s", notes
        )
        ops = [
            t[0]
            for t in (
                ln.split("//")[0].split() for ln in asm.splitlines() if "//" in ln
            )
            if t
        ]
        hist = {}
        for key, pat in (
            ("wmma", r"^v_wmma"),
            ("buffer_load", r"^buffer_load"),
            ("buffer_store", r"^buffer_store"),
            ("ds_load", r"^ds_(read|load)"),
            ("ds_store", r"^ds_(write|store)"),
            ("barrier_wait", r"^s_barrier_wait"),
            ("wait_loadcnt", r"^s_wait_loadcnt"),
            ("wait_xcnt", r"^s_wait_xcnt"),
            ("scratch", r"^scratch_"),
            ("fma", r"^v_fma"),
            ("branches", r"^s_c?branch"),
        ):
            n = sum(1 for o in ops if re.match(pat, o))
            if n:
                hist[key] = n
        rows.append(
            {
                "kernel": name,
                "code_bytes": int(size.group(1)) if size else None,
                "instructions": len(ops),
                "vgpr_count": field("vgpr_count"),
                "sgpr_count": field("sgpr_count"),
                "vgpr_spill": field("vgpr_spill_count"),
                "sgpr_spill": field("sgpr_spill_count"),
                "lds_bytes": field("group_segment_fixed_size"),
                "private_segment_bytes": field("private_segment_fixed_size"),
                "ops": hist,
            }
        )
    return rows


def _fit_route(shim):
    """Compile-only stand-in for a ``layout.lds_map`` whose PERS block holds S4's route tables at every S
    (today's holds ``RouteLayout(32)`` only up to S = 16; requested from B1 by S4): PERS moves down."""
    LY, md = shim.LY, shim.md
    lds_map = LY.lds_map

    def fitted(T):
        m = lds_map(T)
        need = md.RouteLayout(T).words
        if need > m.TAIL - m.PERS:
            m.PERS = (m.TAIL - need) // 16 * 16
        return m

    LY.lds_map = fitted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sizes", type=int, nargs="+")
    ap.add_argument("--stop", action="store_true")
    ap.add_argument("--no-global", action="store_true")
    ap.add_argument("--stamps", action="store_true")
    ap.add_argument("--sync-start", action="store_true")
    ap.add_argument("--lead", type=float, default=0.0)
    ap.add_argument("--feed", type=float, default=0.0)
    ap.add_argument("--ends", action="store_true")
    ap.add_argument("--diag", default=None)
    ap.add_argument("--fit-route", action="store_true")
    ap.add_argument(
        "--out", default=os.path.join(os.environ.get("S5_SCRATCH", "/scratch"), "asm")
    )
    args = ap.parse_args()
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    from s5 import shim

    if args.fit_route:
        _fit_route(shim)
    for S in args.sizes:
        t0 = time.perf_counter()
        launch = shim.build(
            S,
            not args.no_global,
            args.stop,
            args.stamps,
            args.sync_start,
            shim.END_MARKS if args.ends else None,
            args.lead,
            args.feed,
            args.diag,
        )
        names = [n for n in inspect.signature(launch.func).parameters if n != "stream"]
        compiled = flyc.compile(
            launch, *([0] * len(names)), fx.Stream(None), compile_only=True
        )
        tag = (
            f"down_s{S}_st{int(args.stop)}_g{int(not args.no_global)}_tl{int(args.stamps)}"
            f"_sy{int(args.sync_start)}_l{args.lead:g}_f{args.feed:g}_e{int(args.ends)}_d{args.diag or 0}"
        )
        rows = stats(compiled, tag, args.out)
        for r in rows:
            r["compile_s"] = round(time.perf_counter() - t0, 2)
            print(json.dumps(r), flush=True)
        with open(os.path.join(args.out, tag + ".json"), "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
