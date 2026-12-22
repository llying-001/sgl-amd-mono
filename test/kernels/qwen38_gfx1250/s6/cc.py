# SPDX-License-Identifier: Apache-2.0
"""Compile the S6 stage kernel without a GPU and print its asm statistics.

    run.sh cpu -- python3 test/kernels/qwen38_gfx1250/s6/cc.py [--stats] [--noindex] [R ...] [L=4]

Writes <out>/asm/<name>.{elf,s,json} (``S6_OUT``, default /s6) with ``--stats``."""

import json
import os
import sys
import time

import flydsl.compiler as flyc
import flydsl.expr as fx
import s6_common as common


def stats(compiled, name):
    sys.path.insert(0, "/tc")
    import compile_cpu

    out = os.path.join(os.environ.get("S6_OUT", "/s6"), "asm")
    rows = compile_cpu.kernel_stats(compiled, name, out, "gfx1250")
    for r in rows:
        keep = (
            "code_bytes",
            "instructions",
            "vgpr_count",
            "sgpr_count",
            "vgpr_spill",
            "sgpr_spill",
            "lds_bytes",
            "hist",
        )
        print(
            "STATS", name, json.dumps({k: r.get(k) for k in keep if k in r}), flush=True
        )
    return rows


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    L = 4
    for a in list(args):
        if a.startswith("L="):
            L = int(a[2:])
            args.remove(a)
    ring = 4 if "--ring4" in sys.argv else 8
    index = "--noindex" not in sys.argv
    rs = [int(a) for a in args] or [1]
    for R in rs:
        t0 = time.perf_counter()
        key = common.make_key(R, L, 262144 + 64, ring=ring)
        if "--timing" in sys.argv:
            launch = common.build_timing(key, index=index)
        else:
            launch = common.build(key, index=index)
        cf = flyc.compile(launch, 0, 0, 0, 0, 0, 0, fx.Stream(None), compile_only=True)
        dt = time.perf_counter() - t0
        name = (
            f"s6_r{R}_l{L}"
            + ("" if index else "_noidx")
            + ("_time" if "--timing" in sys.argv else "")
        )
        print(f"COMPILED {name} {dt:.1f} s", flush=True)
        if "--stats" in sys.argv:
            stats(cf, name)


if __name__ == "__main__":
    main()
