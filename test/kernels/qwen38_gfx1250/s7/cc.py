# SPDX-License-Identifier: Apache-2.0
"""Compile the S7 stage kernels without a GPU and print their asm statistics.

    run.sh cpu -- python3 test/kernels/qwen38_gfx1250/s7/cc.py [--stats] [--l=L] [R ...]

Writes <out>/asm/<name>.{elf,s,json} (``S7_OUT``, default /s7) with ``--stats``."""

import json
import os
import sys
import time

import flydsl.compiler as flyc
import flydsl.expr as fx
import s7_common as common


def stats(compiled, name):
    sys.path.insert(0, "/tc")
    import compile_cpu

    out = os.path.join(os.environ.get("S7_OUT", "/s7"), "asm")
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
    want_stats = "--stats" in sys.argv
    timing = "--timing" in sys.argv
    capture = "--capture" in sys.argv
    ls = [int(a[4:]) for a in sys.argv[1:] if a.startswith("--l=")] or [4]
    rs = [int(a) for a in args] or [1]
    for R in rs:
        for L in ls:
            t0 = time.perf_counter()
            launch, key = common.build(R, L, capture=capture, timing=timing)
            cf = flyc.compile(
                launch, 0, 0, 0, 0, 0, 0, fx.Stream(None), compile_only=True
            )
            dt = time.perf_counter() - t0
            name = (
                f"s7_r{R}_l{L}" + ("_cap" if capture else "") + ("_t" if timing else "")
            )
            print(f"COMPILED {name} {dt:.1f} s", flush=True)
            if want_stats:
                stats(cf, name)


if __name__ == "__main__":
    main()
