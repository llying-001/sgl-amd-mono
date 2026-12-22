# SPDX-License-Identifier: Apache-2.0
"""Compile the S8 stage launches without a GPU and print their register / code numbers.

run.sh cpu cc -- python3 test/kernels/qwen38_gfx1250/s8/cc.py [--stats DIR] [R=1 L=4 which=both go=0 stamps=0] ...
"""

import os
import sys

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)  # run as a script: ``from s8 import ..``


import inspect
import json
import os
import re
import subprocess
import sys
import time

import flydsl.compiler as flyc
import flydsl.expr as fx


def stats(cf, tag, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    res = {}
    for mod, elf in cf.binaries().items():
        p = os.path.join(out_dir, f"{tag}.elf")
        with open(p, "wb") as f:
            f.write(elf)
        llvm = os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "lib/llvm/bin")
        notes = subprocess.run(
            [f"{llvm}/llvm-readelf", "--notes", "-s", p], capture_output=True, text=True
        ).stdout
        for k in ("vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count", "group_segment_fixed_size",
                  "private_segment_fixed_size"):  # fmt: skip
            mm = re.search(rf"\.{k}:\s+(\d+)", notes)
            res[k] = int(mm.group(1)) if mm else None
        sizes = [int(x.split()[2]) for x in notes.splitlines() if " FUNC " in x]
        res["code_bytes"] = max(sizes) if sizes else None
        dis = subprocess.run(
            [f"{llvm}/llvm-objdump", "-d", "--mcpu=gfx1250", p],
            capture_output=True,
            text=True,
        ).stdout
        with open(os.path.join(out_dir, f"{tag}.s"), "w") as f:
            f.write(dis)
        ins = [
            ln.split("\t")[1].split()[0]
            for ln in dis.splitlines()
            if "\t" in ln and len(ln.split("\t")) > 1 and ln.split("\t")[1].strip()
        ]
        res["instructions"] = len(ins)
        for pat in ("v_wmma", "global_load_tr16", "global_load_b128", "buffer_load", "buffer_store", "ds_load", "ds_store",
                    "s_barrier_wait", "s_wait_loadcnt", "s_wait_storecnt", "s_wait_xcnt", "scratch_"):  # fmt: skip
            res[pat] = sum(1 for i in ins if i.startswith(pat))
    with open(os.path.join(out_dir, f"{tag}.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


def main():
    os.environ["COMPILE_ONLY"] = "1"
    from s8 import build as B

    out_dir, cases, args = None, [], sys.argv[1:]
    if args and args[0] == "--stats":
        out_dir, args = args[1], args[2:]
    for a in args or ["R=1"]:
        kw = dict(x.split("=") for x in a.split(","))
        cases.append(dict(R=int(kw.get("R", 1)), L=int(kw.get("L", 4)), which=kw.get("which", "both"),
                          go=bool(int(kw.get("go", 0))), stamps=bool(int(kw.get("stamps", 0))),
                          reuse=bool(int(kw.get("reuse", 0))),
                          fused=bool(int(kw["fused"])) if "fused" in kw else None))  # fmt: skip
    for cs in cases:
        t0 = time.perf_counter()
        launch = B.build(**cs)
        names = [n for n in inspect.signature(launch.func).parameters if n != "stream"]
        cf = flyc.compile(
            launch, *([0] * len(names)), fx.Stream(None), compile_only=True
        )
        tag = "s8_" + "_".join(
            f"{k}{int(v) if isinstance(v, bool) else v}" for k, v in cs.items()
        )
        line = {"case": tag, "compile_s": round(time.perf_counter() - t0, 2)}
        if out_dir:
            line.update(stats(cf, tag, out_dir))
        print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
