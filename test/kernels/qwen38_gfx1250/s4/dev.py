# SPDX-License-Identifier: Apache-2.0
"""S4 development driver.

python3 -m s4.dev cc <case> <S> [early] [stamps]   CPU: compile a test launch, print VGPRs / spills / code size
python3 -m s4.dev ccall                             CPU: compile every launch the checks use (S = 4, 8)
python3 -m s4.dev run <S> [checks...]               GPU: the named checks of ``checks.py`` for S, then the
                                                    full plan for S = 4 and 8 (S4_ONLY=1: the named ones only)
"""

import json
import sys


def cc(case, S, out=None, stamps=False, var=()):
    sys.path.insert(0, "/tc")
    import compile_cpu

    from . import kernels, shim

    cf = shim.compile_only(kernels.build(case, S, stamps, var))
    name = f"s4_{case}_s{S}" + ("_st" if stamps else "") + kernels.vname(var)
    st = compile_cpu.kernel_stats(cf, name, out or "/s4/out/kstats", "gfx1250")
    for k in st:
        print(
            json.dumps({kk: vv for kk, vv in k.items() if kk not in ("module", "elf")}),
            flush=True,
        )
    return st


def _var(args):
    """``key=value`` words -> a build variant (ints where they parse)."""
    from . import kernels

    kv = {}
    for a in args:
        if "=" in a:
            k, v = a.split("=", 1)
            kv[k] = int(v) if v.lstrip("-").isdigit() else v
    return kernels.variant(**kv)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "cc":
        cc(
            sys.argv[2],
            int(sys.argv[3]),
            stamps="stamps" in sys.argv[4:],
            var=_var(sys.argv[4:]),
        )
    elif mode == "ccall":
        from . import checks

        for S in (4, 8):
            for case in ("router", "route"):
                cc(case, S)
            for case, stamps, var in checks.launches():
                cc(case, S, stamps=stamps, var=var)
    elif mode == "run":
        from . import checks

        sys.exit(checks.main(int(sys.argv[2]), sys.argv[3:]))
