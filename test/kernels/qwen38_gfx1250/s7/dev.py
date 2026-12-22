# SPDX-License-Identifier: Apache-2.0
"""Development driver: run indexer cases on the GPU and print what differs.

run.sh gpu "dev" -- python3 test/kernels/qwen38_gfx1250/s7/dev.py [case ...]
"""

import sys
import time

import s7_common as common
import torch
from s7_common import Case


def check_case(name, R, L, p0s, reqs=None, seed=0, ties=0, verbose=True):
    launch, key = common.build(R, L)
    cs = Case(R, L, p0s, reqs=reqs, seed=seed, ties=ties, key=key)
    cs.publish_prep()
    t0 = time.time()
    cs.run(launch)
    dt = time.time() - t0
    ref64 = cs.ref_logits64()
    ok = True
    msgs = []
    sg_logits = cs.sglang_logits()
    sg_top = cs.sglang_topk(sg_logits).cpu()
    for t in range(cs.S):
        nb = cs.nb_row[t]
        n, blk, loc = cs.read_sel(t)
        want_n = min(nb, 512)
        if n != want_n:
            ok = False
            msgs.append(f"row {t}: count {n} != {want_n}")
            continue
        if nb > 512:
            got = cs.read_ilog(t)
            err = (got.double() - ref64[t]).abs().max().item()
            rel = err / max(ref64[t].abs().max().item(), 1e-30)
            # SGLang's own kernel against the same float64 reference
            sg = sg_logits[t, :nb].cpu()
            rel_sg = (sg.double() - ref64[t]).abs().max().item() / max(
                ref64[t].abs().max().item(), 1e-30
            )
            want = common.stable_topk(got)
            same_own = torch.equal(torch.sort(blk.long()).values, want)
            sgset = torch.sort(sg_top[t].long()).values
            same_sg = torch.equal(torch.sort(blk.long()).values, sgset)
            # SGLang's selection on OUR logits (the selection stage alone against aiter)
            msgs.append(
                f"row {t}: nb {nb} logit rel {rel:.2e} (sglang {rel_sg:.2e}) sel==stable(own) {same_own} sel==sglang {same_sg}"
            )
            ok &= rel < 1e-6 and same_own
            if not same_sg:
                a, b = set(blk.tolist()), set(sgset.tolist())
                msgs.append(
                    f"   only ours {sorted(a - b)[:8]} only sglang {sorted(b - a)[:8]}"
                )
        else:
            same = torch.equal(blk.long(), torch.arange(nb))
            msgs.append(f"row {t}: nb {nb} select-all {same}")
            ok &= same
        asc = bool((blk[1:] > blk[:-1]).all()) if n > 1 else True
        locok = torch.equal(loc.long(), cs.loc_of(t, blk).long())
        if not (asc and locok):
            ok = False
            msgs.append(f"row {t}: ascending {asc} locs {locok}")
    print(
        f"[{'PASS' if ok else 'FAIL'}] {name} R={R} L={L} p0={p0s} ({dt * 1e3:.0f} ms)",
        flush=True,
    )
    if verbose or not ok:
        for m in msgs:
            print("      " + m, flush=True)
    return ok


CASES = {
    "short": lambda: check_case("short", 1, 4, [1000]),
    "edge512": lambda: check_case("edge512", 1, 4, [2045]),
    "seg1": lambda: check_case("seg1", 1, 4, [30000]),
    "k100": lambda: check_case("k100", 1, 4, [100000]),
    "k200": lambda: check_case("k200", 1, 4, [200003]),
    "ties": lambda: check_case("ties", 1, 4, [100001], ties=37),
    "r2": lambda: check_case("r2", 2, 4, [100002, 9000]),
}


def main():
    names = sys.argv[1:] or list(CASES)
    bad = 0
    for n in names:
        try:
            bad += 0 if CASES[n]() else 1
        except Exception as e:  # noqa: BLE001
            bad += 1
            import traceback

            traceback.print_exc()
            print(f"[FAIL] {n}: {type(e).__name__}: {str(e)[:300]}", flush=True)
    print(f"DEV done, {bad} failed", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
