# SPDX-License-Identifier: Apache-2.0
"""Latency of the S6 stage inside a CUDA graph replay (one GPU).

    run.sh gpu "bench" -- python3 test/kernels/qwen38_gfx1250/s6/bench.py [R ...] [--quick]

A timing launch (``s6_common.build_timing``): producer CTAs publish ``qp`` at one clock
tick, the stage runs, observer CTAs stamp when the last pair of each output reached them.
Reported: microseconds from the publish to the observers, median / min / max over the
replays, for a few task placements."""

import statistics
import sys

import ref as R
import s6_common as C
import torch

DEV = torch.device("cuda")


def med(xs):
    return statistics.median(xs)


def run(
    case, name, place=None, n=30, prod=(96, "spread"), pidx=(218, "die"), check=True
):
    th = C.TimingHost(case, place=place, prod=prod, pidx=pidx)
    want = R.prep_ref(case) if check else None
    got = th.eager()
    if check:
        for k in ("q", "kvnew", "qi", "cnew"):
            if k in got:
                assert R.diff_stats(got[k], want[k])[0] == 0, (name, k)
    th.warm()
    rows = [th.replay() for _ in range(n)]
    LY = C.ly()
    dies = {k: sorted({LY.die_of(b) for b in v}) for k, v in th.roles.items()}
    line = (
        f"BENCH {name}: R={case.R} S={case.S} place={tuple(th.place)} "
        f"index tasks on die {dies['prep_idx']}, their producers on die {dies['prod_idx']}, other producers {prod}"
    )
    if case.index:
        for k in ("qi", "cnew"):
            for d in range(2):
                v = [r[k][d] for r in rows]
                line += f" | {k}@die{d} {med(v):.2f} ({min(v):.2f}-{max(v):.2f})"
    for k in ("q", "kvnew"):
        v = [max(r[k]) for r in rows]
        line += f" | {k} {med(v):.2f} ({min(v):.2f}-{max(v):.2f})"
    line += f" | producers' spread {med([r['spread'] for r in rows]):.2f} us"
    print(line, flush=True)
    tr = "      stage stamps (us after the publish; tasks on wave 0 of their CTAs):"
    for k, what in (("iq", "index q"), ("ck", "compression"), ("qt", "q")):
        if k + "_in" in rows[0]:
            a = med([r[k + "_in"] for r in rows])
            b = med([r[k + "_out"] for r in rows])
            tr += f" {what}: inputs seen {a:.2f}, outputs issued {b:.2f};"
    print(tr, flush=True)
    return rows


def prepublished(case, n=30):
    """The stage with ``qp`` already there (published by the host before the launch):
    ticks from the first CTA's entry to the last CTA's end, in graph replays, next to
    the same launch without the stage (the prologue alone)."""
    import time

    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    us = 1e6 / 99.85e6
    res = {}
    for name in ("prologue + stage", "prologue alone"):
        launch = None
        if name == "prologue alone":
            key = C.make_key(case.R, case.L, case.rtt.stride(0), ring=case.ring_n)
            launch = build_stage_kernel(
                key, lambda c: None, name="s6_empty", prologue=True, stamps=True
            )
        ph = C.PrepHost(case, stamps=True, launch=launch)
        ph.publish()
        ph.host.run(ph.launch)
        ph.host.next_step()
        graph = ph.host.capture(
            ph.launch, before=lambda ph=ph: ph.publish(tag=ph.host.tag_dev())
        )
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 1.0:
            for _ in range(100):
                graph.replay()
            torch.cuda.synchronize()
        done, spread = [], []
        for _ in range(n):
            graph.replay()
            torch.cuda.synchronize()
            tl = ph.host.timeline
            ent = tl[:, 0]
            done.append(int(tl[:, 1].max() - ent.min()) * us)
            spread.append(int(ent.max() - ent.min()) * us)
        res[name] = (med(done), med(spread))
    a, b = res["prologue + stage"], res["prologue alone"]
    print(
        f"BENCH qp published before the launch: R={case.R} first CTA's entry -> last CTA's end: "
        f"{a[0]:.2f} us with the stage, {b[0]:.2f} us without (entry spread {a[1]:.2f} / {b[1]:.2f} us)",
        flush=True,
    )


def main():
    rs = [int(a) for a in sys.argv[1:] if not a.startswith("--")] or [1, 2]
    quick = "--quick" in sys.argv
    print("DEVICE", torch.cuda.get_device_properties(0).gcnArchName, flush=True)
    R.RSQ = C.HwRsq()
    P = C.prep_mod()
    cs = R.make_cos_sin(140000, DEV)
    for Rq in rs:
        seqs = [100001 + 777 * i for i in range(Rq)]
        case = R.make_case(Rq, 4, seqs, DEV, seed=20 + Rq, cos_sin=cs)
        if Rq > 2:  # room for the harness roles next to the larger task families
            pidx, prod = (
                ((210, "die"), (96, "spread"))
                if Rq <= 4
                else ((131, "die"), (102, "spread"))
            )
            run(case, "default", P.PLACE, pidx=pidx, prod=prod)
            continue
        # (name, place, index producers' (base, mode))
        variants = [("default", P.PLACE, (218, "die"))]
        if not quick:
            variants += [
                (
                    "index tasks across the dies from their producers",
                    P.PLACE,
                    (90, "die"),
                ),
                (
                    "index tasks on die 0 with their producers",
                    P.PLACE._replace(idx_base=40),
                    (90, "die"),
                ),
                ("wpc16", P.PLACE._replace(idx_wpc=16), (218, "die")),
                ("wpc8", P.PLACE._replace(idx_wpc=8), (218, "die")),
                ("wpc2", P.PLACE._replace(idx_wpc=2), (218, "die")),
                ("wpc1", P.PLACE._replace(idx_wpc=1), (218, "die")),
            ]
        for vname, place, pidx in variants:
            try:
                run(case, vname, place, pidx=pidx)
            except (
                AssertionError
            ) as e:  # a placement that collides with the harness roles
                print(f"BENCH {vname}: skipped ({e})", flush=True)
        if not quick:
            run(
                case,
                "default, other producers on die 0 only",
                P.PLACE,
                prod=(64, "die"),
            )
        prepublished(case)
    if not quick and 1 in rs:  # R = 1 once more at the end, and at another group phase
        case = R.make_case(1, 4, [100001], DEV, seed=21, cos_sin=cs)
        run(case, "default (again)", P.PLACE)
        case = R.make_case(1, 4, [65536], DEV, seed=22, cos_sin=cs)
        run(case, "default, the group inside the batch", P.PLACE)
        run(case, "wpc16, the group inside the batch", P.PLACE._replace(idx_wpc=16))


if __name__ == "__main__":
    main()
