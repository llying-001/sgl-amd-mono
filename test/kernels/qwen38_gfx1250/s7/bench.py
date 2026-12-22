# SPDX-License-Identifier: Apache-2.0
"""Latency of the indexer stages inside a CUDA graph replay, from the in-kernel clock.

A producer CTA publishes qi / cnew once every CTA waits in its polls (T0); one observer
CTA a row, on the row's die, waits for the row's whole ``sel`` list (T1). Per stage point
the stamps of the CTAs that reached it, relative to T0 (us), and the profile of the radix
selects of the last replay:

    run.sh gpu "bench" -- python3 test/kernels/qwen38_gfx1250/s7/bench.py [p0 ...] [--r R] [--rsv N] [--ties N]
"""

import sys

import s7_common as C
import torch


def latency(cs, graph, place, reps=40):
    """Replay ``graph`` ``reps`` times; per replay (qi -> sel of the slowest row, rows,
    qi -> logits stored) in us, and the last replay's timeline."""
    Q = C.qi_mod()
    cap = Q.task_ctas(cs.S, place)
    obs = [Q.task_cta(t % 2, cap - 1 - t // 2) for t in range(cs.S)]
    out = []
    tl = None
    for _ in range(reps):
        graph.replay()
        torch.cuda.synchronize()
        tl = cs.host.timeline.cpu()
        t0 = int(tl[C.producer_cta(cs.S, place), C.TL_T0])
        rows = [(int(tl[b, C.TL_T1]) - t0) / 100.0 for b in obs]
        done = tl[:, Q.TL_SC_DONE]
        done = done[done > 0]
        sc = (int(done.max()) - t0) / 100.0 if done.numel() else 0.0
        out.append((max(rows), rows, sc))
    assert cs.host.error_words() == [0, 0, 0]
    return out, tl


def bench(R, p0s, place=None, reps=40, tag="", ties=0, profile=False):
    Q = C.qi_mod()
    L = 4
    place = place or Q.PLACE
    launch, key = C.build(
        R, L, timing=True, place=place, probe=profile, tag=tag, profile=profile
    )
    cs = C.Case(R, L, p0s, seed=1, stamps=True, key=key, ties=ties)
    cs.run(launch)
    for t in range(cs.S):
        n, blk, _ = cs.read_sel(t)
        if cs.nb_row[t] > 512:
            assert torch.equal(blk.long(), C.stable_topk(cs.read_ilog(t))), t
    cs.host.next_step()
    graph = cs.host.capture(launch, before=lambda: cs.host.timeline.zero_())
    res, tl = latency(cs, graph, place, reps)
    tot = sorted(x[0] for x in res)
    sc = sorted(x[2] for x in res)
    mid = sorted(res, key=lambda x: x[0])[len(res) // 2]
    print(
        f"== R={R} p0={p0s} nb={cs.nb_row[-1]} {tag or 'default'}: qi -> sel median {tot[len(tot) // 2]:.2f} us"
        f" (min {tot[0]:.2f}, p90 {tot[int(len(tot) * 0.9)]:.2f}); qi -> logits stored {sc[len(sc) // 2]:.2f} us",
        flush=True,
    )
    print(
        "   per row (median replay): " + " ".join(f"{x:.2f}" for x in mid[1]),
        flush=True,
    )
    # the last replay: stage points over the CTAs that reached them, probes, radix profiles
    t0 = int(tl[C.producer_cta(cs.S, place), C.TL_T0])

    def us(v):
        return (float(v) - t0) / 100.0

    pts = {"q staged": Q.TL_SC_Q, "scores done": Q.TL_SC_DONE, "sel polled": Q.TL_SEL_POLLED,
           "sel done": Q.TL_SEL_DONE, "merge polled": Q.TL_MG_POLLED, "merge done": Q.TL_MG_DONE}  # fmt: skip
    for k, p in pts.items():
        v = tl[:, p]
        v = v[v > 0].double()
        if v.numel():
            print(f"   {k:13s} first {us(v.min()):6.2f}  median {us(v.median()):6.2f}  last {us(v.max()):6.2f}  ({v.numel()} CTAs)", flush=True)  # fmt: skip
    if not profile:
        return tot[len(tot) // 2]
    cap = Q.task_ctas(cs.S, place)
    prb = [Q.task_cta(0, cap - 8 + k) for k in range(4)]
    names = [
        "one thread, first tile",
        "one thread, last tile",
        "512 threads x 1 pair",
        "512 threads x 16 pairs",
    ]
    print("   probes (row 0 logits seen): " + "; ".join(f"{names[k]} {us(tl[prb[k], C.TL_P0 + k]):.2f}" for k in range(4)), flush=True)  # fmt: skip
    P = Q.TL_PROF
    prof = [
        (P + 16, "pre-poll"),
        (P + 11, "flags" if hasattr(Q, "NFLAG") else "sentinel"),
        (Q.TL_SEL_POLLED, "polled"),
        (Q.TL_MG_POLLED, "polled"),
        (P, "bound"),
    ]
    for p_ in range(Q.PASSES):
        prof += [(P + 1 + 2 * p_, f"hist{p_}"), (P + 2 + 2 * p_, f"scan{p_}")]
    prof += [
        (P + 13, "pre-tie"),
        (P + 14, "pre-slot"),
        (P + 15, "slots"),
        (Q.TL_SEL_DONE, "done"),
        (Q.TL_MG_DONE, "done"),
    ]
    for what, pt in (("select", Q.TL_SEL_POLLED), ("merge", Q.TL_MG_POLLED)):
        ctas = (tl[:, pt] > 0).nonzero().flatten().tolist()
        if not ctas:
            continue
        line = []
        for q, nm in prof:
            v = tl[ctas, q]
            v = v[v > 0].double()
            if v.numel():
                line.append(f"{nm} {us(v.median()):.2f}")
        print(
            f"   {what} profile (median of {len(ctas)} CTAs): " + " | ".join(line),
            flush=True,
        )
        # every task of the kind (its CTA): the same points, us after T0
        plan = Q.host_plan(cs.p0s, L, place)
        tasks = plan["select"] if what == "select" else plan["merge"]
        for task, cta in sorted(tasks.items()):
            row = [
                f"{nm} {us(tl[cta, q]):.2f}" for q, nm in prof if int(tl[cta, q]) > 0
            ]
            print(f"      {what} {task} cta {cta}: " + " | ".join(row), flush=True)
    return tot[len(tot) // 2]


def main():
    Q = C.qi_mod()
    args = sys.argv[1:]
    R, place, tag, ties, profile = 1, Q.PLACE, "", 0, False
    p0s = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--r":
            R = int(args[i + 1])
            i += 1
        elif a == "--rsv":
            place = place._replace(rsv=int(args[i + 1]))
            tag = f"rsv{args[i + 1]}"
            i += 1
        elif a == "--profile":
            profile = True
        elif a == "--ties":
            ties = int(args[i + 1])
            i += 1
        else:
            p0s.append(int(a))
        i += 1
    for p0 in p0s or [30000, 100000, 200000]:
        bench(
            R,
            [p0 + 17 * r for r in range(R)],
            place=place,
            tag=tag + ("_prof" if profile else ""),
            ties=ties,
            profile=profile,
        )


if __name__ == "__main__":
    main()
