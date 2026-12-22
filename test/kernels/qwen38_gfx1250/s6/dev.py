# SPDX-License-Identifier: Apache-2.0
"""Development run of the S6 stage on one GPU: the kernel against the torch reference
and against SGLang's own ops on a list of cases, with every difference printed.

    run.sh gpu "dev" -- python3 test/kernels/qwen38_gfx1250/s6/dev.py [case ...]
"""

import sys
import time
import traceback

import ref as R
import s6_common as C
import torch

DEV = torch.device("cuda")
OUTS = ("qi", "cnew", "q", "kvnew")
POOLS = ("kbuf", "vbuf", "ring", "rope_pos", "comp")


def rows_changed(a, b):
    ne = R.bits(a) != R.bits(b)
    return set(ne.reshape(ne.shape[0], -1).any(dim=1).nonzero().flatten().tolist())


def expected_rows(c):
    """The pool rows a step may write (its own slots) per pool, and the dump rows."""
    own = {k: set() for k in POOLS}
    for row in R.row_plan(c):
        if int(c.loc[row["t"]]) != 0:
            own["kbuf"].add(int(c.loc[row["t"]]))
            own["vbuf"].add(int(c.loc[row["t"]]))
        if c.index:
            own["ring"].add(row["slot"])
            own["rope_pos"].add(row["slot"])
            if row["group"] is not None:
                own["comp"].add(row["group"]["cslot"])
    dump = {
        "kbuf": set(),
        "vbuf": set(),
        "comp": {0},
        "ring": set(range(c.ring_n)),
        "rope_pos": set(range(c.ring_n)),
    }
    return own, dump


def cmp_out(tag, a, b, ok=None):
    bad = 0
    for name in OUTS:
        if name not in a or name not in b:
            continue
        x, y = a[name], b[name]
        n, ulp, dabs = R.diff_stats(x, y)
        bad += n
        print(
            f"  {tag} {name}: {n} of {x.numel()} differ (max {ulp:.1f} bf16 ulp, abs {dabs:.2e})",
            flush=True,
        )
    if "cnew_ok" in a and "cnew_ok" in b:
        same = bool((a["cnew_ok"] == b["cnew_ok"]).all())
        bad += 0 if same else 1
        print(
            f"  {tag} cnew_ok: {a['cnew_ok'].tolist()} vs {b['cnew_ok'].tolist()}",
            flush=True,
        )
    return bad


def cmp_pools(tag, c, got, want):
    """Pools after the step: ``got`` vs ``want`` outside the dump rows."""
    _, dump = expected_rows(c)
    bad = 0
    for name in POOLS:
        keep = torch.ones(got[name].shape[0], dtype=torch.bool, device=got[name].device)
        keep[list(dump[name])] = False
        a, b = got[name][keep], want[name][keep]
        if a.dtype == R.BF:
            n, ulp, dabs = R.diff_stats(a, b)
            extra = f" (max {ulp:.1f} bf16 ulp)"
        else:
            n, extra = int((a != b).sum()), ""
        bad += n
        print(f"  {tag} pool {name}: {n} of {a.numel()} differ{extra}", flush=True)
    return bad


def run_case(c, name, place=None, seq_p0=True):
    print(
        f"CASE {name}: R={c.R} L={c.L} seq={c.seq.tolist()} req={c.req.tolist()} npad={c.npad} index={c.index} ring={c.ring_n}",
        flush=True,
    )
    before = c.clone_pools()
    want = R.prep_ref(c)
    try:
        sg = R.prep_sglang(c)
    except Exception:
        traceback.print_exc()
        sg = None
    ph = C.PrepHost(c, place=place, seq_p0=seq_p0)
    t0 = time.perf_counter()
    got = ph.step()
    torch.cuda.synchronize()
    print(
        f"  launch {time.perf_counter() - t0:.2f} s, error words {ph.host.error_words()}",
        flush=True,
    )
    after = c.clone_pools()
    bad = cmp_out("kernel vs ref", got, want)
    bad += cmp_pools("kernel vs ref", c, after, want["pools"])
    own, dump = expected_rows(c)
    for pname in POOLS:
        ch = rows_changed(after[pname], before[pname])
        stray = ch - own[pname] - dump[pname]
        miss = own[pname] - ch - dump[pname]
        bad += len(stray)
        print(
            f"  pool {pname}: {len(ch)} rows changed, stray {sorted(stray)[:8]}, own rows unchanged {sorted(miss)[:8]}, dump rows touched {sorted(ch & dump[pname])}",
            flush=True,
        )
    if sg is not None:
        cmp_out("kernel vs SGLang", got, sg)
        cmp_pools("kernel vs SGLang", c, after, sg["pools"])
        cmp_out("ref vs SGLang", want, sg)
    print(
        f"RESULT {name}: {'OK' if bad == 0 else 'MISMATCH'} vs ref ({bad})", flush=True
    )
    return ph, got


def cases():
    cs = R.make_cos_sin(140000, DEV)
    mk = lambda *a, **k: R.make_case(*a, DEV, cos_sin=cs, **k)  # noqa: E731
    return {
        "r1_in": lambda: mk(1, 4, [4096], seed=1),
        "r1_s1": lambda: mk(1, 4, [4097], seed=2, mrope=True),
        "r1_s2": lambda: mk(1, 4, [100002], seed=3, mrope=True),
        "r1_s3": lambda: mk(1, 4, [8191], seed=4),
        "r2": lambda: mk(2, 4, [4096 + 5, 77], seed=5, mrope=True),
        "r2_pad": lambda: mk(2, 4, [1234, 1], seed=6, npad=1, mrope=True),
        "r4_pad2": lambda: mk(4, 4, [900, 33, 1, 1], seed=7, npad=2),
        "l1_done": lambda: mk(2, 1, [4099, 515], seed=8, mrope=True),
        "l1_none": lambda: mk(2, 1, [4096, 514], seed=9),
        "l1_noidx": lambda: mk(2, 1, [4099, 514], seed=10, index=False),
        "r8": lambda: mk(8, 4, [64 * i + 3 + i for i in range(8)], seed=11, mrope=True),
    }


def main():
    print("DEVICE", torch.cuda.get_device_properties(0).gcnArchName, flush=True)
    R.RSQ = C.HwRsq()
    P = C.prep_mod()
    print(
        "ARITH kernel",
        P.ATTN_ROPE,
        P.INDEX_ROPE,
        "ref",
        R.ATTN_SUM,
        R.ATTN_ROPE,
        R.INDEX_ROPE,
        R.COMP_MEAN,
        flush=True,
    )
    table = cases()
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or list(table)
    for name in names:
        try:
            run_case(table[name](), name)
        except Exception:
            traceback.print_exc()
            print(f"RESULT {name}: FAILED", flush=True)


if __name__ == "__main__":
    main()
