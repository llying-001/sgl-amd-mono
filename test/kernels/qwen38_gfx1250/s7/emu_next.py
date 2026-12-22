# SPDX-License-Identifier: Apache-2.0
"""Host model of ``qsa_index_next._radix_select`` (the same steps on numpy arrays), checked
against a sort: the bound from the threads' largest (or second largest) keys, the
windowed MSD radix over ``(m, M]`` (12-bit digits), the early exits, the tie
ranks and the slots; for the layouts of a select task (contiguous) and of a merge.

    python3 test/kernels/qwen38_gfx1250/s7/emu_next.py        (no GPU, no FlyDSL)
"""

import numpy as np

THREADS = 512
IMIN, IMAX = -(2**31), 2**31 - 1


def okey(bits):
    bits = bits.astype(np.int64)
    o = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    nan = (bits & 0x7FFFFFFF) > 0x7F800000
    return np.where(nan, 0x7FFFFFFF, o).astype(np.int64)


M32 = 0xFFFFFFFF
WIN = 1 << 26  # the first window below the maximum (8 binades of float keys)


DIGIT_BITS = 12  # digit bits of a pass (4096 bins)
MICRO = 16  # a bin of at most this many keys is finished by ranks
MICROS = 0


def radix_select(keys, oks, topk):
    """keys, oks: [THREADS, n] (int64 ordered keys, bool). Returns (flags, slots, passes)."""
    T, n = keys.shape
    assert topk == T
    keys = np.where(
        oks, keys, IMIN
    )  # an item that does not exist holds the smallest int32
    has = oks.any(1)
    nthr = int(has.sum())
    assert has[:nthr].all(), "the threads that hold an item come first"
    srt = np.sort(keys, axis=1)
    tmax = srt[:, -1]
    tsec = srt[:, -2] if n > 1 else np.full(T, IMIN)
    kmax = int(tmax.max())
    # a lower bound with at least topk keys at or above it
    if nthr >= topk:
        m = int(tmax.min())  # the smallest thread maximum
    elif nthr > T // 2:
        # the smallest second largest key of the threads before the last one
        assert (oks[: nthr - 1].sum(1) >= 2).all()
        m = int(tsec[: nthr - 1].min())
    else:
        m = int(np.where(keys == IMIN, IMAX, keys).min())  # the smallest key
    assert int((keys >= m).sum()) >= topk, "the bound is no bound"
    global WINDOW
    WINDOW = int(((keys > m) & oks).sum())
    dlim = kmax - m  # keys above m have dd = kmax - key in [0, dlim)
    dd = kmax - keys
    assert 0 <= dlim <= M32 and (dd >= 0).all() and (dd <= M32).all()
    # the selection: every key with dd < dex, and with tie the first need_eq of dd == eqd
    dex, eqd, need_eq, tie, remain = 0, dlim, topk, 1, topk
    extra = np.zeros(keys.shape, bool)
    index = np.arange(T * n).reshape(T, n)  # scan order
    passes = 0
    global MICROS
    if dlim != 0:
        hi = (dlim - 1).bit_length() - 1  # -1 for dlim = 1
        s = min(max(hi - (DIGIT_BITS - 1), 0), 26 - DIGIT_BITS)
        base, active = 0, True
        for p in range(4):
            if not active:
                break
            passes += 1
            bins = 1 << DIGIT_BITS
            dgt = (dd >> s) - (base >> s)
            a = (dgt >= 0) & (dgt < bins) & (dd < dlim)
            hist = np.bincount(dgt[a], minlength=bins)
            tot = int(hist.sum())
            found = tot >= remain
            run, digit, nrem, bcnt = 0, 0, 0, 0
            for b in range(bins):  # bin 0 holds the largest keys
                if run < remain <= run + hist[b]:
                    digit, nrem, bcnt = b, remain - run, int(hist[b])
                run += int(hist[b])
            if found:
                nbase = base + (digit << s)
                exact = bcnt == nrem
                edge = nbase + min(1 << s, dlim - nbase)
                dex, eqd = (edge if exact else nbase), nbase
                need_eq, tie = nrem, 0 if exact else 1
                active = (not exact) and s != 0
                if p < 2 and active and bcnt <= MICRO and s <= 17:
                    # a small bin: its keys rank themselves by (dd inside the bin, scan
                    # index); the nrem first are taken
                    mem = (dd < dlim) & (dgt == digit)
                    assert int(mem.sum()) == bcnt
                    pk = ((dd - nbase) << 13) | index
                    lst = pk[mem]
                    assert (lst >= 0).all() and (lst < 2**30).all()
                    rank = (lst[None, None, :] < pk[:, :, None]).sum(-1)
                    extra = mem & (rank < nrem)
                    assert int(extra.sum()) == nrem
                    dex, tie, active = nbase, 0, False
                    MICROS += 1
                base, remain, s = nbase, nrem, max(s - DIGIT_BITS, 0)
            else:
                assert p == 0 or (base == WIN and s == 32 - DIGIT_BITS), (
                    "a bin that held the keys lost them"
                )
                more = p == 0 and dlim > WIN
                dex, eqd, need_eq, tie = dlim, dlim, remain - tot, 1
                active, base, remain, s = more, WIN, remain - tot, 32 - DIGIT_BITS
        assert not active
    mask = extra | (dd < dex)
    if tie:
        eq = dd == eqd
        rank = np.cumsum(eq.reshape(-1)).reshape(T, n) - eq  # exclusive, scan order
        mask = mask | (eq & (rank < need_eq))
    flags = mask
    slots = (np.cumsum(flags.reshape(-1)) - flags.reshape(-1)).reshape(T, n)
    return flags, slots, passes


def reference(keys, oks, topk):
    k = keys.reshape(-1)
    idx = np.flatnonzero(oks.reshape(-1))
    order = idx[np.argsort(-k[idx], kind="stable")]
    return np.sort(order[:topk])


def one(rng, n, kind, nvalid=None, topk=512, balanced=False):
    N = THREADS * n
    if kind == "normal":
        f = rng.standard_normal(N).astype(np.float32)
    elif kind == "relu":  # sums of relus: many exact zeros
        f = np.maximum(rng.standard_normal(N), 0).astype(np.float32) * (
            rng.random(N) < 0.2
        )
    elif kind == "ties":
        f = rng.choice(rng.standard_normal(17).astype(np.float32), N)
    elif kind == "equal":
        f = np.full(N, 1.25, np.float32)
    elif kind == "wide":  # every exponent, both signs, zeros of both signs
        f = (rng.standard_normal(N) * np.exp(rng.uniform(-40, 40, N))).astype(
            np.float32
        )
        f[rng.random(N) < 0.05] = 0.0
        f[rng.random(N) < 0.05] = -0.0
    elif kind == "fewbig":  # fewer than topk keys above the bound
        f = np.zeros(N, np.float32)
        f[rng.choice(N, 100, replace=False)] = rng.random(100).astype(np.float32) + 1
    elif kind == "peaky":  # a few large scores, the rest 4 to 30 binades below
        f = (np.abs(rng.standard_normal(N)) * 2.0 ** rng.uniform(-30, -4, N)).astype(
            np.float32
        )
        f[rng.choice(N, 40, replace=False)] = (
            rng.random(40).astype(np.float32) * 50 + 10
        )
    elif kind == "zeros":  # exact zeros and log-spread positives (some tiles all zero)
        f = (np.abs(rng.standard_normal(N)) * 2.0 ** rng.uniform(-12, 2, N)).astype(
            np.float32
        )
        f[rng.random(N) < 0.7] = 0.0
        f.reshape(THREADS, -1)[rng.choice(THREADS, 60, replace=False)] = 0.0
    elif kind == "step":
        f = (np.arange(N) % 1000).astype(np.float32)
    elif kind == "nan":
        f = rng.standard_normal(N).astype(np.float32)
        f[rng.choice(N, 40, replace=False)] = np.nan
        f[rng.choice(N, 40, replace=False)] = np.inf
    else:
        raise ValueError(kind)
    keys = okey(f.view(np.int32)).reshape(THREADS, n)
    nvalid = N if nvalid is None else nvalid
    if balanced:
        # a merge: thread t holds candidates [t nvalid / 512, (t + 1) nvalid / 512)
        t = np.arange(THREADS)
        cnt = ((t + 1) * nvalid >> 9) - (t * nvalid >> 9)
        oks = np.arange(n)[None, :] < cnt[:, None]
        assert oks.sum() == nvalid
    else:
        oks = (np.arange(N) < nvalid).reshape(THREADS, n)
    topk = min(topk, nvalid)
    flags, slots, passes = radix_select(keys, oks, topk)
    got = np.flatnonzero(flags.reshape(-1))
    want = reference(keys, oks, topk)
    assert np.array_equal(got, want), (kind, n, nvalid, len(got), len(want))
    assert np.array_equal(slots.reshape(-1)[got], np.arange(len(got)))
    return passes, WINDOW


def main():
    rng = np.random.default_rng(0)
    kinds = [
        "normal",
        "relu",
        "ties",
        "equal",
        "wide",
        "fewbig",
        "step",
        "nan",
        "peaky",
        "zeros",
    ]
    stats = {}
    for kind in kinds:
        for n in (16, 9, 4):
            for nvalid in (
                None,
                THREADS * n - 77,
                600,
                513,
                512,
                700 if n > 1 else None,
                257 * n,  # 257 threads: the second-largest bound
                256 * n + 1,  # ... its last thread holds one item
                256 * n,  # 256 threads: the smallest key
                511 * n + 1,
                32 * 12 * n + 5,
            ):
                if nvalid is not None and (nvalid > THREADS * n or nvalid < 512):
                    continue
                for _ in range(6):
                    p, w = one(rng, n, kind, nvalid)
                    what = "full" if nvalid is None else "part"
                    stats.setdefault((kind, what), []).append((p, w))
        # merges: 2 .. 9 segments' candidates, the last segment's 1 .. 512
        for nseg in (2, 3, 4, 8, 9):
            for last in (1, 7, 100, 511, 512):
                for _ in range(3):
                    p, w = one(rng, 9, kind, (nseg - 1) * 512 + last, balanced=True)
                    stats.setdefault((kind, "merge"), []).append((p, w))
    for (kind, what), ps in stats.items():
        print(
            f"{kind:8s} {what:5s} cases {len(ps):3d} passes mean {np.mean([p for p, _ in ps]):.2f} "
            f"max {max(p for p, _ in ps)}  keys above the bound: median {int(np.median([w for _, w in ps]))}"
        )
    print(f"small bins finished by ranks: {MICROS}")
    print("EMU OK")


if __name__ == "__main__":
    main()
