# SPDX-License-Identifier: Apache-2.0
"""Host model of ``qsa_index._radix_select`` (the same steps on numpy arrays), checked
against a sort: the bound from the thread maxima, the MSD radix over ``(m, M]`` from the
first differing bit, the early exits, the tie ranks and the slots.

    python3 test/kernels/qwen38_gfx1250/s7/emu.py        (no GPU, no FlyDSL)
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
FINISH = 32  # a bucket of at most a wave of keys is finished by one wave


def radix_select(keys, oks, topk):
    """keys, oks: [THREADS, n] (int64 ordered keys, bool). Returns (flags, slots, passes)."""
    T, n = keys.shape
    keys = np.where(
        oks, keys, IMIN
    )  # an item that does not exist holds the smallest int32
    nthr = int(oks.any(1).sum())
    tmax = keys.max(1)
    bound, kmax = int(tmax.min()), int(tmax.max())
    # a lower bound with at least topk keys at or above it: the smallest thread maximum when
    # every one of topk threads holds an item, else the smallest key
    m = bound if nthr >= topk else int(np.where(keys == IMIN, IMAX, keys).min())
    dlim = kmax - m  # keys above m have dd = kmax - key in [0, dlim)
    dd = kmax - keys
    assert 0 <= dlim <= M32 and (dd >= 0).all() and (dd <= M32).all()
    thr, need_eq, tie, remain = m, topk, 1, topk
    passes = 0
    if dlim != 0:
        hi = (dlim - 1).bit_length() - 1  # -1 for dlim = 1
        s = min(max(hi - 7, 0), 18)
        base, active = 0, True
        for p in range(5):
            if not active:
                break
            passes += 1
            dgt = (dd >> s) - (base >> s)
            a = (dgt >= 0) & (dgt < 256) & (dd < dlim)
            hist = np.bincount(dgt[a], minlength=256)
            tot = int(hist.sum())
            found = tot >= remain
            run, digit, nrem, bcnt = 0, 0, 0, 0
            for b in range(256):  # bin 0 holds the largest keys
                if run < remain <= run + hist[b]:
                    digit, nrem, bcnt = b, remain - run, int(hist[b])
                run += int(hist[b])
            if found:
                nbase = base + (digit << s)
                exact = bcnt == nrem
                edge = nbase + min(1 << s, dlim - nbase)
                thr = kmax - edge + 1 if exact else kmax - nbase
                need_eq, tie = nrem, 0 if exact else 1
                active = (not exact) and s != 0
                if p == 0 and active and bcnt <= FINISH:
                    # one wave finishes a small bucket: the nrem-th smallest dd, bit by bit
                    rel = dd[a & (dgt == digit)] - nbase
                    assert (
                        len(rel) == bcnt and (rel >= 0).all() and (rel < 1 << s).all()
                    )
                    res = 0
                    for b in range(s - 1, -1, -1):
                        cand = res | (1 << b)
                        if int((rel < cand).sum()) < nrem:
                            res = cand
                    cgt, ceq = int((rel < res).sum()), int((rel == res).sum())
                    thr, need_eq = kmax - (nbase + res), nrem - cgt
                    assert 0 < need_eq <= ceq
                    tie, active = int(ceq > need_eq), False
                base, remain, s = nbase, nrem, max(s - 8, 0)
            else:
                assert base == 0 or s == 24, "a bucket that held the keys lost them"
                more = s != 24 and dlim > WIN
                thr, need_eq, tie = m, remain - tot, 1
                active, base, remain, s = more, WIN, remain - tot, 24
        assert not active
    mask = keys >= thr
    if tie:
        eq = keys == thr
        rank = np.cumsum(eq.reshape(-1)).reshape(T, n) - eq  # exclusive, scan order
        mask = mask & (~eq | (rank < need_eq))
    flags = mask
    slots = (np.cumsum(flags.reshape(-1)) - flags.reshape(-1)).reshape(T, n)
    return flags, slots, passes


def reference(keys, oks, topk):
    k = keys.reshape(-1)
    idx = np.flatnonzero(oks.reshape(-1))
    order = idx[np.argsort(-k[idx], kind="stable")]
    return np.sort(order[:topk])


def one(rng, n, kind, nvalid=None, topk=512):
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
    oks = (np.arange(N) < nvalid).reshape(THREADS, n)
    topk = min(topk, nvalid)
    flags, slots, passes = radix_select(keys, oks, topk)
    got = np.flatnonzero(flags.reshape(-1))
    want = reference(keys, oks, topk)
    assert np.array_equal(got, want), (kind, n, nvalid, len(got), len(want))
    assert np.array_equal(slots.reshape(-1)[got], np.arange(len(got)))
    return passes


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
            ):
                if nvalid is not None and nvalid > THREADS * n:
                    continue
                for _ in range(6):
                    p = one(rng, n, kind, nvalid)
                    stats.setdefault(
                        (kind, "full" if nvalid is None else "part"), []
                    ).append(p)
    for (kind, what), ps in stats.items():
        print(
            f"{kind:8s} {what} cases {len(ps):3d} passes mean {np.mean(ps):.2f} max {max(ps)}"
        )
    print("EMU OK")


if __name__ == "__main__":
    main()
