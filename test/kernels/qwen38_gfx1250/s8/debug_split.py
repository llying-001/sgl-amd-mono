# SPDX-License-Identifier: Apache-2.0
"""Development: run the two stages apart and localize a mismatch.

Arguments: contexts, pad requests, ``kv8`` for FP8 K / V pools.

1. ``stage_qsa_attn`` alone: the published P / (m, l) against the host's;
2. ``stage_qsa_merge`` alone on the host's P / (m, l): og against the chunked reference;
3. both."""

import os
import sys

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)  # run as a script: ``from s8 import ..``


import sys

import torch
from s8 import build as B
from s8 import fixture as F
from s8 import runner as RN


def summarize(name, got, want, coords):
    d = (got.double() - want.double()).abs()
    bad = d > 1e-3 * want.double().abs().clamp(min=1e-3)
    print(
        f"[{name}] n={got.numel()} bitwise={(got == want).float().mean().item():.4f} bad={int(bad.sum())} max_abs={d.max().item():.4g}",
        flush=True,
    )
    if bad.any():
        idx = bad.nonzero()
        for dim, label in enumerate(coords):
            vals, cnt = idx[:, dim].unique(return_counts=True)
            print(
                f"    {label}: "
                + " ".join(f"{int(v)}:{int(c)}" for v, c in zip(vals[:40], cnt[:40])),
                flush=True,
            )
        for i in idx[:6]:
            ii = tuple(int(x) for x in i)
            print(
                f"    at {ii}: got {got[ii].item():.6g} want {want[ii].item():.6g}",
                flush=True,
            )


def main():
    ctx = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "200").split(",")]
    pads = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    kv_fp8 = len(sys.argv) > 3 and sys.argv[3] == "kv8"
    cs = F.make_case(ctx, pads=pads, seed=1, kv_fp8=kv_fp8)
    ref = F.refs(cs)
    P, M, Ls = F.expected_part(cs)
    F.poison_new_slots(cs)
    S = cs.S
    b = RN.Bound(cs)
    h = b.host
    # ---- 1. attn alone
    b.publish()
    tag = h.tag()
    h.run(B.build(cs.R, cs.L, which="attn", kv_fp8=kv_fp8))
    assert h.error_words() == [0, 0, 0], h.error_words()
    words = h.region(0, "part").reshape(-1).cpu()
    gotP, gotML, mltag = F.part_parse(cs, words)
    mlw = mltag == tag
    print(
        "ML pairs written by (row, chunk):",
        mlw.float().mean(dim=(2, 3)).tolist(),
        flush=True,
    )
    used = M > F.NEG / 2
    wP = used[..., None].expand(S, 32, 24, 64)
    summarize(
        "P (used chunks)",
        torch.where(wP, gotP.float(), torch.zeros(())),
        torch.where(wP, P.float(), torch.zeros(())),
        ["row", "chunk", "head", "token"],
    )
    summarize(
        "m",
        torch.where(mlw[..., 0], gotML[..., 0], torch.zeros(())),
        torch.where(mlw[..., 0], M, torch.zeros(())),
        ["row", "chunk", "head"],
    )
    summarize(
        "l",
        torch.where(mlw[..., 1], gotML[..., 1], torch.zeros(())),
        torch.where(mlw[..., 1], Ls, torch.zeros(())),
        ["row", "chunk", "head"],
    )
    print("chunks used (host):", used.any(dim=2).sum(dim=1).tolist(), flush=True)
    h.next_step()
    # ---- 2. merge alone on the host's partials
    b.publish()
    tag = h.tag()
    img = F.part_image(cs, P, M, Ls, tag).to(cs.dev)
    h.region(0, "part").reshape(-1)[: img.numel()] = img
    h.run(B.build(cs.R, cs.L, which="merge", kv_fp8=kv_fp8))
    b.collect()
    print(
        "merge alone: error words",
        h.error_words(),
        "og pairs written",
        float((b.og_tags == tag).float().mean()),
        flush=True,
    )
    og = b.og.view(S, 24, 256).cpu()
    og_ch = ref[2]
    summarize(
        "og merge-only vs chunked", og.float(), og_ch.float(), ["row", "head", "dim"]
    )
    am = b.amax.view(S, 32).cpu()
    want = og.float().abs().view(S, 2, 12, 16, 16).amax(dim=(2, 4)).reshape(S, -1)
    print("amax equal:", bool(torch.equal(am, want)), flush=True)
    h.next_step()
    # ---- 3. both
    tag = b.run(B.build(cs.R, cs.L, kv_fp8=kv_fp8))
    og = b.og.view(S, 24, 256).cpu()
    print(
        "both: og pairs written", float((b.og_tags == tag).float().mean()), flush=True
    )
    summarize("og both vs chunked", og.float(), og_ch.float(), ["row", "head", "dim"])


if __name__ == "__main__":
    main()
