# SPDX-License-Identifier: Apache-2.0
"""Latency of an HC mixer site inside CUDA graph replays (the S1 timing harness).

The launch is ``kernels.build_chain``: mixer "a" (global source) -> a stand-in block
(polls the mixer's output, waits ``delay_ticks`` clock ticks, then ``combine_rows`` on
160 CTAs publishes ``h1`` / ``h1ssq``) -> mixer "m". Thread 0 of every CTA stamps the
100 MHz clock at the points of ``stages/mix.py`` (``TL_*``). Reported for mixer "m",
in us after the LAST combine store of the block (the stream's departure), for the
first and the last CTA to reach the point:

    arr   a down task's poll of the stream (and its partials) has returned
    hn    ... it has its normed branch in LDS (reduce of the partials, norm)
    mm    ... its WMMAs are done
    part  ... it has published its partial (wave reduce, put)
    darr  an up task's poll of the partials has returned (hand-off)
    tt    ... it has tt in LDS (sum over the branches, SiLU)
    x     ... it has published mixx (up GEMM, gates, mean): the last one = the site

and for mixer "a" the same points in us after the launch's first CTA entered (its
weights are requested at entry: no lead at all, and the launch's entry is in it).

Weights cold: every replay reads another copy of both sites' weights (``copies``
x 26.4 MB, far more than the 192 MB L2 between two uses of a copy).

    python3 -m s1.bench [--S 4] [--replays 32] [--copies 16] [--probe] [name=value ...]
"""

import argparse
import json
import sys

import torch

from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import TL_ENTER
from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import mix as MX

from . import host as H
from . import kernels as K
from . import ref as R

TICK_US = 1e6 / 99_850_197  # the device clock
POINTS = ("arr", "hn", "mm", "part", "darr", "tt", "x")  # stages.mix TL_*
UP_POINTS = ("darr", "tt", "x")  # stamped by the up tasks (the others: down tasks)
SLOTS = {
    "a": (LY.P_HCA_NORM, LY.P_HCA_DOWN, LY.P_HCA_UP, LY.P_HCA_INJ),
    "m": (LY.P_HCM_NORM, LY.P_HCM_DOWN, LY.P_HCM_UP, LY.P_HCM_INJ),
}
NAMES = ("norm", "down", "up", "inj")


def _ctas(tasks, base):
    return torch.tensor(
        [LY.task_cta(int(k), base, "die") for k in tasks], dtype=torch.long
    )


def measure(S=4, replays=32, copies=16, seed=0, check=True, **cfg):
    """Replay the chain ``replays`` times -> dict of medians (us) and the spread of the
    site latency. ``cfg``: ``kernels.build_chain`` options (base_a, base_m, tile_base,
    delay_ticks, ends)."""
    cfg = {k: bool(v) if k == "ends" else v for k, v in cfg.items()}
    g = MX.mix_geom(S, True)
    if not cfg.get("ends") and not (cfg.get("pts", -1) >> MX.TL_X) & 1:
        cfg["pts"] = cfg["pts"] | (1 << MX.TL_X)  # the site's end is always stamped
    base_a, base_m, tile_base = (
        cfg.get("base_a", 0),
        cfg.get("base_m", 0),
        cfg.get("tile_base", 0),
    )
    wa, wm = R.random_site(51), R.random_site(52)
    host = H.MixHost(S, {"a": wa, "m": wm}, "global", stamps=True)
    launch = K.build_chain(S, **cfg)
    h, y, _ = host.streams(53 + seed)
    host.y.copy_(y.float())
    host.publish_streams(h, None, "a")
    host.run(launch)
    assert host.error_words() == [0, 0, 0]
    x_eager = host.read_mix("m")["x"].clone()
    host.next_step()
    # the pool of weight copies (copy 0 = the host's own)
    pool = [
        {
            s: {
                n: host.sites[s][n] if i == 0 else host.sites[s][n].clone()
                for n in NAMES
            }
            for s in SLOTS
        }
        for i in range(copies)
    ]
    graph = host.capture(launch)
    sets = {
        "a": (_ctas(range(g.D), base_a), _ctas(range(g.D, g.TASKS), base_a), MX.TL_MIX),
        "m": (_ctas(range(g.D), base_m), _ctas(range(g.D, g.TASKS), base_m), K.TL_M),
    }
    blk = _ctas(range(K.OUT_TILES), tile_base)
    rows = []
    for r in range(replays):
        cp = pool[r % copies]
        for s, sl in SLOTS.items():
            for n, slot in zip(NAMES, sl):
                host.ptab[K.LAYER * LY.N_PTR + slot] = cp[s][n].data_ptr()
        torch.cuda.synchronize()
        graph.replay()
        torch.cuda.synchronize()
        tl = host.timeline.cpu().double() * TICK_US
        t0 = float(tl[:, TL_ENTER].min())
        row = {"enter_spread": float(tl[:, TL_ENTER].max()) - t0}
        row["go"] = float(tl[blk, K.TL_GO].max()) - t0
        t_blk = float(tl[blk, K.TL_BLOCK].max())
        row["combine"] = t_blk - float(tl[blk, K.TL_GO].max())
        for site, (dn, up, tl0) in sets.items():
            ref_t = t0 if site == "a" else t_blk
            for pt, name in enumerate(POINTS):
                ctas = up if name in UP_POINTS else dn
                v = tl[ctas, tl0 + pt]
                ok = bool((v > 0).all())
                row[f"{site}.{name}"] = float(v.max()) - ref_t if ok else float("nan")
                row[f"{site}.{name}0"] = float(v.min()) - ref_t if ok else float("nan")
        rows.append(row)
    assert host.error_words() == [0, 0, 0]
    if check:
        host.back = 1
        assert torch.equal(host.read_mix("m")["x"], x_eager), (
            "a replay's mixx differs from the eager launch's"
        )
    out = {"S": S, "copies": copies, **cfg}
    skip = min(4, replays // 4)  # the first replays warm the code path
    for k in rows[0]:
        out[k] = float(torch.tensor([rw[k] for rw in rows[skip:]]).nanmedian())
    lat = torch.tensor([rw["m.x"] for rw in rows[skip:]])
    out["m.x_p10"], out["m.x_p90"] = float(lat.quantile(0.1)), float(lat.quantile(0.9))
    out["m.x_min"], out["m.x_max"] = float(lat.min()), float(lat.max())
    return out


def fmt(out):
    cfg = " ".join(
        f"{k}={out[k]}"
        for k in out
        if "." not in k and k not in ("enter_spread", "go", "combine")
    )

    def pts(site):
        return " ".join(
            f"{p}={out[f'{site}.{p}0']:.2f}/{out[f'{site}.{p}']:.2f}"
            for p in POINTS
            if out[f"{site}.{p}"] == out[f"{site}.{p}"]
        )

    return (
        f"[{cfg}]\n    m (us after the stream left; first/last CTA): {pts('m')}\n"
        f"      site p10/p50/p90 = {out['m.x_p10']:.2f}/{out['m.x']:.2f}/{out['m.x_p90']:.2f} us "
        f"(min {out['m.x_min']:.2f}, max {out['m.x_max']:.2f})\n"
        f"    a (us after launch entry): {pts('a')}\n"
        f"      block: go={out['go']:.2f} combine={out['combine']:.2f} entry spread={out['enter_spread']:.2f}"
    )


def _probe_host():
    host = H.MixHost(4, {"a": R.random_site(1)}, "global")
    out = torch.zeros(LY.GRID, K.PROBE_WAVES, dtype=torch.int32, device=host.dev)
    mask_t = torch.zeros(4, dtype=torch.int32, device=host.dev)
    host.set_ptr(host.n_layers, LY.G_TEST0, out)
    host.set_ptr(host.n_layers, LY.G_TEST1, mask_t)
    return host, out, mask_t


def _probe_run(host, out, mask_t, launch, mask, before=None):
    """Mean us (over the CTAs and the mask's waves) of the probe's timed section."""
    mask_t[0] = mask
    if before is not None:
        before(None)
    host.run(launch)
    host.next_step()
    graph = host.capture(
        launch, before=None if before is None else (lambda: before(host.tag_dev()))
    )
    waves = [w for w in range(K.PROBE_WAVES) if (mask >> w) & 1]
    vals = []
    for _ in range(5):
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        vals.append(out[:, waves].double().mean().item() * TICK_US)
    return sum(vals[1:]) / len(vals[1:])


# (op, how many) of ``kernels.build_op_probe``
OP_RUNS = (
    [("wmma", 8), ("wmma", 24), ("mma", 5), ("mma", 10), ("mma", 20)]
    + [("barrier", 4), ("barrier", 12), ("lds", 8), ("lds", 24)]
    + [("poll1", n) for n in (1, 2, 4, 8, 12, 16, 24)]
    + [("poll2", n) for n in (1, 3, 5, 10, 16)]
    + [("load", n) for n in (1, 4, 8, 16)]
)


def probes(iters=2000):
    """What a wave's operations cost, with 1 and with all 16 waves of every CTA
    running them: a fixed ALU loop, and ``kernels.build_op_probe``."""
    host, out, mask_t = _probe_host()
    for mask in (0x0001, 0xFFFF):
        us = _probe_run(host, out, mask_t, K.build_simd_probe(iters), mask)
        print(
            f"PROBE alu  mask {mask:#06x}: {us:7.2f} us a wave for {iters} loop iterations",
            flush=True,
        )
    h, _, _ = host.streams(5)

    def publish(tag):
        host.publish(K.LAYER - 1, "h2", h, tag=tag)

    for op, n in OP_RUNS:
        # the GEMM probes also with 4 and 8 waves (adjacent, and every 4th / 2nd)
        masks = (0x0001, 0xFFFF)
        if op in ("wmma", "mma"):
            masks = (0x0001, 0x000F, 0x1111, 0x00FF, 0x5555, 0xFFFF)
        res = []
        for mask in masks:
            try:
                us = _probe_run(
                    host, out, mask_t, K.build_op_probe(op, n), mask, publish
                )
                res.append(f"{mask:#06x}: {us:6.3f} us ({1e3 * us / n:5.1f} ns each)")
            except Exception as e:  # noqa: BLE001
                res.append(f"{mask:#06x}: FAIL {type(e).__name__}: {str(e)[:120]}")
        print(f"PROBE {op:7s} x {n:2d} (wave mask: us): " + "; ".join(res), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, default=4)
    ap.add_argument("--replays", type=int, default=32)
    ap.add_argument("--copies", type=int, default=16)
    ap.add_argument("--json")
    ap.add_argument(
        "--probe", action="store_true", help="run the wave-cost probes first"
    )
    ap.add_argument(
        "cfg",
        nargs="*",
        help="name=value options of kernels.build_chain; ';' separates runs",
    )
    a = ap.parse_args(argv)
    if a.probe:
        try:
            probes()
        except Exception as e:  # noqa: BLE001
            print(f"PROBE_FAIL {type(e).__name__}: {str(e)[:300]}", flush=True)
    runs, cur = [], {}
    for tok in a.cfg:
        if tok == ";":
            runs.append(cur)
            cur = {}
            continue
        k, v = tok.split("=")
        cur[k] = int(v, 0)
    runs.append(cur)
    for cfg in runs:
        kw = dict(cfg)
        S = kw.pop("S", a.S)
        copies = kw.pop("copies", a.copies)
        replays = kw.pop("replays", a.replays)
        try:
            out = measure(S, replays, copies, **kw)
        except Exception as e:  # noqa: BLE001
            print(f"BENCH_FAIL {cfg}: {type(e).__name__}: {str(e)[:300]}", flush=True)
            continue
        print("BENCH " + fmt(out), flush=True)
        if a.json:
            with open(a.json, "a") as f:
                f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    sys.exit(main())
