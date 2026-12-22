# SPDX-License-Identifier: Apache-2.0
"""GPU checks of S4's stages against ``ref.py`` (SGLang's routing, aiter's stage-1 kernel).

Each check returns a dict of measurements and a verdict; ``main`` prints them and the pytest files
(``test_stage_moe_route.py`` / ``test_stage_moe_gu.py``) assert on them.
"""

import json
import os

import torch

from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.moe_route import (
    MID_CODE,
    MID_DW,
    MID_PAIR,
    MID_SCALE,
    ROUTER_ROWS,
    TOPK,
    XQ_STRIDE,
    XS_STRIDE,
    MoeLds,
    RouteLayout,
    route_tables_host,
)

from . import kernels, ref, shim

OUT = os.environ.get("S4_OUT", "/s4/out")
_REF = {}


def reference(S, seed=0):
    if (S, seed) not in _REF:
        _REF[(S, seed)] = ref.reference(S, seed)
    return _REF[(S, seed)]


def make_host(S, r, case):
    h = shim.Host(S)
    fx_ = r["fx"]
    h.set_ptr(shim.P_ROUTER, fx_["router"])
    h.set_ptr(shim.P_SGATE, fx_["sgate"])
    h.set_ptr(shim.P_GU, fx_["w13"])
    h.set_ptr(shim.P_GU_S, fx_["s13"])
    _, words = kernels.dump_words(case, S)
    h.dbg = torch.zeros(256, words, dtype=torch.int32, device=h.dev)
    h.set_gptr(shim.G_DBG, h.dbg)
    return h


def write_x(h, x):
    h.write("m.mixx", x.contiguous().view(torch.int32))


def ref_logits_f32(r):
    """SGLang's routing inputs as the ``logit`` region carries them: the BF16 router logits (as f32) and
    the shared gate's logit at column 512."""
    S = r["x"].shape[0]
    lg = torch.zeros(S, ROUTER_ROWS, dtype=torch.float32, device=r["x"].device)
    lg[:, :512] = r["logits_bf16"].float()
    lg[:, 512] = r["sg64"].view(-1).float()
    return lg


def write_logits(h, lg):
    h.write("logit", lg.contiguous().view(torch.int32))


# ------------------------------------------------------------------ router
def check_router(S, seed=0):
    r = reference(S, seed)
    h = make_host(S, r, "router")
    write_x(h, r["x"])
    shim.run(kernels.build("router", S), h)
    vals, cur = h.read("logit", S * ROUTER_ROWS)
    got = vals.view(torch.float32).view(S, ROUTER_ROWS)
    cur = cur.view(S, ROUTER_ROWS)
    ref64 = torch.cat([r["logits64"], r["sg64"].view(S, 1)], 1)
    err = (got[:, :513].double() - ref64).abs()
    scale = ref64.abs().max()
    # what the routing sees: the logits rounded to bf16
    bf_eq = (got[:, :512].to(torch.bfloat16) == r["logits_bf16"]).float().mean().item()
    # staged activations of CTA 0 / 255 against aiter's route-quant kernel
    L = MoeLds(S)
    hq, hs = ref.mx8_quant_host(r["x"])
    stage_ok = True
    for cta in (0, 131, 255):
        d = h.dbg[cta]
        rows = d[: L.NROW * XQ_STRIDE].view(L.NROW, XQ_STRIDE)[:S, : 2560 // 4]
        xq = rows.contiguous().view(torch.uint8).view(S, 2560)
        xs = d[L.XS - L.XQ : L.XS - L.XQ + 20 * XS_STRIDE].view(20, XS_STRIDE)[:, :S]
        xs = (
            xs.contiguous()
            .view(torch.uint8)
            .view(20, S, 4)
            .permute(1, 0, 2)
            .reshape(S, 80)
        )
        stage_ok &= bool(torch.equal(xq, r["codes1"][:, 0])) and bool(
            torch.equal(xs, hs)
        )
    res = {
        "check": "router", "S": S,
        "published": bool(cur[:, :513].all()),
        "max_abs": err.max().item(), "max_rel": (err.max() / scale).item(),
        "bf16_equal_torch_frac": bf_eq,
        "x_codes_scales_bit_identical_aiter": stage_ok,
        "errors": h.errors(),
    }  # fmt: skip
    res["ok"] = (
        res["published"]
        and res["max_rel"] <= 1e-6
        and stage_ok
        and res["errors"] == [0, 0, 0]
    )
    if not res["ok"]:
        res["detail"] = {
            "unpublished_by_tile": (~cur[:, :528]).view(S, 33, 16).sum((0, 2)).tolist(),
            "err_by_tile": [round(v, 6) for v in err[:, :512].reshape(S, 32, 16).amax((0, 2)).tolist()],
            "sg_err": err[:, 512].tolist(),
            "got_head": got[0, :6].tolist(), "ref_head": ref64[0, :6].tolist(),
            "xq_head": h.dbg[0][:4].tolist(), "ref_xq_head": r["codes1"][0, 0, :16].tolist(),
        }  # fmt: skip
    return res


# ------------------------------------------------------------------ routing
def tables_of(h, S, cta=0):
    L = RouteLayout(S)
    d = h.dbg[cta].cpu()
    f = d.view(torch.float32)
    ns = int(d[L.NSV])
    return {
        "ns": ns,
        "shg": f[L.SHG : L.SHG + S].clone(),
        "topi": d[L.TOPI : L.TOPI + 16 * S].view(S, 16).clone(),
        "topw": f[L.TOPW : L.TOPW + 16 * S].view(S, 16).clone(),
        "slot_e": d[L.SLOT_E : L.SLOT_E + ns].clone(),
        "slot_of": d[L.SLOT_OF : L.SLOT_OF + ROUTER_ROWS].clone(),
        "prk": d[L.PRK : L.words]
        .contiguous()
        .view(torch.int8)
        .view(L.NS_MAX, L.PRK_STRIDE)
        .clone(),
    }


def compare_tables(h, S, ids, w):
    """The dumped route tables of every CTA against SGLang's (ids [S, 11], w [S, 11])."""
    L = RouteLayout(S)
    want = route_tables_host(ids[:, :TOPK], w[:, :TOPK], w[:, TOPK])
    wt = {
        "ns": int(want[L.NSV]),
        "topi": want[L.TOPI : L.TOPI + 16 * S].view(S, 16),
        "topw": want.view(torch.float32)[L.TOPW : L.TOPW + 16 * S].view(S, 16),
        "slot_of": want[L.SLOT_OF : L.SLOT_OF + ROUTER_ROWS],
        "prk": want[L.PRK : L.words]
        .contiguous()
        .view(torch.int8)
        .view(L.NS_MAX, L.PRK_STRIDE),
    }
    t = tables_of(h, S, 0)
    d = h.dbg.clone()
    d[:, L.SLOT_E + t["ns"] : L.SLOT_E + ROUTER_ROWS] = 0  # slots >= ns are undefined
    d[:, L.NSV + 1 : L.SHG] = 0  # pad words
    d[:, L.SHG + S : L.TOPI] = 0
    same_all = bool((d == d[0:1]).all())
    res = {
        "ns": t["ns"], "ns_ref": wt["ns"],
        "all_ctas_identical": same_all,
        "ids_equal": bool(torch.equal(t["topi"], wt["topi"])),
        "slot_e_equal": bool(torch.equal(t["slot_e"], want[L.SLOT_E : L.SLOT_E + wt["ns"]])),
        "slot_of_equal": bool(torch.equal(t["slot_of"], wt["slot_of"])),
        "prk_equal": bool(torch.equal(t["prk"], wt["prk"])),
        "w_max_abs": (t["topw"][:, :TOPK] - wt["topw"][:, :TOPK]).abs().max().item(),
        "w_bit_equal": bool(torch.equal(t["topw"][:, :TOPK], wt["topw"][:, :TOPK])),
        "shg_max_abs": (t["topw"][:, TOPK] - wt["topw"][:, TOPK]).abs().max().item(),
        "shg_dup_equal": bool(torch.equal(t["shg"], t["topw"][:, TOPK])),
    }  # fmt: skip
    if not (
        res["ids_equal"]
        and res["slot_e_equal"]
        and res["prk_equal"]
        and res["slot_of_equal"]
    ):
        res["detail"] = {
            "topi": t["topi"][:, :11].tolist(), "topi_ref": wt["topi"][:, :11].tolist(),
            "slot_e": t["slot_e"].tolist()[:64],
            "ctas_differing": int((d != d[0:1]).any(-1).sum()),
        }  # fmt: skip
    res["tables_ok"] = (
        res["ns"] == res["ns_ref"] and same_all and res["ids_equal"] and res["slot_e_equal"]
        and res["slot_of_equal"] and res["prk_equal"] and res["shg_dup_equal"]
        and res["w_max_abs"] <= 2e-7 and res["shg_max_abs"] <= 2e-7
    )  # fmt: skip
    return res


def check_route(S, seed=0, logits=None, tag="route"):
    """``route`` on SGLang's own BF16 logits (or ``logits`` [S, 528] f32, with SGLang's routing of them)."""
    r = reference(S, seed)
    h = make_host(S, r, "route")
    if logits is None:
        lg, ids, w = ref_logits_f32(r), r["ids"], r["w"]
    else:
        lg = logits
        ids, w = ref.sglang_route(
            r["x"], lg[:, :512].to(torch.bfloat16).contiguous(), r["fx"]["sgate"]
        )
        w = w.clone()
        w[:, TOPK] = torch.sigmoid(
            lg[:, 512].double()
        ).float()  # the gate logit we fed, not x's
    write_logits(h, lg)
    shim.run(kernels.build("route", S), h)
    res = {"check": tag, "S": S, **compare_tables(h, S, ids, w), "errors": h.errors()}
    res["ok"] = res["tables_ok"] and res["errors"] == [0, 0, 0]
    return res


def check_route_ties(S, seed=0):
    """Ties: logits drawn from a handful of bf16 values (many equal logits across the top-10 boundary),
    f32 logits that differ below bf16 precision, +-0.0, and negative / positive mixes."""
    r = reference(S, seed)
    gen = torch.Generator().manual_seed(77 + seed)
    out = []
    for name in ("few_values", "sub_bf16", "zeros", "all_equal"):
        lg = ref_logits_f32(r).cpu()
        if name == "few_values":
            vals = torch.tensor([-2.0, -1.5, -0.25, 0.0, 0.125, 0.75, 1.0, 3.5])
            lg[:, :512] = vals[torch.randint(0, 8, (S, 512), generator=gen)]
        elif name == "sub_bf16":
            base = torch.randn(S, 512, generator=gen).to(torch.bfloat16).float()
            base[:, ::3] = base[:, 1::3][:, : base[:, ::3].shape[1]]  # equal pairs
            jit = (
                (torch.rand(S, 512, generator=gen) - 0.5) * base.abs() * 2.0**-11
            )  # below half a bf16 ulp
            lg[:, :512] = base + jit
        elif name == "zeros":
            z = torch.zeros(S, 512)
            z[:, 1::2] = -0.0
            z[:, 5] = 1.0
            z[:, 300] = -1.0
            lg[:, :512] = z
        else:
            lg[:, :512] = 0.3125
        res = check_route(S, seed, lg.to(r["x"].device), tag=f"route_ties_{name}")
        out.append(res)
    return out


# ------------------------------------------------------------------ gate/up
def mid_compare(h, S, r, ids):
    """Every record of ``mid`` against aiter's stage-1 output of the same (row, route)."""
    n = S * MID_PAIR * MID_DW
    vals, cur = h.read("mid", n)
    vals = vals.view(S, MID_PAIR, MID_DW)
    cur = cur.view(S, MID_PAIR, MID_DW)
    codes = (
        vals[:, :, :MID_CODE]
        .contiguous()
        .view(torch.uint8)
        .view(S, MID_PAIR, 4 * MID_CODE)
    )
    sc = vals[:, :, MID_CODE : MID_CODE + MID_SCALE]
    b = torch.arange(MID_SCALE, device=vals.device)
    scales = ((sc >> (8 * (b % 4))) & 0xFF).to(torch.uint8)
    clean = bool(((sc & ~(0xFF << (8 * (b % 4)))) == 0).all())
    rc, rs = r["codes2"][:, :, : 4 * MID_CODE], r["scales2"][:, :, :MID_SCALE]
    # our record rank k is the kernel's rank of expert ids[t, k]; with SGLang's logits the orders agree
    code_bad = codes != rc
    scale_bad = scales != rs
    return {
        "records": S * MID_PAIR,
        "published": bool(cur[:, :, : MID_CODE + MID_SCALE].all()),
        "pad_untouched": bool((~cur[:, :, MID_CODE + MID_SCALE :]).all()),
        "scale_pairs_clean": clean,
        "code_mismatch": int(code_bad.sum()), "codes": codes.numel(),
        "scale_mismatch": int(scale_bad.sum()), "scales": scales.numel(),
        "records_bit_identical": int((~(code_bad.any(-1) | scale_bad.any(-1))).sum()),
    }  # fmt: skip


def mid_detail(h, S, r):
    """Where ``mid`` differs from aiter's stage 1 (for a failing run's log)."""
    n = S * MID_PAIR * MID_DW
    vals, cur = h.read("mid", n)
    vals = vals.view(S, MID_PAIR, MID_DW)
    cur = cur.view(S, MID_PAIR, MID_DW)
    codes = (
        vals[:, :, :MID_CODE]
        .contiguous()
        .view(torch.uint8)
        .view(S, MID_PAIR, 4 * MID_CODE)
    )
    rc = r["codes2"][:, :, : 4 * MID_CODE]
    bad = codes != rc
    sc = vals[:, :, MID_CODE : MID_CODE + MID_SCALE]
    b = torch.arange(MID_SCALE, device=vals.device)
    scales = ((sc >> (8 * (b % 4))) & 0xFF).to(torch.uint8)
    rs = r["scales2"][:, :, :MID_SCALE]
    out = {
        "unpublished_by_record": (~cur[:, :, : MID_CODE + MID_SCALE]).sum(-1).tolist(),
        "code_bad_by_record": bad.sum(-1).tolist(),
        "code_bad_by_block": bad.view(S * MID_PAIR, 20, 32).sum((0, 2)).tolist(),
        "code_bad_by_ch16": bad.view(S * MID_PAIR, 40, 16).sum((0, 1)).tolist(),
        "scale_bad_by_block": (scales != rs).sum((0, 1)).tolist(),
    }
    idx = bad.nonzero()[:6].tolist()
    out["first_bad"] = [
        (t, k, ch, int(codes[t, k, ch]), int(rc[t, k, ch])) for t, k, ch in idx
    ]
    sidx = (scales != rs).nonzero()[:6].tolist()
    out["first_bad_scale"] = [
        (t, k, bb, int(scales[t, k, bb]), int(rs[t, k, bb])) for t, k, bb in sidx
    ]
    # decoded values of the first bad record: are ours close (a numerics issue) or unrelated (a layout bug)?
    if idx:
        t, k, _ = idx[0]
        ours = codes[t, k].view(torch.float8_e4m3fn).float() * torch.exp2(
            scales[t, k].float() - 127
        ).repeat_interleave(32)
        want = rc[t, k].view(torch.float8_e4m3fn).float() * torch.exp2(
            rs[t, k].float() - 127
        ).repeat_interleave(32)
        out["first_bad_record_rel_err"] = float(
            (ours - want).abs().max() / want.abs().max().clamp_min(1e-30)
        )
        out["first_bad_record_head"] = [ours[:6].tolist(), want[:6].tolist()]
    return out


def check_gu(S, seed=0, case="gu", graph=False, var=()):
    """Gate/up (``case`` "gu": x and SGLang's logits from the host; "front": router + route + gate/up from x
    alone) against aiter's stage-1 kernel, eagerly or from a CUDA graph replay."""
    r = reference(S, seed)
    h = make_host(S, r, case)
    launch = kernels.build(case, S, False, var)
    n = S * MID_PAIR * MID_DW

    def inputs():
        write_x(h, r["x"])
        if case == "gu":
            write_logits(h, ref_logits_f32(r))

    inputs()
    if graph:
        g = shim.graph_of(launch, h)
        torch.cuda.synchronize()
        for _ in range(3):
            h.clear("mid", n)
            inputs()
            g.replay()
            torch.cuda.synchronize()
            h.epoch[:1].sub_(1)  # read with the tag the replay used
            part = mid_compare(h, S, r, r["ids"])
            h.epoch[:1].add_(1)
            if not (
                part["published"]
                and part["code_mismatch"] == 0
                and part["scale_mismatch"] == 0
            ):
                break
        res = part
    else:
        shim.run(launch, h)
        res = mid_compare(h, S, r, r["ids"])
    tab = compare_tables(h, S, r["ids"], r["w"])
    if res["code_mismatch"] or res["scale_mismatch"] or not res["published"]:
        res["detail"] = mid_detail(h, S, r)
    res = {"check": case + kernels.vname(var) + ("_graph" if graph else ""), "S": S, **res,
           **{k: tab[k] for k in ("ns", "ids_equal", "tables_ok", "w_max_abs")}, "errors": h.errors()}  # fmt: skip
    res["ok"] = (
        res["published"] and res["pad_untouched"] and res["scale_pairs_clean"] and res["code_mismatch"] == 0
        and res["scale_mismatch"] == 0 and res["errors"] == [0, 0, 0] and res["ids_equal"]
        and (case != "gu" or res["tables_ok"])
    )  # fmt: skip
    return res


# ------------------------------------------------------------------ timing
# timeline points (lane 0 of a wave of every CTA stores the clock): name -> stamp index
POINTS = (
    ("entry", 0), ("rloads", 7), ("x_staged", 1), ("logits_put", 2), ("route_clr", 8), ("x_fed", 15), ("logits_in", 9), ("rt_poll", 13), ("rt_in", 14),
    ("topk", 3), ("route", 4), ("gu_loop", 5), ("chain0", 10), ("chain1", 11), ("task_done", 12), ("gu_done", 6),
)  # fmt: skip
TASK_BYTES = (
    2 * 20 * 1024 + 20 * 128
)  # a wave's super-row task: two tiles x 20 chunks + the scale dwords


_FLUSH = {}


def flush_l2(dev):
    """Touch 768 MB (the L2 holds 192 MB): the weights a previous replay read are no longer cached, as in
    a real step, where every layer streams other experts."""
    if dev not in _FLUSH:
        _FLUSH[dev] = torch.zeros(192 * 1024 * 1024, dtype=torch.int32, device=dev)
    _FLUSH[dev].add_(1)


def check_time(S, seed=0, case="front", reps=24, var=(), mode="flush", save=True):
    """Stage latency inside a CUDA graph replay, from in-kernel clock stamps (``POINTS``; per point the
    median over replays of [the slowest CTA, the median CTA], in microseconds) and the host's time a replay.
    ``chain0`` / ``chain1`` bracket a wave's weight stream.

    With ``feed=1`` in ``var`` (case "front") x is published inside the launch 3 us after entry, when the
    stages' first weights have arrived, as in a real launch; the times then count from that publish
    (``x_fed``). Otherwise x (and for case "gu" the logits) are in the mailbox before the launch and the
    times count from the first CTA's entry.

    ``mode``: "flush" (default) evicts the L2 before every replay, so the expert weights come from HBM as
    in a real step; "noflush" replays back to back (the 60-110 MB of weights stay in the 192 MB L2)."""
    r = reference(S, seed)
    h = make_host(S, r, case)
    launch = kernels.build(case, S, True, var)
    lg = ref_logits_f32(r)
    dev = r["x"].device
    feed = bool(dict(var).get("feed"))
    if feed:
        h.xw = r["x"].contiguous().view(torch.int32).clone()
        h.set_gptr(shim.G_X, h.xw)

    def inputs():  # a fresh tag every replay: nothing a previous replay published is current
        if not feed:
            write_x(h, r["x"])
        if case == "gu":
            write_logits(h, lg)

    inputs()
    g = shim.graph_of(launch, h)
    ev0, ev1 = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    host_us, raw = [], []
    for _ in range(reps):
        h.stamps.zero_()
        inputs()
        if mode != "noflush":
            flush_l2(dev)
        torch.cuda.synchronize()
        ev0.record()
        g.replay()
        ev1.record()
        torch.cuda.synchronize()
        host_us.append(ev0.elapsed_time(ev1) * 1e3)
        raw.append(h.stamps.cpu().clone())
    st = torch.stack(raw).double()  # [reps, CTA, STAMPS] clock ticks (0: not stamped)
    ref_pt = st[:, :, 15].amax(1) if feed else st[:, :, 0].amin(1)
    us = (st - ref_pt.view(-1, 1, 1)) / 99.85
    us[st == 0] = float("nan")
    ns = tables_of(h, S)["ns"]
    mb = ns * 40 * TASK_BYTES / 1e6
    name = f"time_{case}{kernels.vname(var)}" + ("" if mode == "flush" else "_" + mode)
    res = {"check": name, "S": S, "ns": ns, "expert_MB": round(mb, 2)}
    for pname, i in POINTS:
        col = us[:, :, i]
        if torch.isnan(col).all():
            continue
        worst = torch.nan_to_num(col, nan=-1e9).amax(1).median().item()
        mid = col.nanmedian(1).values.median().item()
        res[pname] = [round(worst, 2), round(mid, 2)]
    if "chain0" in res and "chain1" in res:
        dur = (us[:, :, 11] - us[:, :, 10]).nanmedian(1).values.median().item()
        res["wave_GB_s"] = round(
            TASK_BYTES / 1e3 / dur, 1
        )  # a wave's stream rate (median CTA)
        span = torch.nan_to_num(us[:, :, 11], nan=-1e9).amax(1) - torch.nan_to_num(
            us[:, :, 10], nan=1e9
        ).amin(1)
        res["stream_TB_s"] = round(
            mb / span.median().item(), 2
        )  # all expert bytes / (last end - first start)
    res["host_replay_us"] = round(sorted(host_us)[len(host_us) // 2], 2)
    res["errors"] = h.errors()
    res["ok"] = res["errors"] == [0, 0, 0]
    if save:
        torch.save({"us": us.float(), "res": res}, f"{OUT}/stamps_{name}_S{S}.pt")
    return res


V = kernels.variant
EARLY = V(gu_early=1)
FEED = V(feed=1)
# timing variants of a sweep (front half, x fed in the launch): what moves the latency
SWEEP = (
    V(feed=1, x_after=0), V(feed=1, route_hops=1), V(feed=1, route_hops=1, x_after=0), V(feed=1, gu_early=1),
    V(feed=1, gu_dry=1),
)  # fmt: skip


def launches():
    """(case, stamps, variant) of every gate/up launch the plan builds (for the CPU precompile)."""
    out = []
    for case in ("gu", "front"):
        for var in ((), EARLY, V(route_hops=1)):
            out.append((case, False, var))
    out += [("front", True, var) for var in ((), FEED) + SWEEP]
    out += [("gu", True, ())]
    return out


CHECKS = {
    "router": lambda S: [check_router(S)],
    "route": lambda S: [check_route(S)],
    "ties": lambda S: check_route_ties(S),
    "gu": lambda S: [check_gu(S)],
    "front": lambda S: [check_gu(S, case="front")],
    "gu_graph": lambda S: [check_gu(S, graph=True)],
    "front_graph": lambda S: [check_gu(S, case="front", graph=True)],
    "gu_early": lambda S: [check_gu(S, var=EARLY), check_gu(S, var=EARLY, graph=True)],
    "front_early": lambda S: [
        check_gu(S, case="front", var=EARLY),
        check_gu(S, case="front", var=EARLY, graph=True),
    ],
    "hops1": lambda S: [
        check_gu(S, var=V(route_hops=1)),
        check_gu(S, case="front", var=V(route_hops=1)),
    ],
    "time": lambda S: [
        check_time(S, case="front", var=FEED),
        check_time(S, case="front", var=FEED, mode="noflush"),
        check_time(S, case="front"),
        check_time(S, case="gu"),
    ],
    "sweep": lambda S: [check_time(S, case="front", var=var) for var in SWEEP],
}
# the order of a full run: what the others build on first, the variants last
PLAN = ("router", "route", "ties", "gu", "front", "gu_graph", "front_graph", "gu_early", "front_early", "hops1",
        "time", "sweep")  # fmt: skip


def run_checks(S, names):
    import traceback

    bad = 0
    for name in names:
        try:
            results = CHECKS[name](S)
        except Exception:  # noqa: BLE001  (a failing check must not hide the others of a GPU run)
            print(
                f"[FAIL] {json.dumps({'check': name, 'S': S, 'exception': traceback.format_exc()[-1500:]})}",
                flush=True,
            )
            bad += 1
            continue
        for res in results:
            print(("[PASS] " if res["ok"] else "[FAIL] ") + json.dumps(res), flush=True)
            bad += 0 if res["ok"] else 1
    return bad


def main(S, names):
    """The named checks for ``S`` first; then, unless S4_ONLY=1, the rest of the full plan for S = 4 and 8
    (a GPU slot on this node is scarce: one run does everything)."""
    bad = run_checks(S, names)
    if os.environ.get("S4_ONLY", "0") != "1":
        for s_ in (4, 8):
            bad += run_checks(s_, [n for n in PLAN if not (s_ == S and n in names)])
    return 1 if bad else 0
