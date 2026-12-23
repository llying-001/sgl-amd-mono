# SPDX-License-Identifier: Apache-2.0
"""The MoE block in one launch, router -> gate/up -> down as ``kernel.py`` chains them, so that the down stage gets
the weights gate/up issued for it (``moe_down.brings_tasks`` / ``whole_tiles``; ``stage_down`` alone issues its
own). x is published inside the launch 3 us after entry (``s4/shim.feed_x``); ``h1`` and the gate are the host's.

``case``: x with router weights that give every row chosen experts, so that a test sets the number of route slots
(> 102 slots: gate/up runs a second round)."""

import torch
from s4 import shim as s4shim
from s5 import checks, reference, shim

from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import StageHost, build_stage_kernel
from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import moe_down as md
from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import moe_gu, moe_route

TICK_US = 1e6 / 99.85e6
FED, GU_DONE = 15, 6  # ``c.s4_stamp`` points


def build(S, ahead=True, tap=True, stamps=False):
    """The launcher. ``ahead`` False: gate/up issues no down weights on shared slots."""

    def body(c):
        if stamps:
            c.s4_stamps = c.gptr(s4shim.G_STAMPS)
            c.s4_stamp = s4shim._stamp
        saved = md.brings_tasks
        if not ahead:
            md.brings_tasks = lambda S: False
        try:
            s4shim.feed_x(c, s4shim.FEED_TICKS)
            for stage, args, kw in (
                (moe_route.stage_router, (0, 0), {}),
                (moe_gu.stage_gate_up, (0,), {}),
                (md.stage_down, (0, ("mb", c.mb(0, "h1")), True), {"tap": tap}),
            ):
                stage(c, *args, **kw)
                c.barrier()
                c.fresh()
        finally:
            md.brings_tasks = saved

    name = f"s5block_a{int(ahead)}_t{int(tap)}"
    return build_stage_kernel(shim.key(S), body, name=name, stop=False, stamps=stamps)


def case(weights, S, ns, seed=0):
    """(x, router weights, ids [S, 11], w [S, 11], h1, m.injp image) of a step with ``ns`` route slots."""
    g = torch.Generator().manual_seed(1000 * S + ns + seed)
    n = ns - 1
    assert 10 <= n <= 10 * S
    pool = torch.randperm(512, generator=g)[:n]
    x = (torch.randn(S, reference.HIDDEN, generator=g) * 1.5).to(torch.bfloat16)
    logits = torch.full((S, 512), -6.0)
    for t in range(S):
        own = pool[(torch.arange(10) + t * n // S) % n]
        logits[t, own] = 4.0 - 0.5 * torch.randperm(10, generator=g).float()
    router = (torch.linalg.pinv(x.double()) @ logits.double()).T.to(torch.bfloat16)
    ids, w = reference.route_host({**weights, "router": router}, x)
    got = len(set(ids.reshape(-1).tolist()))
    assert got == ns, f"{got} route slots, not {ns}"
    h1 = (torch.randn(S, md.HC_DIM, generator=g) * 2.0).to(torch.bfloat16)
    gate = 2.0 * torch.rand(S, md.HC, generator=g)
    return x, router, ids, w, h1, checks.injp_image(gate, seed)


class Block:
    """The buffers of the launch for S rows; ``set_case`` / ``run`` / ``read``."""

    def __init__(self, S, weights):
        self.S = S
        self.h = h = StageHost(shim.key(S), deadline_s=5.0, stamps=True)
        self.dev, self.F = h.dev, weights
        g = h.n_layers
        for slot, k in (
            (LY.P_GU, "w13"),
            (LY.P_GU_S, "w13_scale"),
            (LY.P_DN, "w2"),
            (LY.P_DN_S, "w2_scale"),
            (moe_route.P_SGATE, "shared_gate"),
        ):
            h.set_ptr(0, slot, weights[k].to(self.dev).contiguous())
        self.router = torch.zeros(
            512, reference.HIDDEN, dtype=torch.bfloat16, device=self.dev
        )
        self.x = torch.zeros(S, 1280, dtype=torch.int32, device=self.dev)
        self.stamps = torch.zeros(256, 32, dtype=torch.int64, device=self.dev)
        self.hout_ssq = torch.zeros(S, md.HC, md.NPART, device=self.dev)
        h.set_ptr(0, LY.P_ROUTER, self.router)
        h.set_ptr(g, s4shim.G_X, self.x)
        h.set_ptr(g, s4shim.G_STAMPS, self.stamps)
        h.set_ptr(g, LY.G_HOUT_SSQ, self.hout_ssq)
        self.n_out = {
            "mid": S * md.NPAIR * md.MID_DW,
            "dpart": S * md.NPAIR * md.DP_PAIRS,
            "h2": S * md.HC_DIM // 2,
            "h2ssq": S * md.HC * md.NPART,
        }

    def set_case(self, cs):
        x, router, _, _, h1, injp = cs
        self.x.copy_(x.contiguous().view(torch.int32).to(self.dev))
        self.router.copy_(router.to(self.dev))
        self.h.region(0, "h1")[: self.S * md.HC_DIM // 2, 0] = (
            h1.contiguous().view(torch.int32).view(-1).to(self.dev)
        )
        self.h.region(0, "m.injp")[: injp.numel(), 0] = (
            injp.contiguous().view(torch.int32).view(-1).to(self.dev)
        )
        self.n_injp = injp.numel()

    def retag(self):
        """Device ops (graph-capturable): the host's inputs carry the current step's tag."""
        tag = self.h.tag_dev(0)
        self.h.region(0, "h1")[: self.S * md.HC_DIM // 2, 1] = tag
        gate = md.GATE_SLOT * self.S * md.HC
        self.h.region(0, "m.injp")[gate : self.n_injp, 1] = tag

    def clear(self):
        for name, n in self.n_out.items():
            self.h.region(0, name)[:n].zero_()
        self.h.h_out.zero_()
        self.hout_ssq.zero_()
        self.h.timeline.zero_()
        self.stamps.zero_()

    def run(self, launch):
        """One eager launch of a fresh step."""
        self.h.next_step()
        self.clear()
        self.retag()
        self.h.run(launch, 0)
        assert self.h.error_words() == [0, 0, 0], "a wait passed its deadline"

    def read(self, tag=None):
        """{name: raw words} of the outputs, and whether every pair the stages write carries the tag."""
        S, tag = self.S, self.h.tag(0) if tag is None else tag
        out, ok = {}, {}
        for name, n in self.n_out.items():
            r = self.h.region(0, name)[:n].cpu()
            if name == "mid":  # (a record's last pairs are never written)
                r = r.view(-1, md.MID_DW, 2)[:, : md.MID_CODE + md.MID_SCALE]
            out[name], ok[name] = r[..., 0].clone(), bool((r[..., 1] == tag).all())
        out["h_out"] = self.h.h_out.cpu().view(torch.int16)
        out["hout_ssq"] = self.hout_ssq.cpu().view(torch.int32)
        down = out["dpart"].contiguous().view(torch.bfloat16)
        down = down.view(md.SR, md.NPAIR, S, 4 * md.DP_TILE).permute(2, 1, 0, 3)
        return out, ok, down.reshape(S, md.NPAIR, md.HIDDEN)

    def capture(self, launch):
        return self.h.capture(launch, launch_ids=(0,), before=self.retag)

    def times(self):
        """us from the last row of x published: the last CTA out of gate/up, the last and the median CTA done
        with its down tasks, the last CTA with the block's output published."""
        st, tl = self.stamps.cpu().double(), self.h.timeline.cpu().double()
        t0 = st[:, FED].max()

        def us(col, q=1.0):
            return float(torch.quantile(col[col > 0], q) - t0) * TICK_US

        return {
            "gate_up": us(st[:, GU_DONE]),
            "down": us(tl[:, md.TL0 + 3]),
            "down_med": us(tl[:, md.TL0 + 3], 0.5),
            "block": us(tl[:, md.TL0 + 5]),
        }
