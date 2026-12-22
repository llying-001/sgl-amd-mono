# SPDX-License-Identifier: Apache-2.0
"""The test launches of S4's stages (one stage or the MoE front half a launch), on B1's stage harness."""

import functools

from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import moe_gu, moe_route
from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.moe_route import MoeLds, RouteLayout

from . import shim

ROUTER_BASE = 0


def dump_words(case, S):
    """(LDS word offset, words) a case's launch copies out for the host."""
    L = MoeLds(S)
    if case == "router":
        return L.XQ, L.AMX - L.XQ  # the staged E4M3 rows and E8M0 dwords
    return L.RT, RouteLayout(S).words


def _body(case, S, feed=False):
    off, words = dump_words(case, S)

    def router(c):
        moe_route.stage_router(c, 0, ROUTER_BASE)
        shim.dump_lds(c, off, words)

    def route(c):
        moe_route.route(c, 0)
        shim.dump_lds(c, off, words)

    def gu(c):  # gate/up alone: x and the logits come from the host
        moe_route.s4_stamp(c, 0)
        moe_gu.stage_gate_up(c, 0)
        shim.dump_lds(c, off, words)

    def front(c):  # router -> route -> gate/up, as a layer runs them
        moe_route.s4_stamp(c, 0)
        if feed:  # x arrives in the launch (timing), not from the host
            shim.feed_x(c, shim.FEED_TICKS)
        moe_gu.gu_early(c, 0)
        moe_route.stage_router(c, 0, ROUTER_BASE)
        moe_gu.stage_gate_up(c, 0)
        shim.dump_lds(c, off, words)

    return {"router": router, "route": route, "gu": gu, "front": front}[case]


def variant(**opts):
    """A hashable set of build options (``c.s4_opts``): ``gu_early`` (the shared expert before the
    routing), ``gu_window`` (K chunks in flight a wave), ``gu_waves`` (pair -> wave map), ``gu_cm`` (the
    weight loads' cache policy), ``route_hops``, and the timing experiments ``gu_dry`` / ``gu_nowmma``."""
    return tuple(sorted(opts.items()))


def vname(var):
    return "".join(f"_{k.replace('gu_', '')}{v}" for k, v in var)


@functools.cache
def build(case, S, stamps=False, var=()):
    """``feed=1`` in ``var`` (case "front"): x is published inside the launch (``shim.feed_x``)."""
    name = f"s4{case}" + ("st" if stamps else "") + vname(var).replace("_", "")
    opts = dict(var)
    return shim.build(
        name, S, _body(case, S, bool(opts.get("feed"))), stamps_on=stamps, opts=opts
    )
