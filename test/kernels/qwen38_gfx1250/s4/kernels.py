# SPDX-License-Identifier: Apache-2.0
"""The test launches of S4's stages (one stage or the MoE front half a launch), on B1's stage harness."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import rsrc, uniform
from sgl_amd_mono.common.plan import THREADS, cdiv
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


@flyc.jit
def lists_from_logits(c):
    """The router's hand-off from logits of the host's (region ``logit``: f32 pairs row * 528 + expert): the first
    33 CTAs run the router's own ``put_lists`` on a tile each."""
    S, tid = c.S, c.tid
    if c.bid < moe_route.ROUTER_RG:
        r = rsrc(c.mb(0, "logit"))
        tile = uniform(c.bid)
        for i in range_constexpr(cdiv(16 * S, THREADS)):
            t, e = tid // 16 + i * (THREADS // 16), tid % 16
            at = fx.min(t, fx.Int32(S - 1)) * moe_route.ROUTER_ROWS + tile * 16 + e
            v = bo.buffer_load(r, at * 2, vec_width=1, dtype=T.f32)
            moe_route.put_lists(c, 0, tile, t, e, fx.Float32(v))


def _body(case, S, feed=False):
    off, words = dump_words(case, S)

    def router(c):  # and the staging of x in the CTAs without a router tile
        moe_route.stage_router(c, 0, ROUTER_BASE)
        c.barrier()
        moe_route.route_ids(c, 0)
        c.barrier()
        shim.dump_lds(c, off, words)

    def route(c):
        lists_from_logits(c)
        moe_route.route(c, 0)
        shim.dump_lds(c, off, words)

    def gu(c):  # gate/up alone: x and the logits come from the host
        moe_route.s4_stamp(c, 0)
        lists_from_logits(c)
        moe_gu.stage_gate_up(c, 0)
        c.barrier()
        shim.dump_lds(c, off, words)

    def front(c):  # router -> route -> gate/up, as a layer runs them
        moe_route.s4_stamp(c, 0)
        if feed:  # x arrives in the launch (timing), not from the host
            shim.feed_x(c, shim.FEED_TICKS)
        moe_route.stage_router(c, 0, ROUTER_BASE)
        c.barrier()  # as ``kernel.py`` closes a stage
        moe_gu.stage_gate_up(c, 0)
        c.barrier()
        shim.dump_lds(c, off, words)

    return {"router": router, "route": route, "gu": gu, "front": front}[case]


def variant(**opts):
    """A hashable set of build options of a test launch: ``feed`` (x is published inside the launch)."""
    return tuple(sorted(opts.items()))


def vname(var):
    return "".join(f"_{k}{v}" for k, v in var)


@functools.cache
def build(case, S, stamps=False, var=()):
    """``feed=1`` in ``var`` (case "front"): x is published inside the launch (``shim.feed_x``)."""
    name = f"s4{case}" + ("st" if stamps else "") + vname(var).replace("_", "")
    return shim.build(
        name, S, _body(case, S, bool(dict(var).get("feed"))), stamps_on=stamps
    )
