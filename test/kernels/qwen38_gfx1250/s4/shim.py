# SPDX-License-Identifier: Apache-2.0
"""S4's test glue on B1's stage harness (``gfx1250/harness.py``): a launch that runs S4 stage bodies with
the tuning knobs (``c.s4_opts``) and the per-wave timeline hook (``c.s4_stamp``) a test asks for, a host
object with the raw pair access the checks use, CUDA graphs of several launches, and a dump of LDS words.

Test buffers sit in the pointer table's global row: ``G_TEST0`` the timeline ([256][32] int64: lane 0 of
a chosen wave of every CTA stores the clock), ``G_TEST1`` the LDS dump.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import clock, rsrc
from sgl_amd_mono.common.plan import BLOCKS, THREADS
from sgl_amd_mono.qwen38_flash_next.gfx1250 import harness
from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
from sgl_amd_mono.qwen38_flash_next.gfx1250.config import MonoBuild
from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.moe_route import P_SGATE

WAVE = 32
P_ROUTER, P_GU, P_GU_S = LY.P_ROUTER, LY.P_GU, LY.P_GU_S
G_STAMPS, G_DBG, G_X = LY.G_TEST0, LY.G_TEST1, LY.G_TEST2
FEED_BID0 = 200  # the CTAs that feed x in a timing launch: one a row
FEED_TICKS = 300  # ... this many clock ticks (10 ns) after they entered
STAMPS = 32  # int64 clock stamps a CTA
__all__ = [
    "P_GU",
    "P_GU_S",
    "P_ROUTER",
    "P_SGATE",
    "Host",
    "build",
    "compile_only",
    "dump_lds",
    "graph_of",
    "run",
]


def key_of(S):
    """A one-layer launch of S rows = S / 4 requests x 4 verify tokens."""
    assert S % 4 == 0, S
    return MonoBuild(plan="gdn", nreq=S // 4, ntok=4)


@flyc.jit
def _stamp(c, i: int, wave: int):
    tid = c.tid
    r = rsrc(c.s4_stamps + fx.Int64(c.bid) * (STAMPS * 8))
    if tid == wave * WAVE:
        now = clock()
        bo.buffer_store(fx.Int32(now), r, 2 * i)
        bo.buffer_store(fx.Int32(now >> 32), r, 2 * i + 1)


@flyc.jit
def dump_lds(c, off, words):
    """Test only: every CTA copies its LDS words [off, off + words) to the debug buffer [CTA][words]."""
    tid, xi = c.tid, c.xi
    r = rsrc(c.gptr(G_DBG) + fx.Int64(c.bid) * (words * 4))
    for i in range_constexpr(-(-words // THREADS)):
        v = tid + THREADS * i
        if v < words:
            bo.buffer_store(fx.ptr_load(xi + (off + v)), r, v)


@flyc.jit
def feed_x(c, ticks: int):
    """Timing launches only: CTA ``FEED_BID0 + t`` publishes row t of x (its pair words, int32 [S][1280]
    at ``G_X``) into layer 0's ``m.mixx`` ``ticks`` clock ticks after it entered, so the stages under test
    see their input arrive while their weights are already in flight, as in a real launch. Stamps point 15."""
    S, tid, bid = c.S, c.tid, c.bid
    row = bid - FEED_BID0
    if (row >= 0) & (row < S):
        t0 = clock()
        while (clock() - t0) < ticks:
            rocdl.s_sleep(8)
        src = rsrc(c.gptr(G_X) + fx.Int64(row) * (1280 * 4))
        mixx = c.mb(0, "m.mixx")
        for i in range_constexpr(3):
            v = tid + THREADS * i
            if v < 1280:
                w = fx.Int32(bo.buffer_load(src, v, vec_width=1, dtype=T.i32))
                c.put(mixx, row * 1280 + v, w)
        if const_expr(getattr(c, "s4_stamp", None) is not None):
            _stamp(c, 15, 0)


def _enter(c, body, stamps_on, opts):
    c.s4_opts = dict(opts or {})
    if stamps_on:
        c.s4_stamps = c.gptr(G_STAMPS)
        c.s4_stamp = _stamp
    body(c)


def build(name, S, body, stamps_on=False, opts=None):
    """A launch whose every CTA runs ``body(c)`` (``harness.build_stage_kernel``; a wait that times out
    sets the guard's error words instead of stopping the launch). Returns the ``@flyc.jit`` launcher."""
    return harness.build_stage_kernel(
        key_of(S), lambda c: _enter(c, body, stamps_on, opts), name=name, stop=False
    )


# ------------------------------------------------------------------ host side
class Host:
    """``harness.StageHost`` with raw int32 pair access to layer 0's regions."""

    def __init__(self, S, deadline_s=5.0):
        self.S = S
        self.h = harness.StageHost(key_of(S), deadline_s=deadline_s)
        self.dev = self.h.dev
        self.epoch = self.h.epoch
        self.stamps = torch.zeros(BLOCKS, STAMPS, dtype=torch.int64, device=self.dev)
        self.h.set_ptr(self.h.n_layers, G_STAMPS, self.stamps)

    def set_ptr(self, slot, t):
        self.h.set_ptr(0, slot, t)

    def set_gptr(self, slot, t):
        self.h.set_ptr(self.h.n_layers, slot, t)

    @property
    def tag(self):
        return self.h.tag(0)

    def pairs(self, name, n=None):
        """The region's pairs as an int32 [n, 2] view (value, tag)."""
        reg = self.h.region(0, name)
        return reg if n is None else reg[:n]

    def write(self, name, values_i32):
        """Publish ``values_i32`` (flat int32 words) as current-tag pairs of the region."""
        v = values_i32.reshape(-1).to(torch.int32)
        p = self.pairs(name, v.numel())
        p[:, 0] = v
        p[:, 1] = self.tag

    def read(self, name, n):
        """(values int32 [n], tag-is-current bool [n])."""
        p = self.pairs(name, n)
        return p[:, 0].clone(), p[:, 1] == self.tag

    def clear(self, name, n):
        self.pairs(name, n).zero_()

    def args(self):
        return self.h.args(0)

    def errors(self):
        return self.h.error_words()

    def bump(self):
        self.h.next_step()


_compiled = {}


def run(launch, host):
    """One eager launch through a ``CompiledFunction`` (the ``@flyc.jit`` function re-traces every call)."""
    stream = torch.cuda.current_stream()
    cf = _compiled.get(launch)
    if cf is None:
        cf = _compiled[launch] = flyc.compile(launch, *host.args(), stream)
    cf(*host.args(), stream)
    torch.cuda.synchronize()


def graph_of(launch, host, n=1, bump=True, between=None):
    """A CUDA graph of ``n`` launches, then the step moved on (``between()``: device ops captured between
    two launches): replay it with ``g.replay()``."""
    run(launch, host)  # nothing may compile inside a capture
    cf = _compiled[launch]
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(n):
            if i and between is not None:
                between()
            cf(*host.args(), torch.cuda.current_stream())
        if bump:
            host.bump()
    return g


def compile_only(launch):
    """CPU compile (no launch); returns the CompiledFunction."""
    return flyc.compile(launch, 0, 0, 0, 0, 0, 0, fx.Stream(None), compile_only=True)
