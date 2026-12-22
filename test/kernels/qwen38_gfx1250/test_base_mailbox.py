# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next gfx1250 base library: the launch context, tagged-pair mailboxes
and the stage harness on one MI455 (256 CTAs x 512 threads).

* round trips between CTAs on the same cache die and on different dies: every CTA
  publishes 512 tagged pairs, polls the pairs of a partner CTA and publishes what it
  read (+ 1): eager and under CUDA graph replay with fresh tags and new inputs;
* ``put`` (half-wave stores and one-instruction stores), ``put_bf``, ``put4`` and
  two-pair polls with a lane mask;
* the pointer table through scalar loads (rewritten between launches), ``placed`` in
  its three modes against the host-side ``layout.cta_task``;
* a wait nobody satisfies ends at the guard's deadline with its error word set.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.version.hip
        and "gfx125" in torch.cuda.get_device_properties(0).gcnArchName
    ),
    reason="needs a gfx1250 GPU",
)

G, THREADS = 256, 512
TL_PUT, TL_GOT = (
    3,
    4,
)  # relay stamps: thread 0's wave has issued its puts / has its partner's pairs


def _key(R=1, L=4):
    from sgl_amd_mono.qwen38_flash_next.gfx1250.config import MonoBuild

    return MonoBuild(plan="gdn", nreq=R, ntok=L)


def build_relay(partner: str = "same", split: int = 1):
    """Every CTA: pairs [bid * 512 + tid] of ``ilog`` := input; then poll the partner
    CTA's pairs and ``part`` [bid * 512 + tid] := value + 1. ``partner``: "same" the
    neighbouring die slot (same die), "cross" the same slot of the other die, "self"."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr.typing import T

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.base import rsrc
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    def partner_of(c):
        if partner == "same":
            return c.slot_cta(c.dslot ^ 1)
        if partner == "cross":
            return c.slot_cta(c.dslot ^ LY.DIE_CTAS)
        return c.bid

    @flyc.jit
    def body(c):
        src = rsrc(c.gptr(LY.G_TEST0))
        a, b = c.mb(0, "ilog"), c.mb(0, "part")
        x = fx.Float32(
            bo.buffer_load(src, c.bid * THREADS + c.tid, vec_width=1, dtype=T.f32)
        )
        c.put(a, c.bid * THREADS + c.tid, x, split=bool(split))
        c.stamp(TL_PUT)
        p = partner_of(c)
        got = c.poll([(a, p * THREADS + c.tid, 1)])
        c.stamp(TL_GOT)
        v = got[0][0].bitcast(fx.Float32)
        c.put(b, c.bid * THREADS + c.tid, v + 1.0, split=bool(split))

    return build_stage_kernel(
        _key(), body, name=f"relay_{partner}_{split}", stamps=True
    )


def build_forms():
    """CTA 3 publishes with ``put_bf`` / ``put4`` / ``put_words``; CTA 200 polls them
    as two-pair specs under a lane mask and stores what it got to a global buffer."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr import range_constexpr

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.base import bf2_f32, rsrc
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    @flyc.jit
    def body(c):
        mx, ip = c.mb(0, "a.mixx"), c.mb(0, "ip")
        tid = c.tid
        f = fx.Float32(tid)
        if c.bid == 3:
            # bf16 pairs: (tid, -tid / 4)
            c.put_bf(mx, tid, f, f * -0.25)
            # four pairs a thread
            c.put4(ip, tid * 4, [f + 0.5, f + 1.5, f + 2.5, f + 3.5])
        if c.bid == 200:
            ok = (tid & 1) == 0
            got = c.poll([(mx, tid, 1), (ip, tid * 4, 2, ok), (ip, tid * 4 + 2, 2)])
            lo, hi = bf2_f32(got[0][0])
            out = rsrc(c.gptr(LY.G_TEST0), THREADS * 6 * 4)
            vals = [lo, hi] + [w.bitcast(fx.Float32) for w in got[1] + got[2]]
            for j in range_constexpr(6):
                bo.buffer_store(vals[j], out, tid * 6 + j)

    return build_stage_kernel(_key(), body, name="forms")


def build_placed():
    """Every CTA stores what the context tells it: die slot, die, its task index in
    the three placement modes, pointer-table entries, the tag."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr import range_constexpr

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.base import rsrc
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    @flyc.jit
    def body(c):
        out = rsrc(c.gptr(LY.G_TEST0), G * 16 * 4)
        p1 = c.ptr(0, LY.P_IP)
        p2 = c.gptr(LY.G_TEST1)
        vals = [
            c.dslot,
            c.die,
            c.placed(0, "bid"),
            c.placed(37, "bid"),
            c.placed(0, "die"),
            c.placed(37, "die"),
            c.placed(0, "spread"),
            c.placed(37, "spread"),
            fx.Int32(p1),
            fx.Int32(p1 >> 32),
            fx.Int32(p2),
            fx.Int32(p2 >> 32),
            c.tag,
            c.slot_cta(c.dslot),
            c.wave,
            c.lane,
        ]
        # thread 37 of wave 1 (lane 5) reports
        if c.tid == 37:
            for j in range_constexpr(16):
                bo.buffer_store(fx.Int32(vals[j]), out, c.bid * 16 + j)

    return build_stage_kernel(_key(), body, name="placed")


def build_starved():
    """CTA 0 waits for a pair nobody publishes (``stop=False``: the launch returns at
    the deadline with the guard's error word set)."""
    import flydsl.compiler as flyc

    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    @flyc.jit
    def body(c):
        if c.bid == 0:
            if c.tid == 0:
                c.poll([(c.mb(0, "logit"), 5, 1)])

    return build_stage_kernel(_key(), body, name="starved", stop=False)


PING_ROUNDS = 20
LINE_PAIRS = 16  # pairs of a 128-byte line


def build_ping():
    """Thread 0 of CTA b and of CTA b ^ m (m: word 0 of G_TEST0) hand a pair back and
    forth: row b of the int64 [256][3] buffer G_TEST1 := the clock before and after all
    but the first rounds, and the raw workgroup id."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr import const_expr, range_constexpr
    from flydsl.expr.typing import T

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.base import clock, rsrc
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel

    @flyc.jit
    def body(c):
        r_m = rsrc(c.gptr(LY.G_TEST0))
        m = fx.Int32(bo.buffer_load(r_m, 0, vec_width=1, dtype=T.i32))
        out = c.gptr(LY.G_TEST1) + fx.Int64(c.bid * 24)
        box = c.mb(0, "ilog")
        lead = c.bid < (c.bid ^ m)
        first = fx.min(c.bid, c.bid ^ m) * (2 * PING_ROUNDS * LINE_PAIRS)

        def keep(i, v):
            ptr = fx.Pointer[fx.Int64, fx.AddressSpace.Global, 8].ir_type
            fx.generic_store(fx.inttoptr(ptr, out + fx.Int64(8 * i)), v)

        if c.tid == 0:
            keep(2, fx.Int64(fx.block_idx.x))
            for r in range_constexpr(PING_ROUNDS):
                if const_expr(r == 4):
                    keep(0, clock())
                # a round has two lines of its own: the launch has one tag
                there = first + 2 * r * LINE_PAIRS
                back = there + LINE_PAIRS
                if lead:
                    c.put(box, there, fx.Int32(r), False)
                    c.poll([(box, back, 1)])
                else:
                    c.poll([(box, there, 1)])
                    c.put(box, back, fx.Int32(r), False)
            keep(1, clock())

    return build_stage_kernel(_key(), body, name="ping")


def _host(stamps=False, deadline_s=20.0):
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import StageHost

    return StageHost(_key(), deadline_s=deadline_s, stamps=stamps)


def _partner(mode):
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    b = torch.arange(G)
    if mode == "self":
        return b
    flip = 1 if mode == "same" else LY.DIE_CTAS
    return torch.tensor([LY.slot_cta(LY.die_slot(int(x)) ^ flip) for x in b])


@pytest.mark.parametrize("partner", ["same", "cross", "self"])
@pytest.mark.parametrize("split", [1, 0])
def test_round_trip_between_ctas(partner, split):
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    host = _host(stamps=True)
    n = G * THREADS
    x = torch.randn(n, device="cuda")
    host.set_ptr(host.n_layers, LY.G_TEST0, x)
    launch = build_relay(partner, split)
    p = _partner(partner).to("cuda")
    if partner != "self":
        dies = torch.tensor([LY.die_of(b) for b in range(G)], device="cuda")
        assert bool((dies[p] == dies).all()) == (partner == "same")

    def expect():
        return (x.view(G, THREADS)[p] + 1.0).reshape(-1)

    host.run(launch)
    assert host.error_words() == [0, 0, 0]
    assert torch.equal(host.read(0, "ilog", n), x)
    assert torch.equal(host.read(0, "part", n), expect())
    # nothing else was written
    assert int(host.written(0, "part").sum()) == n
    ticks = host.stage_ticks()
    assert 0 < ticks < 100_000, ticks  # under 1 ms

    # CUDA graph replay: fresh tags every replay (the step moves on), new inputs. A
    # (step, launch_id) is never launched twice: the eager launch's pairs would still
    # be current and a consumer could read them before its producer rewrote them.
    host.next_step()
    out = torch.zeros(n, device="cuda")
    tags = torch.zeros(n, dtype=torch.int32, device="cuda")

    def after():
        out.copy_(host.region(0, "part")[:n, 0].view(torch.float32))
        tags.copy_(host.region(0, "part")[:n, 1])

    step0 = host.step
    graph = host.capture(launch, after=after)
    for i in range(3):
        x.copy_(torch.randn(n, device="cuda"))
        graph.replay()
        torch.cuda.synchronize()
        assert host.step == step0 + i + 1
        assert torch.equal(out, expect()), f"replay {i}"
        assert bool((tags == LY.launch_tag(step0 + i, 0)).all())
    assert host.error_words() == [0, 0, 0]


def test_put_forms_and_masked_two_pair_polls():
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    host = _host()
    out = torch.zeros(THREADS, 6, device="cuda")
    host.set_ptr(host.n_layers, LY.G_TEST0, out)
    host.run(build_forms())
    assert host.error_words() == [0, 0, 0]
    t = torch.arange(THREADS, dtype=torch.float32, device="cuda")
    assert torch.equal(out[:, 0], t.to(torch.bfloat16).float())
    assert torch.equal(out[:, 1], (t * -0.25).to(torch.bfloat16).float())
    even = (torch.arange(THREADS, device="cuda") & 1) == 0
    for j in range(4):
        want = t + j + 0.5
        if j < 2:  # the masked spec returns 0 on odd threads
            want = torch.where(even, want, torch.zeros_like(want))
        assert torch.equal(out[:, 2 + j], want), j
    # the regions as the host reads them
    bf = host.read(0, "a.mixx", THREADS).float().view(THREADS, 2)
    assert torch.equal(bf[:, 0], out[:, 0]) and torch.equal(bf[:, 1], out[:, 1])
    ip = host.read(0, "ip", 4 * THREADS).view(torch.float32).view(THREADS, 4)
    assert torch.equal(
        ip, t.view(-1, 1) + torch.tensor([0.5, 1.5, 2.5, 3.5], device="cuda")
    )


def test_context_ids_placement_and_pointer_table():
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    host = _host()
    out = torch.zeros(G, 16, dtype=torch.int32, device="cuda")
    host.set_ptr(host.n_layers, LY.G_TEST0, out)
    launch = build_placed()
    for round_ in range(2):
        # the pointer table is rewritten in place between launches: the kernel's
        # scalar loads must see the new pointers
        a = torch.zeros(1 + round_, device="cuda")
        b = torch.zeros(3 + round_, device="cuda")
        host.set_ptr(0, LY.P_IP, a)
        host.set_ptr(host.n_layers, LY.G_TEST1, b)
        out.zero_()
        host.run(launch)
        o = out.cpu()
        for bid in range(G):
            row = o[bid].tolist()
            assert row[0] == LY.die_slot(bid) and row[1] == LY.die_of(bid), bid
            want = [
                LY.cta_task(bid, base, mode)
                for mode in ("bid", "die", "spread")
                for base in (0, 37)
            ]
            assert row[2:8] == want, (bid, row[2:8], want)
            p1 = (row[8] & 0xFFFFFFFF) | (row[9] << 32)
            p2 = (row[10] & 0xFFFFFFFF) | (row[11] << 32)
            assert (p1, p2) == (a.data_ptr(), b.data_ptr()), (bid, round_)
            assert row[12] == host.tag() and row[13] == bid
            assert row[14] == 37 // 32 and row[15] == 37 % 32
        host.next_step()
    # every task index is taken exactly once in every mode
    for col in range(2, 8):
        assert sorted(o[:, col].tolist()) == list(range(G))


def test_the_die_map_holds_on_every_stream():
    """``layout.die_of`` against measured round trips: a pair of CTAs on one die is faster
    than a pair across the two, on the default stream and on others. The dispatcher deals
    the workgroups from another XCD on another hardware queue, so a die taken from the raw
    workgroup id would fail here."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    host = _host()
    mask = torch.zeros(1, dtype=torch.int32, device="cuda")
    out = torch.zeros(G, 3, dtype=torch.int64, device="cuda")
    host.set_ptr(host.n_layers, LY.G_TEST0, mask)
    host.set_ptr(host.n_layers, LY.G_TEST1, out)
    launch = build_ping()
    bid = torch.arange(G)
    offsets = set()
    streams = [torch.cuda.current_stream()] + [torch.cuda.Stream() for _ in range(6)]
    for i, stream in enumerate(streams):
        with torch.cuda.stream(stream):
            same, cross = [], []
            for m in range(1, LY.XCDS):
                mask.fill_(m)
                for _ in range(3):  # the first launch on a stream may be cold
                    host.run(launch)
                    host.next_step()
                assert host.error_words() == [0, 0, 0]
                o = out.cpu()
                offsets |= set(((o[:, 2] - bid) % LY.XCDS).tolist())
                for x in range(LY.XCDS):
                    trip = int((o[:, 1] - o[:, 0])[bid % LY.XCDS == x].median())
                    one_die = LY.die_of(x) == LY.die_of(x ^ m)
                    (same if one_die else cross).append(trip)
            assert max(same) < min(cross), (i, sorted(same), sorted(cross))
    print("workgroup 0's XCD offsets seen:", sorted(offsets))


def test_a_starved_wait_ends_at_the_deadline():
    import time

    host = _host(deadline_s=0.3)
    launch = build_starved()
    t0 = time.monotonic()
    host.run(launch)
    took = time.monotonic() - t0
    words = host.error_words()
    assert words[0] == 2 and words[2] == 0, words  # 1 + site 1
    assert took < 30.0
