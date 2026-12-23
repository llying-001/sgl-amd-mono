# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next gfx1250 verify prelude (``gfx1250/stages/prelude.py``) on one
MI455 (256 CTAs x 512 threads), alone through the stage harness, against SGLang's own
ops:

* the n-gram ids: bit-identical to ``fused_qwen4_ngram_hash`` (what SGLang's verify
  runs) on the windows ``_prepare_ple_batch`` builds; the same ids from SGLang's
  unfused ``_hash_contexts`` and from a plain int64 model (the proof of the reference);
* the embedding rows: bit-identical to the FP8 gather, the bf16 cast and the
  ``weight_scale`` multiply;
* the n-gram context after every draft position: bit-identical to what
  ``_commit_ple_batch`` writes to the verify scratch;
* S = 4 and 8, EOS tokens in the window, a CUDA graph's pad request (state slot 0,
  ``out_cache_loc`` 0), only the step's own rows written, eager and under CUDA graph
  replay with new tokens every replay;
* a table of SGLang's real geometry (16 primes past 19,999,999: 320001536 rows, 51 GB)
  with ``S9_BIG_TABLE=1``: 64-bit row addresses, and the latency inside a graph replay
  (printed).
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "s9"))

import s9_common as C  # noqa: E402

pytestmark = pytest.mark.skipif(not C.on_gfx1250(), reason="needs a gfx1250 GPU")

L = 4
SENT = -7  # sentinel of int64 buffers the stage must not write
TICK_US = 1.0e6 / 99.85e6  # one tick of the device clock
BIG = os.environ.get("S9_BIG_TABLE") == "1"
_TABLES = {}


def _table(vocab_base):
    """(multipliers, vocab sizes, offsets) on the GPU, the FP8 table, its scale."""
    if vocab_base not in _TABLES:
        mult, vocab, off, rows = C.ngram_meta(vocab_base)
        table = C.ngram_table(rows, seed=vocab_base % 97)
        scale = torch.tensor([0.0123], dtype=C.BF16, device="cuda")
        _TABLES[vocab_base] = (mult.cuda(), vocab.cuda(), off.cuda(), table, scale)
    return _TABLES[vocab_base]


class Rig:
    """The buffers of a prelude launch and their pointers."""

    def __init__(
        self,
        R,
        vocab_base,
        pad=(),
        eos_at=(),
        seed=0,
        stamps=False,
        ids=True,
        emb_mb=False,
    ):
        self.R, self.S = R, R * L
        self.mult, self.vocab, self.off, self.table, self.scale = _table(vocab_base)
        self.b = C.Batch(R, L, seed=seed, pad=pad, eos_at=eos_at)
        g = torch.Generator().manual_seed(77 + seed)
        ctx = torch.randint(0, C.VOCAB, (self.b.n_slots, 2), generator=g)
        ctx[3, 0] = C.EOS  # committed windows with an EOS
        ctx[5, 1] = C.EOS
        self.ctx = ctx.cuda()
        # SGLang's verify scratch: [spec rows + 1][draft tokens][2]; a spare row and a
        # spare position the stage must leave alone
        self.ictx = torch.full(
            (R + 2, L + 1, 2), SENT, dtype=torch.int64, device="cuda"
        )
        self._wire(stamps, ids, emb_mb)

    @classmethod
    def from_step(cls, st, W):
        """A recorded SGLang verify (B2's fixture step ``st``, target weights ``W``):
        its batch, its pools before the forward, its n-gram table."""
        o = cls.__new__(cls)
        pools = st.pools()
        o.b = C.Batch.from_step(st, pools)
        o.R, o.S = o.b.R, o.b.S
        o.mult, o.vocab, o.off, o.table, o.scale = C.fx_ngram(W)
        o.ctx = pools["ngram_ctx"]
        o.ictx = pools["ngram_ictx"]
        o._wire(False, True, False)
        return o

    def _wire(self, stamps, ids, emb_mb):
        from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

        self.emb = torch.full((self.S + 2, C.HIDDEN), -3.0, dtype=C.BF16, device="cuda")
        self.ids = torch.full(
            (self.S + 1, C.NH), SENT, dtype=torch.int64, device="cuda"
        )
        self.meta = torch.cat([self.mult, self.vocab, self.off]).contiguous()
        kw = dict(ictx_row=self.ictx.stride(0), map_i64=self.b.map_i64)
        self.host = host = C.make_host(C.prelude_key(self.R, L, **kw), stamps=stamps)
        self.b.set_pointers(host)
        gi = host.n_layers
        host.set_ptr(gi, LY.G_NGRAM_CTX, self.ctx)
        host.set_ptr(gi, LY.G_NGRAM_META, self.meta)
        host.set_ptr(gi, LY.G_NGRAM_W, self.table)
        host.set_ptr(gi, LY.G_NGRAM_SCALE, self.scale)
        host.set_ptr(gi, LY.G_PLE_EMB, self.emb)
        host.set_ptr(gi, LY.G_NGRAM_ICTX, self.ictx)
        host.set_ptr(gi, LY.G_TEST0, self.ids)
        self.launch = C.build_prelude(
            self.R, L, stamps=stamps, ids=ids, emb_mb=emb_mb, **kw
        )

    def reference(self):
        return C.prelude_sglang(
            self.b, self.ctx, self.mult, self.vocab, self.off, self.table, self.scale
        )

    def check(self, what=""):
        ids, emb, ictx = self.reference()
        S, R = self.S, self.R
        bad = int((self.ids[:S] != ids).sum())
        assert bad == 0, (
            f"{what}: {bad} of {ids.numel()} n-gram ids differ from SGLang's"
        )
        bad = int((C.bits(self.emb[:S]) != C.bits(emb)).sum())
        assert bad == 0, (
            f"{what}: {bad} of {emb.numel()} embedding elements differ from SGLang's"
        )
        assert torch.equal(self.ictx[:R, :L], ictx), (
            f"{what}: the n-gram context rows differ"
        )
        # only this step's rows
        assert bool((self.ictx[R:] == SENT).all()) and bool(
            (self.ictx[:, L:] == SENT).all()
        )
        assert bool((self.emb[S:].float() == -3.0).all())
        assert bool((self.ids[S:] == SENT).all())
        return ids, emb, ictx


def _window_cases(n, seed):
    """[n, 2 + L] token windows with EOS at random places (and a few all-EOS rows)."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randint(0, C.VOCAB, (n, 2 + L), generator=g)
    w[torch.rand(n, 2 + L, generator=g) < 0.25] = C.EOS
    w[: n // 8] = C.EOS
    return w.cuda()


@pytest.mark.parametrize("vocab_base", [3001, 50021])
def test_ngram_reference_is_sglangs(vocab_base):
    """The plain model, SGLang's fused hash kernel and its unfused ``_hash_contexts``
    give the same ids on windows with EOS anywhere (the proof of the reference)."""
    from sglang.kernels.ops.embeddings.qwen4_ngram import fused_qwen4_ngram_hash

    mult, vocab, off, _, _ = _table(vocab_base)
    ctx = _window_cases(512, 5)
    windows = ctx.unfold(1, 3, 1).reshape(-1, 3).contiguous()
    fused = fused_qwen4_ngram_hash(windows, mult, vocab, off, C.EOS)
    model = C.ngram_ids_model(windows, mult, vocab, off)
    generic = C.ngram_ids_sglang_generic(ctx, mult, vocab, off)
    assert torch.equal(fused, model)
    assert torch.equal(fused, generic)
    assert (
        int(fused.min()) >= 0
        and bool((fused < off + vocab).all())
        and bool((fused >= off).all())
    )


CASES = [
    # (R, vocab_base, pad requests, EOS tokens at rows)
    (1, 3001, (), ()),
    (1, 3001, (), (1,)),  # EOS inside the step: the rows after it hash a cut window
    (1, 50021, (), (0, 2)),
    (2, 3001, (), (5,)),
    (2, 50021, (1,), ()),  # a CUDA graph's pad request
    (2, 3001, (0, 1), ()),  # every request padded
    (3, 3001, (), (6,)),
    (4, 50021, (3,), (9,)),
]


@pytest.mark.parametrize("R,vocab_base,pad,eos_at", CASES)
def test_prelude_matches_sglang(R, vocab_base, pad, eos_at):
    rig = Rig(R, vocab_base, pad=pad, eos_at=eos_at, seed=R)
    host = rig.host
    ctx0, meta0 = rig.ctx.clone(), rig.meta.clone()
    ids0, loc0 = rig.b.input_ids.clone(), rig.b.out_cache_loc.clone()
    host.run(rig.launch)
    assert host.error_words() == [0, 0, 0]
    ids, emb, ictx = rig.check("eager")
    if pad:
        # SGLang hashes a pad request's rows as EOS tokens after slot 0's window, and
        # fills its scratch rows with EOS
        for r in pad:
            assert bool((ictx[r] == C.EOS).all())
    # the inputs are read only
    assert torch.equal(rig.ctx, ctx0) and torch.equal(rig.meta, meta0)
    assert torch.equal(rig.b.input_ids, ids0) and torch.equal(rig.b.out_cache_loc, loc0)
    host.next_step()

    # CUDA graph replay: new tokens and new committed windows every replay
    graph = host.capture(rig.launch)
    for i in range(3):
        rig.b.randomize(10 + i)
        if i == 1:
            rig.b.input_ids[rig.S - 2] = C.EOS
        rig.ctx.copy_(torch.randint(0, C.VOCAB, tuple(rig.ctx.shape), device="cuda"))
        rig.ids.fill_(SENT)
        rig.emb.fill_(-3.0)
        rig.ictx.fill_(SENT)
        graph.replay()
        torch.cuda.synchronize()
        rig.check(f"replay {i}")
    assert host.error_words() == [0, 0, 0]


@pytest.mark.parametrize("R,pad", [(1, ()), (2, (1,))])
def test_prelude_emb_as_mailbox_pairs(R, pad):
    """``emb_mb``: the rows also as tagged pairs, for a projection in the same launch."""
    rig = Rig(R, 3001, pad=pad, seed=20 + R, emb_mb=True)
    host = rig.host
    host.run(rig.launch)
    assert host.error_words() == [0, 0, 0]
    _, emb, _ = rig.check("emb_mb")
    n = rig.S * C.HIDDEN // 2
    got = host.read(0, "ple_h", pairs=n).view(rig.S, C.HIDDEN)
    assert torch.equal(C.bits(got), C.bits(emb))
    assert int(host.written(0, "ple_h").sum()) == n


@pytest.mark.parametrize(
    "name", ["r1", "r2", "r3", "r4"], ids=["S4", "S8", "S12", "S16"]
)
def test_prelude_against_sglangs_forward(name, fixture_of):
    """B2's fixtures: verify steps SGLang itself ran on the tiny model (its pools, its
    batch, its n-gram table). The ids and the embedding rows are SGLang's bit for bit,
    and the n-gram verify scratch is left exactly as SGLang's forward left it."""
    fx = fixture_of(name)
    W = fx.weights("verify")
    for i in C.fx_steps(fx, "verify"):
        st = fx.step("verify", i)
        rig = Rig.from_step(st, W)
        ctx0 = rig.ctx.clone()
        rig.host.run(rig.launch)
        assert rig.host.error_words() == [0, 0, 0]
        pre, S = st.trace["prelude"], rig.S
        assert torch.equal(rig.ids[:S], pre["ngram_ids"]), f"{name} verify {i}: ids"
        assert torch.equal(C.bits(rig.emb[:S]), C.bits(pre["ngram_emb"])), (
            f"{name} verify {i}: emb"
        )
        # the whole pool: the step's rows as SGLang wrote them, every other row untouched
        assert torch.equal(rig.ictx, st.post()["ngram_ictx"]), (
            f"{name} verify {i}: context"
        )
        assert torch.equal(rig.ctx, ctx0)
        # and the references of this file agree with the recorded forward
        ids, emb, ictx = rig.reference()
        assert torch.equal(ids, pre["ngram_ids"]) and torch.equal(
            C.bits(emb), C.bits(pre["ngram_emb"])
        )


def _time(rig, n=40):
    """(stage us from its entry stamp to its rows' stores issued, us to the stores'
    acknowledgement) medians over ``n`` graph replays with new tokens each."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import TL_STORED
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.prelude import (
        PRELUDE_ENTER,
        PRELUDE_POINT,
    )

    host = rig.host
    host.run(rig.launch)
    host.next_step()
    graph = host.capture(rig.launch)
    ctas = [LY.task_cta(t, LY.PRELUDE_CTA0, "bid") for t in range(rig.S)]
    done, stored = [], []
    for i in range(n):
        rig.b.randomize(100 + i)
        graph.replay()
        torch.cuda.synchronize()
        tl = host.timeline
        t0 = int(tl[:, PRELUDE_ENTER].min())
        done.append(int(tl[ctas, PRELUDE_POINT].max()) - t0)
        stored.append(int(tl[ctas, TL_STORED].max()) - t0)
    assert host.error_words() == [0, 0, 0]
    med = lambda v: sorted(v)[len(v) // 2] * TICK_US  # noqa: E731
    return med(done), med(stored), min(done) * TICK_US


@pytest.mark.parametrize("R", [1, 2])
def test_prelude_latency_small_table(R):
    rig = Rig(R, 50021, seed=3, stamps=True, ids=False)
    done, stored, best = _time(rig)
    print(f"\nS9_TIME prelude R={R} table=small: {done:.2f} us to the stores issued "
          f"(min {best:.2f}), {stored:.2f} us to their acknowledgement")  # fmt: skip
    rig.ids[: rig.S] = rig.reference()[0]  # ids are not dumped in the timing build
    rig.check("timing build")


@pytest.mark.skipif(not BIG, reason="S9_BIG_TABLE=1: allocates the 51 GB table")
@pytest.mark.parametrize("R", [1, 2])
def test_prelude_real_table(R):
    """SGLang's table geometry: ids past 2^28, row addresses past 4 GiB; latency of
    random rows of a 51 GB table."""
    rig = Rig(R, 20_000_000, seed=4)
    assert rig.table.shape[0] == 320001536
    rig.host.run(rig.launch)
    assert rig.host.error_words() == [0, 0, 0]
    ids, _, _ = rig.check("real table")
    assert int(ids.max()) * C.NGRAM_DIM > 1 << 32
    del rig
    rig = Rig(R, 20_000_000, seed=5, stamps=True, ids=False)
    done, stored, best = _time(rig)
    print(f"\nS9_TIME prelude R={R} table=51GB: {done:.2f} us to the stores issued "
          f"(min {best:.2f}), {stored:.2f} us to their acknowledgement")  # fmt: skip
