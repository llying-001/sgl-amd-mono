# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next gfx1250 MTP input fusion (``gfx1250/stages/mtp.py``:
``stage_mtp_fusion``) on one MI455 (256 CTAs x 512 threads) through the stage harness,
against SGLang's ``_fuse_residual_linear_shared`` (its own ops: ``gemma_rmsnorm``,
``F.linear``) and a model with every rounding point written out.

What is asserted:

* the reference: the model reproduces SGLang's fusion on random inputs up to the
  order of the fp32 sums (``test_mtp_model_is_sglangs``);
* the rows' rstd (embedding rows over 2560, hidden rows over all 10240): within 1e-6
  of float64;
* ``mtp_h``: inside the BF16-GEMM band (each GEMM within 1e-6 of the float64 product,
  relative to the row's largest value, before its bf16 rounding; then the bf16 sum)
  for the rows normalized with the launch's own rstd, i.e. everything but the two
  fp32 row sums is checked exactly;
* against SGLang end to end: within ``E2E_REL`` of the largest value, at least
  ``E2E_SAME`` bit-identical (printed);
* ``mtp_ssq``: the sums of squares of the published ``mtp_h``;
* draft extend S = 4 and 8 (R = 1, 2), draft decode S = R = 1, 2; every pair written;
  eager and under CUDA graph replay with new tokens and hidden states every replay;
  latency inside a graph replay (printed).
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "s9"))

import s9_common as C  # noqa: E402

pytestmark = pytest.mark.skipif(not C.on_gfx1250(), reason="needs a gfx1250 GPU")

TICK_US = 1.0e6 / 99.85e6
E2E_REL, E2E_SAME = 1.0e-2, 0.90
_EMBED = {}


def _embed():
    if "w" not in _EMBED:
        _EMBED["w"] = C.embed_table()
    return _EMBED["w"]


class Rig:
    def __init__(self, R, L, seed=0, stamps=False, dbg=True, tune=None):
        self.R, self.L, self.S, self.tune = R, L, R * L, tune
        self.W = C.mtp_weights(seed)
        self.b = C.Batch(R, L, seed=seed)
        self.embed = _embed()
        self.hidden = C.mtp_hidden(self.S, seed)
        self._wire(stamps, dbg)

    @classmethod
    def from_step(cls, st, W):
        """A recorded SGLang draft forward (B2's fixture step ``st``, draft weights
        ``W``): its tokens, the hidden states it was given, the shared embedding."""
        o = cls.__new__(cls)
        mamba = torch.zeros(
            64, dtype=torch.int32, device="cuda"
        )  # a draft reads no slot
        o.b = C.Batch.from_step(st, {"mamba_map": mamba})
        o.R, o.L, o.S, o.tune = o.b.R, o.b.L, o.b.S, None
        o.W = C.fx_mtp_weights(W)
        o.embed = W["model.embed_tokens.weight"]
        o.hidden = st.batch.hidden_states.clone()
        o._wire(False, True)
        return o

    def _wire(self, stamps, dbg):
        from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

        W, R, L = self.W, self.R, self.L
        kw = dict(map_i64=self.b.map_i64)
        self.rstd = torch.zeros(256, 2 * self.S, dtype=torch.float32, device="cuda")
        self.host = host = C.make_host(C.mtp_key(R, L, **kw), stamps=stamps)
        self.b.set_pointers(host)
        g = host.n_layers
        host.set_ptr(g, LY.G_EMBED_W, self.embed)
        host.set_ptr(g, LY.G_MTP_HIN, self.hidden)
        host.set_ptr(g, LY.G_MTP_PE, W["pe"])
        host.set_ptr(g, LY.G_MTP_PH, W["ph"])
        self.fce, self.fch = self.kernel_weights(W["fce"], W["fch"])
        host.set_ptr(g, LY.G_MTP_FCE, self.fce)
        host.set_ptr(g, LY.G_MTP_FCH, self.fch)
        host.set_ptr(g, LY.G_TEST0, self.rstd)
        self.dbg = dbg
        self.launch = C.build_mtp(R, L, stamps=stamps, dbg=dbg, tune=self.tune, **kw)

    def kernel_weights(self, fce, fch):
        """The two weights as the build reads them: SGLang's params in place, or
        tile-packed copies (a measured variant)."""
        from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.ple import pack_bf16_tiles

        if self.tune is not None and dict(
            self.tune._asdict() if hasattr(self.tune, "_asdict") else self.tune
        ).get("packed"):
            return pack_bf16_tiles(fce), pack_bf16_tiles(fch)
        return fce, fch

    def new_inputs(self, seed):
        self.b.randomize(seed)
        self.hidden.copy_(C.mtp_hidden(self.S, seed))
        self.rstd.zero_()

    def task_ctas(self):
        from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
        from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.mtp import MTP_BASE, MTP_MODE

        return [LY.task_cta(k, MTP_BASE, MTP_MODE) for k in range(LY.OUT_RG)]

    def check(self, h, ssq, what=""):
        """``h`` bf16 [S, 10240], ``ssq`` f32 [S, 4, 160]: the launch's outputs."""
        S, W, ids = self.S, self.W, self.b.input_ids
        stats = {}
        rstd = None
        if self.dbg:
            # every task CTA computed the rows' rstd itself: the same values, near float64's
            r = self.rstd[self.task_ctas()]
            assert bool((r == r[0]).all()), f"{what}: the task CTAs' rstd differ"
            rstd = r[0].clone()
            ref = torch.cat(
                [C.rms_rstd(self.embed[ids]), C.rms_rstd(self.hidden)]
            ).view(-1)
            rel = float(((rstd - ref).abs() / ref).max())
            assert rel <= 1e-6, f"{what}: rstd off by {rel}"
            stats["rstd"] = rel
        _, _, lo, hi, mid = C.mtp_fusion_model(ids, self.hidden, self.embed, W, rstd)
        bad = C.in_band(h, lo, hi)
        if self.dbg:
            assert bad == 0, (
                f"{what}: {bad} of {h.numel()} mtp_h outputs outside the BF16-GEMM band"
            )
        stats["band_miss"] = bad
        stats["mid"] = C.ulp_stats(h, mid)
        _, _, h_s = C.mtp_fusion_sglang(ids, self.hidden, self.embed, W)
        stats["sglang"] = s = C.ulp_stats(h, h_s)
        assert s[2] <= E2E_REL and s[0] >= E2E_SAME, f"{what}: vs SGLang {s}"
        ss = h.float().double().pow(2).view(S, C.HC, -1, 16).sum(-1)
        rel = float(((ssq.double() - ss).abs() / ss.clamp_min(1e-12)).max())
        assert rel <= 1e-5, f"{what}: mtp_ssq off by {rel}"
        return stats


@pytest.mark.parametrize("S", [1, 4, 8, 12, 16])
def test_mtp_model_is_sglangs(S):
    """The model against SGLang's ops on the same inputs (the proof of the reference):
    the normalized rows up to the order of the fp32 row sum, H inside the band."""
    W = C.mtp_weights(3)
    embed = _embed()
    g = torch.Generator().manual_seed(S)
    ids = torch.randint(0, C.VOCAB, (S,), generator=g).cuda()
    hidden = C.mtp_hidden(S, 9)
    en_s, hn_s, h_s = C.mtp_fusion_sglang(ids, hidden, embed, W)
    en, hn, lo, hi, mid = C.mtp_fusion_model(ids, hidden, embed, W)
    s_en, s_hn = C.ulp_stats(en, en_s), C.ulp_stats(hn, hn_s)
    s_h = C.ulp_stats(mid, h_s)
    print(
        f"\nS9_REF mtp S={S}: en {s_en} hn {s_hn} H {s_h} band misses {C.in_band(h_s, lo, hi)}"
    )
    assert s_en[1] <= 1.0 and s_en[0] >= 0.99, s_en
    assert s_hn[1] <= 1.0 and s_hn[0] >= 0.99, s_hn
    assert s_h[2] <= E2E_REL and s_h[0] >= E2E_SAME, s_h
    # SGLang's own GEMMs on the model's rows are bf16 GEMMs too: inside the band
    import torch.nn.functional as F

    fe = F.linear(en.to(C.BF16), W["fce"], None)
    fh = F.linear(hn.to(C.BF16).view(-1, C.HC, C.HIDDEN), W["fch"], None)
    miss = C.in_band((fe.unsqueeze(-2) + fh).view(hidden.shape), lo, hi)
    print(
        f"S9_REF mtp S={S}: torch's GEMMs on the model's rows, outside the 1e-6 band: {miss}"
    )
    assert miss <= h_s.numel() // 1000


# draft extend R x 4, draft decode R x 1; the spin build takes all rows at once
CASES = [(1, 4), (2, 4), (3, 4), (4, 4), (1, 1), (2, 1), (3, 1), (4, 1)]
SPIN_CASES = [(R, L) for R, L in CASES if R * L <= 8]


@pytest.mark.parametrize("R,L", CASES)
def test_mtp_fusion_matches_sglang(R, L):
    _fusion_case(R, L)


@pytest.mark.parametrize("R,L", SPIN_CASES)
def test_mtp_fusion_spin_matches_sglang(R, L):
    """``MtpTune(sync="spin")``: the staging meets on LDS words instead of barriers
    (written while the GPUs were paused: first run after the repair)."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.mtp import MtpTune

    _fusion_case(R, L, MtpTune(sync="spin"))


def _fusion_case(R, L, tune=None):
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    rig = Rig(R, L, seed=R * 10 + L, tune=tune)
    host, S = rig.host, rig.S
    hid0, ids0 = rig.hidden.clone(), rig.b.input_ids.clone()
    host.run(rig.launch)
    assert host.error_words() == [0, 0, 0]
    h = host.read(0, "mtp_h").view(S, C.HC_DIM)
    ssq = host.read(0, "mtp_ssq").view(S, C.HC, LY.NPART)
    stats = rig.check(h, ssq, "eager")
    print(f"\nS9_STAT mtp R={R} L={L} eager: {stats}")
    assert int(host.written(0, "mtp_h").sum()) == S * C.HC_DIM // 2
    assert int(host.written(0, "mtp_ssq").sum()) == S * C.HC * LY.NPART
    assert torch.equal(C.bits(rig.hidden), C.bits(hid0)) and torch.equal(
        rig.b.input_ids, ids0
    )
    host.next_step()

    # CUDA graph replay: new tokens and hidden states every replay
    names = ["mtp_h", "mtp_ssq"]
    outs = {n: torch.zeros_like(host.region(0, n)) for n in names}
    step0 = host.step

    def after():
        for n in names:
            outs[n].copy_(host.region(0, n))

    graph = host.capture(rig.launch, after=after)
    for i in range(2):
        rig.new_inputs(50 + i)
        graph.replay()
        torch.cuda.synchronize()
        for n in names:
            assert bool((outs[n][:, 1] == LY.launch_tag(step0 + i, 0)).all()), (
                f"replay {i}: stale {n}"
            )
        h = outs["mtp_h"][:, 0].contiguous().view(C.BF16).view(S, C.HC_DIM)
        ssq = (
            outs["mtp_ssq"][:, 0]
            .contiguous()
            .view(torch.float32)
            .view(S, C.HC, LY.NPART)
        )
        stats = rig.check(h, ssq, f"replay {i}")
        print(f"S9_STAT mtp R={R} L={L} replay {i}: {stats}")
    assert host.error_words() == [0, 0, 0]


# what mtp_h may differ from SGLang's own forward by: two GEMMs in another fp32 sum
# order, and SGLang's rstd is another fp32 sum of the row: a normalized element that
# lands on the other side of a bf16 rounding tie moves the outputs of its row and
# branch by |w| steps (r1, draft extend 0: one such element of h_n, 128 outputs one
# step off). The stream is a sum of two GEMM outputs that cancel, so a distance in
# steps of the element itself means little near zero (B2's measure reads 14976 steps
# there): every element within one bf16 step of the row's largest magnitude
# (2^-7 max|row|; measured <= 0.0034), and H_SAME of all elements bit-identical
H_ABS, H_SAME = 2.0**-7, 0.99


@pytest.mark.parametrize("name", ["r1", "r2", "r3", "r4"], ids=["R1", "R2", "R3", "R4"])
@pytest.mark.parametrize("kind", ["draft_extend", "draft_decode"])
def test_mtp_fusion_against_sglangs_forward(kind, name, fixture_of):
    """B2's fixtures: draft forwards SGLang itself ran on the tiny model (draft
    extend R x 4 rows, draft decode R x 1). ``mtp_h`` against the streams SGLang's
    fusion computed (B2's oracle), besides this file's own checks."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    fx = fixture_of(name)
    W = fx.weights(kind)
    for i in C.fx_steps(fx, kind)[:6]:
        st = fx.step(kind, i)
        rig = Rig.from_step(st, W)
        host, S = rig.host, rig.S
        host.run(rig.launch)
        assert host.error_words() == [0, 0, 0]
        h = host.read(0, "mtp_h").view(S, C.HC_DIM)
        ssq = host.read(0, "mtp_ssq").view(S, C.HC, LY.NPART)
        what = f"{name} {kind} {i}"
        stats = rig.check(
            h, ssq, what
        )  # rstd, band, ssq, SGLang's ops on the same inputs
        rep = C.steps_report(h, st.trace["fusion"]["h"])
        print(
            f"\nS9_ORACLE mtp {what} S={S}: mtp_h {rep.same_bits}/{rep.total} bit-identical "
            f"to SGLang's forward, max {rep.max_ulp:g} steps; {stats}"
        )
        err = C.row_err(h, st.trace["fusion"]["h"], S)
        print(
            f"S9_ORACLE mtp {what}: max |mtp_h - SGLang's| = {err:.3g} of the row's max"
        )
        assert err <= H_ABS and rep.same_bits >= H_SAME * rep.total, (err, str(rep))


def test_mtp_rows_ok():
    """The rows staged at once: a launch of more takes them in chunks."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.mtp import (
        CHUNK_ROWS,
        mtp_rows_ok,
    )

    assert all(mtp_rows_ok(S) for S in (1, 2, 4, CHUNK_ROWS))
    assert not mtp_rows_ok(12)


def _time(rig, pts, n=30, copies=8):
    """Medians / minima (us from the first CTA's entry of the stage) over ``n`` graph
    replays of the stamps ``pts`` (the last task CTA of each). New tokens every replay
    (other embedding rows); the two weights rotate through ``copies`` copies (8 x
    26 MB > the 192 MB L2), so every replay streams them from HBM."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.mtp import MTP_ENTER

    host = rig.host
    pool = [(rig.fce, rig.fch)]
    pool += [(rig.fce.clone(), rig.fch.clone()) for _ in range(copies - 1)]
    host.run(rig.launch)
    host.next_step()
    graph = host.capture(rig.launch)
    ctas = rig.task_ctas()
    rows = []
    for i in range(n):
        rig.new_inputs(70 + i)
        fce, fch = pool[i % copies]
        host.set_ptr(host.n_layers, LY.G_MTP_FCE, fce)
        host.set_ptr(host.n_layers, LY.G_MTP_FCH, fch)
        graph.replay()
        torch.cuda.synchronize()
        tl = host.timeline
        t0 = int(tl[:, MTP_ENTER].min())
        rows.append([int(tl[ctas, p].max()) - t0 for p in pts])
    assert host.error_words() == [0, 0, 0]
    t = torch.tensor(rows, dtype=torch.float64) * TICK_US
    return t.median(dim=0).values.tolist(), t.min(dim=0).values.tolist()


@pytest.mark.parametrize("packed", [False, True], ids=["inplace", "packed"])
@pytest.mark.parametrize("R,L", CASES)
def test_mtp_latency(R, L, packed):
    """The stage inside a CUDA graph replay, cold weights and new tokens. The build
    has no timeline mark inside the stage (a mark's lane condition waits until the
    weight loads in flight are accepted); ``test_mtp_latency_breakdown`` has them."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import mtp as MT

    _latency_case(R, L, MT.MtpTune(packed=packed, marks=False), packed, "")


@pytest.mark.parametrize("packed", [False, True], ids=["inplace", "packed"])
@pytest.mark.parametrize("R,L", SPIN_CASES)
def test_mtp_latency_spin(R, L, packed):
    """``test_mtp_latency`` of the ``sync="spin"`` build (first run after the repair)."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import mtp as MT

    tune = MT.MtpTune(packed=packed, sync="spin", marks=0)
    _latency_case(R, L, tune, packed, " sync=spin")


def _latency_case(R, L, tune, packed, label):
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import mtp as MT

    rig = Rig(R, L, seed=5, stamps=True, dbg=False, tune=tune)
    med, best = _time(rig, (MT.MTP_POINT,))
    print(
        f"\nS9_TIME mtp R={R} L={L} weights={'packed' if packed else 'in place'}{label}: mtp_h "
        f"pairs issued {med[0]:.2f} us (min {best[0]:.2f})"
    )
    S = rig.S
    h = rig.host.region(0, "mtp_h")[:, 0].contiguous().view(C.BF16).view(S, C.HC_DIM)
    ssq = (
        rig.host.region(0, "mtp_ssq")[:, 0]
        .contiguous()
        .view(torch.float32)
        .view(S, C.HC, LY.NPART)
    )
    rig.check(h, ssq, "timing build")


@pytest.mark.parametrize("L", [4, 1])
def test_mtp_latency_breakdown(L):
    """Where the time goes at R = 1 (SGLang's weights in place): marks inside the
    stage (each of them costs a wait under the stream)."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import mtp as MT

    rig = Rig(1, L, seed=5, stamps=True, dbg=False, tune=MT.MtpTune())
    names = ("loads issued", "rows staged", "WMMAs done", "mtp_h pairs issued")
    pts = (MT.MTP_ISSUED_POINT, MT.MTP_STAGED_POINT, MT.MTP_MMA_POINT, MT.MTP_POINT)
    med, _ = _time(rig, pts)
    print(
        f"\nS9_TIME mtp R=1 L={L} breakdown (us, last task CTA): "
        + ", ".join(f"{n} {m:.2f}" for n, m in zip(names, med))
    )


@pytest.mark.parametrize("L", [4, 1])
def test_mtp_latency_spin_profile(L):
    """The staging of the ``sync="spin"`` build without weight traffic, with a mark
    after each pass (no load is in flight, so the marks cost nothing): what the
    instructions alone take (first run after the repair)."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import mtp as MT

    tune = MT.MtpTune(sync="spin", dry=True, marks=2)
    rig = Rig(1, L, seed=5, stamps=True, dbg=False, tune=tune)
    names = (
        "loads issued",
        "pass 1 done",
        "rstd there",
        "pass 2 done",
        "rows staged",
        "WMMAs done",
        "mtp_h pairs issued",
    )
    pts = (
        MT.MTP_ISSUED_POINT,
        MT.MTP_P1_POINT,
        MT.MTP_RSTD_POINT,
        MT.MTP_P2_POINT,
        MT.MTP_STAGED_POINT,
        MT.MTP_MMA_POINT,
        MT.MTP_POINT,
    )
    med, _ = _time(rig, pts)
    print(
        f"\nS9_TIME mtp R=1 L={L} sync=spin, no weight traffic (us, thread 0 of the last task "
        "CTA): " + ", ".join(f"{n} {m:.2f}" for n, m in zip(names, med))
    )
