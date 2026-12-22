# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next gfx1250 PLE block (``gfx1250/stages/ple.py``: ``stage_ple_proj``,
``stage_ple_apply``) on one MI455 (256 CTAs x 512 threads) through the stage harness,
against SGLang's own ops and a model of them with every rounding point written out
(``s9/s9_common.py``).

What is asserted:

* the reference: the model reproduces SGLang's PLE (``grouped_gemma_rmsnorm``,
  ``fused_qwen4_gate_reduce``, ``fused_qwen4_verify_conv`` with torch's bf16 depthwise
  conv) on random inputs (``test_ple_model_is_sglangs``);
* ``ple_kv``: inside the BF16-GEMM band of the float64 product (relative error <=
  1e-6 of the row's largest value before the bf16 rounding);
* the two scalars a reducer publishes per (token, branch): the gate activation within
  one bf16 ulp of the model's on the launch's own ``ple_kv`` (its reductions sum in
  another order), ``rc`` within 1e-5;
* given those scalars, everything else is the launch's element-wise arithmetic: the
  windows written to the verify scratch are bit-identical to the model's, ``ple_h``
  within one bf16 ulp of the added PLE output (the hardware exp of the SiLU);
* against SGLang end to end (its own GEMM, norms and gate): ``ple_h`` and the windows
  within ``E2E_REL`` of the largest value, at least ``E2E_SAME`` bit-identical;
* ``ple_ssq``: the sums of squares of the published ``ple_h``;
* a pad request: h unchanged, zero windows; only the step's rows of the verify
  scratch written, the committed state untouched; S = 4 and 8; eager and under CUDA
  graph replay with new inputs every replay; latency inside a graph replay (printed).
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "s9"))

import s9_common as C  # noqa: E402

pytestmark = pytest.mark.skipif(not C.on_gfx1250(), reason="needs a gfx1250 GPU")

L = 4
SENT = 123.0  # sentinel of the verify scratch rows the stage must not write
TICK_US = 1.0e6 / 99.85e6
# end to end against SGLang (another GEMM order, another norm sum order): a flip of a
# gate activation moves a whole (token, branch) by one bf16 ulp of the activation
E2E_REL, E2E_SAME = 2.0e-2, 0.90


class Rig:
    def __init__(
        self, R, seed=0, pad=(), stamps=False, what="both", tune=None, red=None
    ):
        self.R, self.S, self.what, self.tune = R, R * L, what, tune
        self.red = red
        self.W = C.ple_weights(seed)
        self.b = C.Batch(R, L, seed=seed, pad=pad)
        self.emb, self.h = C.ple_inputs(self.S, seed)
        self.state = C.ple_state(self.b.n_slots, seed)
        # SGLang's verify scratch [spec rows + 1][draft tokens][10240][9]; a spare row
        self.iwin = torch.full(
            (R + 1, L, C.HC_DIM, C.SLEN), SENT, dtype=C.BF16, device="cuda"
        )
        self.spare_rows = True
        self._wire(stamps)

    @classmethod
    def from_step(cls, st, W, what="both"):
        """A recorded SGLang verify (B2's fixture step ``st``, target weights ``W``):
        its batch, its pools before the forward, the n-gram embedding and the streams
        after layer 0 of SGLang's own forward."""
        o = cls.__new__(cls)
        pools = st.pools()
        o.b = C.Batch.from_step(st, pools)
        o.R, o.S, o.what, o.tune, o.red = o.b.R, o.b.S, what, None, None
        o.W = C.fx_ple_weights(W)
        o.emb = st.trace["prelude"]["ngram_emb"].clone()
        o.h = st.trace["layers"][0]["h"].clone()
        o.state = pools["short_conv"]
        o.iwin = pools["short_conv_ist"]
        o.spare_rows = False
        o._wire(False)
        return o

    def _wire(self, stamps):
        from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
        from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.ple import P_PLE_WV, PLE_SC

        W, R = self.W, self.R
        kw = dict(ple_ist_row=self.iwin.stride(0), map_i64=self.b.map_i64)
        self.host = host = C.make_host(C.ple_key(R, L, **kw), stamps=stamps)
        self.b.set_pointers(host)
        self.wk, self.wv = self.kernel_weights(W["key"], W["value"])
        host.set_ptr(0, LY.P_PLE_W, self.wk)
        host.set_ptr(0, P_PLE_WV, self.wv)
        host.set_ptr(0, LY.P_PLE_NK, W["nk"])
        host.set_ptr(0, LY.P_PLE_NQ, W["nq"])
        host.set_ptr(0, LY.P_PLE_NC, W["nc"])
        host.set_ptr(0, LY.P_PLE_CW, W["cw"])
        host.set_ptr(0, LY.P_PLE_STATE, self.state)
        host.set_ptr(0, LY.P_PLE_ISTATE, self.iwin)
        host.set_ptr(host.n_layers, LY.G_PLE_EMB, self.emb)
        host.h_in.copy_(self.h)
        self.sc = PLE_SC
        self.launch = C.build_ple(
            R,
            L,
            stamps=stamps,
            what=self.what,
            tune=self.tune,
            red=self.red,
            **kw,
        )

    def kernel_weights(self, key, val):
        """The projection weights as the build reads them: SGLang's params in place,
        or tile-packed copies (a measured variant)."""
        from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.ple import pack_bf16_tiles

        if self.tune is not None and dict(
            self.tune._asdict() if hasattr(self.tune, "_asdict") else self.tune
        ).get("packed"):
            return pack_bf16_tiles(key), pack_bf16_tiles(val)
        return key, val

    # ---- the batch's layout as SGLang's _prepare_ple_batch resolves it
    def layout(self):
        valid = self.b.valid_rows()
        slots = torch.where(valid, self.b.slots, 0)
        return slots, valid.repeat_interleave(L)

    def new_inputs(self, seed):
        emb, h = C.ple_inputs(self.S, seed)
        self.emb.copy_(emb)
        self.h.copy_(h)
        self.host.h_in.copy_(h)
        self.state.copy_(C.ple_state(self.b.n_slots, seed))
        self.iwin.fill_(SENT)

    def sglang_kv(self):
        return C.bf16_linear_sglang(self.emb, self.W["key"]), C.bf16_linear_sglang(
            self.emb, self.W["value"]
        )

    def sglang(self, key=None, val=None):
        """SGLang's PLE on the rig's inputs -> (gv, gvn, out, h2, windows [R, L, C, 9])."""
        if key is None:
            key, val = self.sglang_kv()
        slots, valid_tok = self.layout()
        iwin = torch.zeros(self.R + 1, L, C.HC_DIM, C.SLEN, dtype=C.BF16, device="cuda")
        gv, gvn, out, h2 = C.ple_apply_sglang(
            key.contiguous(),
            val.contiguous(),
            self.h,
            self.W,
            self.state,
            slots,
            valid_tok,
            L,
            iwin,
        )
        return gv, gvn, out, h2, iwin[: self.R]

    # ---- the launch's outputs
    def outputs(self, region=None):
        host, S = self.host, self.S
        rd = (lambda n, p: host.read(0, n, p)) if region is None else region
        out = {}
        if self.what in ("proj", "both", "proj_mb", "parts"):
            kv = rd("ple_kv", None).view(S, -1)
            out["key"], out["val"] = (
                kv[:, : C.HC_DIM].contiguous(),
                kv[:, C.HC_DIM :].contiguous(),
            )
        if self.what in ("apply", "both", "parts", "apply_done"):
            out["h2"] = rd("ple_h", None).view(S, C.HC_DIM)
            out["ssq"] = rd("ple_ssq", None).view(S, C.HC, -1)
            sc = rd(self.sc, 2 * C.HC * S).view(S, C.HC, 2)
            out["act"], out["rc"] = sc[..., 0].contiguous(), sc[..., 1].contiguous()
            out["win"] = self.iwin[: self.R].clone()
        return out

    def check(self, o, key=None, val=None, what="", e2e=True):
        """``o``: the launch's outputs; ``key`` / ``val``: the ``ple_kv`` the apply
        stage read (default: the launch's own)."""
        S, R, W = self.S, self.R, self.W
        slots, valid_tok = self.layout()
        if "key" in o:
            for name, w in (("key", W["key"]), ("val", W["value"])):
                ref = self.emb.double() @ w.double().T
                bad = C.in_band(o[name], *C.band(ref))
                assert bad == 0, (
                    f"{what}: {bad} {name} outputs outside the BF16-GEMM band"
                )
            key, val = o["key"], o["val"]
        if "h2" not in o:
            return {}
        # the reducers' scalars against the model on the same ple_kv
        m = C.ple_model(key, val, self.h, W, self.state, slots, valid_tok, L)
        act_ulp = C.ulp_stats(o["act"], m["act"])
        assert act_ulp[1] <= 1.0, (
            f"{what}: gate activation {act_ulp} (more than one bf16 ulp)"
        )
        rc_rel = float(((o["rc"] - m["rc"]).abs() / m["rc"]).max())
        assert rc_rel <= 1e-5, f"{what}: rc off by {rc_rel}"
        # given the scalars, the launch's arithmetic
        m2 = C.ple_model(
            key,
            val,
            self.h,
            W,
            self.state,
            slots,
            valid_tok,
            L,
            act=o["act"],
            rc=o["rc"],
        )
        win_bad = int((C.bits(o["win"]) != C.bits(m2["win"].to(C.BF16))).sum())
        assert win_bad == 0, f"{what}: {win_bad} window elements differ from the model"
        d = (o["h2"].float() - m2["h2"]).abs()
        ulp = torch.pow(
            2.0, torch.floor(torch.log2(m2["out"].abs().clamp_min(1e-30))) - 7
        )
        ulp_h = torch.pow(
            2.0, torch.floor(torch.log2(m2["h2"].abs().clamp_min(1e-30))) - 7
        )
        worst = float((d / torch.maximum(ulp, ulp_h)).max())
        h_same = float((d == 0).float().mean())
        assert worst <= 1.0, f"{what}: ple_h {worst} ulps from the model"
        assert h_same >= 0.995, (
            f"{what}: only {h_same} of ple_h bit-identical to the model"
        )
        # the sum-of-squares partials of what was published: 40 channels a partial
        ss = o["h2"].float().double().pow(2).view(S, C.HC, -1, 40).sum(-1)
        rel = float(((o["ssq"].double() - ss).abs() / ss.clamp_min(1e-12)).max())
        assert rel <= 1e-5, f"{what}: ple_ssq off by {rel}"
        # pad requests: nothing added, zero windows
        inv = ~valid_tok
        if bool(inv.any()):
            assert torch.equal(C.bits(o["h2"][inv]), C.bits(self.h[inv]))
            assert bool((o["win"].view(S, -1)[inv].float() == 0).all())
        # only this step's rows of the verify scratch
        if self.spare_rows:
            assert bool((self.iwin[R:].float() == SENT).all())
        stats = dict(act=act_ulp, rc=rc_rel, h_model=(h_same, worst))
        if e2e:
            _, _, out_s, h2_s, win_s = self.sglang()
            hs = C.ulp_stats(o["h2"], h2_s)
            ws = C.ulp_stats(o["win"], win_s)
            assert hs[2] <= E2E_REL and ws[2] <= E2E_REL, f"{what}: vs SGLang {hs} {ws}"
            assert hs[0] >= E2E_SAME and ws[0] >= E2E_SAME, (
                f"{what}: vs SGLang {hs} {ws}"
            )
            stats.update(h_sglang=hs, win_sglang=ws)
        return stats


@pytest.mark.parametrize("R,pad", [(1, ()), (2, (1,))])
def test_ple_model_is_sglangs(R, pad):
    """The model against SGLang's ops on the same inputs (the proof of the reference):
    the conv, the output and the windows bit for bit given SGLang's gated values; the
    gate and the norms up to the order of their fp32 sums."""
    rig = Rig(R, seed=11 + R, pad=pad)
    slots, valid_tok = rig.layout()
    key, val = rig.sglang_kv()
    gv, gvn, out, h2, win = rig.sglang(key, val)
    W = rig.W
    # torch's depthwise conv sums the 4 taps in fp32 and rounds once (a rounding after
    # every tap, as a bf16 accumulator would do, is not what it computes)
    conv = lambda r: C.ple_conv_model(  # noqa: E731
        gv, gvn, rig.h, W, rig.state, slots, valid_tok, L, rounding=r
    )
    out_m, h2_m, win_m = conv("f32")
    s_out = C.ulp_stats(out_m, out)
    print(
        f"\nS9_REF conv model vs SGLang: fp32 taps, one rounding {s_out}; exact sum, one "
        f"rounding {C.ulp_stats(conv('f64')[0], out)}; a rounding a tap {C.ulp_stats(conv('tap')[0], out)}"
    )
    assert torch.equal(C.bits(win_m.to(C.BF16)), C.bits(win)), "windows"
    assert s_out[0] >= 0.9999 and s_out[1] <= 1.0, s_out
    assert C.ulp_stats(h2_m, h2)[0] >= 0.9999
    # the gate + norms: fp32 sums in another order than SGLang's kernels
    m = C.ple_model(key, val, rig.h, W, rig.state, slots, valid_tok, L)
    s_gv, s_gvn = C.ulp_stats(m["gv"], gv), C.ulp_stats(m["gvn"], gvn)
    s_h = C.ulp_stats(m["h2"], h2)
    print(f"S9_REF model vs SGLang: gv {s_gv} gvn {s_gvn} h2 {s_h}")
    assert s_gv[1] <= 1.0 and s_gv[0] >= 0.9, s_gv
    assert s_h[2] <= E2E_REL and s_h[0] >= E2E_SAME, s_h
    # a pad request
    if pad:
        inv = ~valid_tok
        assert bool((out[inv].float() == 0).all())
        assert bool((win.view(rig.S, -1)[inv].float() == 0).all())


@pytest.mark.parametrize(
    "R,pad", [(1, ()), (2, ()), (2, (1,)), (2, (0,)), (3, ()), (4, (2,))]
)
def test_ple_block_matches_sglang(R, pad):
    """``stage_ple_proj`` + ``stage_ple_apply`` as launch 1 runs them."""
    _block_case(R, pad)


@pytest.mark.parametrize("red", ["late4", "late8"])
@pytest.mark.parametrize(
    "R,pad", [(1, ()), (2, ()), (2, (1,)), (2, (0,)), (3, ()), (4, (2,))]
)
def test_ple_block_late_reducer_matches_sglang(R, pad, red):
    """``stage_ple_apply(red="late4" / "late8")``: the reducer that issues its value
    pairs early (written while the GPUs were paused: first run after the repair)."""
    _block_case(R, pad, red)


def _block_case(R, pad, red=None):
    rig = Rig(R, seed=R, pad=pad, red=red)
    host = rig.host
    state0 = rig.state.clone()
    host.run(rig.launch)
    assert host.error_words() == [0, 0, 0]
    stats = rig.check(rig.outputs(), what="eager")
    print(f"\nS9_STAT ple R={R} pad={pad} eager: {stats}")
    assert torch.equal(C.bits(rig.state), C.bits(state0)), (
        "the committed state was written"
    )
    host.next_step()

    # CUDA graph replay with new inputs (emb, h, committed windows) every replay
    names = ["ple_kv", "ple_h", "ple_ssq", rig.sc]
    outs = {n: torch.zeros_like(host.region(0, n)) for n in names}
    step0 = host.step

    def after():
        for n in names:
            outs[n].copy_(host.region(0, n))

    graph = host.capture(rig.launch, after=after)
    for i in range(2):
        rig.new_inputs(40 + i)
        graph.replay()
        torch.cuda.synchronize()

        def rd(n, pairs):
            reg = outs[n] if pairs is None else outs[n][:pairs]
            assert bool((reg[:, 1] == host_tag(step0 + i)).all()), (
                f"replay {i}: stale pairs in {n}"
            )
            v = reg[:, 0].contiguous()
            return v.view(C.BF16) if n in ("ple_kv", "ple_h") else v.view(torch.float32)

        stats = rig.check(rig.outputs(rd), what=f"replay {i}")
        print(f"S9_STAT ple R={R} pad={pad} replay {i}: {stats}")
    assert host.error_words() == [0, 0, 0]


def host_tag(step):
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    return LY.launch_tag(step, 0)


@pytest.mark.parametrize("R", [1, 2, 3, 4])
def test_ple_apply_on_sglangs_projections(R):
    """``stage_ple_apply`` alone on SGLang's own key / value projections (published by
    the host): the PLE after the GEMMs against SGLang's."""
    rig = Rig(R, seed=20 + R, what="apply")
    host = rig.host
    key, val = rig.sglang_kv()
    kv = torch.cat([key, val], dim=1).contiguous()
    host.publish(0, "ple_kv", kv)
    host.run(rig.launch)
    assert host.error_words() == [0, 0, 0]
    stats = rig.check(rig.outputs(), key=key, val=val, what="apply")
    print(f"\nS9_STAT ple_apply R={R} on SGLang's projections: {stats}")
    # every pair the stage must write, and no other pair of its outputs
    S = rig.S
    assert int(host.written(0, "ple_h").sum()) == S * C.HC_DIM // 2
    assert int(host.written(0, "ple_ssq").sum()) == S * C.HC * 64
    assert int(host.written(0, rig.sc).sum()) == 2 * C.HC * S


# what the block may differ from SGLang's own forward by: the projections come from
# another fp32 sum order, the output and the windows follow. Every element within one
# bf16 step of its row's largest magnitude (2^-7 max|row|: ``s9_common.row_err``; B2's
# measure in steps of the element itself is printed: a GEMM output or a stream
# element near zero is tens of its own steps off), and the share below bit-identical
ROW_ERR = 2.0**-7
KV_SAME, H_SAME, WIN_SAME = 0.98, 0.99, 0.995


@pytest.mark.parametrize(
    "name", ["r1", "r2", "r3", "r4"], ids=["S4", "S8", "S12", "S16"]
)
def test_ple_against_sglangs_forward(name, fixture_of):
    """B2's fixtures: verify steps SGLang itself ran on the tiny model. The launch
    gets SGLang's n-gram embedding, its streams after layer 0 and its pools; its
    ``ple_kv`` / ``ple_h`` and the verify scratch are compared with what SGLang's
    forward computed and left (B2's oracle), besides this file's own checks."""
    from qwen38_gfx1250 import reference as REF

    fx = fixture_of(name)
    W = fx.weights("verify")
    for i in C.fx_steps(fx, "verify"):
        st = fx.step("verify", i)
        rig = Rig.from_step(st, W)
        state0 = rig.state.clone()
        rig.host.run(rig.launch)
        assert rig.host.error_words() == [0, 0, 0]
        o = rig.outputs()
        what = f"{name} verify {i}"
        rig.check(o, what=what, e2e=False)  # band, reducers, model, ssq, pad rows
        assert torch.equal(C.bits(rig.state), C.bits(state0)), (
            "the committed state was written"
        )
        # ---- B2's oracle: SGLang's own values
        regions = REF.layer_trace(st.trace, st.batch, 1, W)["regions"]
        post = st.post()
        kv = C.steps_report(
            torch.cat([o["key"], o["val"]], dim=1), regions["ple_kv"].value
        )
        h = C.steps_report(o["h2"], regions["ple_h"].value)
        win = C.steps_report(rig.iwin, post["short_conv_ist"])
        print(
            f"\nS9_ORACLE ple {what}: ple_kv {kv.same_bits}/{kv.total} bit-identical, max "
            f"{kv.max_ulp:g} steps; ple_h {h.same_bits}/{h.total}, max {h.max_ulp:g}; verify "
            f"scratch (whole pool) {win.same_bits}/{win.total}, max {win.max_ulp:g}"
        )
        S = rig.S
        e_kv = C.row_err(
            torch.cat([o["key"], o["val"]], dim=1), regions["ple_kv"].value, S
        )
        e_h = C.row_err(o["h2"], regions["ple_h"].value, S)
        n_win = rig.iwin.shape[0] * rig.iwin.shape[1]
        e_win = C.row_err(rig.iwin, post["short_conv_ist"], n_win)
        print(
            f"S9_ORACLE ple {what}: max error / row max: ple_kv {e_kv:.3g}, ple_h {e_h:.3g}, "
            f"verify scratch {e_win:.3g}"
        )
        assert e_kv <= ROW_ERR and kv.same_bits >= KV_SAME * kv.total, (e_kv, str(kv))
        assert e_h <= ROW_ERR and h.same_bits >= H_SAME * h.total, (e_h, str(h))
        assert e_win <= ROW_ERR and win.same_bits >= WIN_SAME * win.total, (
            e_win,
            str(win),
        )
        # the rows of the scratch the step does not own are SGLang's, untouched
        R = rig.R
        assert torch.equal(C.bits(rig.iwin[R:]), C.bits(post["short_conv_ist"][R:]))
        # SGLang's projections are inside the same band (the criterion is SGLang's own)
        for nm, w in (("key", rig.W["key"]), ("value", rig.W["value"])):
            ref = rig.emb.double() @ w.double().T
            assert C.in_band(st.trace["layers"][1]["ple"][nm], *C.band(ref)) == 0


# ---- the pieces a launch plan may rearrange (the projection next to the prelude in
# launch 0, on the CTAs its stages leave idle; the apply stage in launch 1)
@pytest.mark.parametrize("R", [1, 2])
def test_ple_projection_from_mailbox(R):
    """The projection with emb as tagged pairs of this launch (``stage_prelude(emb_mb=)``)."""
    rig = Rig(R, seed=40 + R, what="proj_mb")
    host = rig.host
    host.publish(0, "ple_h", rig.emb)
    host.run(rig.launch)
    assert host.error_words() == [0, 0, 0]
    rig.check(rig.outputs(), what="proj_mb")
    assert int(host.written(0, "ple_kv").sum()) == rig.S * 6400


@pytest.mark.parametrize("R", [1, 2])
def test_ple_projection_in_parts(R):
    """The projection as two ``ple_proj_part`` calls on two sets of CTAs, then the
    apply stage: the same block."""
    rig = Rig(R, seed=50 + R, what="parts")
    host = rig.host
    host.run(rig.launch)
    assert host.error_words() == [0, 0, 0]
    stats = rig.check(rig.outputs(), what="parts")
    print(f"\nS9_STAT ple parts R={R}: {stats}")


@pytest.mark.parametrize("R", [1, 2])
def test_ple_apply_on_an_earlier_launchs_projections(R):
    """``kv=("done", ...)``: the apply stage reads ``ple_kv`` pairs whose tags are not
    this launch's (an earlier launch wrote them)."""
    rig = Rig(R, seed=60 + R, what="apply_done")
    host = rig.host
    key, val = rig.sglang_kv()
    host.publish(0, "ple_kv", torch.cat([key, val], dim=1).contiguous(), tag=7)
    host.run(rig.launch)
    assert host.error_words() == [0, 0, 0]
    stats = rig.check(rig.outputs(), key=key, val=val, what="apply_done")
    print(f"\nS9_STAT ple apply_done R={R}: {stats}")


def _time(rig, pts, n=30, copies=4):
    """Medians / minima (us from the first CTA's entry of the block) over ``n`` graph
    replays of the stamps ``pts`` (the last CTA of each). The weights rotate through
    ``copies`` copies (4 x 65.5 MB > the 192 MB L2), so every replay streams them
    from HBM as a serving step does."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.ple import P_PLE_WV, PLE_ENTER

    host = rig.host
    pool = [(rig.wk, rig.wv)]
    pool += [(rig.wk.clone(), rig.wv.clone()) for _ in range(copies - 1)]
    host.run(rig.launch)
    host.next_step()
    graph = host.capture(rig.launch)
    rows = []
    for i in range(n):
        rig.new_inputs(60 + i)
        k, v = pool[i % copies]
        host.set_ptr(0, LY.P_PLE_W, k)
        host.set_ptr(0, P_PLE_WV, v)
        graph.replay()
        torch.cuda.synchronize()
        tl = host.timeline
        t0 = int(tl[:, PLE_ENTER].min())
        rows.append([int(tl[:, p].max()) - t0 for p in pts])
    assert host.error_words() == [0, 0, 0]
    t = torch.tensor(rows, dtype=torch.float64) * TICK_US
    return t.median(dim=0).values.tolist(), t.min(dim=0).values.tolist()


@pytest.mark.parametrize("packed", [False, True], ids=["inplace", "packed"])
@pytest.mark.parametrize("R", [1, 2])
def test_ple_latency(R, packed):
    """The block inside a CUDA graph replay, cold weights. The build has no timeline
    mark inside the projection (a mark's lane condition waits until the weight loads
    in flight are accepted); ``test_ple_latency_breakdown`` has them."""
    _latency_case(R, packed)


@pytest.mark.parametrize("packed", [False, True], ids=["inplace", "packed"])
@pytest.mark.parametrize("R", [1, 2])
def test_ple_latency_late_reducer(R, packed):
    """``test_ple_latency`` with ``red="late4"`` (first run after the repair)."""
    _latency_case(R, packed, "late4")


def _latency_case(R, packed, red=None):
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import ple as P

    tune = P.ProjTune(packed=packed, marks=False)
    rig = Rig(R, seed=30 + R, stamps=True, tune=tune, red=red)
    pts = (P.PLE_PROJ_POINT, P.PLE_RED_POINT, P.PLE_APPLY_POINT)
    med, best = _time(rig, pts)
    f = lambda v: " / ".join(f"{x:.2f}" for x in v)  # noqa: E731
    print(
        f"\nS9_TIME ple R={R} weights={'packed' if packed else 'in place'} reducer="
        f"{red or 'poll8'}: projection pairs issued / reducers done / ple_h pairs issued: "
        f"{f(med)} us (min {f(best)})"
    )
    # the last replay's outputs (the step has moved on since)
    host = rig.host
    step = host.step - 1

    def rd(n, pairs):
        reg = host.region(0, n) if pairs is None else host.region(0, n)[:pairs]
        assert bool((reg[:, 1] == host_tag(step)).all()), f"stale pairs in {n}"
        v = reg[:, 0].contiguous()
        return v.view(C.BF16) if n in ("ple_kv", "ple_h") else v.view(torch.float32)

    rig.check(rig.outputs(rd), what="timing build", e2e=False)


def test_ple_latency_breakdown():
    """Where the time goes at R = 1 (SGLang's weights in place): marks inside the
    projection and the apply stage (each mark inside the projection costs a wait)."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages import ple as P

    rig = Rig(1, seed=31, stamps=True, tune=P.ProjTune())
    names = (
        "loads issued",
        "emb staged",
        "WMMAs done",
        "projection pairs issued",
        "a reducer's poll done",
        "reducers done",
        "a channel poll done",
        "ple_h pairs issued",
    )
    pts = (
        P.PLE_ISSUED_POINT,
        P.PLE_STAGED_POINT,
        P.PLE_MMA_POINT,
        P.PLE_PROJ_POINT,
        P.PLE_RPOLL_POINT,
        P.PLE_RED_POINT,
        P.PLE_CPOLL_POINT,
        P.PLE_APPLY_POINT,
    )
    med, best = _time(rig, pts)
    print(
        "\nS9_TIME ple R=1 breakdown (us, last CTA): "
        + ", ".join(f"{n} {m:.2f}" for n, m in zip(names, med))
    )
