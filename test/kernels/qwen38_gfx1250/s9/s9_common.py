# SPDX-License-Identifier: Apache-2.0
"""Private helpers of the S9 stage tests (prelude, PLE block, MTP input fusion of the
Qwen3.8-Flash-Next gfx1250 monokernel): the stage launches, host-side fixtures, and
the references.

Two references for every stage:

* ``*_sglang``: SGLang's own ops on explicit tensors, called as SGLang's forward calls
  them (``fused_qwen4_ngram_hash``, ``grouped_gemma_rmsnorm``, ``fused_qwen4_gate_reduce``,
  ``fused_qwen4_verify_conv``, the unquantized-linear dispatch, ``gemma_rmsnorm``,
  ``F.linear``), with the batch layout of ``_prepare_ple_batch`` / ``_commit_ple_batch``;
* ``*_model``: the math in plain torch with every bf16 rounding point written out
  (sums in float64), which the kernel is compared with where SGLang's float order
  cannot be reproduced bit for bit. ``test_stage_*`` prove the models against the
  SGLang ops on random inputs first.
"""

import os

import torch
import torch.nn.functional as F

HIDDEN, HC, HC_DIM, EPS = 2560, 4, 10240, 1e-6
NH, NGRAM_DIM, HPN = 16, 160, 8
SLEN, DIL = 9, 3
EOS = 248044
VOCAB = 248320
BF16 = torch.bfloat16
GEMM_TOL = 1e-6  # BF16 GEMM against float64, relative to the row's largest |value|
# debugging: S9_STOP=0 builds the launches so that a wait that times out (S9_DEADLINE
# seconds) sets the guard's error words and runs on, instead of stopping with a GPU fault
DEV = os.environ.get("S9_DEVICE", "cuda")  # "cpu": dry runs of the references
STOP = os.environ.get("S9_STOP", "1") != "0"
DEADLINE = float(os.environ.get("S9_DEADLINE", "20"))


def on_gfx1250() -> bool:
    return bool(
        torch.cuda.is_available()
        and torch.version.hip
        and "gfx125" in torch.cuda.get_device_properties(0).gcnArchName
    )


# ---------------------------------------------------------------- stage launches
def verify_key(R, L=4, plan="gdn", **kw):
    from sgl_amd_mono.qwen38_flash_next.gfx1250.config import MonoBuild

    kw.setdefault("eos_token_id", EOS)
    kw.setdefault("pos_stride", 0)
    kw.setdefault("map_i64", True)
    return MonoBuild(plan=plan, nreq=R, ntok=L, **kw)


def prelude_key(R, L=4, **kw):
    return verify_key(R, L, prelude=True, first_src="embed", **kw)


def ple_key(R, L=4, **kw):
    return verify_key(R, L, ple_first=True, **kw)


def mtp_key(R, L, **kw):
    return verify_key(R, L, plan="qsa", first_src="mtp", final_mix=True, **kw)


def build_prelude(R, L=4, stamps=False, ids=True, emb_mb=False, **kw):
    """``stage_prelude`` alone (after the launch prologue); the ids go to G_TEST0.
    ``emb_mb``: emb also as tagged pairs of layer 0's (unused) ``ple_h`` region."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.prelude import stage_prelude

    def body_ids(c):
        stage_prelude(c, ids_out=c.gptr(LY.G_TEST0))

    def body_mb(c):
        stage_prelude(c, ids_out=c.gptr(LY.G_TEST0), emb_mb=c.mb(0, "ple_h"))

    def body(c):
        stage_prelude(c)

    assert ids or not emb_mb
    return build_stage_kernel(
        prelude_key(R, L, **kw),
        body_mb if emb_mb else (body_ids if ids else body),
        name=f"prelude_i{int(ids)}_m{int(emb_mb)}",
        prologue=True,
        stamps=stamps,
        stop=STOP,
    )


PLE_KINDS = ("proj", "apply", "both", "proj_mb", "parts", "apply_done")


def build_ple(R, L=4, stamps=False, what="both", tune=None, red=None, **kw):
    """The PLE block of layer 0 of the launch, h from ``h_in``. ``what``: "proj";
    "apply" (``ple_kv`` published by the host); "both" (as launch 1 runs them);
    "proj_mb" (the projection with emb from the mailbox region ``ple_h``, as a launch
    that runs it next to the prelude); "parts" (the projection in two pieces on two
    sets of CTAs, then the apply stage); "apply_done" (the apply stage on ``ple_kv``
    pairs an earlier launch wrote: read without their tags). ``tune``: a
    ``ple.ProjTune`` (or its fields as a dict) for the projection."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.ple import (
        ProjTune,
        ple_proj_part,
        stage_ple_apply,
        stage_ple_proj,
    )

    tune = ProjTune(**tune) if isinstance(tune, dict) else tune
    tag = "" if tune is None else "_" + "_".join(str(v) for v in tune)
    akw = {} if red is None else dict(red=red)
    tag += "" if red is None else f"_{red}"

    def src(c):
        return ("global", c.h_in, "global", c.gptr(LY.G_HIN_SSQ), LY.NPART)

    def body_proj(c):
        stage_ple_proj(c, 0, tune=tune)

    def body_apply(c):
        stage_ple_apply(c, 0, src(c), **akw)

    def body_both(c):
        stage_ple_proj(c, 0, tune=tune)
        c.fresh()
        stage_ple_apply(c, 0, src(c), **akw)

    def body_proj_mb(c):
        stage_ple_proj(c, 0, emb=("mb", c.mb(0, "ple_h")), tune=tune)

    def body_parts(c):
        # tiles [0, 500) on CTAs 0..199, tiles [500, 800) on CTAs 156..255
        stage_ple_proj(c, 0, part=ple_proj_part(c, 0, 500, c.bid, 200), tune=tune)
        c.fresh()
        stage_ple_proj(
            c, 0, part=ple_proj_part(c, 500, 300, c.bid - 156, 100), tune=tune
        )
        c.fresh()
        stage_ple_apply(c, 0, src(c), **akw)

    def body_apply_done(c):
        stage_ple_apply(c, 0, src(c), kv=("done", c.mb(0, "ple_kv")), **akw)

    body = {
        "proj": body_proj,
        "apply": body_apply,
        "both": body_both,
        "proj_mb": body_proj_mb,
        "parts": body_parts,
        "apply_done": body_apply_done,
    }[what]
    return build_stage_kernel(
        ple_key(R, L, **kw),
        body,
        name=f"ple_{what}{tag}",
        prologue=True,
        stamps=stamps,
        stop=STOP,
    )


def build_mtp(R, L, stamps=False, dbg=False, tune=None, **kw):
    """``stage_mtp_fusion`` alone (after the launch prologue): draft extend L = 4,
    draft decode L = 1. ``dbg``: the rows' rstd of every task CTA -> G_TEST0.
    ``tune``: an ``mtp.MtpTune`` (or its fields as a dict)."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import build_stage_kernel
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.mtp import (
        MtpTune,
        stage_mtp_fusion,
    )

    tune = MtpTune(**tune) if isinstance(tune, dict) else tune
    tag = "" if tune is None else "_" + "_".join(str(v) for v in tune)

    def body(c):
        stage_mtp_fusion(c, tune=tune)

    def body_dbg(c):
        stage_mtp_fusion(c, rstd_out=c.gptr(LY.G_TEST0), tune=tune)

    return build_stage_kernel(
        mtp_key(R, L, **kw),
        body_dbg if dbg else body,
        name=f"mtp_fusion_d{int(dbg)}{tag}",
        prologue=True,
        stamps=stamps,
        stop=STOP,
    )


# CPU compile cases (mono-wt/s9_scratch/cc.py s9_common:cases): the launches the tests
# build, so a GPU run finds them in the FlyDSL cache
def cases():
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.mtp import MtpTune
    from sgl_amd_mono.qwen38_flash_next.gfx1250.stages.ple import ProjTune

    out = []
    ictx = dict(ictx_row=(4 + 1) * 2)
    for R in (1, 2):
        out.append((f"s9_prelude_r{R}", build_prelude(R, **ictx)))
        out.append(
            (f"s9_prelude_r{R}_t", build_prelude(R, stamps=True, ids=False, **ictx))
        )
        out.append((f"s9_ple_r{R}", build_ple(R)))
        out.append((f"s9_ple_apply_r{R}", build_ple(R, what="apply")))
        out.append((f"s9_prelude_r{R}_mb", build_prelude(R, emb_mb=True, **ictx)))
        for what in ("proj_mb", "parts", "apply_done"):
            out.append((f"s9_ple_{what}_r{R}", build_ple(R, what=what)))
        for packed in (False, True):
            t = ProjTune(packed=packed, marks=False)
            out.append(
                (f"s9_ple_r{R}_t{int(packed)}", build_ple(R, stamps=True, tune=t))
            )
        for L in (4, 1):
            out.append((f"s9_mtp_r{R}_l{L}", build_mtp(R, L, dbg=True)))
            for packed in (False, True):
                t = MtpTune(packed=packed, marks=False)
                out.append(
                    (
                        f"s9_mtp_r{R}_l{L}_t{int(packed)}",
                        build_mtp(R, L, stamps=True, tune=t),
                    )
                )
    out.append(("s9_ple_r1_marks", build_ple(1, stamps=True, tune=ProjTune())))
    for L in (4, 1):
        out.append(
            (f"s9_mtp_r1_l{L}_marks", build_mtp(1, L, stamps=True, tune=MtpTune()))
        )
    # the variants written while the GPUs were paused (first run after the repair)
    for R in (1, 2):
        for red in ("late4", "late8"):
            out.append((f"s9_ple_r{R}_{red}", build_ple(R, red=red)))
        for packed in (False, True):
            t = ProjTune(packed=packed, marks=False)
            name = f"s9_ple_r{R}_late4_t{int(packed)}"
            out.append((name, build_ple(R, stamps=True, tune=t, red="late4")))
        for L in (4, 1):
            spin = MtpTune(sync="spin")
            out.append((f"s9_mtp_r{R}_l{L}_spin", build_mtp(R, L, dbg=True, tune=spin)))
            for packed in (False, True):
                t = MtpTune(packed=packed, sync="spin", marks=0)
                name = f"s9_mtp_r{R}_l{L}_spin_t{int(packed)}"
                out.append((name, build_mtp(R, L, stamps=True, tune=t)))
    for L in (4, 1):
        t = MtpTune(sync="spin", dry=True, marks=2)
        out.append((f"s9_mtp_r1_l{L}_spin_prof", build_mtp(1, L, stamps=True, tune=t)))
    return out


def case(name, R, L=4, stamps=0):
    f = {"prelude": build_prelude, "ple": build_ple}.get(name)
    if f is not None:
        return f(int(R), int(L), stamps=bool(stamps))
    if name.startswith("ple_"):
        return build_ple(int(R), int(L), stamps=bool(stamps), what=name[4:])
    assert name == "mtp", name
    return build_mtp(int(R), int(L), stamps=bool(stamps))


# ---------------------------------------------------------------- host fixtures
def make_host(key, stamps=False):
    from sgl_amd_mono.qwen38_flash_next.gfx1250.harness import StageHost

    return StageHost(key, deadline_s=DEADLINE, stamps=stamps)


class Batch:
    """The batch tensors of a launch (what SGLang's ForwardBatch holds) and the tables
    the launch prologue reads. ``slots[r]`` is request r's state slot (0: a pad
    request); ``out_cache_loc`` of a pad request is 0."""

    def __init__(self, R, L, seed=0, pad=(), vocab=VOCAB, n_slots=12, eos_at=()):
        g = torch.Generator().manual_seed(1000 + seed)
        S = R * L
        self.R, self.L, self.S = R, L, S
        ids = torch.randint(0, vocab, (S,), generator=g)
        for t in eos_at:
            ids[t] = EOS
        loc = torch.randint(1, 1 << 20, (S,), generator=g)
        req = torch.randperm(n_slots - 1, generator=g)[:R] + 1  # request pool rows
        mamba = torch.randperm(n_slots - 1, generator=g) + 1  # slot of every pool row
        mamba = torch.cat([torch.zeros(1, dtype=torch.long), mamba])
        for r in pad:
            loc[r * L : (r + 1) * L] = 0
            mamba[req[r]] = 0
        self.input_ids = ids.to(DEV)
        self.out_cache_loc = loc.to(DEV)
        self.req_pool_indices = req.to(DEV)
        self.mamba_map = mamba.to(DEV)  # int64 (map_i64)
        self.positions = (torch.arange(S) % L + 7).to(DEV)
        self.slots = self.mamba_map[self.req_pool_indices]
        self.n_slots = n_slots

    @classmethod
    def from_step(cls, st, pools):
        """The batch of a recorded SGLang forward (B2's ``fixtures.Step``) on its pools."""
        b = st.batch
        o = cls.__new__(cls)
        o.R, o.L, o.S = b.R, b.L, b.R * b.L
        o.input_ids = b.input_ids.clone()
        o.out_cache_loc = b.out_cache_loc.clone()
        o.req_pool_indices = b.req_pool_indices.clone()
        o.mamba_map = pools["mamba_map"]
        o.positions = b.positions.clone()
        o.slots = o.mamba_map[o.req_pool_indices.long()].long()
        o.n_slots = pools["short_conv"].shape[0] if "short_conv" in pools else 0
        assert (
            o.input_ids.dtype
            == o.out_cache_loc.dtype
            == o.req_pool_indices.dtype
            == torch.int64
        )
        assert o.positions.dtype == torch.int64 and o.positions.dim() == 1
        return o

    @property
    def map_i64(self):
        return self.mamba_map.dtype == torch.int64

    def set_pointers(self, host):
        from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

        g = host.n_layers
        host.set_ptr(g, LY.G_POS, self.positions)
        host.set_ptr(g, LY.G_REQ, self.req_pool_indices)
        host.set_ptr(g, LY.G_MAMBA_MAP, self.mamba_map)
        host.set_ptr(g, LY.G_SEQ, self.positions)
        host.set_ptr(g, LY.G_LOC, self.out_cache_loc)
        host.set_ptr(g, LY.G_INPUT_IDS, self.input_ids)

    def randomize(self, seed, vocab=VOCAB):
        """New tokens (in place: a captured graph reads the same buffers)."""
        g = torch.Generator().manual_seed(5000 + seed)
        self.input_ids.copy_(torch.randint(0, vocab, (self.S,), generator=g))

    def valid_rows(self):
        return self.slots.ne(0) & self.out_cache_loc.view(self.R, self.L).ne(0).any(
            dim=1
        )


# ---------------------------------------------------------------- B2's fixtures
def fx_steps(fx, kind):
    """The indices of the recorded forwards of ``kind`` (verify / draft_extend /
    draft_decode) of a B2 fixture."""
    return [i for k, i in fx.kinds() if k == kind]


def fx_ngram(W):
    """(multipliers, vocab sizes, offsets, FP8 table, scale) of the fixture's target."""
    e = "model.layers.1.ple.ple_embedding."
    return (
        W[e + "layer_multipliers"],
        W[e + "ngram_heads_vocab_sizes"],
        W[e + "ngram_heads_offsets"],
        W[e + "ngram_embedding.weight"],
        W[e + "ngram_embedding.weight_scale"],
    )


def fx_ple_weights(W):
    p = "model.layers.1.ple."
    return {
        "key": W[p + "key_proj.weight"],
        "value": W[p + "value_proj.weight"],
        "nk": W[p + "norm_key.weight"],
        "nq": W[p + "norm_query.weight"],
        "nc": W[p + "norm_conv.weight"],
        "cw": W[p + "conv1d.weight"],
    }


def fx_mtp_weights(W):
    return {
        "fce": W["fc_embedding.weight"],
        "fch": W["fc_hidden.weight"],
        "pe": W["pre_fc_norm_embedding.weight"],
        "ph": W["pre_fc_norm_hidden.weight"],
    }


def steps_report(got, want):
    """B2's comparison of two bf16 tensors in bf16 steps (``mailbox_host.compare``,
    mode "ulp" with no limit) -> its ``Report`` (``same_bits``, ``total``, ``max_ulp``)."""
    from qwen38_gfx1250 import mailbox_host as MH
    from qwen38_gfx1250 import reference as REF

    n = want.shape[0]
    return MH.compare(
        got.to(BF16).reshape(n, -1),
        REF.Expect(want.to(BF16).reshape(n, -1), "ulp", 1e30),
    )


def row_err(got, want, rows):
    """max |got - want| as a fraction of the largest magnitude of ``want``'s row (the
    two as [rows, -1]; a row of zeros counts 1): a bf16 step of a row's largest
    element is 2^-8 .. 2^-7 of it. The distance in steps of the element itself
    (B2's measure) says little for an element far below its row's scale: a sum of
    terms that cancel, or a GEMM output near zero, is many of its own steps off."""
    g = got.float().reshape(rows, -1)
    w = want.float().reshape(rows, -1)
    top = w.abs().amax(1, keepdim=True).clamp_min(1.0e-30)
    return float(((g - w).abs() / top).max())


def bits(t):
    return t.contiguous().view(torch.int16)


def bfr(x):
    """float32 -> bf16 (RNE) -> float32."""
    return x.to(BF16).to(torch.float32)


# ---------------------------------------------------------------- n-gram (prelude)
def ngram_meta(vocab_base, seed=1234, vocab_size=VOCAB, real=True):
    """(multipliers [3], head vocab sizes [16], head offsets [16], padded rows) as
    SGLang's ``Qwen4ExpNGramEmbedding`` builds them for PLE layer index 0 (``real``:
    through its own methods)."""
    from types import SimpleNamespace

    from sglang.srt.models.qwen4_exp import Qwen4ExpNGramEmbedding as E

    ns = SimpleNamespace(
        config=SimpleNamespace(seed=seed),
        unigram_vocab_size=vocab_size,
        ple_layer_index=0,
        ngram_heads=NH,
        ngram_vocab_size_base=vocab_base,
        _PRIME_1=E._PRIME_1,
        _SPLITMIX_GAMMA=E._SPLITMIX_GAMMA,
        _MASK64=E._MASK64,
        _splitmix64=E._splitmix64,
        _find_nth_prime_after=E._find_nth_prime_after,
    )
    mult = E._build_layer_multipliers(ns, 3)
    sizes, offsets, total = E._build_head_vocab_and_offsets(ns)
    rows = -(-total // 128) * 128
    return mult, torch.tensor(sizes), torch.tensor(offsets), rows


def ngram_table(rows, seed=0):
    """A random FP8 E4M3 table [rows, 160] on the GPU without NaN codes."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    out = torch.empty(rows, NGRAM_DIM, dtype=torch.uint8, device=DEV)
    step = 1 << 22
    for i in range(0, rows, step):
        n = min(step, rows - i)
        t = torch.randint(
            0, 256, (n, NGRAM_DIM), generator=g, device=DEV, dtype=torch.uint8
        )
        t[(t & 0x7F) == 0x7F] = 0x30  # 0x7F / 0xFF are NaN
        out[i : i + n] = t
    return out.view(torch.float8_e4m3fn)


def ngram_window(b: Batch, ctx):
    """(context [R, 2 + L], valid_rows [R], effective slots [R]): ``_prepare_ple_batch``
    for a target verify with full rows."""
    valid = b.valid_rows()
    slots = torch.where(valid, b.slots, 0)
    padded = torch.where(valid.view(-1, 1), b.input_ids.view(b.R, b.L), EOS)
    return torch.cat([ctx[slots], padded], dim=1), valid, slots


def ngram_ids_model(contexts, mult, vocab, off):
    """The 16 ids of [n, 3] windows, int64 torch ops (the fused hash kernel's math)."""
    t0, t1, t2 = contexts[:, 0], contexts[:, 1], contexts[:, 2]
    p2 = torch.where((t0 == EOS) | (t1 == EOS), EOS, t0)
    mix2 = (t2 * mult[0]) ^ (t1 * mult[1])
    mix3 = mix2 ^ (p2 * mult[2])
    mixed = torch.cat(
        [mix2.view(-1, 1).expand(-1, HPN), mix3.view(-1, 1).expand(-1, HPN)], dim=1
    )
    return torch.remainder(mixed, vocab.view(1, -1)) + off.view(1, -1)


def ngram_ids_sglang_generic(context, mult, vocab, off):
    """SGLang's unfused ``_hash_contexts`` on the [R, 2 + L] window tensor (its own
    method, run on a stand-in module) -> ids of rows (r, j) [R * L, 16]."""
    from types import SimpleNamespace

    from sglang.srt.models.qwen4_exp import Qwen4ExpNGramEmbedding as E

    ns = SimpleNamespace(eos_token_id=EOS)
    R, W = context.shape
    L = W - 2
    ctxs = context.unfold(1, 3, 1).reshape(R * L, 3)
    shifted = [ctxs] + [E._shift_right_ignore_eos(ns, ctxs, s) for s in (1, 2)]
    blocks = []
    for ngram in (2, 3):
        mix = shifted[0] * mult[0]
        for pos in range(1, ngram):
            mix = torch.bitwise_xor(mix, shifted[pos] * mult[pos])
        h0 = (ngram - 2) * HPN
        ids = torch.remainder(
            mix[:, -1:].unsqueeze(-1), vocab[h0 : h0 + HPN].view(1, 1, -1)
        )
        blocks.append((ids + off[h0 : h0 + HPN].view(1, 1, -1))[:, 0])
    return torch.cat(blocks, dim=-1)


def prelude_sglang(b: Batch, ctx, mult, vocab, off, table, scale):
    """What SGLang's forward computes / writes for the batch -> (ids [S, 16] int64, emb
    bf16 [S, 2560], the verify scratch's context rows int64 [R, L, 2])."""
    from sglang.kernels.ops.embeddings.qwen4_ngram import fused_qwen4_ngram_hash

    context, valid, _ = ngram_window(b, ctx)
    contexts = context.unfold(1, 3, 1).reshape(b.S, 3).contiguous()
    ids = fused_qwen4_ngram_hash(contexts, mult, vocab, off, EOS)
    rows = table.view(torch.uint8)[ids].view(
        torch.float8_e4m3fn
    )  # the embedding gather
    emb = (rows.to(BF16) * scale).flatten(start_dim=-2)
    steps = context.unfold(1, 2, 1)[:, 1:]
    ictx = torch.where(valid.view(-1, 1, 1), steps, torch.full_like(steps, EOS))
    return ids, emb, ictx


# ---------------------------------------------------------------- PLE
def ple_weights(seed=0, scale=1.0):
    g = torch.Generator().manual_seed(200 + seed)

    def rnd(*shape, s=1.0):
        return (torch.randn(*shape, generator=g) * s).to(BF16).to(DEV)

    return {
        "key": rnd(HC_DIM, HIDDEN, s=0.03 * scale),
        "value": rnd(HIDDEN, HIDDEN, s=0.03 * scale),
        "nk": rnd(HC_DIM, s=0.2),
        "nq": rnd(HC_DIM, s=0.2),
        "nc": rnd(HC_DIM, s=0.2),
        "cw": rnd(HC_DIM, 1, 4, s=0.5),
    }


def ple_inputs(S, seed=0):
    """(emb bf16 [S, 2560], h bf16 [S, 10240]) with rows of different magnitude."""
    g = torch.Generator().manual_seed(300 + seed)
    emb = torch.randn(S, HIDDEN, generator=g) * torch.logspace(-0.5, 0.5, S).view(-1, 1)
    h = torch.randn(S, HC_DIM, generator=g) * torch.logspace(0.5, -0.5, S).view(-1, 1)
    return emb.to(BF16).to(DEV), h.to(BF16).to(DEV)


def ple_state(n_slots, seed=0):
    g = torch.Generator().manual_seed(400 + seed)
    return torch.randn(n_slots, HC_DIM, SLEN, generator=g).to(BF16).to(DEV)


def bf16_linear_sglang(x, w):
    """An unquantized bf16 linear through SGLang's own dispatch."""
    from types import SimpleNamespace

    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    return UnquantizedLinearMethod().apply(SimpleNamespace(weight=w), x)


def gnorm_sglang(x, w):
    from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import grouped_gemma_rmsnorm

    return grouped_gemma_rmsnorm(x.contiguous(), w, HIDDEN, EPS)


def ple_apply_sglang(key, val, h, W, state, slots, valid_tok, L, iwin):
    """SGLang's PLE after the projections (``Qwen4ExpPLELayer.forward``, target verify
    with PLE fusion): -> (gv, gvn, out, h + out), writes ``iwin[:R, :L]``. ``slots``:
    the effective state slots [R]; ``valid_tok`` bool [S]."""
    from sglang.kernels.ops.elementwise.qwen4_gate import fused_qwen4_gate_reduce
    from sglang.kernels.ops.mamba.qwen4_short_conv import fused_qwen4_verify_conv

    n = h.shape[0]
    key_n = gnorm_sglang(key, W["nk"])
    q_n = gnorm_sglang(h, W["nq"])
    gv = fused_qwen4_gate_reduce(
        key_n.view(n, HC, HIDDEN), q_n.view(n, HC, HIDDEN), val.contiguous()
    ).flatten(-2)
    gvn = gnorm_sglang(gv, W["nc"])
    out = fused_qwen4_verify_conv(
        gvn,
        gv,
        W["cw"],
        state,
        slots,
        valid_tok,
        L,
        DIL,
        iwin,
        intermediate_state_indices=None,
    )
    return gv, gvn, out, h + out


def gnorm_model(x, w):
    """Per-branch Gemma RMS norm with the kernel's rounding: bf((x * rstd) * (1 + w)),
    the mean in float64."""
    n = x.shape[0]
    xf = x.float().view(n, HC, HIDDEN)
    var = xf.double().pow(2).mean(-1, keepdim=True)
    rstd = (1.0 / torch.sqrt(var + EPS)).float()
    return bfr((xf * rstd) * (1.0 + w.float().view(1, HC, HIDDEN))).view(n, HC_DIM)


def ple_gate_model(key, val, h, W):
    """-> (act [n, 4] f32 bf16-valued, gv [n, 10240] f32)."""
    n = h.shape[0]
    kn = gnorm_model(key, W["nk"]).view(n, HC, HIDDEN)
    qn = gnorm_model(h, W["nq"]).view(n, HC, HIDDEN)
    g = bfr(bfr(kn * qn).double().sum(-1).float())
    g = bfr(g * torch.tensor(HIDDEN**-0.5, dtype=torch.float32, device=g.device))
    mag = bfr(g.abs().clamp_min(1.0e-6))
    root = bfr(torch.sqrt(mag))
    act = bfr(torch.sigmoid(bfr(root * torch.sign(g))))
    gv = bfr(act.unsqueeze(-1) * val.float().view(n, 1, HIDDEN)).view(n, HC_DIM)
    return act, gv


def ple_conv_model(gv, gvn, h, W, state, slots, valid_tok, L, rounding="f32"):
    """The dilated conv over each request's tokens -> (out, h', windows [R, L, 10240,
    9] f32). ``rounding``: "f32" = the 4 taps summed in fp32 in tap order, one rounding
    to bf16 (torch's depthwise conv, and the kernel); "f64" = the exact sum, one
    rounding; "tap" = a bf16 rounding after every tap."""
    n = h.shape[0]
    R = n // L
    seq = torch.cat(
        [state[slots].float(), gvn.float().view(R, L, HC_DIM).transpose(1, 2)], dim=-1
    )  # [R, C, 9 + L]
    w = W["cw"].float().view(HC_DIM, 4)
    taps = [w[:, i].view(1, -1, 1) * seq[:, :, 3 * i : 3 * i + L] for i in range(4)]
    if rounding == "f32":
        cv = bfr(((taps[0] + taps[1]) + taps[2]) + taps[3])
    elif rounding == "f64":
        cv = bfr(
            (
                taps[0].double()
                + taps[1].double()
                + taps[2].double()
                + taps[3].double()
            ).float()
        )
    else:
        cv = torch.zeros_like(taps[0])
        for t in taps:
            cv = bfr(cv + bfr(t))
    cv = cv.transpose(1, 2).reshape(n, HC_DIM)
    out = bfr(gv.float() + bfr(cv * torch.sigmoid(cv)))
    out = torch.where(valid_tok.view(-1, 1), out, torch.zeros_like(out))
    win = seq.unfold(2, SLEN, 1)[:, :, 1 : L + 1].permute(0, 2, 1, 3)
    win = torch.where(valid_tok.view(R, L, 1, 1), win, torch.zeros_like(win))
    return out, bfr(h.float() + out), win


def ple_rc_model(gv):
    """rc [n, 4] = 1 / sqrt(mean_2560(gv^2) + eps) (float64 mean, f32 result)."""
    n = gv.shape[0]
    var = gv.float().view(n, HC, HIDDEN).double().pow(2).mean(-1)
    return (1.0 / torch.sqrt(var + EPS)).float()


def ple_model(key, val, h, W, state, slots, valid_tok, L, act=None, rc=None):
    """The whole apply model -> dict(act, rc, gv, gvn, out, h2, win). ``act`` / ``rc``
    [n, 4] f32: the launch's own two scalars per (token, branch) (its reducers
    publish them); then everything after them is the launch's arithmetic, element by
    element."""
    n = h.shape[0]
    act_m, gv = ple_gate_model(key, val, h, W)
    if act is not None:
        gv = bfr(act.unsqueeze(-1) * val.float().view(n, 1, HIDDEN)).view(n, HC_DIM)
    rc_m = ple_rc_model(gv)
    rcu = rc_m if rc is None else rc
    gvn = bfr(
        (gv.view(n, HC, HIDDEN) * rcu.unsqueeze(-1))
        * (1.0 + W["nc"].float().view(1, HC, HIDDEN))
    )
    gvn = gvn.view(n, HC_DIM)
    out, h2, win = ple_conv_model(gv, gvn, h, W, state, slots, valid_tok, L)
    return dict(act=act_m, rc=rc_m, gv=gv, gvn=gvn, out=out, h2=h2, win=win)


# ---------------------------------------------------------------- MTP fusion
def mtp_weights(seed=0):
    g = torch.Generator().manual_seed(600 + seed)

    def rnd(*shape, s=1.0):
        return (torch.randn(*shape, generator=g) * s).to(BF16).to(DEV)

    return {
        "fce": rnd(HIDDEN, HIDDEN, s=0.03),
        "fch": rnd(HIDDEN, HIDDEN, s=0.03),
        "pe": rnd(HIDDEN, s=0.2),
        "ph": rnd(HC_DIM, s=0.2),
    }


def embed_table(vocab=VOCAB, seed=0):
    g = torch.Generator(device=DEV).manual_seed(700 + seed)
    return (torch.randn(vocab, HIDDEN, generator=g, device=DEV) * 0.05).to(BF16)


def mtp_hidden(S, seed=0):
    g = torch.Generator().manual_seed(800 + seed)
    h = torch.randn(S, HC_DIM, generator=g) * torch.logspace(0.7, -0.7, S).view(-1, 1)
    return h.to(BF16).to(DEV)


def mtp_fusion_sglang(ids, hidden, embed, W):
    """``_fuse_residual_linear_shared`` with SGLang's ops -> (en, hn, H [S, 10240])."""
    from sglang.kernels.ops.layernorm.minimax_m3_rmsnorm import gemma_rmsnorm

    e = F.embedding(ids, embed)
    en = gemma_rmsnorm(e, W["pe"], EPS)
    fe = F.linear(en, W["fce"], None)
    hn = gemma_rmsnorm(hidden, W["ph"], EPS)
    fh = F.linear(hn.view(-1, HC, HIDDEN), W["fch"], None)
    return en, hn, (fe.unsqueeze(-2) + fh).view(hidden.shape)


def rms_rstd(x):
    """1 / sqrt(mean(x^2) + eps) over the last dim (float64 mean) -> f32 [n, 1]."""
    var = x.float().double().pow(2).mean(-1, keepdim=True)
    return (1.0 / torch.sqrt(var + EPS)).float()


def rms_model(x, w, rstd=None):
    """Gemma RMS norm over the whole last dim with the kernel's rounding,
    bf((x * rstd) * (1 + w)); ``rstd`` f32 [n]: the launch's own."""
    r = rms_rstd(x) if rstd is None else rstd.view(-1, 1)
    return bfr((x.float() * r) * (1.0 + w.float()))


def mtp_fusion_model(ids, hidden, embed, W, rstd=None, tol=GEMM_TOL):
    """-> (en, hn, H_lo, H_hi, H_mid): the bf16 band of H for GEMMs within ``tol`` of
    float64 (relative to the row's largest |value|), and its centre. ``rstd`` f32
    [2 S]: the launch's row rstd (S embedding rows, then S hidden rows)."""
    S = ids.shape[0]
    en = rms_model(embed[ids], W["pe"], None if rstd is None else rstd[:S])
    hn = rms_model(hidden, W["ph"], None if rstd is None else rstd[S:])
    a = en.double() @ W["fce"].double().T  # [S, 2560]
    c = hn.double().view(-1, HC, HIDDEN) @ W["fch"].double().T  # [S, 4, 2560]
    a_lo, a_hi = band(a, tol)
    c_lo, c_hi = band(c, tol)
    lo = bfr(a_lo.unsqueeze(-2) + c_lo).view(hidden.shape)
    hi = bfr(a_hi.unsqueeze(-2) + c_hi).view(hidden.shape)
    mid = bfr(bfr(a.float()).unsqueeze(-2) + bfr(c.float())).view(hidden.shape)
    return en, hn, lo, hi, mid


# ---------------------------------------------------------------- comparisons
def band(ref64, tol=GEMM_TOL):
    """(lo, hi) f32 bf16-valued: what a bf16 GEMM output may be when its fp32 value is
    within ``tol`` x (the row's largest |value|) of the float64 product ``ref64``."""
    t = tol * ref64.abs().amax(dim=-1, keepdim=True)
    return bfr((ref64 - t).float()), bfr((ref64 + t).float())


def in_band(got, lo, hi):
    """How many elements of ``got`` (bf16) lie outside [lo, hi]."""
    g = got.float()
    return int(((g < lo) | (g > hi)).sum())


def ulp_stats(got, ref):
    """(fraction bit-identical, max |diff| in bf16 ulps of the larger of the two
    values, max |diff| / max |ref|) of two bf16-valued tensors."""
    g, r = got.float().double(), ref.float().double()
    same = float((bits(got.to(BF16)) == bits(ref.to(BF16))).float().mean())
    mag = torch.maximum(g.abs(), r.abs()).clamp_min(1e-30)
    ulp = torch.pow(2.0, torch.floor(torch.log2(mag)) - 7)
    d = (g - r).abs()
    return same, float((d / ulp).max()), float(d.max() / r.abs().max().clamp_min(1e-30))
