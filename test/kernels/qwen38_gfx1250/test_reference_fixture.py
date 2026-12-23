# SPDX-License-Identifier: Apache-2.0
"""The dumped fixtures and the oracle, without SGLang's scheduler: what a stage
test's process has.

* ``test_replay``: every recorded forward (target verify, draft extend, draft
  decode) is recomputed by the oracle from the dumped weights and the pools
  before it, and must equal, bit for bit, the hidden states and logits SGLang
  returned, every pool SGLang left (whole storages) and the trace recorded while
  SGLang ran beside the oracle (``test_reference_proof`` is that run, live).
  It is the proof that a process set up by ``reference.setup()`` alone computes
  what SGLang's scheduler process computes.
* ``test_coverage``: the recorded steps do exercise the edge cases the stages
  must handle.
* ``test_regions``: the oracle's region values round-trip through the mailbox
  encoding, and every state write the oracle names is a real one.
* ``test_bench_of_every_layer_kind``: ``StageBench`` for every layer kind.
* ``test_derived_regions_are_the_state_sglang_wrote``: the regions the oracle
  derives against the pools SGLang left.

Only ``test_replay`` runs kernels and needs a GPU; the others need the dumped
fixtures alone and run on the CPU.
"""

import pytest
import torch
from qwen38_gfx1250 import fixtures
from qwen38_gfx1250 import reference as REF
from qwen38_gfx1250.conftest import load_fixture, needs_gpu

# r4 (R = 4) and r1.real (the real checkpoint's tensors) are optional builds: a
# missing fixture skips its case with the command that builds it
CASES = ("r1s", "r1", "r2")
MORE = ("r4", "r1.real")


@needs_gpu
@pytest.mark.parametrize("name", CASES + MORE)
def test_replay(name):
    fx = load_fixture(name)
    assert fx.meta["proven"], (
        "the fixture was dumped from a run the oracle did not match"
    )
    bad = []
    for kind, index in fx.kinds():
        step = fx.step(kind, index)
        assert step.proof["ok"], (kind, index, step.proof)
        r = fixtures.replay(step)
        if not r["ok"]:
            bad.append((kind, index, r))
    assert not bad, bad[:3]


def _groups(positions, L):
    """Per request: (its first position, the positions whose 4-token compression
    group completes in the window)."""
    out = []
    for p0 in positions.view(-1, L)[:, 0].tolist():
        done = [p for p in range(p0, p0 + L) if (p + 1) % REF.RATIO == 0]
        out.append((p0, done))
    return out


def test_coverage():
    seen = set()
    for name in CASES:
        fx = load_fixture(name, device="cpu")
        for kind, index in fx.kinds():
            b = fx.step(kind, index).batch
            if kind == "draft_decode":
                continue
            blocks = (b.positions + 1) // REF.RATIO
            if int(blocks.max()) > 8192:
                seen.add("more than one 8192-block top-k segment")
            if int(blocks.min()) <= REF.BLOCK_TOPK:
                seen.add("a row with at most 512 blocks (never scored)")
            if (
                int(blocks.max()) > REF.BLOCK_TOPK
                and int(blocks.min()) > REF.BLOCK_TOPK
            ):
                seen.add("every row scored")
            for p0, done in _groups(b.positions, b.L):
                for p in done:
                    if p - (REF.RATIO - 1) >= p0:
                        seen.add("a compression group whole inside the batch")
                    else:
                        seen.add("a compression group straddling the batch's start")
                if (p0 + b.L) % REF.RATIO:
                    seen.add("a group left pending at the batch's end")
            if b.R > 1 and len({int(x) % REF.RATIO for x in b.positions.view(-1, b.L)[:, 0]}) > 1:  # fmt: skip
                seen.add("requests at different group phases in one batch")
            if kind == "draft_extend":
                for a in b.num_accept_tokens.tolist():
                    seen.add(f"accept length {a}")
    want = {
        "more than one 8192-block top-k segment",
        "a row with at most 512 blocks (never scored)",
        "every row scored",
        "a compression group whole inside the batch",
        "a compression group straddling the batch's start",
        "a group left pending at the batch's end",
    }
    assert want <= seen, sorted(want - seen)
    assert len([s for s in seen if s.startswith("accept length")]) >= 2, seen


@pytest.mark.parametrize("name", ("r1", "r2"))
def test_regions(name):
    from qwen38_gfx1250 import mailbox_host as MB

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    fx = load_fixture(name, device="cpu")
    for kind in ("verify", "draft_extend", "draft_decode"):
        step = fx.step(kind, 0)
        b, pre, post = step.batch, step.pools(), step.post()
        changed = set(post.changed_rows(pre))
        layers = range(fx.n_layers) if kind == "verify" else (0,)
        sizes = dict(LY.region_pairs(b.n, b.R))
        named = set()
        for i in layers:
            lt = REF.layer_trace(step.trace, b, i, fx.weights(kind), post)
            named |= set(lt["writes"])
            # the oracle's writes are pools SGLang's forward really changed
            for w in lt["writes"]:
                assert w in changed or w.endswith(("rope_pos", "comp")), (kind, i, w)
            for rname, e in lt["regions"].items():
                # encode -> a region's pairs -> decode: the oracle's value again
                reg = torch.zeros(sizes[rname.split(".")[-1] if rname not in sizes else rname], 2, dtype=torch.int32, device="cpu")  # fmt: skip
                for pair0, values in MB.encode(rname, e, pre["req_to_token"], b.row_requests()):  # fmt: skip
                    words = values.contiguous().reshape(-1).view(torch.int32)
                    reg[pair0 : pair0 + words.numel(), 0] = words
                    reg[pair0 : pair0 + words.numel(), 1] = 7
                got, written = MB.decode(rname, reg, 7, e)
                rep = MB.compare(got, e, written, rname)
                assert rep.ok and (rep.exact or e.reduce == "sum0"), str(rep)
        # and every pool the forward changed is either a layer's write or one of
        # SGLang's own (the committed conv windows its verify kernels scribble)
        extra = {c for c in changed if c not in named and c.rsplit(".", 1)[-1] not in REF.SGLANG_ONLY_WRITES}  # fmt: skip
        assert not extra, (kind, sorted(extra))


def _cpu_host():
    """B1's ``StageHost`` with its buffers on the CPU: the same scratch layout,
    pointer table, tags, publish and read; it cannot launch."""
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import harness
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY
    from sgl_amd_mono.qwen38_flash_next.gfx1250.config import HC_DIM

    class CpuHost(harness.StageHost):
        def __init__(self, key, deadline_s=20.0, stamps=False):
            self.torch, self.key = torch, key
            self.S, self.R = key.nreq * key.ntok, key.nreq
            self.n_layers = len(key.layers)
            self.dev = torch.device("cpu")
            self.regions, self.scratch_bytes = LY.scratch_layout(self.n_layers + 2, self.S, self.R)  # fmt: skip
            self.pairs = dict(LY.region_pairs(self.S, self.R))
            self.scratch = torch.zeros(self.scratch_bytes // 4, dtype=torch.int32)
            self.epoch = torch.zeros(64, dtype=torch.int32)
            self.ptab = torch.zeros((self.n_layers + 2) * LY.N_PTR, dtype=torch.int64)
            self.h_in = torch.zeros(self.S, HC_DIM, dtype=torch.bfloat16)
            self.h_out = torch.zeros_like(self.h_in)
            self.timeline, self._keep = None, []

    return harness, CpuHost


@pytest.mark.parametrize("name", ("r1", "r2"))
def test_bench_of_every_layer_kind(name, monkeypatch):
    """``StageBench`` for a GDN layer, the PLE layer, the QSA layer and the
    draft's two step kinds, without a launch: the build key, every pointer a
    stage of that layer reads (SGLang's tensors in place), and every region of
    the oracle through the scratch with the launch's tag. Runs on the CPU too
    (the host's buffers on the CPU): it needs the dumped fixture only."""
    from qwen38_gfx1250.conftest import on_gfx1250
    from qwen38_gfx1250.mailbox_host import StageBench

    from sgl_amd_mono.qwen38_flash_next.gfx1250 import layout as LY

    device = "cuda" if on_gfx1250() else "cpu"
    if device == "cpu":
        harness, host = _cpu_host()
        monkeypatch.setattr(harness, "StageHost", host)
    fx = load_fixture(name, device=device)
    common = ("P_HCA_NORM P_HCA_DOWN P_HCA_UP P_HCA_INJ P_HCM_NORM P_HCM_DOWN P_HCM_UP "
              "P_HCM_INJ P_ROUTER P_GU P_GU_S P_DN P_DN_S P_IP P_IP_S P_OUT P_OUT_S")  # fmt: skip
    gdn = "P_CONV_W P_NEG_A P_DT_BIAS P_NORM_W P_CONV_STATE P_SSM_STATE P_ISSM P_ICONV"
    qsa = "P_IP2 P_IP2_S P_QNORM P_KNORM P_IQNORM P_IKNORM P_KBUF P_VBUF P_RING P_COMP"
    ple = "P_PLE_W P_PLE_NK P_PLE_NQ P_PLE_NC P_PLE_CW P_PLE_STATE P_PLE_ISTATE"
    glob = ("G_POS G_LOC G_REQ G_SEQ G_RTT G_COS G_ROPEPOS G_MAMBA_MAP G_INPUT_IDS "
            "G_EMBED_W G_FIN_OUT G_HIN_SSQ G_HOUT_SSQ")  # fmt: skip
    verify = "G_NGRAM_W G_NGRAM_SCALE G_NGRAM_CTX G_NGRAM_META G_NGRAM_ICTX G_PLE_EMB"
    draft = "G_MTP_HIN G_MTP_PE G_MTP_PH G_MTP_FCE G_MTP_FCH G_MTP_INDICES G_MTP_CAPTURED_LEN"

    def slots(names):
        return [(n, getattr(LY, n)) for n in names.split()]

    for kind, layer in (
        ("verify", 0),
        ("verify", 1),
        ("verify", 3),
        ("draft_extend", 0),
        ("draft_decode", 0),
    ):
        step = fx.step(kind, 0)
        bench = StageBench(step, layer)
        b, key = step.batch, bench.key
        is_qsa = kind != "verify" or layer == 3
        assert key.plan == ("qsa" if is_qsa else "gdn"), (kind, layer, key.plan)
        assert (key.nreq, key.ntok, key.ring) == (b.R, b.L, 8)
        assert key.ple_first == (kind == "verify" and layer == 1)
        assert key.first_src == ("global" if kind == "verify" else "mtp")
        tab = bench.host.ptab.view(3, LY.N_PTR)
        need = slots(common) + slots(qsa if is_qsa else gdn)
        if key.ple_first:
            need += slots(ple)
        missing = [n for n, s in need if int(tab[0, s]) == 0]
        assert not missing, (kind, layer, missing)
        need = slots(glob) + slots(verify if kind == "verify" else draft)
        if kind == "draft_extend":
            need += slots("G_MTP_ACCEPT")
        missing = [n for n, s in need if int(tab[1, s]) == 0]
        assert not missing, (kind, layer, missing)
        assert all(
            int(tab[2, s]) != 0 for _, s in slots("P_HCA_NORM P_HCA_DOWN P_HCA_UP")
        )
        # the pointers are SGLang's own tensors
        p = f"model.layers.{bench.layer}."
        W = bench.W
        assert int(tab[0, LY.P_ROUTER]) == W[p + "mlp.gate.weight"].data_ptr()
        assert int(tab[0, LY.P_GU]) == W[p + "mlp.experts.w13_weight"].data_ptr()
        assert int(tab[0, LY.P_DN_S]) == W[p + "mlp.experts.w2_weight_scale"].data_ptr()
        if is_qsa:
            assert int(tab[0, LY.P_IP]) == W[p + "qkv_proj.weight"].data_ptr()
            assert int(tab[0, LY.P_KBUF]) == bench.pools[bench.P + "k"].data_ptr()
        else:
            assert (
                int(tab[0, LY.P_IP])
                == W[p + "linear_attn._fused_in_proj_weight"].data_ptr()
            )
            assert int(tab[0, LY.P_NEG_A]) == W[p + "linear_attn.A_log"].data_ptr()
            assert (
                int(tab[0, LY.P_SSM_STATE]) == bench.pools[bench.P + "ssm"].data_ptr()
            )
        assert int(tab[1, LY.G_RTT]) == bench.pools["req_to_token"].data_ptr()
        # every region through the real scratch, with the launch's tag
        for rname, e in bench.regions.items():
            bench.publish(rname)
            rep = bench.compare(rname)
            assert rep.ok and (rep.exact or e.reduce == "sum0"), str(rep)
        # the PLE layer's launch gets the streams before the PLE
        assert torch.equal(bench.host.h_in, bench._h_in())
        # publishing is not a state write
        assert not bench.untouched(list(bench.pools))
        del bench
        if device == "cuda":
            torch.cuda.empty_cache()


@pytest.mark.parametrize("name", ("r1", "r2", "r4"))
def test_derived_regions_are_the_state_sglang_wrote(name):
    """The regions the oracle derives (not copies of a trace tensor) against the
    pools SGLang's forward left, located independently through the pool diff.
    Runs on the CPU: it needs the dumped fixture only.

    * ``cnew``: slot 0 of request r is r's own completed group (SGLang's write
      plan is batch-wide and compact: it must not be read as one entry a row),
      and those compressed-cache slots are exactly the rows the forward changed;
    * ``kvnew``: what the KV cache holds at ``out_cache_loc``;
    * ``sel``: a row's blocks are distinct blocks it sees, all of them for a row
      with at most 512.
    """
    fx = load_fixture(name, device="cpu")
    for kind in ("verify", "draft_extend"):
        for step in fx.steps(kind):
            b = step.batch
            pre, post = step.pools(), step.post()
            changed = post.changed_rows(pre)
            layer = fx.n_layers - 1 if kind == "verify" else 0
            P = f"L{layer}." if kind == "verify" else "D."
            lt = REF.layer_trace(step.trace, b, layer, None, post)
            e = lt["regions"]["cnew"]
            slots = []
            for r in range(b.R):
                assert bool(e.mask[r, 0].all()) and not bool(e.mask[r, 1:].any())
                p0 = int(b.positions.view(b.R, b.L)[r, 0])
                (p,) = [p for p in range(p0, p0 + b.L) if (p + 1) % REF.RATIO == 0]
                block = (p + 1) // REF.RATIO - 1
                req = int(b.req_pool_indices[r])
                slot = int(post["req_to_token"][req, REF.RATIO * block]) // REF.RATIO
                want = post[P + "comp"][slot].reshape(-1)
                assert torch.equal(
                    e.value[r, 0].view(torch.int16), want.view(torch.int16)
                )
                assert float(e.value[r, 0].float().abs().sum()) > 0, "a zero key"
                slots.append(slot)
            wrote = [s for s in changed[P + "comp"].tolist() if s != 0]
            assert sorted(slots) == sorted(wrote), (kind, step.index, slots, wrote)
            kv = lt["regions"]["kvnew"].value
            loc = b.out_cache_loc.long()
            got = torch.cat([post[P + "k"][loc].reshape(b.n, -1), post[P + "v"][loc].reshape(b.n, -1)], dim=-1)  # fmt: skip
            assert torch.equal(kv.view(torch.int16), got.view(torch.int16))
            assert sorted(changed[P + "k"].tolist()) == sorted(loc.tolist())
            blocks = lt["regions"]["sel"].value
            seen = (b.positions.long() + 1) // REF.RATIO
            for t in range(b.n):
                row = blocks[t][blocks[t] >= 0]
                assert row.numel() == min(int(seen[t]), REF.BLOCK_TOPK)
                assert row.unique().numel() == row.numel() and int(row.max()) < int(
                    seen[t]
                )
                if int(seen[t]) <= REF.BLOCK_TOPK:
                    assert torch.equal(row.long(), torch.arange(int(seen[t])))
