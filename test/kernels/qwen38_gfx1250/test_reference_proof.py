# SPDX-License-Identifier: Apache-2.0
"""The proof that the reference oracle is SGLang.

SGLang itself (its scheduler, TpModelWorker and EAGLE worker, the ``agentic``
flags, the pools ``--enable-amd-monokernel`` makes it allocate) runs requests on
the tiny checkpoint in this process. Every target verify, draft extend and draft
decode forward of the recorded speculative steps is then run a second time from
the same pool state by the oracle's chain of per-stage references, both under
``optape.Tape``. A forward passes when

* the two tapes hold the same leaf ops (SGLang's Triton / JIT kernels, aiter's
  GEMMs and fused MoE, the lm_head GEMM) in the same order, with bit-identical
  tensors and equal scalars going in and bit-identical tensors coming out;
* SGLang's hidden states and logits equal the oracle's bit for bit;
* every pool storage (KV, index-key ring, compressed keys, RoPE positions, GDN
  verify snapshots and conv windows, PLE windows, n-gram history, the draft's
  shared selection) is bit-identical after the oracle's run;
* the index scores agree bit for bit wherever SGLang computes them;
* a second oracle run from the same state gives the same bits.

Nothing is within a tolerance. Not compared on the tape (``optape.OWN_OPS`` /
``UNINITIALIZED``): memory SGLang's kernels leave unwritten (scores of rows with
at most 512 blocks; aiter's tile-padding rows inside the fused MoE, whose inputs
and result are compared), and the draft's selection capture / lookup, which the
oracle computes itself and which is compared through the pools and the
attention's inputs.

One SGLang a process: the cases share a session (``--max-running-requests 2``).
"""

import pytest
from qwen38_gfx1250 import fixtures
from qwen38_gfx1250.conftest import needs_gpu

_SESSION = []


def _session():
    if not _SESSION:
        from qwen38_gfx1250 import tiny_ckpt
        from qwen38_gfx1250.sglang_session import Session

        ckpt = tiny_ckpt.default_dir(fixtures.FIXTURE_DIR, layers=4, seed=0, source="random")  # fmt: skip
        tiny_ckpt.build(ckpt, layers=4, seed=0, source="random")
        _SESSION.append(Session(ckpt, conc=2, eager=True))
    return _SESSION[0]


@needs_gpu
@pytest.mark.parametrize(
    "contexts",
    [(71,), (32790,), (32790, 9013), (2049, 515)],
    ids=["R1-short", "R1-long", "R2-long", "R2-near-512-blocks"],
)
def test_oracle_is_sglang(contexts):
    lines = []
    rep = fixtures.build(
        "proof", contexts=contexts, steps=3, warm=1, dump=False,
        session=_session(), log=lines.append,
    )  # fmt: skip
    kinds = [k for k, _, _ in rep["steps"]]
    assert kinds.count("verify") == 3 and kinds.count("draft_extend") == 3
    assert kinds.count("draft_decode") == 6
    assert rep["ok"], "\n".join(lines)
