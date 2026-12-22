# SPDX-License-Identifier: Apache-2.0
"""The gfx1250 hardware math instructions as elementwise torch functions.

SGLang's Triton GDN kernels reach ``exp`` / ``log`` / ``sqrt`` / ``rsqrt`` through ``v_exp_f32``
(2^x), ``v_log_f32`` (log2), ``v_sqrt_f32`` and ``v_rsq_f32``; their last bits are the hardware's,
so the S3 reference evaluates the same instructions (one tiny FlyDSL kernel an op) instead of a
host libm.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import rocdl
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common.arch import BLOCKS
from sgl_amd_mono.common.ops import rsrc
from sgl_amd_mono.common.plan import THREADS

OPS = {
    "exp2": rocdl.exp2,  # v_exp_f32
    "log2": rocdl.log,  # v_log_f32
    "sqrt": rocdl.sqrt,  # v_sqrt_f32
    "rsq": rocdl.rsq,  # v_rsq_f32
}
GRID = min(BLOCKS, 64)
_compiled = {}


def _build(op):
    fn = OPS[op]

    @flyc.kernel(name=f"s3_hwmath_{op}", known_block_size=[THREADS, 1, 1])
    def k(src: Int64, dst: Int64, n: Int32, rounds: Int32):
        # out-of-range elements: the sized buffers' range check returns 0 / drops the store
        rs = rsrc(src, fx.Int64(n) * 4)
        rd = rsrc(dst, fx.Int64(n) * 4)
        i = fx.block_idx.x * THREADS + fx.thread_idx.x
        r = fx.Int32(0)
        while r < rounds:
            x = fx.Float32(bo.buffer_load(rs, i, vec_width=1, dtype=T.f32))
            bo.buffer_store(fx.Float32(fn(T.f32, x.ir_value())), rd, i)
            i = i + GRID * THREADS
            r = r + 1

    @flyc.jit
    def launch(
        src: Int64,
        dst: Int64,
        n: Int32,
        rounds: Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _ = op
        k(src, dst, n, rounds).launch(grid=(GRID,), block=(THREADS,), stream=stream)

    return launch


def hw(op: str, x: torch.Tensor) -> torch.Tensor:
    """``op`` (exp2 / log2 / sqrt / rsq) of the f32 tensor ``x`` on its GPU, by the hardware instruction."""
    assert x.dtype == torch.float32 and x.is_cuda, (x.dtype, x.device)
    src = x.contiguous().reshape(-1)
    n = src.numel()
    if n == 0:
        return x.clone()
    assert n * 4 < 2**31
    dst = torch.empty_like(src)
    rounds = -(-n // (GRID * THREADS))
    args = (src.data_ptr(), dst.data_ptr(), n, rounds)
    stream = torch.cuda.current_stream()
    cf = _compiled.get(op)
    if cf is None:
        cf = _compiled[op] = flyc.compile(_build(op), *args, stream)
    else:
        cf(*args, stream)
    return dst.reshape(x.shape)


def compile_all():
    """Compile-only (no device): for CPU precompiles."""
    for op in OPS:
        flyc.compile(_build(op), 0, 0, 0, 0, fx.Stream(None), compile_only=True)
