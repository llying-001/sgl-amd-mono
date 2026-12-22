# SPDX-License-Identifier: Apache-2.0
"""Package S2's own reference of the FP8 projection stages: random weights brought
into the form SGLang keeps them in on gfx1250 (the transforms of its loader, by
calling the functions it calls), SGLang's per-token activation quantization and
aiter's W8A8 GEMM, and the hyper-connection combine in torch.

What SGLang does with a Quark per-channel FP8 linear on gfx1250
(``quark_w8a8_fp8.py``, ``fp8_utils.apply_fp8_linear``):

* load: ``weight = shuffle_weight(w, (16, 16)).t()`` for every width aiter's GEMM
  takes (N % 64 == 0 or N % 96 == 0: all of this model's), F32 ``weight_scale`` [N];
* GDN: ``Qwen3_5GatedDeltaNet._finalize_fused_fp8_in_proj`` packs ``in_proj_qkvz``
  (16384 rows) and ``in_proj_ba`` (96 rows) into one zero-initialized [16512, 2560]
  weight (its scale ones), a multiple of 64 rows;
* forward: ``per_token_group_quant_fp8(x, group_size=K)`` then
  ``gemm_a8w8_bpreshuffle(XQ, WQ = weight.T, x_scale [M, 1], w_scale [N, 1])``, bf16.
"""

import torch

HIDDEN = 2560
GDN_QKVZ, GDN_BA = 16384, 96
IP_ROWS, IP_PACKED_ROWS = 16480, 16512
QKV_ROWS, IDX_ROWS = 13312, 640
VAL_DIM = 6144
HC, MIX_KSPLIT, NPART = 4, 10, 160


def fp8_weight(n, k, seed, spread=False):
    """A random Quark-style FP8 linear: (float8_e4m3fn [n, k], F32 scale [n])."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(n, k, generator=g) * 40.0
    if spread:  # rows / columns of very different magnitude: small truncation groups
        w = (
            w
            * torch.logspace(-2.5, 0.3, n, base=10.0).view(-1, 1)[
                torch.randperm(n, generator=g)
            ]
        )
        w = (
            w
            * torch.logspace(-1.5, 0.0, k, base=10.0).view(1, -1)[
                :, torch.randperm(k, generator=g)
            ]
        )
    w = w.clamp(-448, 448).to(torch.float8_e4m3fn)
    scale = torch.rand(n, generator=g) * 0.02 + 0.001
    return w, scale


def sglang_fp8_param(w):
    """The [N, K] tensor SGLang's GEMM reads (``layer.weight.T``) for the checkpoint
    weight ``w``: aiter's (16, 16) shuffle, as ``quark_w8a8_fp8`` applies at load."""
    from aiter.ops.shuffle import shuffle_weight
    from sglang.srt.layers.quantization.fp8_utils import use_aiter_bpreshuffle_gemm

    assert use_aiter_bpreshuffle_gemm(w.shape[0]), w.shape
    return shuffle_weight(w.clone(), (16, 16)).contiguous()


def packed_in_proj(seed, spread=False):
    """(weight [16512, 2560], scale [16512]) as ``_finalize_fused_fp8_in_proj``
    builds them from ``in_proj_qkvz`` and ``in_proj_ba``, on the GPU."""
    qkvz, s_qkvz = fp8_weight(GDN_QKVZ, HIDDEN, seed, spread)
    ba, s_ba = fp8_weight(GDN_BA, HIDDEN, seed + 1, spread)
    weight = torch.zeros(IP_PACKED_ROWS, HIDDEN, dtype=torch.float8_e4m3fn)
    scale = torch.ones(IP_PACKED_ROWS, 1, dtype=torch.float32)
    offset = 0
    for w, s in ((qkvz, s_qkvz), (ba, s_ba)):
        n = w.shape[0]
        # SGLang's loader has shuffled each projection already (both widths are
        # aiter bpreshuffle widths); the packing copies the shuffled rows
        weight[offset : offset + n].copy_(sglang_fp8_param(w))
        scale[offset : offset + n].copy_(s.view(-1, 1))
        offset += n
    assert offset == IP_ROWS
    return weight.cuda().contiguous(), scale.view(-1).cuda().contiguous()


def linear_param(n, k, seed, spread=False):
    """(shuffled weight [n, k], scale [n]) of one FP8 linear, on the GPU."""
    w, s = fp8_weight(n, k, seed, spread)
    return sglang_fp8_param(w).cuda().contiguous(), s.cuda().contiguous()


def acts(S, k, seed, scale=1.0):
    """bf16 activation rows [S, k] of very different magnitude (each its own scale)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(S, k, generator=g) * scale * torch.logspace(-2, 1, S).view(-1, 1)
    return x.to(torch.bfloat16).cuda().contiguous()


def fp8_linear(x, weight, scale):
    """SGLang's ``apply_fp8_linear`` on gfx1250 for a per-channel FP8 weight and a
    bf16 input: (bf16 [M, N], FP8 codes [M, K], F32 activation scales [M])."""
    from aiter import gemm_a8w8_bpreshuffle
    from sglang.srt.layers.quantization.fp8_utils import per_token_group_quant_fp8

    xq, xs = per_token_group_quant_fp8(x, group_size=x.shape[1])
    y = gemm_a8w8_bpreshuffle(
        xq, weight, xs.view(-1, 1), scale.view(-1, 1), dtype=torch.bfloat16
    )
    return y, xq, xs.view(-1)


def og_amax_parts(og, kind):
    """The producers' max |og| partials of the rows of ``og`` [S, 6144] (F32 [S,
    parts]): the GDN core's (value head, 32-row split) ``hv * 4 + s``, the QSA
    merge's (KV head, 16-dim tile) ``kvh * 16 + tile``."""
    S = og.shape[0]
    a = og.float().abs()
    if kind == "gdn":
        return a.view(S, 48, 4, 32).amax(-1).reshape(S, 192).contiguous()
    return a.view(S, 2, 12, 16, 16).amax(dim=(2, 4)).reshape(S, 32).contiguous()


def injp_parts(S, seed):
    """The site's ``injp`` region as the mixer (package S1) leaves it: F32 [KSPLIT, S,
    HC], slots 0 .. 8 its K-slice partials of the combine-gate logits, slot 9 the
    combine gate 2 sigmoid(logit / HC) itself."""
    g = torch.Generator().manual_seed(seed)
    parts = torch.randn(MIX_KSPLIT, S, HC, generator=g) * 0.8
    parts[MIX_KSPLIT - 1] = 2.0 * torch.sigmoid(parts[: MIX_KSPLIT - 1].sum(0) / HC)
    return parts.cuda().contiguous()


def combine(h, y, injp):
    """The hyper-connection combine (``notes_model.md`` 3.2) with the mixer's gate:
    h1[t, b] = bf16(h[t, b] + y[t] * gate[t, b]). -> (h1 bf16 [S, 10240] rounded
    from the float64 value, that float64 value, gate)."""
    S = h.shape[0]
    gate = injp[MIX_KSPLIT - 1].double()
    exact = h.view(S, HC, HIDDEN).double() + y.double().view(S, 1, HIDDEN) * gate.view(
        S, HC, 1
    )
    return (
        exact.to(torch.bfloat16).view(S, HC * HIDDEN),
        exact.view(S, HC * HIDDEN),
        gate,
    )


def bits(t):
    return t.contiguous().view(torch.int16)
