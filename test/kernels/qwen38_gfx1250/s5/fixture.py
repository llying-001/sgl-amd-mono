# SPDX-License-Identifier: Apache-2.0
"""MoE tensors of one layer in the layout SGLang keeps them in on gfx1250 (private S5 fixture, used until B2's
fixtures are merged).

SGLang's FusedMoE holds all 512 routed experts plus the shared expert (slot 512) stacked, the intermediate
dimension zero-padded 640 -> 768 (``get_moe_weight_sizes(is_aiter_moe=True)``), and
``Quark W4A4 MXFP4 MoE.process_weights_after_loading`` (gfx1250 branch) applies aiter's
``moe_shuffle_weight(w13, is_guinterleave=True, gate_up=True)`` (gate / up rows interleaved, then the 16 x 16
byte-tile shuffle), ``moe_shuffle_weight(w2)`` and ``moe_shuffle_scale`` (n32k4). The transforms below call
those very aiter functions (they are what the scheme imports)::

    w13  U8 [513, 1536, 1280]   w13_scale U8 [513, 48, 2560]
    w2   U8 [513, 2560, 384]    w2_scale  U8 [513, 80, 768]

``real_moe(layer)`` reads the checkpoint's tensors (about 5 s, CPU); ``random_moe(seed)`` draws random MXFP4
codes / E8M0 scales with the same zero padding.
"""

import json
import os

import torch

MODEL = os.environ.get("S5_MODEL", "/model")
N_EXPERTS, SHARED = 512, 512
E_ALL = N_EXPERTS + 1
INTER, INTER_PAD, HIDDEN = 640, 768, 2560
W13_BYTES = 2 * INTER_PAD * HIDDEN // 2  # per expert
W2_BYTES = HIDDEN * INTER_PAD // 2
S13_BYTES = 2 * INTER_PAD * HIDDEN // 32
S2_BYTES = HIDDEN * INTER_PAD // 32


def sglang_layout(w13, w2, s13, s2):
    """Raw padded stacks (gate rows 0.., up rows 768.. of w13) -> what SGLang holds after load on gfx1250."""
    from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight

    E = w13.shape[0]
    out = {
        "w13_scale": moe_shuffle_scale(
            s13.contiguous(), experts_cnt=E, is_guinterleave=True, gate_up=True
        ),
        "w2_scale": moe_shuffle_scale(s2.contiguous(), experts_cnt=E),
        "w13": torch.as_tensor(
            moe_shuffle_weight(w13.contiguous(), is_guinterleave=True, gate_up=True)
        ),
        "w2": torch.as_tensor(moe_shuffle_weight(w2.contiguous())),
    }
    out = {k: v.contiguous().view(torch.uint8).view(E, -1) for k, v in out.items()}
    assert out["w13"].shape[1] == W13_BYTES and out["w2"].shape[1] == W2_BYTES
    assert (
        out["w13_scale"].shape[1] == S13_BYTES and out["w2_scale"].shape[1] == S2_BYTES
    )
    return out


def _raw_stacks():
    return (
        torch.zeros(E_ALL, 2 * INTER_PAD, HIDDEN // 2, dtype=torch.uint8),
        torch.zeros(E_ALL, HIDDEN, INTER_PAD // 2, dtype=torch.uint8),
        torch.zeros(E_ALL, 2 * INTER_PAD, HIDDEN // 32, dtype=torch.uint8),
        torch.zeros(E_ALL, HIDDEN, INTER_PAD // 32, dtype=torch.uint8),
    )


def real_moe(layer=0, prefix="model.language_model.layers."):
    """The layer's experts from the checkpoint, in SGLang's layout (+ the raw w2 stack for float references and
    the bf16 router / shared gate weights)."""
    from safetensors import safe_open

    with open(os.path.join(MODEL, "model.safetensors.index.json")) as f:
        index = json.load(f)["weight_map"]
    files = {}

    def tensor(name):
        fn = index[name]
        if fn not in files:
            files[fn] = safe_open(os.path.join(MODEL, fn), framework="pt")
        return files[fn].get_tensor(name)

    w13, w2, s13, s2 = _raw_stacks()
    base = f"{prefix}{layer}.mlp."
    for e in range(E_ALL):
        p = base + (f"experts.{e}." if e < N_EXPERTS else "shared_expert.")
        g, u, d = (
            tensor(p + n + ".weight") for n in ("gate_proj", "up_proj", "down_proj")
        )
        gs, us, ds = (
            tensor(p + n + ".weight_scale")
            for n in ("gate_proj", "up_proj", "down_proj")
        )
        assert g.shape == (INTER, HIDDEN // 2) and d.shape == (HIDDEN, INTER // 2), (
            g.shape,
            d.shape,
        )
        # FusedMoE padded loading: gate rows 0.., up rows 768.., pad rows / columns and their scales zero
        w13[e, :INTER], w13[e, INTER_PAD : INTER_PAD + INTER] = (
            g.view(torch.uint8),
            u.view(torch.uint8),
        )
        s13[e, :INTER] = gs.view(torch.uint8)
        s13[e, INTER_PAD : INTER_PAD + INTER] = us.view(torch.uint8)
        w2[e, :, : INTER // 2] = d.view(torch.uint8)
        s2[e, :, : INTER // 32] = ds.view(torch.uint8)
    out = sglang_layout(w13, w2, s13, s2)
    out["w2_raw"], out["s2_raw"] = w2, s2
    out["router"] = tensor(base + "gate.weight")
    out["shared_gate"] = tensor(base + "shared_expert_gate.weight")
    return out


def random_moe(seed=0):
    """Random experts with the checkpoint's shapes and padding: MXFP4 codes uniform, E8M0 scales around the real
    tensors' (gate / up near 2^-6 .. 2^-3, down near 2^-7 .. 2^-4)."""
    g = torch.Generator().manual_seed(seed)
    w13, w2, s13, s2 = _raw_stacks()

    def codes(shape):
        return torch.randint(0, 256, shape, generator=g, dtype=torch.uint8)

    for half in (0, INTER_PAD):
        w13[:, half : half + INTER] = codes((E_ALL, INTER, HIDDEN // 2))
        s13[:, half : half + INTER] = torch.randint(
            121, 125, (E_ALL, INTER, HIDDEN // 32), generator=g, dtype=torch.uint8
        )
    w2[:, :, : INTER // 2] = codes((E_ALL, HIDDEN, INTER // 2))
    s2[:, :, : INTER // 32] = torch.randint(
        120, 124, (E_ALL, HIDDEN, INTER // 32), generator=g, dtype=torch.uint8
    )
    out = sglang_layout(w13, w2, s13, s2)
    out["w2_raw"], out["s2_raw"] = w2, s2
    out["router"] = (torch.randn(N_EXPERTS, HIDDEN, generator=g) * 0.02).to(
        torch.bfloat16
    )
    out["shared_gate"] = (torch.randn(1, HIDDEN, generator=g) * 0.02).to(torch.bfloat16)
    return out


# ------------------------------------------------------------------ host decoders (float references)
FP4_TABLE = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ]
)


def fp4_values(packed):
    """Packed MXFP4 bytes [..., K / 2] -> E2M1 values [..., K] (low nibble = the even K)."""
    p = packed.to(torch.int64)
    return torch.stack([FP4_TABLE[p & 0xF], FP4_TABLE[p >> 4]], -1).flatten(-2)


def e8m0(codes):
    return torch.exp2(codes.to(torch.float64) - 127.0)


def w2_dequant(F, e):
    """float64 [2560, 768] down weight of expert e (from the raw stacks kept next to the layout)."""
    return fp4_values(F["w2_raw"][e]).double() * e8m0(F["s2_raw"][e]).repeat_interleave(
        32, -1
    )


if __name__ == "__main__":
    import sys

    F = real_moe(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    for k, v in F.items():
        print(f"{k:12s} {str(v.dtype):16s} {tuple(v.shape)}")
