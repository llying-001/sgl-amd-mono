# SPDX-License-Identifier: Apache-2.0
"""Host-side pointer tables of the Qwen3.8-Flash-Next gfx1250 launches, and the
inverses of SGLang's gfx1250 load-time layouts (check mode, tests).

Nothing is packed on gfx1250: the launches read every weight SGLang loaded in
place (``weights.py``). BF16 matrices are SGLang's row-major [out, in] params (the
BF16 WMMA takes 32 contiguous bytes a lane of a row), FP8 linears AITER's (16, 16)
shuffle, the experts AITER's A8W4 layout. So where gfx950 read one packed copy,
a row here carries SGLang's separate params:

* the mixers' down projection ``P_HC?_DOWN`` [320, 10240] and the combine gate
  ``P_HC?_INJ`` [4, 10240];
* the router ``P_ROUTER`` [512, 2560] and the shared expert's gate ``P_SGATE``
  [1, 2560];
* the PLE key projection ``P_PLE_W`` [10240, 2560] and value projection
  ``P_PLE_WV`` [2560, 2560];
* the GDN recurrence's ``P_NEG_A`` = SGLang's F32 ``A_log`` itself (SGLang
  evaluates ``-exp(A_log)`` in the kernel), ``P_DT_BIAS`` / ``P_NORM_W`` in BF16;
* b and a are rows 16384..16479 of the packed input projection ``P_IP`` (no
  ``P_BA``).

Plain torch: the kernel modules do not import it, so it stays out of the kernels'
cache key."""

import torch

from . import layout as LY
from .config import HIDDEN, MOE_INTER, N_EXPERTS

# Layer-row slots gfx950 had no use for (its packed copies held these). The layout
# module owns the slot numbers; until it names them, the two free slots are used.
P_SGATE = getattr(LY, "P_SGATE", 38)  # shared_expert_gate.weight bf16 [1, 2560]
P_PLE_WV = getattr(LY, "P_PLE_WV", 39)  # ple.value_proj.weight bf16 [2560, 2560]


def check_moe_params(m) -> None:
    """Shape / dtype / layout asserts on the MXFP4 MoE params the kernel reads
    (AITER's gfx1250 A8W4 layout)."""
    E = N_EXPERTS + 1
    shapes = {
        "gu": (E, LY.GU_ROWS, HIDDEN // 2),
        "dn": (E, HIDDEN, LY.DN_K // 2),
        "gu_s": (E, LY.GU_SR, HIDDEN),
        "dn_s": (E, LY.DN_SR, LY.DN_K),
    }
    for k, shape in shapes.items():
        assert tuple(m[k].shape) == shape, (k, tuple(m[k].shape), shape)
        assert m[k].is_contiguous() and m[k].element_size() == 1, k
    assert m["gu"].dtype == torch.uint8 and m["dn"].dtype == torch.uint8
    assert m["gu"].numel() == E * LY.GU_BYTES and m["dn"].numel() == E * LY.DN_BYTES
    assert (
        m["gu_s"].numel() == E * LY.GU_SBYTES and m["dn_s"].numel() == E * LY.DN_SBYTES
    )


def _common_rows(row, t) -> None:
    """The hyper-connection, router and MoE pointers every layer row carries."""
    row[LY.P_HCA_NORM] = t["hca"]["norm"].data_ptr()
    row[LY.P_HCA_DOWN] = t["hca"]["down"].data_ptr()
    row[LY.P_HCA_UP] = t["hca"]["up"].data_ptr()
    row[LY.P_HCA_INJ] = t["hca"]["inj"].data_ptr()
    row[LY.P_HCM_NORM] = t["hcm"]["norm"].data_ptr()
    row[LY.P_HCM_DOWN] = t["hcm"]["down"].data_ptr()
    row[LY.P_HCM_UP] = t["hcm"]["up"].data_ptr()
    row[LY.P_HCM_INJ] = t["hcm"]["inj"].data_ptr()
    row[LY.P_ROUTER] = t["router"].data_ptr()
    row[P_SGATE] = t["sgate"].data_ptr()
    row[LY.P_GU] = t["moe"]["gu"].data_ptr()
    row[LY.P_GU_S] = t["moe"]["gu_s"].data_ptr()
    row[LY.P_DN] = t["moe"]["dn"].data_ptr()
    row[LY.P_DN_S] = t["moe"]["dn_s"].data_ptr()


def gdn_ptr_row(t, conv_state, ssm_state):
    """Pointer table row of a GDN layer; conv / ssm state: the base of the layer's
    [slots, ...] pools."""
    row = [0] * LY.N_PTR
    _common_rows(row, t)
    row[LY.P_IP] = t["ip"].data_ptr()
    row[LY.P_IP_S] = t["ip_s"].data_ptr()
    row[LY.P_CONV_W] = t["conv_w"].data_ptr()
    row[LY.P_NEG_A] = t["a_log"].data_ptr()
    row[LY.P_DT_BIAS] = t["dt_bias"].data_ptr()
    row[LY.P_NORM_W] = t["norm_w"].data_ptr()
    row[LY.P_OUT] = t["out"].data_ptr()
    row[LY.P_OUT_S] = t["out_s"].data_ptr()
    row[LY.P_CONV_STATE] = conv_state.data_ptr()
    row[LY.P_SSM_STATE] = ssm_state.data_ptr()
    return row


def qsa_ptr_row(t, k_buf, v_buf, ring, comp, *, rp_store):
    """Pointer table row of a QSA layer (and its KV / index-ring / compressed
    buffers)."""
    for b in (k_buf, v_buf):  # addressed with 64-bit pointers (any pool size)
        assert b.is_contiguous() and b.shape[-2:] == (2, 256)
    for b in (ring, comp):
        assert b.is_contiguous() and b.numel() * b.element_size() < 2**32, (
            "buffer offsets are 32-bit"
        )
    row = [0] * LY.N_PTR
    _common_rows(row, t)
    row[LY.P_IP] = t["qp"].data_ptr()
    row[LY.P_IP_S] = t["qp_s"].data_ptr()
    row[LY.P_IP2] = t["qp2"].data_ptr()
    row[LY.P_IP2_S] = t["qp2_s"].data_ptr()
    row[LY.P_OUT] = t["out"].data_ptr()
    row[LY.P_OUT_S] = t["out_s"].data_ptr()
    row[LY.P_QNORM] = t["qnorm"].data_ptr()
    row[LY.P_KNORM] = t["knorm"].data_ptr()
    row[LY.P_IQNORM] = t["iqnorm"].data_ptr()
    row[LY.P_IKNORM] = t["iknorm"].data_ptr()
    row[LY.P_KBUF] = k_buf.data_ptr()
    row[LY.P_VBUF] = v_buf.data_ptr()
    row[LY.P_RING] = ring.data_ptr()
    row[LY.P_COMP] = comp.data_ptr()
    row[LY.P_RP_STORE] = int(rp_store)
    return row


def global_ptr_row(
    positions,
    out_cache_loc,
    req_pool_idx,
    seq_lens,
    req_to_token,
    cos_sin,
    rope_pos,
    mamba_map,
):
    """The global row's step tensors. ``cos_sin``: SGLang's RoPE table, the F32
    [positions, 64] (cos 32 | sin 32) its own gfx1250 kernels read."""
    assert cos_sin.dtype == torch.float32 and req_to_token.dtype == torch.int32
    row = [0] * LY.N_PTR
    row[LY.G_MAMBA_MAP] = mamba_map.data_ptr()
    row[LY.G_POS] = positions.data_ptr()
    row[LY.G_LOC] = out_cache_loc.data_ptr()
    row[LY.G_REQ] = req_pool_idx.data_ptr()
    row[LY.G_SEQ] = seq_lens.data_ptr()
    row[LY.G_RTT] = req_to_token.data_ptr()
    row[LY.G_COS] = cos_sin.data_ptr()
    row[LY.G_ROPEPOS] = rope_pos.data_ptr()
    return row


def add_ple_ptrs(row, t, state):
    """Add PLE pointers (and the [slots, 10240, 9] short-conv state base) to a layer row."""
    assert (
        state.dtype == torch.bfloat16
        and state.is_contiguous()
        and state[0].numel() * 2 == LY.PLE_STATE_SLOT_BYTES
    )
    row[LY.P_PLE_W] = t["wk"].data_ptr()
    row[P_PLE_WV] = t["wv"].data_ptr()
    row[LY.P_PLE_NK] = t["nk"].data_ptr()
    row[LY.P_PLE_NQ] = t["nq"].data_ptr()
    row[LY.P_PLE_NC] = t["nc"].data_ptr()
    row[LY.P_PLE_CW] = t["cw"].data_ptr()
    row[LY.P_PLE_STATE] = state.data_ptr()
    return row


def mixer_ptr_row(final: dict):
    """The model-level (or the draft's) mixer's row: norm, down, up (no combine)."""
    frow = [0] * LY.N_PTR
    frow[LY.P_HCA_NORM] = final["norm"].data_ptr()
    frow[LY.P_HCA_DOWN] = final["down"].data_ptr()
    frow[LY.P_HCA_UP] = final["up"].data_ptr()
    return frow


def mtp_rows(m, k_buf, v_buf, ring, comp, grow):
    """Pointer rows of a draft launch: [QSA layer row, global row (+ fusion
    pointers), final-mixer row]."""
    row = qsa_ptr_row(m["layer"], k_buf, v_buf, ring, comp, rp_store=True)
    grow[LY.G_MTP_PE] = m["pe"].data_ptr()
    grow[LY.G_MTP_PH] = m["ph"].data_ptr()
    grow[LY.G_MTP_FCE] = m["fce"].data_ptr()
    grow[LY.G_MTP_FCH] = m["fch"].data_ptr()
    return [row, grow, mixer_ptr_row(m["final"])]


# ---------------------------------------------------------------- inverses
def unshuffle16(w):
    """AITER's 16 x 16 tile shuffle's inverse for 1-byte elements: [N, K bytes]
    storage -> row-major [N, K bytes]. It undoes ``shuffle_weight(w, (16, 16))`` of
    an FP8 linear and the tile shuffle of ``moe_shuffle_weight`` (byte b of row 16 T
    + m, 16-byte block J is stored at T * 16 * K + J * 256 + m * 16 + b)."""
    w = w.view(torch.uint8)
    rows, kb = w.shape
    return w.reshape(rows // 16, kb // 16, 16, 16).permute(0, 2, 1, 3).reshape(rows, kb)


def unshuffle_n32k4(s):
    """AITER's n32k4 E8M0 scale layout's inverse: [N / 32, 32 G] storage -> row-major
    [N, G] (G groups of 32 K a row, a multiple of 4). The scale of (row 32 sr + l,
    group 4 kc + j) is stored at sr * 32 G + kc * 128 + l * 4 + j, i.e. as
    [sr][kc][l][j]."""
    s = s.view(torch.uint8)
    sr, width = s.shape
    g = width // 32
    assert width % 128 == 0, width
    return s.reshape(sr, g // 4, 32, 4).permute(0, 2, 1, 3).reshape(sr * 32, g)


def unshuffle_moe_expert(m, e, *, block_fp8=False):
    """Expert e of SGLang's gfx1250 A8W4 MoE params back to the checkpoint layout,
    real rows / K only: -> (gate, up, down, gate_scales, up_scales, down_scales),
    all bytes (packed FP4 pairs, E8M0 codes)."""
    assert not block_fp8, "the gfx1250 kernel reads the Quark MXFP4 checkpoint"
    I = MOE_INTER
    gu, gus = unshuffle16(m["gu"][e]), unshuffle_n32k4(m["gu_s"][e])
    dn, dns = unshuffle16(m["dn"][e]), unshuffle_n32k4(m["dn_s"][e])
    # GUGU: row 2 i = gate i, row 2 i + 1 = up i
    return (
        gu[0 : 2 * I : 2],
        gu[1 : 2 * I : 2],
        dn[:, : I // 2],
        gus[0 : 2 * I : 2],
        gus[1 : 2 * I : 2],
        dns[:, : I // 32],
    )


def moe_padding_is_zero(m, e) -> bool:
    """The pad rows / K of expert e (intermediate 640 -> 768) hold zero codes."""
    I = MOE_INTER
    gu, dn = unshuffle16(m["gu"][e]), unshuffle16(m["dn"][e])
    return not bool(gu[2 * I :].any()) and not bool(dn[:, I // 2 :].any())
