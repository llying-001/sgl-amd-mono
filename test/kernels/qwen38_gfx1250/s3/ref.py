# SPDX-License-Identifier: Apache-2.0
"""Torch reference of the GDN core stage (conv1d, gates, l2norm, gated delta rule, gated RMS norm).

It reproduces, operation by operation, what SGLang's kernels compute on gfx1250 for a target verify
of R requests x 4 draft tokens:

* ``causal_conv1d_update`` (``kernels/ops/mamba/causal_conv1d_triton.py``): the four taps are
  **bf16 x bf16 products rounded to bf16**, summed in fp32 from +0.0 in tap order, SiLU as
  ``acc / (1 + exp(-acc))``, output rounded to bf16;
* ``fused_sigmoid_gating_delta_rule_update`` (``kernels/ops/attention/linear/
  fused_sigmoid_gating_recurrent.py``, BV = 32, one wave32 warp): gates, l2norm, and per token
  ``S = fl(S e)``, ``u = fl(fl(v - S k) beta)``, ``S = fma(k, u, S)``, ``o = bf16(S q)``, with
  Triton's reduction trees (below) and its exp / log / sqrt lowerings on the hardware ops;
* the gated RMS norm (``kernels/ops/attention/fla/layernorm_gated.py``):
  ``bf16(((x rstd) w) sigmoid(z))``, ``rstd = rsq(fma(sum x^2, 1/128, eps))``; its sum's tree
  depends on the batch (``norm_wide``).

The reduction orders are read from the code Triton generates for gfx1250 (``.amdgcn`` of the
serving cache): a 128-vector is held 4 (l2norm, norm) or 8 (state K blocks) elements a lane and
summed in-lane, then over the lanes of a 16-lane row by xor 8, 4, 2, 1 and over the two rows last.

``prove_ref.py`` checks this module bit for bit against the SGLang kernels on the GPU. Everything
runs on the GPU (the hardware math instructions come from ``hwmath``).
"""

import numpy as np
import torch
from hwmath import hw

HV, HK, DK, DV = 48, 16, 128, 128
KEY_DIM, VAL_DIM = HK * DK, HV * DV
CONV_DIM = 2 * KEY_DIM + VAL_DIM  # 10240: q | k | v
QKVZ = CONV_DIM + VAL_DIM  # 16384
IP_ROWS = QKVZ + 2 * HV  # 16480: q | k | v | z | b | a
CONV_K = 4
SPLIT = 4  # 32-row splits a value head (the og_amax / ssq partials)
BF16, F32 = torch.bfloat16, torch.float32


def _c(bits: int) -> float:
    """The fp32 constant with these bits, as a Python float (exact)."""
    return float(np.array([bits], dtype=np.uint32).view(np.float32)[0])


LOG2E = _c(0x3FB8AA3B)
LN2 = _c(0x3F317217)
LN2_LO = _c(0x3377D1CF)
LN2_32 = _c(0x41B17218)  # 32 ln 2
L2_EPS = _c(0x358637BD)  # 1e-6
SCALE = _c(0x3DB504F3)  # 128 ** -0.5
NORM_EPS = 1e-6


def bf(x):
    """fp32 -> bf16 (round to nearest even) -> fp32."""
    return x.to(BF16).to(F32)


def fma(a, b, c):
    """fp32 fused multiply-add, correctly rounded: the product is exact in fp64, the sum's rounding
    error is recovered (TwoSum) and decides an fp32 tie the fp64 sum landed on."""
    p = a.double() * b.double()
    cd = c.double()
    s = p + cd
    bb = s - p
    err = (p - (s - bb)) + (cd - bb)
    bits = s.view(torch.int64)
    tie = ((bits & 0x1FFFFFFF) == 0x10000000) & (err != 0)
    up = torch.nextafter(s, torch.full_like(s, float("inf")))
    dn = torch.nextafter(s, torch.full_like(s, float("-inf")))
    s = torch.where(tie, torch.where(err > 0, up, dn), s)
    return s.float()


def exp_t(x):
    """Triton's ``tl.exp`` on gfx1250: 2^(x log2e) by ``v_exp_f32``, rescaled below 2^-126."""
    t = x * LOG2E
    lt = t < -126.0
    r = hw("exp2", t + torch.where(lt, 64.0, 0.0).to(F32))
    return r * torch.where(lt, 2.0**-64, 1.0).to(F32)


def log_t(x):
    """Triton's ``tl.log``: ``v_log_f32`` (log2) times ln 2 held as two fp32 (fma-corrected)."""
    lt = x < 2.0**-126
    y = hw("log2", x * torch.where(lt, 2.0**32, 1.0).to(F32))
    r = y * LN2
    e = fma(y, torch.tensor(LN2, device=x.device), -r)
    e = fma(y, torch.tensor(LN2_LO, device=x.device), e)
    r = torch.where(y.abs() < float("inf"), r + e, y)
    return r - torch.where(lt, LN2_32, 0.0).to(F32)


def sigmoid_t(x):
    return 1.0 / (1.0 + exp_t(-x))


def xor_tree16(p):
    """Sum over the last dim (16) as a 16-lane row reduces it: partners xor 8, then 4, 2, 1."""
    assert p.shape[-1] == 16
    for half in (8, 4, 2, 1):
        p = p[..., half:] + p[..., :half]
    return p[..., 0]


def lane_tree32(s):
    """Sum over the last dim (32 lanes): each 16-lane row by ``xor_tree16``, then the two rows."""
    assert s.shape[-1] == 32
    rows = xor_tree16(s.reshape(*s.shape[:-1], 2, 16))
    return rows[..., 1] + rows[..., 0]


def sumsq128(x):
    """sum x^2 over the last dim (128), 4 elements a lane: fma(e0, e0, e2^2) + fma(e1, e1, e3^2)."""
    e = x.reshape(*x.shape[:-1], 32, 4)
    t0 = fma(e[..., 0], e[..., 0], e[..., 2] * e[..., 2])
    t1 = fma(e[..., 1], e[..., 1], e[..., 3] * e[..., 3])
    return lane_tree32(t0 + t1)


def dot128(s, k):
    """sum_K S[..., K] k[..., K] (128 K; k broadcasts), 8 K a lane x 16 lanes:
    (fma(S0,k0,S2 k2) + fma(S4,k4,S6 k6)) + (fma(S1,k1,S3 k3) + fma(S5,k5,S7 k7)), then xor 8, 4, 2, 1."""
    sb = s.reshape(*s.shape[:-1], 16, 8)
    kb = k.reshape(*k.shape[:-1], 16, 8)
    a0 = fma(sb[..., 0], kb[..., 0], sb[..., 2] * kb[..., 2])
    a1 = fma(sb[..., 1], kb[..., 1], sb[..., 3] * kb[..., 3])
    b0 = fma(sb[..., 4], kb[..., 4], sb[..., 6] * kb[..., 6])
    b1 = fma(sb[..., 5], kb[..., 5], sb[..., 7] * kb[..., 7])
    return xor_tree16((a0 + b0) + (a1 + b1))


# ---------------------------------------------------------------- conv
def conv_ref(x, state, w):
    """x bf16 [R, L, C] (the in_proj q | k | v of L tokens), state bf16 [R, C, 3] (the committed
    window, oldest first), w bf16 [C, 4] -> (y bf16 [R, L, C], row bf16 [R, C, L + 2]): the conv + SiLU
    outputs and the deduplicated window row [s1, s2, x0 .. x(L-1)] (token j's window = columns j .. j+2)."""
    R, L, C = x.shape
    cols = torch.cat(
        [state.to(F32), x.to(F32).transpose(1, 2)], dim=-1
    )  # [R, C, 3 + L]
    wf = w.to(F32)
    ys = []
    for j in range(L):
        acc = torch.zeros(R, C, dtype=F32, device=x.device)
        for i in range(CONV_K):
            acc = acc + bf(cols[..., j + i] * wf[:, i])
        ys.append((acc / (1.0 + exp_t(-acc))).to(BF16))
    return torch.stack(ys, dim=1), cols[..., 1:].to(BF16).contiguous()


# ---------------------------------------------------------------- gates and l2norm
def gates_ref(a, b, a_log, dt_bias):
    """a, b bf16 [R, L, HV]; A_log fp32 [HV]; dt_bias bf16 [HV] -> (decay = exp(g), beta) fp32 [R, L, HV],
    g = -exp(A_log) softplus(a + dt_bias)."""
    x = a.to(F32) + dt_bias.to(F32)
    bx = x * 1.0
    sp = torch.where(bx <= 20.0, log_t(exp_t(bx) + 1.0) * 1.0, x)
    g = sp * (-exp_t(a_log.to(F32)))
    return exp_t(g), 1.0 / (1.0 + exp_t(-b.to(F32)))


def l2norm_ref(q, k):
    """q, k bf16 [..., 128] -> fp32 q / sqrt(sum q^2 + 1e-6) * 128^-0.5, k / sqrt(sum k^2 + 1e-6)."""
    qf, kf = q.to(F32), k.to(F32)
    rq = 1.0 / hw("sqrt", sumsq128(qf) + L2_EPS)
    rk = 1.0 / hw("sqrt", sumsq128(kf) + L2_EPS)
    return (qf * rq[..., None]) * SCALE, kf * rk[..., None]


# ---------------------------------------------------------------- gated delta rule
def gdr_ref(q, k, v, a, b, a_log, dt_bias, s0):
    """q, k bf16 [R, L, HK, 128]; v bf16 [R, L, HV, 128]; a, b bf16 [R, L, HV]; s0 bf16 [R, HV, 128 V, 128 K]
    -> (o bf16 [R, L, HV, 128], snapshots bf16 [R, L, HV, 128, 128])."""
    R, L = q.shape[:2]
    decay, beta = gates_ref(a, b, a_log, dt_bias)
    qn, kn = l2norm_ref(q, k)
    rep = HV // HK
    s = s0.to(F32) + 0.0  # Triton: zeros + load (a -0.0 element becomes +0.0)
    outs, snaps = [], []
    for j in range(L):
        kj = kn[:, j].repeat_interleave(rep, dim=1)[:, :, None, :]  # [R, HV, 1, K]
        qj = qn[:, j].repeat_interleave(rep, dim=1)[:, :, None, :]
        s = s * decay[:, j, :, None, None]
        u = (v[:, j].to(F32) - dot128(s, kj)) * beta[:, j, :, None]  # [R, HV, V]
        s = fma(kj, u[..., None], s)
        outs.append(dot128(s, qj).to(BF16))
        snaps.append(s.to(BF16))
    return torch.stack(outs, dim=1), torch.stack(snaps, dim=1)


# ---------------------------------------------------------------- gated RMS norm
def norm_wide(S: int) -> bool:
    """Which tree SGLang's gated norm sums a row's 128 squares with at S verify rows: its kernel
    takes ``rows_per_block = next_pow2(ceil(48 S / 512))`` rows a program, and from 2 rows on
    (S >= 12) a lane holds 8 elements of a row and a 16-lane row reduces them (``dot128``'s tree);
    with one row a program a lane holds 4 and the 32 lanes reduce them (``sumsq128``)."""
    return HV * S > 2 * 256


def norm_ref(o, z, w, eps=NORM_EPS, wide=False):
    """o, z bf16 [..., 128]; w bf16 [128] -> bf16 ((o rstd) w) sigmoid(z), rstd = rsq(sum o^2 / 128 + eps)."""
    x = o.to(F32)
    ss = dot128(x, x) if wide else sumsq128(x)
    rstd = hw("rsq", ss * (1.0 / 128.0) + eps)
    y = ((x * rstd[..., None]) * w.to(F32)) * sigmoid_t(z.to(F32))
    return y.to(BF16)


# ---------------------------------------------------------------- the stage
def core_ref(ip, conv_state, conv_w, a_log, dt_bias, norm_w, ssm, R, L=4, parts=1):
    """The GDN core stage of R requests x L tokens (``parts``: CTAs a unit is split over; it only
    sets which rows a partial of ``og_amax`` / ``ssq`` covers).

    ip bf16 [S, 16480] (row t = request t // L, token t % L: q | k | v | z | b | a);
    conv_state bf16 [R, 10240, 3] and ssm bf16 [R, 48, 128, 128]: each request's committed states
    -> dict: ``og`` bf16 [S, 6144], ``og_amax`` / ``ssq`` fp32 [S, 192] (``partials``), ``o`` bf16
    [S, 48, 128], ``snap`` bf16 [R, L, 48, 128, 128], ``win`` bf16 [R, 10240, L + 2], ``y`` bf16 [S, 10240]."""
    S = R * L
    assert ip.shape == (S, IP_ROWS) and ip.dtype == BF16
    x = ip[:, :CONV_DIM].reshape(R, L, CONV_DIM)
    y, win = conv_ref(x, conv_state, conv_w)
    q = y[..., :KEY_DIM].reshape(R, L, HK, DK)
    k = y[..., KEY_DIM : 2 * KEY_DIM].reshape(R, L, HK, DK)
    v = y[..., 2 * KEY_DIM :].reshape(R, L, HV, DV)
    z = ip[:, CONV_DIM:QKVZ].reshape(S, HV, DV)
    b = ip[:, QKVZ : QKVZ + HV].reshape(R, L, HV)
    a = ip[:, QKVZ + HV :].reshape(R, L, HV)
    o, snap = gdr_ref(q, k, v, a, b, a_log, dt_bias, ssm)
    o = o.reshape(S, HV, DV)
    og = norm_ref(o, z, norm_w, wide=norm_wide(S))
    amax, ssq = partials(o, og, parts)
    return {
        "og": og.reshape(S, VAL_DIM),
        "og_amax": amax,
        "ssq": ssq,
        "o": o,
        "snap": snap,
        "win": win,
        "y": y.reshape(S, CONV_DIM),
    }


def partials(o, og, parts=1):
    """o, og bf16 [S, HV, 128] -> (og_amax, ssq) fp32 [S, HV * 4]: per (row, head) four partials of
    max |og| and of sum o^2 (4 rows a lane as ``sumsq128``; the norm lane g holds rows 4 g ..).

    parts 1: slot s = the 32 rows 32 s .. (ssq: its 8 lanes by xor 4, 2, 1).
    parts 2: og_amax as parts 1; ssq slot 2 h = the 64 rows of half h as the norm's tree sums them
    (its 16 lanes by xor 8, 4, 2, 1), slot 2 h + 1 = 0.
    parts 4: slot 2 h + c = the norm lanes 16 h + 2 m + c (m < 8): rows 64 h + 8 m + 4 c + e (ssq:
    the 8 lanes by xor 4, 2, 1 on m, as the norm's tree sums the lanes of one parity).
    The norm's sum is (slot 0 + slot 1) + (slot 2 + slot 3) for parts 2 and 4, bit for bit."""
    S = o.shape[0]
    e = o.to(F32).reshape(S, HV, 32, 4)
    t = fma(e[..., 0], e[..., 0], e[..., 2] * e[..., 2]) + fma(
        e[..., 1], e[..., 1], e[..., 3] * e[..., 3]
    )
    a = og.to(F32).abs().reshape(S, HV, 32, 4).amax(dim=-1)  # per norm lane

    def tree(p, halves):
        for half in halves:
            p = p[..., half:] + p[..., :half]
        return p[..., 0]

    if parts == 4:
        t4 = t.reshape(S, HV, 2, 8, 2).permute(0, 1, 2, 4, 3)  # [h][c][m]
        a4 = a.reshape(S, HV, 2, 8, 2).permute(0, 1, 2, 4, 3)
        return a4.amax(dim=-1).reshape(S, -1), tree(t4, (4, 2, 1)).reshape(S, -1)
    amax = a.reshape(S, HV, SPLIT, 8).amax(dim=-1).reshape(S, -1)
    if parts == 2:
        ssq = torch.zeros(S, HV, 2, 2, dtype=F32, device=o.device)
        ssq[..., 0] = tree(t.reshape(S, HV, 2, 16), (8, 4, 2, 1))
        return amax, ssq.reshape(S, -1)
    assert parts == 1, parts
    return amax, tree(t.reshape(S, HV, SPLIT, 8), (4, 2, 1)).reshape(S, -1)
