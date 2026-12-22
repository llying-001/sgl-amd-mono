# SPDX-License-Identifier: Apache-2.0
"""Reference of the hyper-connection (HC) mixer and combine as OUR SGLang runs them on
gfx1250, in float64, with the error envelope the kernels are held to.

The math (``sglang/srt/layers/hyperconnection.py`` ``GatedResidual`` with the decode
kernels it dispatches to on gfx1250: ``grouped_gemma_rmsnorm`` -> ``hc_mix_twopass``;
``hc_combine_split``), rounding points included::

    rstd[t, b] = rsqrt(mean(h[t, b]^2) + 1e-6)                     fp32
    hn[t, k]   = bf16(h[t, k] * rstd[t, k // 2560] * (1 + wn[k]))  <- rounded to bf16
    d[t, i]    = sum_k hn[t, k] Wd[i, k]                           fp32 accumulation
    tt[t, i]   = bf16(silu(d[t, i] / 4))                           <- rounded to bf16
    l[t, b, j] = sum_i tt[t, i] Wu[b 2560 + j, i]                  fp32 accumulation
    x[t, j]    = bf16(1/4 sum_b sigmoid(l[t, b, j]) hn[t, b 2560 + j])
    gate[t, b] = 2 sigmoid((sum_k hn[t, k] Winj[b, k]) / 4)
    h'[t, b 2560 + j] = bf16(h[t, b 2560 + j] + gate[t, b] y[t, j])

Every implementation of this (SGLang's kernels, the monokernel) accumulates in fp32
in its own order and uses its own rsqrt / exp, so two correct implementations differ:

* an fp32 GEMM output is within ``C_GEMM`` of the exact product, relative to the
  largest output of that GEMM (bf16 WMMA measured 3.4e-7; the limit is 1e-6);
* a norm / sigmoid / SiLU value is within ``E_FUNC`` relative;
* a value rounded to bf16 is the rounding of a value inside that tolerance: when the
  exact value is closer to a rounding tie than the tolerance, either neighbour is a
  correct result, and that one-ulp choice propagates into everything computed from it.

``Val`` carries a float64 value with the bound of |implementation - value| that these
three rules allow; the propagation is plain interval arithmetic. A kernel (or SGLang)
output ``o`` passes when ``|o - v| <= e`` (fp32 outputs) or ``|o - v| <= e + ulp/2``
(bf16 outputs). Where no tie is near, ``e`` is a few 1e-7 relative, so a bf16 output
must then be THE correctly rounded value; where a tie is near, the envelope widens by
exactly what the two legal roundings differ by.
"""

from dataclasses import dataclass

import torch

HC = 4
HIDDEN = 2560
HC_DIM = HC * HIDDEN
LOWRANK = 320
EPS = 1e-6
KSPLIT = 4  # down / inject partials: one K slice a branch (2560)
KSLICE = HC_DIM // KSPLIT
NPART = HIDDEN // 16  # sum-of-squares partials per (row, branch): one per 16 elements

C_GEMM = 1e-6  # fp32-accumulated bf16 GEMM, relative to the largest |output|
E_FUNC = 1e-6  # rsqrt / exp / reciprocal composites (norm, sigmoid, SiLU), relative
F32 = 2.0**-24  # one fp32 rounding, relative


@dataclass
class Val:
    """A float64 value ``v`` and the bound ``e`` of |a correct implementation - v|."""

    v: torch.Tensor
    e: torch.Tensor


def bf16_ulp(x):
    """Spacing of bf16 (8 significant bits) at |x| (float64)."""
    ax = x.abs().clamp_min(2.0**-120)
    return torch.exp2(torch.floor(torch.log2(ax)) - 7)


def bf16_rne(x):
    """float64 -> the nearest bf16 (ties to even), as float64."""
    u = bf16_ulp(x)
    return torch.round(x / u) * u  # torch.round: half to even


def round_bf16(val: Val) -> Val:
    """The bf16 rounding of a toleranced value: the rounding of ``v``; a correct
    implementation may round to the other neighbour where a tie lies within ``e``."""
    u = bf16_ulp(val.v)
    frac = (val.v.abs() / u) % 1.0
    tie_dist = (frac - 0.5).abs() * u
    amb = tie_dist <= val.e
    # beyond a tie the error can exceed one ulp only if e itself does
    err = torch.where(amb, u, torch.zeros_like(u)) + torch.where(
        val.e > u, val.e, torch.zeros_like(u)
    )
    return Val(bf16_rne(val.v), err)


def gemm(x: Val, w: torch.Tensor) -> Val:
    """out[..., n] = sum_k x[..., k] w[n, k] in fp32: exact product + C_GEMM of the
    largest |output| + the inputs' errors through |w|."""
    wd = w.double()
    v = x.v @ wd.T
    e = C_GEMM * v.abs().max() + x.e @ wd.abs().T
    return Val(v, e)


def sigmoid(x: Val) -> Val:
    v = torch.sigmoid(x.v)
    return Val(v, 0.25 * x.e + E_FUNC * v)


def silu(x: Val) -> Val:
    v = x.v * torch.sigmoid(x.v)
    # |d silu / dx| <= 1.1
    return Val(v, 1.1 * x.e + E_FUNC * v.abs())


def ssq_partials(h: torch.Tensor, nparts: int = NPART) -> torch.Tensor:
    """fp32 [S, 4, nparts] sum-of-squares partials of the streams ``h`` (bf16 [S,
    10240]), as a producer publishes them: partial p of (row, branch) covers the
    branch's elements [p * 2560 / nparts, (p + 1) * 2560 / nparts)."""
    S = h.shape[0]
    sq = h.float().view(S, HC, nparts, HIDDEN // nparts) ** 2
    return sq.sum(-1)


def norm(h: torch.Tensor, wn: torch.Tensor, ssq: torch.Tensor = None) -> tuple:
    """(hn, pre, rstd): the bf16 per-branch Gemma RMS norm of ``h``, its unrounded
    value and rstd [S, 4]. ``ssq``: the partials the implementation gets its rstd
    from (default: of ``h``)."""
    S = h.shape[0]
    hd = h.double()
    ss = (hd.view(S, HC, HIDDEN) ** 2).sum(-1) if ssq is None else ssq.double().sum(-1)
    rstd = (ss / HIDDEN + EPS) ** -0.5
    pre = (
        hd.view(S, HC, HIDDEN) * rstd[..., None] * (1.0 + wn.double().view(HC, HIDDEN))
    )
    pre = pre.reshape(S, HC_DIM)
    # sum of the partials, rsqrt, two multiplies
    pre = Val(pre, pre.abs() * (E_FUNC + 4 * F32))
    return round_bf16(pre), pre, Val(rstd, rstd * E_FUNC)


@dataclass
class MixRef:
    hn: Val  # [S, 10240] bf16 normed streams
    hn_pre: Val  # the same before rounding
    rstd: Val  # [S, 4]
    part: Val  # [KSPLIT, S, 320] fp32 down partials of the K slices (branches)
    d: Val  # [S, 320] down projection (fp32)
    tt_pre: Val  # [S, 320] silu(d / 4) before rounding
    tt: Val  # [S, 320] bf16
    logit: Val  # [S, 4, 2560] up projection (fp32)
    x_pre: Val  # [S, 2560] mixer output before rounding
    x: Val  # [S, 2560] bf16
    inj_part: Val = None  # [KSPLIT, S, 4] inject partials
    inj: Val = None  # [S, 4] inject logits
    gate: Val = None  # [S, 4] combine gate 2 sigmoid(inj / 4)


def mix(h, wn, w_down, w_up, w_inj=None, ssq=None) -> MixRef:
    """The HC mixer site. ``h`` bf16 [S, 10240]; ``wn`` [10240]; ``w_down`` [320,
    10240]; ``w_up`` [10240, 320]; ``w_inj`` [4, 10240] or None (final mixer)."""
    S = h.shape[0]
    hn, pre, rstd = norm(h, wn, ssq)

    def sliced(w):
        vs, es = [], []
        for s in range(KSPLIT):
            ks = slice(s * KSLICE, (s + 1) * KSLICE)
            p = gemm(Val(hn.v[:, ks], hn.e[:, ks]), w[:, ks])
            vs.append(p.v)
            es.append(p.e)
        return Val(torch.stack(vs), torch.stack(es))

    part = sliced(w_down)
    dv = part.v.sum(0)
    d = Val(dv, part.e.sum(0) + KSPLIT * F32 * part.v.abs().sum(0))
    tt_pre = silu(Val(d.v / HC, d.e / HC))
    tt = round_bf16(tt_pre)
    lg = gemm(tt, w_up)  # [S, 10240]
    logit = Val(lg.v.view(S, HC, HIDDEN), lg.e.view(S, HC, HIDDEN))
    g = sigmoid(logit)
    hv, he = hn.v.view(S, HC, HIDDEN), hn.e.view(S, HC, HIDDEN)
    xv = (g.v * hv).sum(1) / HC
    xe = (g.e * hv.abs() + g.v * he).sum(1) / HC + 6 * F32 * (g.v * hv.abs()).sum(
        1
    ) / HC
    x_pre = Val(xv, xe)
    out = MixRef(hn, pre, rstd, part, d, tt_pre, tt, logit, x_pre, round_bf16(x_pre))
    if w_inj is not None:
        out.inj_part = sliced(w_inj)
        iv = out.inj_part.v.sum(0)
        out.inj = Val(
            iv, out.inj_part.e.sum(0) + KSPLIT * F32 * out.inj_part.v.abs().sum(0)
        )
        sg = sigmoid(Val(out.inj.v / HC, out.inj.e / HC))
        out.gate = Val(2 * sg.v, 2 * sg.e)
    return out


@dataclass
class CombineRef:
    pre: Val  # [S, 10240] new streams before rounding
    out: Val  # [S, 10240] bf16


def combine(h, y, gate: Val) -> CombineRef:
    """h'[t, b, j] = bf16(h[t, b, j] + gate[t, b] * y[t, j]) (``h`` bf16 [S, 10240],
    ``y`` the block output [S, 2560], float: what the producer stage holds in fp32)."""
    S = h.shape[0]
    hd, yd = h.double().view(S, HC, HIDDEN), y.double().view(S, 1, HIDDEN)
    gy = gate.v[..., None] * yd
    v = hd + gy
    e = gate.e[..., None] * yd.abs() + 2 * F32 * (hd.abs() + gy.abs())
    pre = Val(v.reshape(S, HC_DIM), e.reshape(S, HC_DIM))
    return CombineRef(pre, round_bf16(pre))


# ---------------------------------------------------------------- checks
def check_f32(name, got, val: Val, slack=1.0):
    """|got - v| <= e for an fp32 output; returns (ok, message with the margins)."""
    g = got.double().reshape(val.v.shape)
    d = (g - val.v).abs()
    bad = d > val.e * slack
    scale = val.v.abs().max().clamp_min(1e-30)
    msg = (
        f"{name}: max|err|={d.max().item():.3e} ({(d.max() / scale).item():.2e} of max|ref|), "
        f"worst err/bound={(d / val.e.clamp_min(1e-300)).max().item():.3f}, outside={int(bad.sum())}/{bad.numel()}"
    )
    return not bool(bad.any()), msg


def check_bf16(name, got, pre: Val):
    """A bf16 output against the unrounded toleranced value ``pre``: |got - v| <= e +
    ulp / 2. Also reports how many elements are not THE rounding of v (legal only
    next to a tie) and the largest deviation in ulps."""
    g = got.double().reshape(pre.v.shape)
    u = torch.maximum(bf16_ulp(g), bf16_ulp(pre.v))
    d = (g - pre.v).abs()
    bad = d > pre.e + 0.5 * u * (1 + 1e-9)
    exact = g == bf16_rne(pre.v)
    msg = (
        f"{name}: not the rounding of the reference at {int((~exact).sum())}/{exact.numel()} elements, "
        f"max deviation {(d / u).max().item():.3f} ulp, outside the envelope={int(bad.sum())}"
    )
    return not bool(bad.any()), msg


def stats_bf16(a, b):
    """(fraction of bit-equal elements, max |a - b| in bf16 ulps) of two bf16 tensors."""
    ad, bd = a.double().reshape(-1), b.double().reshape(-1)
    u = torch.maximum(bf16_ulp(ad), bf16_ulp(bd))
    return float((ad == bd).double().mean()), float(((ad - bd).abs() / u).max())


# ---------------------------------------------------------------- random fixtures
def random_site(seed: int, inject: bool = True, device="cpu", real: dict = None):
    """Random HC weights with the scales of the real checkpoint (bf16, row-major, the
    layout SGLang keeps): norm [10240], down [320, 10240], up [10240, 320], inj [4,
    10240]. ``real``: a dict of real tensors to use instead (same keys)."""
    if real is not None:
        w = {k: v.to(device).contiguous() for k, v in real.items()}
        if not inject:
            w.pop("inj", None)
        return w
    g = torch.Generator().manual_seed(seed)
    w = {
        "norm": torch.randn(HC_DIM, generator=g) * 0.5,
        "down": torch.randn(LOWRANK, HC_DIM, generator=g) * 0.05,
        "up": torch.randn(HC_DIM, LOWRANK, generator=g) * 0.1,
    }
    if inject:
        w["inj"] = torch.randn(HC, HC_DIM, generator=g) * 0.03
    return {k: v.to(torch.bfloat16).to(device).contiguous() for k, v in w.items()}


def random_streams(seed: int, S: int, device="cpu"):
    """bf16 [S, 10240] residual streams with a different scale per (row, branch), and
    a block output [S, 2560] (bf16-representable fp32)."""
    g = torch.Generator().manual_seed(seed)
    scale = torch.exp(torch.randn(S, HC, 1, generator=g) * 0.7)
    h = (torch.randn(S, HC, HIDDEN, generator=g) * scale).reshape(S, HC_DIM)
    y = torch.randn(S, HIDDEN, generator=g) * 1.5
    return h.to(torch.bfloat16).to(device).contiguous(), y.to(torch.bfloat16).to(
        device
    ).contiguous()
