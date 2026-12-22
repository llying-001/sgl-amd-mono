# SPDX-License-Identifier: Apache-2.0
"""SGLang's own hyper-connection site on this GPU: ``GatedResidual`` with the given
weights, ``mix`` then ``combine``, through whatever kernels SGLang dispatches to (on
gfx1250 decode: ``grouped_gemma_rmsnorm``, ``hc_mix_twopass``, ``hc_combine_split``).
The S1 reference is proven against this."""

import torch


def sglang_site(w: dict, h: torch.Tensor, y: torch.Tensor) -> dict:
    """``w``: norm / down / up / inj (bf16, on the GPU); ``h`` bf16 [S, 10240]; ``y``
    bf16 [S, 2560]. Returns x, the normed streams, the combined streams and the
    names of the kernels SGLang ran."""
    import sglang.kernels.ops.elementwise.hc_combine as hc_combine_mod
    import sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm as norm_mod
    import sglang.srt.layers.hyperconnection as hcm

    cfg = hcm.HyperConnectionConfig(
        hc_count=4,
        hidden_size=h.shape[1] // 4,
        params_dtype=torch.bfloat16,
        hc_lowrank=w["down"].shape[0],
        rms_norm_eps=1e-6,
        hc_per_branch_norm=True,
    )
    mod = hcm.GatedResidual(cfg, use_mix=True, use_combine="inj" in w)
    # as the model loader leaves it: every parameter bf16 on the GPU
    mod = mod.to(device=h.device, dtype=torch.bfloat16)
    with torch.no_grad():
        mod.hc_norm.weight.copy_(w["norm"])
        mod.input_mix_weight_down.weight.copy_(w["down"])
        mod.input_mix_weight_up.weight.copy_(w["up"])
        if "inj" in w:
            mod.block_inject_weight.weight.copy_(w["inj"])
    paths = {}

    def spy(owner, name, tag):
        fn = getattr(owner, name)

        def wrapped(*a, **k):
            paths[tag] = name
            return fn(*a, **k)

        setattr(owner, name, wrapped)
        return fn

    saved = [
        (hcm, "hc_mix_twopass", spy(hcm, "hc_mix_twopass", "mix")),
        (
            hc_combine_mod,
            "hc_combine_split",
            spy(hc_combine_mod, "hc_combine_split", "combine"),
        ),
        (
            norm_mod,
            "grouped_gemma_rmsnorm",
            spy(norm_mod, "grouped_gemma_rmsnorm", "norm"),
        ),
    ]
    try:
        with torch.no_grad():
            x, residuals = mod.mix(h)
            out = {"x": x, "hn": residuals[1]}
            if "inj" in w:
                out["h_new"] = mod.combine(y, residuals)
    finally:
        for owner, name, fn in saved:
            setattr(owner, name, fn)
    torch.cuda.synchronize()
    out["paths"] = paths
    return out
