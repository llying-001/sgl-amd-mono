# SPDX-License-Identifier: Apache-2.0
"""A tiny Qwen3.8-Flash-Next checkpoint in the real checkpoint's format, for SGLang
to load: the real geometry (hidden 2560, 512 experts + the shared one, 24 / 2
attention heads, 48 GDN value heads, ...) on the first ``layers`` decoder layers
(4: GDN, GDN + PLE, GDN, QSA) plus the MTP layer, with a small PLE n-gram table.

Names, dtypes and shapes are read from the real checkpoint's safetensors headers, so
the tiny checkpoint is whatever the real one is, cut to ``layers`` layers:

* ``source="random"``: every tensor random, with the statistics of the real
  tensors (FP8 codes of rows scaled to 448 with per-channel scales around 2.4e-4,
  E8M0 scales 118..121, Gemma norm offsets, decays, ...), so activations stay
  finite and generic through the stack.
* ``source="real"``: the real tensors of those layers, of the MTP layer, the
  embedding and the LM head. The PLE n-gram table (51 GB in the real checkpoint)
  stays a small random one in both modes; its hashing metadata is rebuilt for it.

The vision tower is copied from the real checkpoint in both modes (0.9 GB): SGLang
then serves the checkpoint as the real one, with MRoPE positions.

    python3 -m qwen38_gfx1250.tiny_ckpt --out /fixtures/ckpt_rand_l4_s0
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import time

import torch

REAL_DIR = "/model"
NGRAM_BASE = 20000  # first head vocabulary: the first prime past this - 1
NGRAM_PARTS = 4  # shards the tiny n-gram table is stored in
NGRAM_HEADS = 16
_ST_DTYPES = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F8_E4M3": torch.float8_e4m3fn,
    "U8": torch.uint8,
    "I64": torch.int64,
    "F16": torch.float16,
}
_LAYER = re.compile(r"^(model\.language_model|mtp)\.layers\.(\d+)\.")


def read_header(path: str) -> dict:
    """A safetensors file's header: name -> {dtype, shape, data_offsets}."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header


def real_schema(real_dir: str = REAL_DIR) -> dict:
    """name -> (shard file, dtype, shape) of the real checkpoint."""
    with open(os.path.join(real_dir, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    headers, out = {}, {}
    for name, fname in weight_map.items():
        if fname not in headers:
            headers[fname] = read_header(os.path.join(real_dir, fname))
        h = headers[fname][name]
        out[name] = (fname, h["dtype"], tuple(h["shape"]))
    return out


def ngram_vocab(base: int = NGRAM_BASE, heads: int = NGRAM_HEADS):
    """The head vocabulary sizes, offsets and the padded table rows, as
    ``Qwen4ExpNGramEmbedding._build_head_vocab_and_offsets`` derives them from
    ``ngram_vocab_size_base`` (PLE layer index 0, padded to a multiple of 128)."""
    import sympy

    sizes, offsets, total, prime = [], [], 0, base - 1
    for _ in range(heads):
        prime = int(sympy.nextprime(prime))
        sizes.append(prime)
        offsets.append(total)
        total += prime
    return sizes, offsets, (total + 127) // 128 * 128


class _Rand:
    """Random tensors with the real tensors' statistics (measured on layers 0, 1
    and 3 and the MTP head of the real checkpoint)."""

    def __init__(self, seed: int):
        self.g = torch.Generator().manual_seed(seed)

    def randn(self, shape, std=1.0, mean=0.0):
        return torch.randn(shape, generator=self.g) * std + mean

    def fp8_weight(self, shape):
        # rows scaled so that their largest code is 448, as Quark's per-channel
        # quantization leaves them (real: std 70..90 code units)
        w = self.randn(shape, 90.0)
        amax = w.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        return (w * (448.0 / amax)).clamp(-448, 448).to(torch.float8_e4m3fn)

    def fp8_scale(self, shape):
        # per-channel scales, log-normal around 2.4e-4 (real: 3e-5 .. 2e-3)
        s = torch.exp(self.randn(shape, 0.45) + torch.log(torch.tensor(2.4e-4)))
        return s.clamp(3e-5, 2e-3).float()

    def u8(self, shape, lo=0, hi=256):
        return torch.randint(lo, hi, shape, generator=self.g, dtype=torch.uint8)

    def tensor(self, name: str, dtype: str, shape: tuple) -> torch.Tensor:
        leaf = name.rsplit(".", 1)[-1]
        if dtype == "U8":
            if leaf == "weight_scale":  # E8M0: 2^-9 .. 2^-6 (real 118..121)
                return self.u8(shape, 118, 122)
            return self.u8(shape)  # packed MXFP4 nibbles
        if dtype == "F8_E4M3":
            return self.fp8_weight(shape)
        if dtype == "F32":
            assert leaf == "weight_scale", name
            return self.fp8_scale(shape)
        assert dtype == "BF16", (name, dtype)
        if name.endswith("linear_attn.A_log"):
            x = self.randn(shape, 2.5, 1.5).clamp(-3.5, 5.0)
        elif name.endswith("linear_attn.dt_bias"):
            x = self.randn(shape, 2.5, -3.3).clamp(-8.0, 2.5)
        elif name.endswith("linear_attn.norm.weight"):
            x = self.randn(shape, 0.03, 0.97)
        elif name.endswith("linear_attn.conv1d.weight"):
            x = self.randn(shape, 0.25)
        elif name.endswith("ple.conv1d.weight"):
            x = self.randn(shape, 0.1)
        elif name.endswith("hc_norm.weight"):
            x = self.randn(shape, 0.3)
        elif name.endswith("input_mix_weight_down.weight"):
            x = self.randn(shape, 0.03)
        elif name.endswith("input_mix_weight_up.weight"):
            x = self.randn(shape, 0.07)
        elif name.endswith("block_inject_weight.weight"):
            x = self.randn(shape, 0.02)
        elif name.endswith(("q_norm.weight", "k_norm.weight")):
            x = self.randn(shape, 0.1, 0.28)
        elif name.endswith(("q_layernorm.weight", "k_layernorm.weight")):
            x = self.randn(shape, 0.07, -0.04)
        elif name.endswith("pre_fc_norm_embedding.weight"):
            x = self.randn(shape, 0.07, -0.76)
        elif name.endswith("pre_fc_norm_hidden.weight"):
            x = self.randn(shape, 0.3, -0.33)
        elif ".ple.norm_" in name:
            x = self.randn(shape, 0.1, -0.1)
        elif name.endswith("ngram_embedding.weight_scale"):
            x = torch.full(shape, 2.0e-4)
        elif name.endswith("mlp.gate.weight"):
            x = self.randn(shape, 0.025)
        elif name.endswith("mlp.shared_expert_gate.weight"):
            x = self.randn(shape, 0.006)
        elif name.endswith("embed_tokens.weight"):
            x = self.randn(shape, 0.0065)
        elif len(shape) == 2:  # key_proj, value_proj, fc_*, lm_head
            x = self.randn(shape, 0.8 * shape[-1] ** -0.5)
        else:
            raise ValueError(f"no random rule for {name} {dtype} {shape}")
        return x.to(torch.bfloat16)


def tiny_config(real_dir: str, layers: int, ngram_base: int, ngram_parts: int) -> dict:
    with open(os.path.join(real_dir, "config.json")) as f:
        cfg = json.load(f)
    t = cfg["text_config"]
    assert layers % 4 == 0 and 4 <= layers <= t["num_hidden_layers"], layers
    t["num_hidden_layers"] = layers
    t["layer_types"] = t["layer_types"][:layers]
    t["ngram_vocab_size_base"] = ngram_base
    t["split_ngram_parts"] = ngram_parts
    q = cfg["quantization_config"]
    q["exclude"] = [
        e
        for e in q["exclude"]
        if not (m := _LAYER.match(e)) or m.group(1) == "mtp" or int(m.group(2)) < layers
    ]
    return cfg


def build(
    out_dir: str,
    *,
    layers: int = 4,
    seed: int = 0,
    source: str = "random",
    real_dir: str = REAL_DIR,
    ngram_base: int = NGRAM_BASE,
    ngram_parts: int = NGRAM_PARTS,
    log=print,
) -> str:
    """Write the tiny checkpoint to ``out_dir`` (skipped when it is complete)."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    done = os.path.join(out_dir, "DONE")
    if os.path.exists(done):
        return out_dir
    assert source in ("random", "real"), source
    tic = time.time()
    tmp = out_dir + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    schema = real_schema(real_dir)
    rnd = _Rand(seed)
    sizes, offsets, rows = ngram_vocab(ngram_base)
    shard_rows = (rows + ngram_parts - 1) // ngram_parts
    ple = "model.language_model.layers.1.ple.ple_embedding."
    groups: dict = {}  # output file -> [(name, source file, dtype, shape)]
    for name, (fname, dtype, shape) in schema.items():
        m = _LAYER.match(name)
        if m and m.group(1) != "mtp" and int(m.group(2)) >= layers:
            continue
        if ".ngram_embedding.shard_" in name:
            continue
        if "visual" in name:
            key = "visual"
        elif m:
            key = f"{'mtp' if m.group(1) == 'mtp' else 'layer'}{m.group(2)}"
        else:
            key = "misc"
        groups.setdefault(key, []).append((name, fname, dtype, shape))
    weight_map, total = {}, 0
    handles: dict = {}

    def real(name, fname):
        if fname not in handles:
            handles[fname] = safe_open(os.path.join(real_dir, fname), framework="pt")
        return handles[fname].get_tensor(name)

    for gi, (key, items) in enumerate(sorted(groups.items())):
        tensors = {}
        for name, fname, dtype, shape in items:
            if name == ple + "ngram_heads_vocab_sizes":
                t = torch.tensor(sizes, dtype=torch.int64)
            elif name == ple + "ngram_heads_offsets":
                t = torch.tensor(offsets, dtype=torch.int64)
            elif key == "visual" or source == "real" or dtype == "I64":
                t = real(name, fname)  # incl. the n-gram layer multipliers
            else:
                t = rnd.tensor(name, dtype, shape)
            assert tuple(t.shape) == shape and t.dtype == _ST_DTYPES[dtype], name
            tensors[name] = t
        if key == "layer1":
            for i in range(ngram_parts):
                n = min(shard_rows, rows - i * shard_rows)
                w = rnd.randn((n, 160), 37.0).clamp(-256, 256)
                tensors[f"{ple}ngram_embedding.shard_{i}.weight"] = w.to(
                    torch.float8_e4m3fn
                )
        fname = f"model-{gi + 1:05d}-of-{len(groups):05d}.safetensors"
        save_file(tensors, os.path.join(tmp, fname))
        weight_map.update({n: fname for n in tensors})
        nbytes = sum(t.numel() * t.element_size() for t in tensors.values())
        total += nbytes
        log(f"  {fname}: {key}, {len(tensors)} tensors, {nbytes / 1e9:.2f} GB")
        del tensors
    handles.clear()
    with open(os.path.join(tmp, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f)
    with open(os.path.join(tmp, "config.json"), "w") as f:
        json.dump(tiny_config(real_dir, layers, ngram_base, ngram_parts), f, indent=1)
    for fname in os.listdir(real_dir):
        if fname.endswith(".safetensors") or fname in (
            "config.json",
            "model.safetensors.index.json",
        ):
            continue
        src = os.path.join(real_dir, fname)
        if os.path.isfile(src):
            shutil.copy(src, os.path.join(tmp, fname))
    meta = dict(layers=layers, seed=seed, source=source, ngram_base=ngram_base,
                ngram_parts=ngram_parts, ngram_rows=rows, bytes=total)  # fmt: skip
    with open(os.path.join(tmp, "DONE"), "w") as f:
        json.dump(meta, f)
    shutil.rmtree(out_dir, ignore_errors=True)
    os.rename(tmp, out_dir)
    log(f"tiny checkpoint {out_dir}: {total / 1e9:.1f} GB in {time.time() - tic:.0f} s")
    return out_dir


def default_dir(root: str, *, layers: int = 4, seed: int = 0, source: str = "random"):
    tag = f"rand_s{seed}" if source == "random" else "real"
    return os.path.join(root, f"ckpt_{tag}_l{layers}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("QWEN38_FIXTURE_DIR", "/fixtures"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source", default="random", choices=("random", "real"))
    ap.add_argument("--real-dir", default=REAL_DIR)
    a = ap.parse_args()
    out = a.out or default_dir(a.root, layers=a.layers, seed=a.seed, source=a.source)
    build(out, layers=a.layers, seed=a.seed, source=a.source, real_dir=a.real_dir)
