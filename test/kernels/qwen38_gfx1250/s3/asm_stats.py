# SPDX-License-Identifier: Apache-2.0
"""Compile a launch without a device and read its code object: code size, instructions, VGPRs /
SGPRs, spills, LDS, and counts of the memory, wait and barrier instructions (CPU only)."""

import os
import re
import subprocess

import flydsl.compiler as flyc
import flydsl.expr as fx

LLVM_BIN = os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "lib/llvm/bin")


def compile_only(launch, nargs=6):
    """Compile ``launch`` (``nargs`` kernel arguments) without a device: the CompiledFunction."""
    return flyc.compile(launch, *([0] * nargs), fx.Stream(None), compile_only=True)


def kernel_stats(compiled, tag, out_dir):
    """Write <tag>.elf / <tag>.s and return [{kernel, code_bytes, instructions, vgpr_count, ...}]."""
    os.makedirs(out_dir, exist_ok=True)
    out = []
    for i, (module, elf) in enumerate(sorted(compiled.binaries().items())):
        base = os.path.join(out_dir, tag + (f".{i}" if i else ""))
        with open(base + ".elf", "wb") as f:
            f.write(elf)
        notes = subprocess.run(
            [f"{LLVM_BIN}/llvm-readelf", "--notes", "-s", base + ".elf"],
            capture_output=True,
            text=True,
        ).stdout
        asm = subprocess.run(
            [f"{LLVM_BIN}/llvm-objdump", "-d", "--mcpu=gfx1250", base + ".elf"],
            capture_output=True,
            text=True,
        ).stdout
        with open(base + ".s", "w") as f:
            f.write(asm)

        def field(name):
            m = re.search(rf"\.{name}:\s+(\S+)", notes)
            if not m:
                return None
            return int(m.group(1)) if m.group(1).isdigit() else m.group(1)

        name = field("name")
        size = re.search(
            rf"\s(\d+)\s+FUNC\s+GLOBAL\s+\S+\s+\d+\s+{re.escape(str(name))}\s", notes
        )
        ops = [
            line.split("//")[0].split()[0]
            for line in asm.splitlines()
            if "//" in line and line.split("//")[0].split()
        ]
        hist = {}
        for key, pat in (
            ("barrier", r"^s_barrier"),
            ("wait_loadcnt", r"^s_wait_loadcnt"),
            ("wait_storecnt", r"^s_wait_storecnt"),
            ("wait_xcnt", r"^s_wait_xcnt"),
            ("buffer_load", r"^buffer_load"),
            ("buffer_store", r"^buffer_store"),
            ("global_load", r"^global_load"),
            ("global_store", r"^global_store"),
            ("ds_load", r"^ds_(read|load)"),
            ("ds_store", r"^ds_(write|store)"),
            ("scratch", r"^scratch_"),
            ("branches", r"^s_c?branch"),
            ("set_vgpr_msb", r"^s_set_vgpr_msb"),
        ):
            n = sum(1 for o in ops if re.match(pat, o))
            if n:
                hist[key] = n
        out.append(
            {
                "kernel": name,
                "module": module,
                "code_bytes": int(size.group(1)) if size else None,
                "instructions": len(ops),
                "vgpr_count": field("vgpr_count"),
                "sgpr_count": field("sgpr_count"),
                "vgpr_spill": field("vgpr_spill_count"),
                "sgpr_spill": field("sgpr_spill_count"),
                "lds_bytes": field("group_segment_fixed_size"),
                "private_segment_bytes": field("private_segment_fixed_size"),
                "ops": hist,
                "asm": base + ".s",
            }
        )
    return out


def barrier_neighbours(asm_path, before=2):
    """For every ``s_barrier_signal`` of a disassembly: the ``before`` instructions in front of it
    (a ``gpu.barrier()`` shows as ``s_wait_loadcnt 0x0`` / ``s_wait_storecnt 0x0`` right there)."""
    with open(asm_path) as f:
        ops = [ln.split("//")[0].split() for ln in f if "//" in ln]
    ops = [" ".join(o) for o in ops if o and o[0] != "s_delay_alu"]
    return [
        ops[max(i - before, 0) : i]
        for i, o in enumerate(ops)
        if o.startswith("s_barrier_signal")
    ]
