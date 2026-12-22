# SPDX-License-Identifier: Apache-2.0
"""The stages of the Qwen3.8-Flash-Next gfx1250 monokernel, one module a stage group.

A stage is ``stage_xxx(c, layer, ...)``: ``c`` is the launch context of
``gfx1250/base.py`` (``BASE_API.md``). Stages interact only through the mailbox
regions of ``layout.scratch_layout`` and the global buffers of the pointer table, so
each one runs alone in ``harness.build_stage_kernel``."""
