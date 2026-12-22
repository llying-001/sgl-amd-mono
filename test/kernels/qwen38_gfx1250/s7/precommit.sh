#!/usr/bin/env bash
# pre-commit (the repository's hooks) on the S7 files, inside the image (it has pre-commit; the
# hook environments are cached in the scratch directory). The worktree is mounted at its host
# path because its .git points into the main checkout.
set -euo pipefail
WS=${WS:-$HOME/qwen_workspace}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WT=$(cd "$HERE/../../../.." && pwd)
OUT=${S7_OUT:-$WS/mono-wt/s7_scratch}
cd "$WT"
files=(sgl_amd_mono/qwen38_flash_next/gfx1250/stages/qsa_index.py
  test/kernels/qwen38_gfx1250/test_stage_qsa_index.py test/kernels/qwen38_gfx1250/s7/*)
docker run --rm --name "${USER}_s7_precommit_$$" --ulimit core=0 \
  -v "$WS/sgl-amd-mono:$WS/sgl-amd-mono" -v "$WT:$WT" -v "$OUT:/s7" \
  -e PRE_COMMIT_HOME=/s7/pre-commit-home -e HOME=/s7/home -w "$WT" \
  rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220 bash -c "
    mkdir -p /s7/home; git config --global --add safe.directory '*'
    timeout 900 python3 -m pre_commit run --files ${files[*]}; rc=\$?
    chown -R $(id -u):$(id -g) /s7 sgl_amd_mono/qwen38_flash_next/gfx1250/stages test/kernels/qwen38_gfx1250
    exit \$rc"
