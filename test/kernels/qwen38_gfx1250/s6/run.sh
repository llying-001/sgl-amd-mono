#!/usr/bin/env bash
# S6 (QSA prep) container wrapper.
#   run.sh cpu -- <cmd ...>             no GPU (gfx1250 compile-only / unit tests)
#   run.sh gpu "<what>" -- <cmd ...>    one GPU through gpulock (time limit inside the container)
#   run.sh chown
# /mono = this worktree (read-only), /s6 = the scratch directory (logs, asm), /tc = the toolchain,
# /fixtures = B2's fixture dumps (read-only).
set -euo pipefail
WS=${WS:-$HOME/qwen_workspace}
IMAGE=rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MONO=${MONO:-$(cd "$HERE/../../../.." && pwd)}
OUT=${S6_OUT:-$WS/mono-wt/s6_scratch}
FLYCACHE=$WS/.flydsl_cache
JITCACHE=$WS/.jit_cache/$(echo "$IMAGE" | tr '/:' '__')
export PATH=$HOME/.local/bin:$PATH
mode=${1:?cpu | gpu | chown}
shift
mkdir -p "$OUT/out" "$OUT/asm"
COMMON=(
  --rm --ulimit core=0
  -v "$WS/sglang/python:/sgl-workspace/sglang/python:ro"
  -v "$MONO:/mono:ro"
  -v "$OUT:/s6"
  -v "$WS/mono_research/toolchain:/tc:ro"
  -v "$WS/mono_fixtures:/fixtures:ro"
  -v "$FLYCACHE:/root/.flydsl/cache"
  --env AITER_JIT_DIR=/jit_cache/aiter
  --env TRITON_CACHE_DIR=/jit_cache/triton
  --env PYTHONDONTWRITEBYTECODE=1
  --env PYTHONPATH=/mono:/mono/test/kernels:/tc/site:/mono/test/kernels/qwen38_gfx1250/s6
  --env QWEN38_FIXTURE_DIR=/fixtures
  --env HSA_DISABLE_COREDUMP_ON_EXCEPTION=1
  --env S6_OUT=/s6
  --env SGLANG_JIT_CACHE_DIR=/s6/sgl_jit_cache
  -w /mono
)
# shellcheck disable=SC2206
EXTRA_FLAGS=(${EXTRA:-})
case "$mode" in
cpu)
  [ "${1:-}" = "--" ] && shift
  exec docker run --name "${USER}_s6_${NAME:-cpu_$$}" "${COMMON[@]}" -v "$JITCACHE:/jit_cache:ro" \
    --env FLYDSL_GPU_ARCH=gfx1250 --env GPU_ARCHS=gfx1250 \
    --env SGLANG_AMD_MONO_BLOCKS=256 --env CU_NUM=256 \
    "${EXTRA_FLAGS[@]}" "$IMAGE" timeout "${TIMEOUT:-3600}" "$@"
  ;;
gpu)
  what=${1:?a short description for gpulock status}
  shift
  [ "${1:-}" = "--" ] && shift
  exec gpulock run -n "$USER mono s6 $what" -- \
    docker run --name "${USER}_s6_${NAME:-gpu_$$}" "${COMMON[@]}" -v "$JITCACHE:/jit_cache" \
    --device=/dev/kfd --device=/dev/dri --group-add video \
    --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
    --shm-size 16g --ulimit memlock=-1 \
    --env HIP_VISIBLE_DEVICES --env SGLANG_USE_AITER=1 \
    "${EXTRA_FLAGS[@]}" "$IMAGE" timeout "${TIMEOUT:-840}" "$@"
  ;;
chown)
  for d in "$OUT" "$FLYCACHE"; do
    docker run --rm -v "$d:/d" --entrypoint chown "$IMAGE" -R "$(id -u):$(id -g)" /d
  done
  ;;
*)
  echo "usage: run.sh cpu -- cmd | run.sh gpu \"what\" -- cmd | run.sh chown" >&2
  exit 2
  ;;
esac
