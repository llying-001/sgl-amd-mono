#!/usr/bin/env bash
# S4 container wrapper.
#   run.sh cpu -- <cmd ...>               no GPU (compile-only, unit tests)
#   run.sh gpu "<what>" -- <cmd ...>      one GPU through gpulock
#   run.sh chown
# /mono = the s4 worktree (ro), /s4 = scratch dir (rw: logs, caches), /tc = toolchain (ro),
# /wmma = wmma research (ro: wlib.py, cache/layer0.pt), /model = the real checkpoint (ro)
set -euo pipefail
WS=${WS:-$HOME/qwen_workspace}
IMAGE=rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220
MONO=${MONO:-$WS/mono-wt/s4}
SCRATCH=${SCRATCH:-$WS/mono-wt/s4_scratch}
FLYCACHE=$WS/.flydsl_cache
JITCACHE=$WS/.jit_cache/$(echo "$IMAGE" | tr '/:' '__')
export PATH=$HOME/.local/bin:$PATH
mode=${1:?cpu | gpu | chown}
shift
mkdir -p "$SCRATCH/out"
COMMON=(
  --rm --ulimit core=0
  -v "$WS/sglang/python:/sgl-workspace/sglang/python:ro"
  -v "$MONO:/mono:ro"
  -v "$SCRATCH:/s4"
  -v "$WS/mono_research/toolchain:/tc:ro"
  -v "$WS/mono_research/wmma:/wmma:ro"
  -v "$FLYCACHE:/root/.flydsl/cache"
  -v "${MODEL_DIR:-$WS/model}:/model:ro"
  --env AITER_JIT_DIR=/jit_cache/aiter
  --env TRITON_CACHE_DIR=/jit_cache/triton
  --env PYTHONDONTWRITEBYTECODE=1
  --env PYTHONPATH=/mono:/tc/site:/mono/test/kernels/qwen38_gfx1250
  --env HSA_DISABLE_COREDUMP_ON_EXCEPTION=1
  --env SGLANG_USE_AITER=1
  --env S4_OUT=/s4/out
  -w /mono
)
# shellcheck disable=SC2206
EXTRA_FLAGS=(${EXTRA:-})
case "$mode" in
cpu)
  [ "${1:-}" = "--" ] && shift
  exec docker run --name "${USER}_s4_${NAME:-cpu_$$}" "${COMMON[@]}" -v "$JITCACHE:/jit_cache:ro" \
    --env FLYDSL_GPU_ARCH=gfx1250 --env GPU_ARCHS=gfx1250 \
    --env SGLANG_AMD_MONO_BLOCKS=256 --env CU_NUM=256 \
    "${EXTRA_FLAGS[@]}" "$IMAGE" timeout "${TIMEOUT:-3600}" "$@"
  ;;
gpu)
  what=${1:?a short description for gpulock status}
  shift
  [ "${1:-}" = "--" ] && shift
  exec gpulock run -n "$USER mono s4 $what" -- \
    docker run --name "${USER}_s4_${NAME:-gpu_$$}" "${COMMON[@]}" -v "$JITCACHE:/jit_cache" \
    --device=/dev/kfd --device=/dev/dri --group-add video \
    --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
    --shm-size 16g --ulimit memlock=-1 \
    --env HIP_VISIBLE_DEVICES \
    "${EXTRA_FLAGS[@]}" "$IMAGE" timeout "${TIMEOUT:-840}" "$@"
  ;;
chown)
  for d in "$SCRATCH" "$FLYCACHE"; do
    docker run --rm -v "$d:/d" --entrypoint chown "$IMAGE" -R "$(id -u):$(id -g)" /d
  done
  ;;
*)
  echo "usage: run.sh cpu -- cmd | run.sh gpu \"what\" -- cmd | run.sh chown" >&2; exit 2;;
esac
