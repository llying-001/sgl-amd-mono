#!/usr/bin/env bash
# One-shot containers for the Qwen3.8-Flash-Next gfx1250 fixtures, oracle and stage tests.
#
#   run.sh cpu [gfx1250|gfx950] -- <command ...>   no GPU: unit tests, compile-only
#   run.sh gpu "<what>" -- <command ...>           one GPU through gpulock
#   run.sh chown                                   give root-owned outputs back to the user
#
# The command runs in /mono = the worktree this script lives in, with
#   /sgl-workspace/sglang/python  our SGLang (read-only)
#   /fixtures                     $WS/mono_fixtures: tiny checkpoints and fixture dumps (shared)
#   /model                        the real checkpoint (read-only; only to build tiny checkpoints)
#   /root/.flydsl/cache           the shared FlyDSL cache
# SGLANG_CACHE_DIR=/fixtures/sglang_cache keeps SGLang's Rust radix-tree build (54 s) across containers.
# PYTHONPATH = /mono, /mono/test/kernels (the qwen38_gfx1250 package) and the plugin's dist-info.
#
# Environment: PKG=<work package, for container / lock names; default b2>  NAME=<suffix>
#              GPU=<cards to pick one from (0 or 0-2), through gpulock -g; default: all>
#              TIMEOUT=<seconds inside the container; gpu 840, cpu 3600>  EXTRA="docker flags"
set -euo pipefail

WS=${WS:-$HOME/qwen_workspace}
IMAGE=${IMAGE:-rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MONO=${MONO:-$(cd "$HERE/../../.." && pwd)}
SGLANG_SRC=${SGLANG_SRC:-$WS/sglang}
FIXTURES=${FIXTURES:-$WS/mono_fixtures}
MODEL_DIR=${MODEL_DIR:-$WS/model}
FLYCACHE=${FLYCACHE:-$WS/.flydsl_cache}
JITCACHE=${JITCACHE:-$WS/.jit_cache/$(echo "$IMAGE" | tr '/:' '__')}
PKG=${PKG:-b2}
export PATH=$HOME/.local/bin:$PATH

mode=${1:?cpu | gpu | chown}
shift
mkdir -p "$FIXTURES" "$FLYCACHE" "$JITCACHE"

COMMON=(
  --rm --ulimit core=0
  -v "$SGLANG_SRC/python:/sgl-workspace/sglang/python:ro"
  -v "$MONO:/mono"
  -v "$WS/mono_research/toolchain/site:/tc/site:ro"
  -v "$FIXTURES:/fixtures"
  -v "$MODEL_DIR:/model:ro"
  -v "$FLYCACHE:/root/.flydsl/cache"
  --env AITER_JIT_DIR=/jit_cache/aiter
  --env TRITON_CACHE_DIR=/jit_cache/triton
  --env PYTHONDONTWRITEBYTECODE=1
  --env PYTHONPATH=/mono:/mono/test/kernels:/tc/site
  --env HSA_DISABLE_COREDUMP_ON_EXCEPTION=1
  --env QWEN38_FIXTURE_DIR=/fixtures
  --env SGLANG_CACHE_DIR=/fixtures/sglang_cache
  -w /mono
)
# shellcheck disable=SC2206
EXTRA_FLAGS=(${EXTRA:-})

case "$mode" in
cpu)
  arch=gfx1250
  if [ "${1:-}" != "--" ]; then arch=$1; shift; fi
  [ "${1:-}" = "--" ] && shift
  exec docker run --name "${USER}_${PKG}_${NAME:-cpu_$$}" "${COMMON[@]}" -v "$JITCACHE:/jit_cache:ro" \
    --env FLYDSL_GPU_ARCH="$arch" --env GPU_ARCHS="$arch" \
    --env SGLANG_AMD_MONO_BLOCKS=256 --env CU_NUM=256 \
    "${EXTRA_FLAGS[@]}" "$IMAGE" timeout "${TIMEOUT:-3600}" "$@"
  ;;
gpu)
  what=${1:?a short description for gpulock status}
  shift
  [ "${1:-}" = "--" ] && shift
  exec gpulock run ${GPU:+-g "$GPU" -N 1} -n "$USER mono $PKG $what" -- \
    docker run --name "${USER}_${PKG}_${NAME:-gpu_$$}" "${COMMON[@]}" -v "$JITCACHE:/jit_cache" \
    --device=/dev/kfd --device=/dev/dri --group-add video \
    --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
    --shm-size 16g --ulimit memlock=-1 \
    --env HIP_VISIBLE_DEVICES \
    "${EXTRA_FLAGS[@]}" "$IMAGE" timeout "${TIMEOUT:-840}" "$@"
  ;;
chown)
  for d in "$FIXTURES" "$FLYCACHE"; do
    docker run --rm -v "$d:/d" --entrypoint chown "$IMAGE" -R "$(id -u):$(id -g)" /d
  done
  ;;
*)
  echo "usage: run.sh cpu [arch] -- cmd | run.sh gpu \"what\" -- cmd | run.sh chown" >&2
  exit 2
  ;;
esac
