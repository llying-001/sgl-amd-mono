#!/usr/bin/env bash
# Inside the container, on the GPU of this gpulock run: several steps, each with its own
# time limit and log (/s7/out/<tag>.<name>.log); a summary line a step on stdout.
#   run.sh gpu "<what>" -- bash test/kernels/qwen38_gfx1250/s7/batch.sh <tag> "name:seconds:command" ...
set -uo pipefail
tag=$1
shift
mkdir -p /s7/out
for step in "$@"; do
  name=${step%%:*}
  rest=${step#*:}
  secs=${rest%%:*}
  cmd=${rest#*:}
  log=/s7/out/$tag.$name.log
  t0=$(date +%s)
  (cd /mono && timeout "$secs" bash -c "$cmd") >"$log" 2>&1
  rc=$?
  echo "STEP $name rc=$rc $(($(date +%s) - t0)) s: $(grep -E "passed|failed|error|DEV done|^==" "$log" | tail -3 | tr '\n' ' ' | cut -c1-300)"
done
chown -R "${HOST_UID:-0}:${HOST_GID:-0}" /s7 2>/dev/null
echo "BATCH $tag done"
