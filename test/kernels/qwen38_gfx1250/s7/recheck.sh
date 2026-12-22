#!/usr/bin/env bash
# The GPU runs of the indexer: the test file and the bench on the
# stage file as delivered, then on the next implementation (S7_IMPL=next). One gpulock job of
# about 6 minutes; logs in <scratch>/out/rc.*.log.
#   test/kernels/qwen38_gfx1250/s7/recheck.sh
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
T=test/kernels/qwen38_gfx1250
PYTEST="python3 -m pytest -q -rA -s --durations=6 -p no:cacheprovider $T/test_stage_qsa_index.py"
NAME=${NAME:-recheck} TIMEOUT=840 "$HERE/run.sh" gpu "recheck: stage file, then the next select" -- \
  bash $T/s7/batch.sh rc \
  "pytest:240:$PYTEST" \
  "bench:60:python3 $T/s7/bench.py 30000 100000 200000 262140" \
  "pytest_next:240:S7_IMPL=next $PYTEST" \
  "bench_next:60:S7_IMPL=next python3 $T/s7/bench.py 30000 100000 200000 262140" \
  "prof_next:60:S7_IMPL=next python3 $T/s7/bench.py --profile 30000 100000"
