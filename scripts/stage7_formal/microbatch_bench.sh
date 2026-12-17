#!/usr/bin/env bash
set -euo pipefail
bench=$(cd "$(dirname "$0")" && pwd)
source /root/autodl-tmp/stage7-code/stage7-env.sh
cd "$bench"
fix="$STAGE7_WORK/parallel-m2-pageable-v1"
export STAGE8_PAGEABLE_BACKUP=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
(cd "$fix" && sha256sum -c parallel-ready.sha256)
if [[ ${1:-} == prepare ]]; then
    [[ ! -e started ]]
    CUDA_VISIBLE_DEVICES='' python microbatch_bench.py prepare
    exit
fi
exec 7>>"$fix/m2-retry.lock"
exec 6>>"$STAGE7_WORK/parallel-four-v1/parallel.lock"
exec 9>>"$fix/parallel.lock"
exec 8>>"$STAGE7_WORK/grpo500-VLp13s/pair.lock"
for fd in 7 6 9 8; do
    flock -n "$fd" || { echo "Instance 4 already has an active launcher"; exit 1; }
done
[[ ! -e started ]] || { echo "Benchmark already started. See $bench/bench.log"; exit 1; }
nohup python microbatch_bench.py run >bench.log 2>&1 </dev/null &
pid=$!
echo "PID=$pid   LOG=$bench/bench.log   REPORT=$bench/summary.json"
tail --pid="$pid" -n +1 -f bench.log
wait "$pid"
