#!/usr/bin/env bash
set -euo pipefail
suite=$(cd "$(dirname "$0")" && pwd)
source /root/autodl-tmp/stage7-code/stage7-env.sh
cd "$suite"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
if [[ ${1:-} == prepare ]]; then
    exec 9>"$suite/parallel.lock"
    flock -n 9 || { echo "Another process owns this suite"; exit 1; }
    CUDA_VISIBLE_DEVICES='' python parallel.py prepare
    sha256sum manifest.json > parallel-ready.sha256
    exit
fi
case "${1:-}" in B3|B3-triple|B4|M1|M2) arm=$1; shift ;; *) echo 'Expected prepare or B3/B3-triple/B4/M1/M2'; exit 2 ;; esac
sha256sum -c parallel-ready.sha256
exec 9>"$suite/parallel.lock"
flock -n 9 || { echo "Already running in $suite"; exit 1; }
legacy="$STAGE7_WORK/grpo500-VLp13s"
if [[ -d "$legacy" ]]; then
    exec 8>>"$legacy/pair.lock"
    flock -n 8 || { echo "Original GRPO launcher is active on this instance"; exit 1; }
fi
phase=run
case "${1:-}" in pilot|full) phase=$1; shift ;; esac
log="$suite/$arm-console.log"
nohup python parallel.py "$phase" "$arm" "$@" >> "$log" 2>&1 </dev/null &
pid=$!
echo "PID=$pid  LOG=$log"
tail --pid="$pid" -n 8 -f "$log"
wait "$pid"
