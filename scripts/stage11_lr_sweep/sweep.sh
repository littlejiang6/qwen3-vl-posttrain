#!/usr/bin/env bash
# B3-triple learning-rate sweep.  CPU:  bash sweep.sh prepare
#                                 GPU:  bash sweep.sh [--only 3e-5 1e-4 1e-5]
#                                 any:  bash sweep.sh report
set -euo pipefail
suite=$(cd "$(dirname "$0")" && pwd)
source /root/autodl-tmp/stage7-code/stage7-env.sh
cd "$suite"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
if [[ ${1:-} == report ]]; then
    CUDA_VISIBLE_DEVICES='' python sweep.py report
    exit
fi
exec 9>"$suite/sweep.lock"
flock -n 9 || { echo "Another sweep process owns $suite"; exit 1; }
if [[ ${1:-} == prepare ]]; then
    CUDA_VISIBLE_DEVICES='' python sweep.py prepare
    sha256sum manifest.json > sweep-ready.sha256
    exit
fi
sha256sum -c sweep-ready.sha256
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then
    echo "GPU is in use (stage-10 inference or another run); stop it first"; exit 1
fi
for other in "$STAGE7_WORK"/parallel-four-v1/parallel.lock "$STAGE7_WORK"/grpo500-VLp13s/pair.lock; do
    if [[ -e $other ]]; then
        exec 8>>"$other"
        flock -n 8 || { echo "Another stage-7 launcher holds $other"; exit 1; }
        exec 8>&-
    fi
done
log="$suite/sweep-console.log"
nohup python sweep.py run "$@" >> "$log" 2>&1 </dev/null &
pid=$!
echo "PID=$pid  LOG=$log"
tail --pid="$pid" -n 8 -f "$log"
wait "$pid"
