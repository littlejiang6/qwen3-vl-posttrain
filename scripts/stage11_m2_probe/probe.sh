#!/usr/bin/env bash
set -euo pipefail
suite=$(cd "$(dirname "$0")" && pwd)
source /root/autodl-tmp/stage7-code/stage7-env.sh
cd "$suite"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 SWANLAB_MODE=offline STAGE8_PAGEABLE_BACKUP=1
py=/root/autodl-tmp/stage7/venv/bin/python
sha256sum -c code.sha256
if [[ ${1:-} == prepare ]]; then
    CUDA_VISIBLE_DEVICES='' "$py" -u train_probe.py prepare
    CUDA_VISIBLE_DEVICES='' "$py" -u evaluate_probe.py prepare
    sha256sum code.sha256 training-preflight.json eval-preflight.json preview/M2/resolved.yaml training/validation_ids.json > ready.sha256
    exit
fi
[[ $# == 0 ]] || exit 2
sha256sum -c ready.sha256
if [[ -s gate-report.json ]]; then
    "$py" -c "import json; print('Completed:', json.load(open('gate-report.json'))['decision'])"
    exit
fi
exec 9>probe.lock
flock -n 9 || { echo "M2 probe already running; see $(pwd)/console.log"; exit 1; }
work=/root/autodl-tmp/stage7
exec 8>>"$work/parallel-four-v1/parallel.lock"
flock -n 8 || { echo "Formal training owns this GPU"; exit 1; }
if [[ -d "$work/lr-sweep-20261123" ]]; then
    exec 7>>"$work/lr-sweep-20261123/sweep.lock"
    flock -n 7 || { echo "B3-triple sweep is active; start this probe after it finishes"; exit 1; }
fi
gpu_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
[[ -z $gpu_pids ]] || { echo "GPU busy: $gpu_pids"; exit 1; }
nohup bash -c '
    set -eu
    /root/autodl-tmp/stage7/venv/bin/python -u train_probe.py train
    /root/autodl-tmp/stage7/venv/bin/python -u evaluate_probe.py run
' >>console.log 2>&1 </dev/null &
pid=$!
echo "PID=$pid LOG=$(pwd)/console.log"
tail --pid="$pid" -n 10 -f console.log
wait "$pid"
