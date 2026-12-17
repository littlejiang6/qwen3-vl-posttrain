#!/usr/bin/env bash
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source /root/autodl-tmp/stage7-code/stage7-env.sh
cd "$here"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$here:$here/../paired-grpo3-C7Ig6o/code" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
case "${1:-start}" in
  prepare)
    CUDA_VISIBLE_DEVICES='' python fixed_update.py prepare
    sha256sum ready.json > cpu-ready.sha256 ;;
  start)
    sha256sum -c cpu-ready.sha256
    (set -o noclobber; date -Is > started.txt) || { echo "Already started. Log: $here/console.log"; exit 1; }
    nohup bash "$here/run.sh" worker > "$here/console.log" 2>&1 </dev/null &
    pid=$!
    echo "PID=$pid  LOG=$here/console.log  REPORT=$here/comparison.json"
    tail --pid="$pid" -n +1 -f "$here/console.log"
    wait "$pid" ;;
  worker)
    trap 'echo "$?" > "$here/exit_code"' EXIT
    python fixed_update.py run ;;
  *) exit 64 ;;
esac
