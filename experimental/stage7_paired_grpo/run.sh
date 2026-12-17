#!/usr/bin/env bash
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source /root/autodl-tmp/stage7-code/stage7-env.sh
cd "$here"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTHONPATH="$here/code"
case "${1:-start}" in
  prepare)
    CUDA_VISIBLE_DEVICES='' python paired_grpo.py prepare
    CUDA_VISIBLE_DEVICES='' python -m unittest discover -s "$here/code/tests" -p test_stage7_speed.py -v
    sha256sum manifest.json > "$here/cpu-ready.sha256"
    ;;
  start)
    sha256sum -c cpu-ready.sha256
    exec 9>"$here/pair.lock"
    flock -n 9 || { echo "Pair already running"; exit 1; }
    test ! -e "$here/baseline/started.json" || { echo "Trial already started"; exit 1; }
    nohup bash "$here/run.sh" worker > "$here/pair.log" 2>&1 </dev/null &
    echo "PID=$!  LOG=$here/pair.log  REPORT=$here/comparison.json"
    ;;
  worker)
    trap 'echo "$?" > "$here/exit_code"' EXIT
    sha256sum -c cpu-ready.sha256
    python paired_grpo.py run ;;
  *) exit 64 ;;
esac
