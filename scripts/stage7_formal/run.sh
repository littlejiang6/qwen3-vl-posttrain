#!/usr/bin/env bash
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source /root/autodl-tmp/stage7-code/stage7-env.sh
cd "$here"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
case "${1:-start}" in
  prepare)
    CUDA_VISIBLE_DEVICES='' python formal.py prepare
    sha256sum manifest.json > cpu-ready.sha256 ;;
  start)
    sha256sum -c cpu-ready.sha256
    if test -f comparison.json; then echo "Completed: $here/comparison.json"; exit 0; fi
    exec 9>"$here/pair.lock"
    flock -n 9 || { echo "Already running. Log: $here/console.log"; exit 1; }
    nohup bash "$here/run.sh" worker >> "$here/console.log" 2>&1 </dev/null &
    pid=$!
    echo "PID=$pid  LOG=$here/console.log  REPORT=$here/comparison.json"
    tail --pid="$pid" -n 12 -f "$here/console.log"
    wait "$pid" ;;
  worker)
    trap 'echo "$?" > "$here/exit_code"' EXIT
    python formal.py run ;;
  sync) CUDA_VISIBLE_DEVICES='' python formal.py sync "$2" ;;
  *) exit 64 ;;
esac
