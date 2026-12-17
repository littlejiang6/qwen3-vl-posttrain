#!/usr/bin/env bash
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source /root/autodl-tmp/stage7-code/stage7-env.sh
cd "$here"
set -u
export PYTHONPATH="$here/deps" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false

case "${1:-start}" in
  prepare)
    export CUDA_VISIBLE_DEVICES=''
    python paired.py prepare
    ;;
  preflight)
    export CUDA_VISIBLE_DEVICES=''
    out=$(mktemp -d "$here/cpu-XXXXXX")
    python paired.py check
    for kind in conv linear; do
      python paired.py "$kind" --cpu-smoke --out "$out/$kind"
    done
    python compare.py --cpu-smoke "$out"
    sha256sum frozen/protocol.json > "$out/passed.sha256"
    ln -s "$out/passed.sha256" "$here/cpu-passed.sha256"
    echo "CPU_PREFLIGHT_PASSED=$out"
    ;;
  start)
    sha256sum -c cpu-passed.sha256
    exec 9>"$here/run.lock"
    flock -n 9 || { echo "A paired run is active here" >&2; exit 1; }
    out=$(mktemp -d "$here/gpu-XXXXXX")
    nohup bash "$here/run.sh" worker "$out" > "$out/console.log" 2>&1 </dev/null &
    echo "PID=$!  LOG=$out/console.log  REPORT=$out/summary.json"
    ;;
  worker)
    out=$2
    trap 'echo "$?" > "$out/exit_code"' EXIT
    sha256sum -c cpu-passed.sha256
    CUDA_VISIBLE_DEVICES='' python paired.py check
    for kind in conv linear; do
      python paired.py "$kind" --out "$out/$kind"
    done
    python compare.py "$out"
    ;;
  *) exit 64 ;;
esac
