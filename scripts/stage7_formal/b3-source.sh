#!/usr/bin/env bash
# Manual entry for the original 50680 experiment when B4 is assigned to another machine.
set -euo pipefail
source /root/autodl-tmp/stage7-code/stage7-env.sh
cd /root/autodl-tmp/stage7/grpo500-VLp13s
sha256sum -c cpu-ready.sha256
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
exec 9>pair.lock
if flock -n 9; then
    # The pair supervisor has stopped. Resume B3 using its own manifest and certified checkpoint.
    nohup python -c 'from formal import bound_inputs,start_arm; bound_inputs(); print(start_arm("B3"),flush=True)' >> B3-only.log 2>&1 </dev/null &
    pid=$!
    echo "B3 only. PID=$pid  LOG=$PWD/B3-only.log"
    tail --pid="$pid" -n 8 -f B3-only.log
    wait "$pid"
else
    # The old Python process already loaded its immutable B3 -> B4 loop. Reserve its as-yet
    # unused B4 pathname exclusively. Its B3 completion is written before it tries mkdir("B4").
    python - <<'PY'
from pathlib import Path
import json
p = Path("B4")
claim = {"assigned": "external B4 instance", "authoritative_local_result": "B3/finished.json"}
try:
    with p.open("x") as f:
        f.write(json.dumps(claim) + "\n")
except FileExistsError:
    if not p.is_file() or json.loads(p.read_text()) != claim:
        raise SystemExit("An existing B4 artifact is present. No change made.")
print("B3 continues. B4 assigned externally. Read B3/finished.json for B3 completion.")
PY
fi
