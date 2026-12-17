#!/usr/bin/env bash
set -euo pipefail

# Run from the cloud checkout after sourcing stage7-env.sh.
repo="${STAGE7_REPO:-$PWD}"
work="${STAGE7_WORK:?source stage7-env.sh first}"
bench=$(mktemp -d "$work/benchmark-B3-XXXXXX")
echo "BENCHMARK_WORK=$bench"
mkdir "$bench/code"
cp -a "$repo/configs" "$repo/training" "$bench/code/"
for package in scripts evaluation rewards data_engine; do
  if [[ -d "$repo/$package" ]]; then ln -s "$repo/$package" "$bench/code/$package"; fi
done
ln -s "$work/b1" "$bench/b1"
ln -s "$work/data" "$bench/data"
cd "$bench/code"
export STAGE7_REPO="$PWD" STAGE7_WORK="$bench"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

# Use the installed checkout's compatibility fixes and preserve earlier run bindings.
python - <<'PY'
import json
import os
from pathlib import Path
import yaml

manifest = json.loads((Path(os.environ["STAGE7_WORK"]) / "data/dataset.json").read_text())
for split in ("train", "validation"):
    longest = manifest["splits"][split]["max_prompt_tokens"]
    if longest > 1024:
        raise ValueError(f"{split} has a {longest}-token prompt")
path = Path("configs/verl/stage7.yaml")
cfg = yaml.safe_load(path.read_text())
cfg["data"]["max_prompt_length"] = 1024
cfg["trainer"]["test_freq"] = 50
if cfg["trainer"]["n_gpus_per_node"] != 1 or cfg["trainer"]["nnodes"] != 1:
    raise ValueError("Expected the single-GPU configuration")
path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
PY
python -m training.train_grpo B3 --work "$bench" --steps 5
python - <<'PY'
import json
import os
from pathlib import Path
from statistics import mean

run = Path(os.environ["STAGE7_WORK"]) / "runs/B3"
attempt, = run.glob("attempt_*")
assert json.loads((attempt / "finished.json").read_text())["steps"] == 5
rows = [json.loads(line) for line in (attempt / "metrics.jsonl").read_text().splitlines()]
steady = [r["data"]["timing_s/step"] for r in rows if 2 <= r["step"] <= 5 and "timing_s/step" in r["data"]]
assert len(steady) == 4
validation = next(r["data"]["timing_s/testing"] for r in rows if r["step"] == 5 and "timing_s/testing" in r["data"])
for step in (0, 5):
    with (run / "validation" / f"{step}.jsonl").open() as records:
        assert sum(1 for line in records if line.strip()) == 600
print(f"Training steps 2-5 (seconds): {steady}")
print(f"Mean seconds per training step: {mean(steady):.2f}")
print(f"Full validation, 600 samples (seconds): {validation:.2f}")
print(f"B3 estimate, 500 steps + 11 validations (hours, excluding startup and saves): {(500 * mean(steady) + 11 * validation) / 3600:.2f}")
PY
