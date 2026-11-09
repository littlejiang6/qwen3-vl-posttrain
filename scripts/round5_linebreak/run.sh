#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
bundle="$PWD/round5_linebreak_v001"
export PYTHONPATH="$bundle/runtime${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
data="$PWD/datasets/generated/stage5_sft_round5_linebreak_v001"
smoke="$PWD/outputs/qwen3vl4b_sft_round5_linebreak_smoke_v001"
formal="$PWD/outputs/qwen3vl4b_sft_round5_linebreak_v001"
oldval="$PWD/results/validation_round2_v001"
val="$PWD/results/validation_round5_linebreak_v001"
revision=ebb281ec70b05090aa6165b016eac8ec08e71b17
train=(python -u "$bundle/runtime/scripts/stage5.py" train --data "$data" --revision "$revision")
case "${1:-}" in
  check)
    sha256sum --check --quiet "$bundle/SHA256SUMS"
    (cd "$oldval" && sha256sum --check --quiet "$bundle/round2_validation.sha256")
    python "$bundle/check_config.py"
    python "$bundle/runtime/scripts/prepare_round5_linebreak_sft.py" \
      --parent "$PWD/datasets/generated/stage5_sft_round4_ordered_v001" \
      --output-dir "$data" --report-dir "$val/data_verification" --check-only
    "${train[@]}" --config "$bundle/lora.yaml" --output-dir "$formal" --dry-run | tee "$val/cpu_dry_run.json"
    python "$bundle/check_processor.py" --data "$data" --config "$bundle/lora.yaml" --report "$val/processor_check.json"
    ;;
  smoke)
    "${train[@]}" --config "$bundle/lora_smoke.yaml" --output-dir "$smoke"
    "${train[@]}" --config "$bundle/lora_smoke.yaml" --output-dir "$smoke" --resume-from-checkpoint "$smoke/checkpoint-1"
    ;;
  train)
    "${train[@]}" --config "$bundle/lora.yaml" --output-dir "$formal"
    ;;
  validation)
    mkdir -p "$val"
    python -u "$bundle/runtime/scripts/run_inference.py" --config "$bundle/validation.json" --adapter "$formal/final_adapter" \
      --input-jsonl "$oldval/inputs.jsonl" --output-jsonl "$val/predictions_256.jsonl" --resume --fail-fast
    python "$bundle/score.py" | tee "$val/score.log"
    ;;
  *) echo "Usage: bash round5_linebreak_v001/run.sh {check|smoke|train|validation}" >&2; exit 2 ;;
esac
