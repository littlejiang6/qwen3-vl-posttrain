#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export STAGE7_REPO="$PWD"
export STAGE7_WORK="${STAGE7_WORK:-/root/autodl-tmp/stage7}"
case "${1:-help}" in
  export)
    shift
    exec python scripts/export_stage7_b1.py --output "$STAGE7_WORK/b1" "$@" ;;
  data)
    shift
    exec python scripts/prepare_verl_data.py --b1 "$STAGE7_WORK/b1" --output "$STAGE7_WORK/data" "$@" ;;
  audit)
    shift
    exec python scripts/audit_stage7.py --work "$STAGE7_WORK" "$@" ;;
  sync)
    shift
    exec python scripts/check_stage7_sync.py --work "$STAGE7_WORK" "$@" ;;
  smoke2|smoke4|B3|B4)
    exec python -m training.train_grpo --work "$STAGE7_WORK" "$@" ;;
  help|-h|--help)
    echo 'Usage: bash scripts/run_verl.sh export | data | smoke2 | smoke4 | B3 | B4 | audit PROFILE'
    echo 'Training options: --steps N, --resume, --print-command. See docs/stage7_grpo.md.' ;;
  *) echo "Unknown stage-seven command: $1" >&2; exit 2 ;;
esac
