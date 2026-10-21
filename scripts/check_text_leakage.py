"""Join real image/text-only model predictions against a held-out manifest."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_engine.stage3.dataset import read_rows
from evaluation.inference_engine import config_digest
from evaluation.run_inference import validate_resume_records
from evaluation.text_leakage import compare_predictions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-predictions", type=Path, required=True)
    parser.add_argument("--text-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Output already exists; choose a new path")
    try:
        # 项目推理入口会保存配置 sidecar；比较时要求只允许输入模态不同。
        digests, prediction_sets = [], []
        for predictions in (args.image_predictions, args.text_predictions):
            sidecar = predictions.with_name(predictions.stem + ".run.json")
            run = json.loads(sidecar.read_text(encoding="utf-8"))
            config = run["effective_config"]
            records = read_rows(predictions)
            validate_resume_records(predictions, config)
            prediction_sets.append(records)
            config["runtime"].pop("input_mode", None)
            digests.append(config_digest(config))
        if digests[0] != digests[1]:
            raise ValueError("Model/generation/prompt configurations differ between conditions")
        report = compare_predictions(read_rows(args.manifest), *prediction_sets)
        report["configuration_comparison"] = "matched_except_input_mode"
        report["input_sha256"] = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in (
            ("manifest", args.manifest), ("image_predictions", args.image_predictions), ("text_predictions", args.text_predictions))}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in report.items() if key != "records"}, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
