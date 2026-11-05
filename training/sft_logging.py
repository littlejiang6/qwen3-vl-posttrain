"""Append raw local metrics first, then mirror them to a SwanLab experiment."""

import importlib.metadata
import json
import math
import os
import time
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path


SCALARS = {
    "loss": "loss/train", "eval_loss": "loss/validation", "learning_rate": "train/learning_rate",
    "grad_norm": "train/gradient_norm", "epoch": "train/epoch",
    "optimizer_step_seconds": "performance/optimizer_step_seconds", "eval_runtime": "performance/validation_seconds",
    "gpu_allocated_mib": "memory/current_allocated_mib", "gpu_reserved_mib": "memory/current_reserved_mib",
    "gpu_step_peak_allocated_mib": "memory/step_peak_allocated_mib",
    "gpu_step_peak_reserved_mib": "memory/step_peak_reserved_mib",
    "gpu_peak_allocated_mib": "memory/run_peak_allocated_mib", "gpu_peak_reserved_mib": "memory/run_peak_reserved_mib",
    "total_tokens_mean": "tokens/total_mean", "total_tokens_max": "tokens/total_max",
    "visual_tokens_mean": "tokens/visual_mean", "visual_tokens_max": "tokens/visual_max",
    "supervised_tokens_mean": "tokens/supervised_mean", "supervised_tokens_max": "tokens/supervised_max",
    "step_samples": "tokens/samples_per_optimizer_step", "nan": "events/nonfinite", "oom": "events/oom",
}


def append_json(path, value):
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def write_state(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class SFTMetricsLogger:
    def __init__(self, root, started, *, initial_step=0):
        self.root, self.started, self.step = Path(root), started, initial_step

        #给当前运行尝试生成一个几乎不会重复的标识符
        #每次创建日志记录器都会生成新的 attempt_id。同一次运行的日志使用同一个 ID；重新启动或断点续训会得到新 ID，方便区分多次运行尝试。
        self.attempt_id = uuid.uuid4().hex

        self.run = self.sdk = None
        self.sync_failed = False
        self.metadata = {"mode": "disabled", "attempt_id": self.attempt_id}

    def start(self, config, *, resumed=False):
        tracking = config.get("tracking", {})
        #tracking保存 SwanLab 实验记录相关的配置
        # tracking = {
        #     "mode": "online",
        #     "project": "evigrpo-vl",
        #     "workspace": None,
        #     "experiment_name": None,
        # }

        mode = os.environ.get("SWANLAB_MODE", tracking.get("mode", "disabled"))
        if mode not in ("online", "offline", "local", "disabled"):
            raise ValueError("SWANLAB_MODE must be online, offline, local or disabled")
        self.metadata["mode"] = mode
        if mode == "disabled":
            return
        try:
            import swanlab
        except ImportError as exc:
            raise RuntimeError("Install requirements-sft.txt to use SwanLab, or set SWANLAB_MODE=disabled") from exc
        self.sdk = swanlab
        project = tracking.get("project", "evigrpo-vl")
        workspace = tracking.get("workspace")
        state_path = self.root / "swanlab.json"
        prior = json.loads(state_path.read_text(encoding="utf-8")) if resumed and state_path.exists() else {}
        continue_run = bool(mode == "online" and prior.get("mode") == mode and prior.get("project") == project
                            and prior.get("workspace") == workspace and prior.get("run_id")
                            and self.step >= prior.get("last_step", 0))
        name = tracking.get("experiment_name") or self.root.name
        if resumed and not continue_run:
            name += f"-resume-{self.step}-{self.attempt_id[:6]}"
        kwargs = {"project": project, "workspace": workspace, "name": name, "mode": mode,
                  "log_dir": str(self.root / "swanlog"),
                  "config": {key: config[key] for key in ("model", "processor", "training", "lora")},
                  "settings": swanlab.Settings(interactive=False, terminal={"proxy_type": "none"},
                                                probe={"monitor": False})}
        if continue_run:
            kwargs.update(id=prior["run_id"], resume="must")
        self.run = swanlab.init(**kwargs)
        self.metadata.update(project=project, workspace=workspace, run_id=self.run.id, url=self.run.url if mode == "online" else None,
                             sdk_version=importlib.metadata.version("swanlab"), continued_run=continue_run,
                             last_step=self.step, status="running")
        self._save_state()
        self.log({"nan": 0, "oom": 0}, self.step, event="start")
        self.log_length_histograms()

    def _save_state(self):
        write_state(self.root / "swanlab.json", self.metadata)

    def _sync_error(self, exc):
        self.sync_failed = True
        error = {"attempt_id": self.attempt_id, "step": self.step, "type": type(exc).__name__, "message": str(exc)}
        append_json(self.root / "tracking_errors.jsonl", error)
        self.metadata["sync_error"] = error
        warnings.warn("SwanLab logging failed; raw metrics continue in metrics.jsonl. See tracking_errors.jsonl.", RuntimeWarning)

    def log(self, values, step, *, event="trainer_log"):
        self.step = step
        nonfinite = [key for key, value in values.items() if isinstance(value, (float, int)) and not math.isfinite(value)]
        # JSON has no NaN/Inf numeric literals. Preserve their explicit string value before failing.
        raw = {key: str(value) if key in nonfinite else value for key, value in values.items()}
        record = {**raw, "step": step, "event": event, "attempt_id": self.attempt_id,
                  "timestamp": datetime.now(timezone.utc).isoformat(), "wall_seconds": time.perf_counter() - self.started}
        append_json(self.root / "metrics.jsonl", record)
        if nonfinite:
            raise ValueError(f"Nonfinite training metric: {', '.join(nonfinite)}")
        if self.run is not None and not self.sync_failed:
            scalars = {SCALARS.get(key, f"trainer/{key}"): float(value) for key, value in values.items()
                       if isinstance(value, (float, int))}
            try:
                if scalars:
                    self.run.log(scalars, step=step)
                self.metadata["last_step"] = max(step, self.metadata["last_step"])
                self._save_state()
            except Exception as exc:
                self._sync_error(exc)

    def log_length_histograms(self):
        if self.run is None or self.sync_failed:
            return
        try:
            from pyecharts.charts import Bar
            for split in ("train", "validation"):
                path = self.root / f"{split}_lengths.jsonl"
                if not path.exists():
                    continue
                rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
                rows = [row for row in rows if not row["rejected"]]
                for field in ("total_tokens", "target_tokens", "visual_tokens"):
                    values = [row[field] for row in rows]
                    if not values:
                        continue
                    width = max(1, math.ceil((max(values) + 1) / 20))
                    counts = [0] * (max(values) // width + 1)
                    for value in values:
                        counts[value // width] += 1
                    labels = [f"{i * width}-{(i + 1) * width - 1}" for i in range(len(counts))]
                    chart = Bar().add_xaxis(labels).add_yaxis("samples", counts)
                    self.run.log({f"length_distribution/{split}_{field}": self.sdk.ECharts(chart)}, step=self.step)
        except Exception as exc:
            self._sync_error(exc)

    def finish(self, status, failure=None):
        if status in ("failed", "interrupted"):
            message = (failure or {}).get("message", "")
            self.log({"nan": int("nonfinite" in message.lower() or "nan" in message.lower()),
                      "oom": int(bool((failure or {}).get("oom"))), "failure": failure}, self.step, event="failure")
        if self.run is not None:
            try:
                self.run.finish(state="success" if status == "completed" else "aborted" if status == "interrupted" else "crashed",
                                error=(failure or {}).get("message"))
            except Exception as exc:
                self._sync_error(exc)
            self.metadata.update(status=status, last_step=self.step)
            self._save_state()
            append_json(self.root / "swanlab_runs.jsonl", self.metadata)
