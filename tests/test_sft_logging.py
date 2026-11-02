"""Local-first metrics, SwanLab step identity, resume boundaries and offline SDK."""

import importlib.util
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from training.sft_logging import SFTMetricsLogger, write_state
from training.sft_runtime import load_sft_config


ROOT = Path(__file__).resolve().parents[1]


def config():
    return load_sft_config(ROOT / "configs/sft/lora.yaml")


def fake_sdk():
    run = SimpleNamespace(id="test-run", url="https://example.invalid/test-run", log=Mock(), finish=Mock())
    return SimpleNamespace(init=Mock(return_value=run), Settings=Mock(), ECharts=Mock()), run


class SFTLoggingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_jsonl_preserves_raw_values_and_swanlab_uses_optimizer_step(self):
        sdk, run = fake_sdk()
        with patch.dict("sys.modules", {"swanlab": sdk}), patch.dict("os.environ", {"SWANLAB_MODE": "online"}), patch("training.sft_logging.importlib.metadata.version", return_value="test"):
            logger = SFTMetricsLogger(self.root, time.perf_counter())
            logger.start(config())
            logger.log({"loss": 1.23456789, "grad_norm": 2.5, "learning_rate": .00005}, 10)
            logger.log({"eval_loss": 1.7, "eval_runtime": 12.5}, 10)
            logger.finish("completed")
        rows = [json.loads(line) for line in (self.root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows[1]["loss"], 1.23456789)
        self.assertEqual(rows[1]["step"], 10)
        self.assertEqual(rows[1]["attempt_id"], rows[2]["attempt_id"])
        run.log.assert_any_call({"loss/train": 1.23456789, "train/gradient_norm": 2.5, "train/learning_rate": .00005}, step=10)
        run.log.assert_any_call({"loss/validation": 1.7, "performance/validation_seconds": 12.5}, step=10)
        run.finish.assert_called_once_with(state="success", error=None)

    def test_upload_failure_leaves_local_metrics_and_training_can_continue(self):
        logger = SFTMetricsLogger(self.root, time.perf_counter())
        logger.run = SimpleNamespace(log=Mock(side_effect=RuntimeError("network unavailable")))
        logger.metadata["last_step"] = 0
        with self.assertWarnsRegex(RuntimeWarning, "raw metrics continue"):
            logger.log({"loss": 1.2}, 1)
        logger.log({"loss": 1.1}, 2)
        rows = [json.loads(line) for line in (self.root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row["loss"] for row in rows], [1.2, 1.1])
        logger.run.log.assert_called_once()
        self.assertTrue((self.root / "tracking_errors.jsonl").exists())

    def test_nonfinite_and_oom_are_preserved_as_events(self):
        logger = SFTMetricsLogger(self.root, time.perf_counter())
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            logger.log({"loss": float("nan")}, 3)
        logger.finish("failed", {"message": "Nonfinite training loss", "oom": False})
        logger.finish("failed", {"message": "CUDA out of memory", "oom": True})
        rows = [json.loads(line) for line in (self.root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows[0]["loss"], "nan")
        self.assertEqual(rows[1]["nan"], 1)
        self.assertEqual(rows[2]["oom"], 1)
        self.assertEqual(rows[2]["event"], "failure")

    def test_online_resume_continues_run_and_rewind_creates_new_run(self):
        for checkpoint_step, last_step, expected_resume in ((10, 10, True), (5, 10, False)):
            with self.subTest(checkpoint_step=checkpoint_step):
                prior = {"mode": "online", "project": "evigrpo-vl", "workspace": None, "run_id": "previous", "last_step": last_step}
                write_state(self.root / "swanlab.json", prior)
                sdk, _ = fake_sdk()
                with patch.dict("sys.modules", {"swanlab": sdk}), patch.dict("os.environ", {"SWANLAB_MODE": "online"}), patch("training.sft_logging.importlib.metadata.version", return_value="test"):
                    logger = SFTMetricsLogger(self.root, time.perf_counter(), initial_step=checkpoint_step)
                    logger.start(config(), resumed=True)
                kwargs = sdk.init.call_args.kwargs
                self.assertEqual("id" in kwargs, expected_resume)
                self.assertEqual(logger.metadata["continued_run"], expected_resume)
                if expected_resume:
                    self.assertEqual(kwargs["id"], "previous")
                    self.assertEqual(kwargs["resume"], "must")
                else:
                    self.assertIn("resume-5", kwargs["name"])

    def test_disabled_mode_never_imports_or_initializes_sdk(self):
        sdk, _ = fake_sdk()
        with patch.dict("sys.modules", {"swanlab": sdk}), patch.dict("os.environ", {"SWANLAB_MODE": "disabled"}):
            logger = SFTMetricsLogger(self.root, time.perf_counter())
            logger.start(config())
            logger.log({"loss": 1.3}, 1)
            logger.finish("completed")
        sdk.init.assert_not_called()
        self.assertTrue((self.root / "metrics.jsonl").exists())

    def test_default_validation_frequency_and_tracking_config(self):
        settings = config()
        self.assertEqual(settings["training"]["eval_steps"], 10)
        self.assertEqual(settings["training"]["logging_steps"], 1)
        self.assertEqual(settings["tracking"]["mode"], "online")
        smoke = load_sft_config(ROOT / "configs/sft/lora_smoke.yaml")
        self.assertEqual(smoke["training"]["eval_steps"], 1)

    @unittest.skipUnless(importlib.util.find_spec("swanlab"), "Install requirements-sft.txt for real offline SwanLab SDK checks")
    def test_real_swanlab_offline_records_scalars_histograms_and_finishes(self):
        # No account, pretrained weights, network or cloud run is used.
        for split in ("train", "validation"):
            (self.root / f"{split}_lengths.jsonl").write_text(json.dumps({"rejected": False, "total_tokens": 300,
                "target_tokens": 40, "visual_tokens": 256}) + "\n", encoding="utf-8")
        with patch.dict("os.environ", {"SWANLAB_MODE": "offline", "SWANLAB_ROOT": str(self.root / "sdk_config")}):
            logger = SFTMetricsLogger(self.root, time.perf_counter())
            try:
                logger.start(config())
                logger.log({"loss": 1.234, "gpu_allocated_mib": 100, "total_tokens_mean": 300}, 1)
                logger.log({"eval_loss": 1.1}, 1)
            finally:
                logger.finish("completed")
        self.assertFalse(logger.sync_failed)
        self.assertEqual(logger.metadata["mode"], "offline")
        self.assertEqual(logger.metadata["status"], "completed")
        self.assertTrue(any((self.root / "swanlog").rglob("*.swanlab")))


if __name__ == "__main__":
    unittest.main()
