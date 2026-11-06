"""Cloud report/backup collection without model inference or credentials."""

import json
import os
import tarfile
import tempfile
import unittest
from pathlib import Path

from scripts.export_round1 import digest, export, resolve_paths, write_json


class Round1ExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.env = {"TRAIN_DIR": "outputs/qwen3vl4b_sft_lora_fixture", "SMOKE_DIR": "outputs/qwen3vl4b_sft_smoke_fixture",
            "PROTOCOL": "results/protocol/protocol.json", "B0_DIR": "results/b0", "B1_DIR": "results/b1",
            "COMPARE_DIR": "results/compare", "VAL_DIR": "results/validation", "CKPT_VAL_DIR": "results/checkpoint",
            "SFT_DATA": "datasets/generated/sft"}
        for key, raw in self.env.items():
            path = self.root / raw
            (path.parent if key == "PROTOCOL" else path).mkdir(parents=True)
        self.out = self.root / "exports/bundle"
        train = self.root / self.env["TRAIN_DIR"]
        run = {"status": "completed", "global_step": 113, "parameters_updated": True,
            "initial_validation": {"eval_loss": 1.2}, "final_validation": {"eval_loss": .02},
            "effective_config": {"model": {"revision": "a" * 40}}}
        write_json(train / "run.json", run)
        write_json(train / "trainer_state.json", {"log_history": [{"step": 100, "eval_loss": .021}]})
        write_json(train / "reload_check.json", {"passed": True})
        for folder in ("final_adapter", "checkpoint-100", "checkpoint-113"):
            (train / folder).mkdir()
            for name in ("adapter_config.json", "model_provenance.json", "trainer_state.json"):
                write_json(train / folder / name, {"fixture": True})
            for name in ("adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth"):
                (train / folder / name).write_bytes(b"FAKE WEIGHTS FOR UNIT TEST ONLY")
        for name in ("training_binding.json", "config.json", "gradient_audit.json", "parameter_scope.json", "length_audit.json"):
            write_json(train / name, {})
        for name in ("requirements-lock.txt", "metrics.jsonl"):
            (train / name).write_text("")
        write_json(self.root / self.env["SMOKE_DIR"] / "run.json", {"status": "completed"})
        write_json(self.root / self.env["PROTOCOL"], {})
        for key in ("B0_DIR", "B1_DIR"):
            path = self.root / self.env[key] / "report"
            path.mkdir()
            write_json(path / "metrics.json", {"conditions": {}, "manual_review": {"reviewed": 100}})
            (path / "image.records.jsonl").write_text("")
        comparison = {"stage5_complete": False, "gates": {"training_completed": True, "truncation_rate": False},
            "training_run_sha256": digest(train / "run.json"), "protocol_sha256": digest(self.root / self.env["PROTOCOL"]),
            "report_hashes": [digest(self.root / self.env[k] / "report/metrics.json") for k in ("B0_DIR", "B1_DIR")]}
        write_json(self.root / self.env["COMPARE_DIR"] / "comparison.json", comparison)
        for key in ("VAL_DIR", "CKPT_VAL_DIR"):
            path = self.root / self.env[key]
            (path / "report").mkdir()
            write_json(path / "binding.json", {"fixture": True})
            write_json(path / "report/metrics.json", {"binding_sha256": digest(path / "binding.json")})
            (path / "report/cases.jsonl").write_text("")
        data = self.root / self.env["SFT_DATA"]
        write_json(data / "sft_data.json", {"dataset": "../source"})
        (data / "train.jsonl").write_text("")
        (data.parent / "source").mkdir()
        (data.parent / "source/image.png").write_bytes(b"FAKE IMAGE")
        (self.root / "scripts").mkdir()
        (self.root / "scripts/fixture.py").write_text("# fixture\n")

    def test_archives_reconstruct_checkpoints_and_checksums(self):
        original = digest(self.root / self.env["TRAIN_DIR"] / "run.json")
        result = export(self.root, self.env, self.out)
        self.assertEqual(result["warnings"], [])
        self.assertEqual(original, digest(self.root / self.env["TRAIN_DIR"] / "run.json"))
        with tarfile.open(self.out / "round1_adapters_and_checkpoints.tar") as tar:
            names = tar.getnames()
            self.assertIn("qwen3-vl-posttrain/" + self.env["TRAIN_DIR"] + "/checkpoint-113/optimizer.pt", names)
        with tarfile.open(self.out / "round1_reports_and_code.tar.gz") as tar:
            names = tar.getnames()
            self.assertIn("qwen3-vl-posttrain/" + self.env["TRAIN_DIR"] + "/checkpoint-113/trainer_state.json", names)
            self.assertIn("round1_export/ROUND1_SUMMARY.md", names)
        with tarfile.open(self.out / "round1_datasets.tar.gz") as tar:
            self.assertIn("qwen3-vl-posttrain/datasets/generated/source/image.png", tar.getnames())
        for line in (self.out / "SHA256SUMS").read_text().splitlines():
            checksum, name = line.split("  ", 1)
            self.assertEqual(checksum, digest(self.out / name))

    def test_credentials_not_copied_and_restore_is_whitelisted(self):
        (self.root / self.env["TRAIN_DIR"] / ".env").write_text("HF_TOKEN=DO_NOT_COPY")
        (self.root / "outputs/stage5_round1_session.env").write_text("export API_KEY=DO_NOT_COPY")
        self.env["HF_TOKEN"] = "DO_NOT_COPY"
        export(self.root, self.env, self.out)
        inventory = json.loads((self.out / "inventory.json").read_text(encoding="utf-8"))
        self.assertFalse(any(x["path"].endswith(".env") for x in inventory["files"]))
        self.assertNotIn("DO_NOT_COPY", (self.out / "restore_paths.sh").read_text())

    def test_missing_and_mismatched_reports_are_explicit(self):
        (self.root / self.env["B1_DIR"] / "report/metrics.json").unlink()
        write_json(self.root / self.env["TRAIN_DIR"] / "run.json", {"status": "failed"})
        result = export(self.root, self.env, self.out, archives=False)
        self.assertTrue(any("compare -> training" in w for w in result["warnings"]))
        summary = (self.out / "ROUND1_SUMMARY.md").read_text(encoding="utf-8")
        self.assertIn("未通过项目：truncation_rate", summary)
        self.assertIn("正式训练状态：failed", summary)
        self.assertFalse((self.out / "round1_reports_and_code.tar.gz").exists())

    def test_failed_attempts_logs_and_external_paths(self):
        failed = self.root / "outputs/qwen3vl4b_sft_smoke_failed"
        failed.mkdir()
        write_json(failed / "run.json", {"status": "failed", "failure": {"message": "fixture"}})
        (self.root / "outputs/qwen3vl4b_sft_smoke_failed.log").write_text("fixture error")
        result = export(self.root, self.env, self.out, archives=False)
        self.assertTrue(any(x["status"] == "failed" for x in result["run_history"]))
        inventory = json.loads((self.out / "inventory.json").read_text(encoding="utf-8"))
        self.assertTrue(any(x["path"].endswith("failed.log") for x in inventory["files"]))
        with self.assertRaises(ValueError):
            resolve_paths(self.root, {"TRAIN_DIR": str(self.root.parent)}, [])
        with self.assertRaises(FileExistsError):
            export(self.root, self.env, self.out)


if __name__ == "__main__":
    unittest.main()
