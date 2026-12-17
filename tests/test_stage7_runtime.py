"""Preserve metric values when writing the pinned verl JSONL logger."""
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from training.verl_runtime import json_values, setup_worker


class Stage7RuntimeTests(unittest.TestCase):
    def test_numpy_metric_values_survive_json_roundtrip(self):
        original = dict(count=np.int32(7), large=np.uint64(2**63+1), loss=np.float32(0.125),
                        valid=np.bool_(True), nested=(np.array([[1, 2]], dtype=np.int64), None))
        decoded = json.loads(json.dumps(json_values(original)))
        self.assertEqual(decoded, dict(count=7, large=2**63+1, loss=0.125, valid=True,
                                       nested=[[[1, 2]], None]))
        self.assertIsInstance(original["count"], np.int32)

    def test_unsupported_values_are_not_silently_stringified(self):
        with self.assertRaises(TypeError):
            json.dumps(json_values({"bad": object()}))

    @unittest.skipUnless(importlib.util.find_spec("verl") is not None, "verl required")
    def test_actual_file_logger_is_idempotent_and_flushes_numpy_metrics(self):
        from verl.utils.tracking import FileLogger

        setup_worker()
        installed = FileLogger.log
        setup_worker()
        self.assertIs(FileLogger.log, installed)
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "metrics.jsonl"
            with patch.dict(os.environ, {"VERL_FILE_LOGGER_PATH": str(path)}):
                logger = FileLogger("test", "test")
                try:
                    logger.log({"num_turns": np.int32(2), "mean": np.float32(0.25)}, np.int64(1))
                    self.assertEqual(json.loads(path.read_text()), dict(step=1, data=dict(num_turns=2, mean=0.25)))
                finally:
                    logger.finish()


if __name__ == "__main__":
    unittest.main()
