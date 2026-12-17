"""Small compatibility hooks for the pinned verl runtime."""
from functools import wraps

import numpy as np


def json_values(value):
    """Preserve numeric values while removing NumPy-only JSON types."""
    if isinstance(value, np.generic):
        return json_values(value.item())
    if isinstance(value, np.ndarray):
        return json_values(value.tolist())
    if isinstance(value, dict):
        return {key: json_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_values(item) for item in value]
    return value


def setup_worker():
    """Run through Ray's worker setup hook before TaskRunner creates its logger."""
    from verl.utils.tracking import FileLogger

    original = FileLogger.log
    if getattr(original, "_stage7_json_values", False):
        return

    @wraps(original)
    def log(self, data, step):
        result = original(self, json_values(data), json_values(step))
        self.fp.flush()
        return result

    log._stage7_json_values = True
    FileLogger.log = log
