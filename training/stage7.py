"""Shared identities and file formats for the round-two GRPO experiments."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.record_baseline import sha256_file

ROOT = Path(__file__).resolve().parents[1]
BASE = "Qwen/Qwen3-VL-4B-Instruct"
REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
SOURCE = Path(os.environ.get("STAGE7_SOURCE", ROOT)).resolve()
ADAPTER = SOURCE / "outputs/qwen3vl4b_sft_round2_lora_v001/final_adapter"
ROUND2_SHA = "88b13925da21bd030024aa0554fc784dd2deb087825c5a5762c787b1540098b1"
DATASET = SOURCE / "datasets/generated/stage3_train7200_v002"
PROMPT_LIMIT = 3840
RESPONSE_LIMIT = 256


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def token_digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


@contextmanager
def new_directory(destination):
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")
    with TemporaryDirectory(dir=destination.parent) as temporary:
        stage = Path(temporary) / "build"
        stage.mkdir()
        yield stage
        stage.rename(destination)


def verify_b1(path):
    report = read_json(path / "stage7_b1.json")
    if (report["base"], report["revision"], report["adapter_sha256"]) != (BASE, REVISION, ROUND2_SHA):
        raise ValueError("Expected the verified stage-five round-two model")
    if not report["checks"] or not all(item["passed"] for item in report["checks"]):
        raise ValueError("Incomplete B1 merge/reload verification")
    actual = {p.name: sha256_file(p) for p in path.iterdir() if p.is_file() and p.name != "stage7_b1.json"}
    if actual != report["files"]:
        raise ValueError("Exported B1 files have changed")
    return report
