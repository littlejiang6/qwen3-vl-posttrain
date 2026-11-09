"""Build a deterministic AutoDL execution archive from verified round-five inputs."""

import gzip
import io
import json
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.record_baseline import sha256_file
from training.sft_runtime import load_sft_config

BUNDLE = "round5_linebreak_v001"
DATA = "datasets/generated/stage5_sft_round5_linebreak_v001"


def build():
    output = ROOT / "artifacts/round5"
    verification = output / "verification"
    for name in ("data_audit.json", "processor_check.json"):
        if json.loads((verification / name).read_text(encoding="utf-8-sig"))["status"] != "passed":
            raise ValueError(f"Verification did not pass: {name}")
    dry_run = json.loads((verification / "cpu_dry_run.json").read_text(encoding="utf-8-sig"))
    if dry_run["status"] != "data_check_only" or dry_run["counts"] != {"train": 7200, "validation": 600}:
        raise ValueError("CPU dry-run did not verify the complete release")
    payload = {}
    templates = ROOT / "scripts/round5_linebreak"
    for path in templates.iterdir():
        if path.is_file() and path.suffix in (".py", ".json", ".yaml", ".sh"):
            payload[f"{BUNDLE}/{path.name}"] = path.read_bytes().replace(b"\r\n", b"\n")
    with tarfile.open(ROOT / "artifacts/round4/stage5_round4_ordered_v001.tar.gz") as archive:
        for name in ("lora.yaml", "validation.json"):
            if payload[f"{BUNDLE}/{name}"] != archive.extractfile(f"round4_ordered_v001/{name}").read().replace(b"\r\n", b"\n"):
                raise ValueError(f"Round-four frozen configuration differs: {name}")
        payload[f"{BUNDLE}/round2_validation.sha256"] = archive.extractfile("round4_ordered_v001/round2_validation.sha256").read()
    effective = load_sft_config(templates / "lora.yaml")
    payload[f"{BUNDLE}/round4_effective_config.json"] = (json.dumps(effective, ensure_ascii=False, indent=2) + "\n").encode()
    sources = []
    for folder in ("data_engine", "evaluation", "training"):
        sources.extend((ROOT / folder).rglob("*.py"))
    sources.extend(ROOT / name for name in (
        "scripts/stage5.py", "scripts/run_inference.py", "scripts/prepare_round2_sft.py",
        "scripts/prepare_round4_ordered_sft.py", "scripts/prepare_round5_linebreak_sft.py",
        "configs/inference/base.yaml", "requirements.txt", "requirements-sft.txt", "requirements-data.txt"))
    for path in sources:
        payload[f"{BUNDLE}/runtime/{path.relative_to(ROOT).as_posix()}"] = path.read_bytes().replace(b"\r\n", b"\n")
    for name in ("sft_data.json", "train.jsonl", "validation.jsonl"):
        payload[f"{DATA}/{name}"] = (ROOT / DATA / name).read_bytes()
    for path in verification.iterdir():
        if path.is_file() and path.suffix in (".json", ".jsonl"):
            payload[f"{BUNDLE}/local_verification/{path.name}"] = path.read_bytes()
    import hashlib
    checksums = "".join(f"{hashlib.sha256(content).hexdigest()}  {name}\n" for name, content in sorted(payload.items()))
    payload[f"{BUNDLE}/SHA256SUMS"] = checksums.encode()
    destination = output / "stage5_round5_linebreak_v001.tar.gz"
    with destination.open("wb") as target, gzip.GzipFile(fileobj=target, mode="wb", filename="", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as archive:
            for name, content in sorted(payload.items()):
                info = tarfile.TarInfo(name)
                info.size = len(content)
                info.mode = 0o755 if name.endswith(".sh") else 0o644
                archive.addfile(info, io.BytesIO(content))
    digest = sha256_file(destination)
    destination.with_name(destination.name + ".sha256").write_text(f"{digest}  {destination.name}\n", encoding="ascii")
    print(json.dumps(dict(archive=str(destination), sha256=digest, bytes=destination.stat().st_size,
                         files=len(payload)), indent=2))


if __name__ == "__main__":
    build()
