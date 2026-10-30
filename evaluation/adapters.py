"""Bind a local SFT adapter to its exact base model and inference protocol."""

import json
from pathlib import Path

from evaluation.record_baseline import sha256_file


def adapter_identity(path, config):
    root = Path(path).expanduser().resolve()
    provenance = json.loads((root / "model_provenance.json").read_text(encoding="utf-8"))
    adapter_config = json.loads((root / "adapter_config.json").read_text(encoding="utf-8"))
    if provenance.get("schema") != "stage5-adapter-v1":
        raise ValueError("Adapter requires stage 5 model provenance")
    for key in ("name_or_path", "revision"):
        if provenance["model"][key] != config["model"][key]:
            raise ValueError(f"Adapter base model {key} differs from evaluation")
    if adapter_config.get("base_model_name_or_path") != config["model"]["name_or_path"] or adapter_config.get("revision") != config["model"]["revision"]:
        raise ValueError("PEFT base model identity differs from provenance")
    for key in ("processor", "prompt"):
        if provenance[key] != config[key]:
            raise ValueError(f"SFT/evaluation {key} differs")
    return {"path": str(root), "files": {name: sha256_file(root / name) for name in
            ("adapter_config.json", "adapter_model.safetensors", "model_provenance.json")}}


def verify_adapter(config):
    identity = config["model"].get("adapter")
    if identity is not None and adapter_identity(identity["path"], config) != identity:
        raise ValueError("Adapter files changed since the inference configuration was bound")
    return identity
