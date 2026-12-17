"""Freeze one RL adapter and a balanced panel against the verified Stage 7 B1."""
from collections import defaultdict
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re

import pyarrow.parquet as pq
import torch
import yaml
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from evaluation.record_baseline import sha256_file
from training.stage7 import ROUND2_SHA, new_directory, read_json, save_json, token_digest, verify_b1


HERE = Path(__file__).resolve().parent
WORK = Path("/root/autodl-tmp/stage7")
B1 = WORK / "b1"
PARQUET = WORK / "data/validation.parquet"
PREDICTIONS = Path("/root/qwen3-vl-posttrain/results/validation_round2_v001/predictions_256.jsonl")
TRIAL = WORK / "linear-grpo1-38IA8T"
FROZEN = HERE / "frozen"
FAMILIES = ("count_by_color_shape", "spatial_relation", "supplementary_angle", "visual_arithmetic")
SIZES = (660, 825)
VARIANTS = ("original", "relevant", "irrelevant")
SEED = 20261120
# Operational criteria for this 24-case screen only.
LIMITS = dict(mae=0.01, p99=0.10, maximum=0.25, top1_change_rate=0.005,
              mean_evidence_f1_loss=0.01)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows_by_id():
    rows = pq.read_table(PARQUET).to_pylist()
    indexed = {r["extra_info"]["sample_id"]: r for r in rows}
    require(len(rows) == len(indexed) == 600, "Expected 600 unique validation samples")
    return indexed


def select_panel(rows):
    groups = defaultdict(dict)
    cells = defaultdict(list)
    for sid, row in rows.items():
        e = row["extra_info"]
        gold = json.loads(row["reward_model"]["ground_truth"])
        require(all(gold[k] == e[k] for k in ("sample_id", "split", "variant", "counterfactual_group")),
                f"Gold identity mismatch: {sid}")
        require(gold["split"] == "validation" and gold["task_family"] == row["data_source"], sid)
        members = groups[e["counterfactual_group"]]
        require(e["variant"] not in members, f"Duplicate variant: {sid}")
        members[e["variant"]] = sid
    for group, members in groups.items():
        require(set(members) == set(VARIANTS), f"Incomplete group: {group}")
        cell = {(rows[s]["data_source"], rows[s]["extra_info"]["visual_tokens"]) for s in members.values()}
        require(len(cell) == 1, f"Mixed size or family: {group}")
        for v in VARIANTS[1:]:
            require(rows[members[v]]["extra_info"]["parent_sample_id"] == members["original"], group)
        cells[cell.pop()].append(group)
    require(set(cells) == {(family, size) for family in FAMILIES for size in SIZES}, "Strata changed")
    panel = []
    for cell in sorted(cells):
        group = min(cells[cell], key=lambda s: hashlib.sha256(s.encode()).digest())
        panel.extend(groups[group][v] for v in VARIANTS)
    return panel


def model_inputs(row, proc):
    e = row["extra_info"]
    sid = e["sample_id"]
    raw = row["images"][0]["bytes"]
    require(hashlib.sha256(raw).hexdigest() == e["image_sha256"], f"Image: {sid}")
    system, user = row["prompt"]
    require(system["role"] == "system" and user["role"] == "user" and
            user["content"].startswith("<image>") and user["content"].count("<image>") == 1, sid)
    messages = [system, {"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": user["content"].removeprefix("<image>")}]}]
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    with Image.open(BytesIO(raw)) as im:
        size = list(im.size)
        inputs = proc(text=[text], images=[im.convert("RGB")], return_tensors="pt")
    ids = inputs.input_ids[0].tolist()
    grid = inputs.image_grid_thw[0].tolist()
    count = int(inputs.image_grid_thw.prod()) // proc.image_processor.merge_size ** 2
    pixels = inputs.pixel_values.float().contiguous().numpy().tobytes()
    require(token_digest(ids) == e["prompt_sha256"] and len(ids) == e["prompt_tokens"] <= 1024, f"Prompt: {sid}")
    require(hashlib.sha256(pixels).hexdigest() == e["pixels_sha256"] and count == e["visual_tokens"], f"Pixels: {sid}")
    identity = {k: e[k] for k in ("sample_id", "counterfactual_group", "variant", "visual_tokens",
                                   "image_sha256", "prompt_sha256", "pixels_sha256")}
    return inputs, dict(identity, task_family=row["data_source"], image_size=size, grid=grid)


def base_model():
    return Qwen3VLForConditionalGeneration.from_pretrained(
        B1, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa")


def fingerprints(state):
    return {name: {"shape": list(t.shape), "dtype": str(t.dtype),
                   "sha256": hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()}
            for name, t in sorted(state.items())}


def freeze_adapter(dest):
    cfg = yaml.safe_load((TRIAL / "probe.yaml").read_text())["actor_rollout_ref"]["model"]
    require(Path(cfg["path"]) == B1 and (cfg["lora_rank"], cfg["lora_alpha"]) == (16, 32), "Unexpected actor config")
    model = base_model()
    torch.manual_seed(SEED)
    model = get_peft_model(model, LoraConfig(r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"],
                           target_modules=cfg["target_modules"], bias="none", task_type="CAUSAL_LM"))
    state = get_peft_model_state_dict(model)
    old = read_json(TRIAL / "sync_events/initial_actor.json")
    matched = set()
    for key, t in state.items():
        m = re.fullmatch(r"base_model\.model\.model\.language_model\.layers\.(\d+)\.self_attn\.([qkvo]_proj)\.lora_([AB])\.weight", key)
        require(m is not None, f"Unexpected key: {key}")
        alias = ".".join(m.groups())
        require(list(t.shape) == old[alias]["shape"] and str(t.dtype) == old[alias]["dtype"], key)
        require(torch.isfinite(t).all().item() and bool(t.count_nonzero().item()) == (m[3] == "A"), key)
        matched.add(alias)
    require(len(matched) == 288 and matched == old.keys(), "Incomplete RL adapter")
    model.save_pretrained(dest, safe_serialization=True, save_embedding_layers=False)
    expected = fingerprints(state)
    require(fingerprints(load_file(dest / "adapter_model.safetensors")) == expected, "PEFT save mismatch")
    return expected


def code_hashes():
    files = [HERE / name for name in ("paired.py", "protocol.py", "compare.py", "run.sh", "linear_trial_hook.py")]
    for subdir in ("evaluation", "training"):
        files.extend((HERE / "deps" / subdir).glob("*.py"))
    return {str(p.relative_to(HERE)): sha256_file(p) for p in sorted(files)}


def prepare():
    require(not torch.cuda.is_available(), "Prepare with CUDA_VISIBLE_DEVICES empty")
    verify_b1(B1)
    b1_hash = sha256_file(B1 / "stage7_b1.json")
    data = read_json(WORK / "data/dataset.json")
    parquet_hash = sha256_file(PARQUET)
    require(b1_hash == data["b1_binding_sha256"] and parquet_hash == data["files"][PARQUET.name], "B1/data binding")
    rows = rows_by_id()
    preds = [json.loads(line) for line in PREDICTIONS.read_text().splitlines()]
    refs = {r["sample_id"]: r for r in preds}
    require(len(refs) == len(preds) and refs.keys() == rows.keys(), "Reference sample IDs")
    proc = AutoProcessor.from_pretrained(B1, local_files_only=True)
    panel = []
    for sid in select_panel(rows):
        row, ref = rows[sid], refs[sid]
        _, ident = model_inputs(row, proc)
        gold = json.loads(row["reward_model"]["ground_truth"])
        require(ref["status"] == "ok" and ref["input_mode"] == "image" and ref["question"] == gold["question"]
                and ref["model"]["adapter"]["files"]["adapter_model.safetensors"] == ROUND2_SHA
                and ref["prompt"] == row["prompt"][1]["content"].removeprefix("<image>"), f"Reference: {sid}")
        # Fix the tokenization of the archived response text; it excludes the stop token.
        ids = proc.tokenizer.encode(ref["response"], add_special_tokens=False)
        require(0 < len(ids) <= 256, f"Reference length: {sid}")
        panel.append(dict(identity=ident, reference_ids=ids, reference_sha256=token_digest(ids), gold=gold))
    with new_directory(FROZEN) as dest:
        prints = freeze_adapter(dest / "adapter")
        save_json(dest / "fingerprints.json", prints)
        save_json(dest / "panel.json", panel)
        paths = [dest / "panel.json", dest / "fingerprints.json", dest / "adapter/adapter_model.safetensors",
                 dest / "adapter/adapter_config.json"]
        save_json(dest / "protocol.json", dict(b1_manifest=b1_hash, parquet=parquet_hash,
                  source_predictions_sha256=sha256_file(PREDICTIONS), init_seed=SEED, limits=LIMITS,
                  generation="HF greedy, batch 1, BF16/SDPA, 256 new tokens", code=code_hashes(),
                  files={str(p.relative_to(dest)): sha256_file(p) for p in paths}))
    print(f"FROZEN {len(prints)} tensors, {len(panel)} cases, {sum(len(r['reference_ids']) for r in panel)} fixed tokens", flush=True)


def check_frozen(full=False):
    manifest = read_json(FROZEN / "protocol.json")
    require(manifest["code"] == code_hashes() and manifest["limits"] == LIMITS, "Code or criteria changed")
    for name, digest in manifest["files"].items():
        require(sha256_file(FROZEN / name) == digest, f"Frozen file changed: {name}")
    require(sha256_file(B1 / "stage7_b1.json") == manifest["b1_manifest"]
            and sha256_file(PARQUET) == manifest["parquet"], "B1/data changed")
    if full:
        verify_b1(B1)
    return manifest
