"""Paired B1/M2 normal-image pilot using 60 frozen Stage 10 counterfactual groups."""
import argparse
from collections import Counter, defaultdict
import gc
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys
from types import MethodType


ARMS = ("B1", "M2")
GROUP_QUOTAS = {"test_iid": 20, "test_template": 10, "test_style": 10,
                "test_parameter": 10, "test_difficulty": 10}
SEED = 42
PROJECTION = "qwen3_vl_patch_embed_linear_v1"
CONV_SELECTION = "d182ca253fc83014f35f93f6297c29c89f2fba211d3bd0a9334245fdce7c4f17"


def bind_linear_projection(embed):
    from torch.nn import Conv3d, functional as F
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchEmbed
    if type(embed) is not Qwen3VLVisionPatchEmbed:
        raise ValueError("Unexpected Qwen3-VL patch embedding module")
    conv = embed.proj
    expected = (embed.temporal_patch_size, embed.patch_size, embed.patch_size)
    if (type(conv) is not Conv3d or conv.kernel_size != expected or conv.stride != expected
            or conv.groups != 1 or conv.padding != (0, 0, 0) or conv.dilation != (1, 1, 1)):
        raise ValueError("Unexpected patch projection geometry")
    width = conv.weight.flatten(1).shape[1]
    embed.linear_patch_calls = 0

    def forward(self, hidden_states):
        if hidden_states.ndim != 2 or hidden_states.shape[1] != width:
            raise ValueError("Expected flattened Qwen3-VL patches")
        self.linear_patch_calls += 1
        return F.linear(hidden_states.to(self.proj.weight.dtype), self.proj.weight.flatten(1), self.proj.bias)

    embed.forward = MethodType(forward, embed)
    return embed


def patch_model(model):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchEmbed
    embeds = [module for module in model.modules() if isinstance(module, Qwen3VLVisionPatchEmbed)]
    if len(embeds) != 1:
        raise ValueError(f"Expected one Qwen3-VL visual patch embedding, found {len(embeds)}")
    return bind_linear_projection(embeds[0])


def check_projection(b1):
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchEmbed
    config = AutoConfig.from_pretrained(b1, local_files_only=True).vision_config
    embed = Qwen3VLVisionPatchEmbed(config).double().eval()
    weights = json.loads((b1/"model.safetensors.index.json").read_bytes())["weight_map"]
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    with torch.inference_mode():
        for name, param in embed.proj.named_parameters():
            key, = [k for k in weights if k.endswith(f"visual.patch_embed.proj.{name}")]
            with safe_open(b1/weights[key], framework="pt", device="cpu") as tensors:
                param.copy_(tensors.get_tensor(key))
        pixels = torch.randn(8, embed.proj.weight.flatten(1).shape[1], generator=generator, dtype=torch.float32)
        reference = embed(pixels)
        patch_model(embed)
        actual = embed(pixels)
        torch.testing.assert_close(actual, reference, atol=1e-10, rtol=1e-10)
        if embed.linear_patch_calls != 1 or actual.shape != (8, config.hidden_size):
            raise ValueError("Linear patch preflight did not exercise the expected HF projection")
    return {"patches": len(pixels), "cpu_fp64_max_abs_error": (actual-reference).abs().max().item()}


def row_binding(selection_hash, arm):
    return {"selection": selection_hash, "arm": arm, "condition": "image", "visual_projection": PROJECTION}


def select_groups(gold):
    families = sorted({r["task_family"] for r in gold})
    strata = defaultdict(list)
    for row in gold:
        if row["variant"] == "original":
            strata[row["split"], row["task_family"]].append(row["counterfactual_group"])
    if len(families) != 4 or {key[0] for key in strata} != set(GROUP_QUOTAS):
        raise ValueError("Expected the five Stage 10 splits and four task families")
    chosen = set()
    offset = 0
    for split, quota in GROUP_QUOTAS.items():
        each, remainder = divmod(quota, len(families))
        for i, family in enumerate(families):
            count = each + int((i - offset) % len(families) < remainder)
            groups = strata[split, family]
            if len(groups) < count:
                raise ValueError(f"Insufficient original groups in {split}/{family}")
            ordered = sorted(groups, key=lambda g: hashlib.sha256(f"stage10-pilot360/{SEED}/{g}".encode()).digest())
            chosen.update(ordered[:count])
        offset = (offset + remainder) % len(families)
    selected = [r for r in gold if r["counterfactual_group"] in chosen]
    variants = defaultdict(list)
    for row in selected:
        variants[row["counterfactual_group"]].append(row["variant"])
    if len(variants) != 60 or any(sorted(v) != ["irrelevant", "original", "relevant"] for v in variants.values()):
        raise ValueError("Expected 60 complete counterfactual groups")
    return selected


def cached_prediction(stage, path, sid, binding):
    row = stage.read(path)
    if row.get("sample_id") != sid or row.get("status") != "ok" or row.get("binding") != binding:
        raise ValueError(f"Prediction does not match the frozen pilot: {path}")
    return row


def probe_gold(gold):
    groups = {next(r["counterfactual_group"] for r in gold if r["split"] == split and r["variant"] == "original")
              for split in ("test_iid", "test_difficulty")}
    return [r for r in gold if r["counterfactual_group"] in groups]


def conv_reference(stage, root, selection, gold):
    lock = root/"selection.json"
    stage.require(stage.sha256_file(lock) == CONV_SELECTION, "Expected the original Conv3d pilot")
    prior = stage.read(lock)
    for key in ("sample_ids", "models", "condition", "seed", "parent_selection_sha256", "protocol_sha256"):
        stage.require(prior[key] == selection[key], f"Different Conv3d pilot {key}")
    rows = {}
    for arm in ARMS:
        binding = {"arm": arm, "condition": "image", "selection": CONV_SELECTION}
        for case in gold:
            sid = case["sample_id"]
            rows[arm, sid] = cached_prediction(stage, root/"predictions"/arm/"rows"/(sid+".json"), sid, binding)
    return rows


def compare_probe(stage, root, gold, reference, settings, selection_hash):
    report = {"conv_selection_sha256": CONV_SELECTION, "linear_selection_sha256": selection_hash,
              "visual_projection": PROJECTION, "models": {}}
    for arm in ARMS:
        ids = [r["sample_id"] for r in gold]
        old = [reference[arm, sid] for sid in ids]
        new = [cached_prediction(stage, root/"predictions"/arm/"rows"/(sid+".json"), sid,
                                 row_binding(selection_hash, arm)) for sid in ids]
        rows = []
        for conv, linear in zip(stage.evaluate_rows(gold, old, settings), stage.evaluate_rows(gold, new, settings), strict=True):
            a, b = conv["inference_record"], linear["inference_record"]
            stage.require(a["sample_id"] == b["sample_id"] and a["prompt"] == b["prompt"] and
                          a["image_path"] == b["image_path"] and a["metrics"]["input_tokens"] == b["metrics"]["input_tokens"],
                          f"{arm}: mismatched projection inputs")
            rows.append({"sample_id": a["sample_id"], "same_response": a["response"] == b["response"],
                         "conv_seconds": a["metrics"]["latency_seconds"], "linear_seconds": b["metrics"]["latency_seconds"],
                         "conv_output_tokens": a["metrics"]["output_tokens"], "linear_output_tokens": b["metrics"]["output_tokens"],
                         "conv_correct": conv["exact_match"], "linear_correct": linear["exact_match"]})
        conv_s = mean(r["conv_seconds"] for r in rows)
        linear_s = mean(r["linear_seconds"] for r in rows)
        report["models"][arm] = {"rows": rows, "conv_mean_seconds": conv_s, "linear_mean_seconds": linear_s,
                                 "generate_speedup": conv_s / linear_s}
        print(f"{arm} matched generate time: Conv3d {conv_s:.2f} s, linear {linear_s:.2f} s ({conv_s/linear_s:.2f}x)")
    stage.write_json_atomic(root/"scores/projection-probe.json", report)


def predict(stage, root, kit, samples, model_base, b1, cfg, processor, selection_hash, *, export=True):
    import torch
    stage.require(torch.cuda.is_available(), "The manual run requires a GPU")
    torch.manual_seed(cfg["runtime"]["seed"])
    total = len(samples)
    for arm in ARMS:
        folder = root/"predictions"/arm
        binding = row_binding(selection_hash, arm)
        completed = {}
        for sample in samples:
            sid = sample.sample_id
            path = folder/"rows"/(sid+".json")
            if path.is_file():
                completed[sid] = cached_prediction(stage, path, sid, binding)
        print(f"{arm} image  {len(completed)}/{total} saved", flush=True)
        if len(completed) < total:
            engine = stage.engine_for(arm, kit, model_base, b1, cfg, processor)
            embed = patch_model(engine.model)
            engine.config["runtime"]["input_mode"] = "image"
            for sample in samples:
                sid = sample.sample_id
                if sid in completed:
                    continue
                initial = embed.linear_patch_calls
                row = engine.infer(sample)
                stage.require(embed.linear_patch_calls > initial, f"{arm}/{sid}: linear vision projection did not run")
                stage.require(row["sample_id"] == sid and row["status"] == "ok", sid)
                row["binding"] = binding
                stage.write_json_atomic(folder/"rows"/(sid+".json"), row)
                completed[sid] = row
                print(f"{arm} image  {len(completed)}/{total} saved  {row['metrics']['latency_seconds']:.2f} s", flush=True)
            del engine, embed
            gc.collect()
            torch.cuda.empty_cache()
        if export:
            tmp = folder/"predictions.tmp"
            stage.write_rows(tmp, [completed[s.sample_id] for s in samples])
            tmp.replace(folder/"predictions.jsonl")


def score(stage, root, gold, settings, selection_hash):
    records = {}
    ids = [r["sample_id"] for r in gold]
    for arm in ARMS:
        path = root/"predictions"/arm/"predictions.jsonl"
        pred = stage.read_jsonl(path, arm)
        binding = row_binding(selection_hash, arm)
        stage.require([p["sample_id"] for p in pred] == ids and
                      all(p.get("binding") == binding and p.get("status") == "ok" for p in pred), path)
        records[arm] = stage.evaluate_rows(gold, pred, settings)
    result = {"selection_sha256": selection_hash, "condition": "image", "visual_projection": PROJECTION, "subsets": {}}
    for split in ("all", *GROUP_QUOTAS):
        by_arm, subset = {}, {}
        for arm in ARMS:
            subset[arm] = [r for r in records[arm] if split == "all" or r["split"] == split]
            by_arm[arm] = stage.units(subset[arm])
        before, after = by_arm["B1"], by_arm["M2"]
        group_ids = sorted(before)
        stage.require(before.keys() == after.keys(), split)
        metrics = next(iter(before.values())).keys()
        pairs = list(zip(subset["B1"], subset["M2"], strict=True))
        result["subsets"][split] = {
            "groups": len(group_ids), "rows_per_model": len(pairs),
            "models": {a: {m: mean(g[m] for g in by_arm[a].values()) for m in metrics} for a in ARMS},
            "M2_minus_B1": {m: stage.bootstrap_ci([[after[g][m] - before[g][m]] for g in group_ids],
                            samples=settings["bootstrap_samples"], seed=settings["seed"]) for m in metrics},
            "identical_response_count": sum(b["inference_record"]["response"] == a["inference_record"]["response"] for b,a in pairs),
            "wrong_to_correct": sum(not b["exact_match"] and a["exact_match"] for b,a in pairs),
            "correct_to_wrong": sum(b["exact_match"] and not a["exact_match"] for b,a in pairs),
        }
    stage.write_json_atomic(root/"scores/paired-image.json", result)
    all_rows = result["subsets"]["all"]
    for arm in ARMS:
        print(f"{arm} original accuracy: {all_rows['models'][arm]['original_accuracy']:.1%}")
    delta = all_rows["M2_minus_B1"]["original_accuracy"]
    print(f"M2 minus B1: {delta['estimate']:+.1%}, paired 95% CI [{delta['low']:+.1%}, {delta['high']:+.1%}]")
    print(root/"scores/paired-image.json")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "check", "probe", "run", "score"))
    parser.add_argument("--kit", type=Path, default=Path("/root/autodl-tmp/stage10-five-runs-20261122"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--b1", type=Path, default=Path("/root/autodl-tmp/stage7/b1"))
    parser.add_argument("--conv-root", type=Path, default=Path("/root/autodl-tmp/stage10-pilot360-20261123"))
    args = parser.parse_args()
    kit, root = args.kit.resolve(), args.root.resolve()
    sys.path.insert(0, str(kit/"scripts"))
    import stage10 as stage
    spec, protocol, full_gold, inputs = stage.frozen(kit)
    gold = select_groups(full_gold)
    ids = [r["sample_id"] for r in gold]
    by_id = {s.sample_id: s for s in inputs["image"]}
    samples = [by_id[sid] for sid in ids]
    counts = dict(Counter(r["split"] for r in gold if r["variant"] == "original"))
    selection = {"schema": "stage10-pilot360-linear-v2", "visual_projection": PROJECTION,
                 "seed": SEED, "models": list(ARMS), "condition": "image",
                 "parent_selection_sha256": stage.sha256_file(kit/"selection.json"),
                 "protocol_sha256": spec["protocol_sha256"], "runner_sha256": stage.sha256_file(Path(__file__)),
                 "groups_per_split": counts, "sample_ids": ids}
    lockfile = root/"selection.json"
    if args.action == "freeze" and not lockfile.is_file():
        stage.write_json_atomic(lockfile, selection)
    stage.require(stage.read(lockfile) == selection, "Pilot selection or runner has changed")
    print(f"Pilot verified: {len(ids)} images x 2 models; original groups: {counts}", flush=True)
    if args.action == "freeze":
        return
    selection_hash = stage.sha256_file(lockfile)
    if args.action == "score":
        score(stage, root, gold, protocol["settings"], selection_hash)
        return
    cfg = protocol["inference_config"]
    model_base, processors = stage.resources(kit, spec, cfg, args.b1)
    stage.cpu_check({"image": samples}, cfg, gold, protocol["settings"], processors)
    projection_check = check_projection(args.b1)
    if args.action == "check":
        stage.write_json_atomic(root/"cpu_preflight.json", {"selection_sha256": selection_hash,
                                "models": list(ARMS), "images_per_model": len(ids), "groups_per_split": counts,
                                "visual_projection": PROJECTION, "projection_check": projection_check})
        print("CPU preflight passed", flush=True)
        return
    import fcntl
    with (root/".run.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "probe":
            cases = probe_gold(gold)
            reference = conv_reference(stage, args.conv_root, selection, cases)
            predict(stage, root, kit, [by_id[r["sample_id"]] for r in cases], model_base, args.b1, cfg,
                    processors[1], selection_hash, export=False)
            compare_probe(stage, root, cases, reference, protocol["settings"], selection_hash)
            return
        predict(stage, root, kit, samples, model_base, args.b1, cfg, processors[1], selection_hash)
        score(stage, root, gold, protocol["settings"], selection_hash)


if __name__ == "__main__":
    main()
