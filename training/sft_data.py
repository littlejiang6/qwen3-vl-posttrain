"""Verified stage 3 trajectories and assistant-only multimodal supervision."""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path

from data_engine.config import COLOR_NAMES, SHAPE_NAMES
from data_engine.stage3.dataset import read_rows, validate_dataset
from data_engine.stage3.program import execute, object_index
from evaluation.inference_engine import build_messages, build_prompt, visual_input_metrics
from evaluation.parse_output import parse_output
from evaluation.record_baseline import sha256_file
from evaluation.stage4_protocol import relative, write_json, write_rows


def reasoning_trace(scene):
    """Describe the restricted program in postorder; never request teacher reasoning."""
    object_index(scene)
    lines = []

    def visit(node):
        op = node["op"]
        value, evidence = execute(scene, node)
        if op == "object":
            return value
        if op == "read":
            lines.append(f"读取图中 {node['id']} 的数值为 {value}。")
        elif op == "line_total":
            lines.append(f"{node['id']} 是直线，对应平角为 180 度。")
        elif op == "count":
            region = f"区域 {node['region']} 内" if node.get("region") else "全图中"
            found = sorted(set(evidence) - {node.get("region")})
            lines.append(f"{region}的{COLOR_NAMES[node['color']]}{SHAPE_NAMES[node['shape']]}为 "
                         f"{', '.join(found) if found else '无'}，共 {value} 个。")
        elif op == "neighbor":
            anchor = visit(node["anchor"])
            direction = {"left": "左侧", "right": "右侧", "above": "上方", "below": "下方"}[node["direction"]]
            lines.append(f"沿同一行或列，{anchor} {direction}最近的对象是 {value}。")
        else:
            left, right = visit(node["left"]), visit(node["right"])
            if op == "direction":
                # State only the observed direction, without exposing hidden coordinates.
                direction = {"left": "左侧", "right": "右侧", "above": "上方", "below": "下方"}[value]
                lines.append(f"比较图中位置，{left} 位于 {right} 的{direction}，答案为 {value}。")
            else:
                symbol = {"add": "+", "sub": "-", "mul": "×"}[op]
                lines.append(f"计算 {left} {symbol} {right} = {value}。")
        return value

    visit(scene["program"])
    return "".join(dict.fromkeys(lines))


def trajectory(row, manifest, destination):
    scene = row["scene_graph"]
    answer, evidence = execute(scene)
    if row["reasoning_program"] != scene["program"] or answer != row["answer"] or evidence != row["evidence_object_ids"]:
        raise ValueError(f"Unverified SFT truth: {row['sample_id']}")
    target = f"<evidence>\n{', '.join(evidence)}\n</evidence>\n<analysis>\n{reasoning_trace(scene)}\n</analysis>\n<answer>\n{answer}\n</answer>"
    parsed = parse_output(target)
    if not parsed["parse_success"] or parsed["answer"] != answer or set(parsed["evidence"]) != set(evidence):
        raise ValueError(f"Invalid generated target: {row['sample_id']}")
    image = (Path(manifest).parent / row["image_path"]).resolve()
    if sha256_file(image) != row["image_sha256"]:
        raise ValueError(f"Image changed: {image}")
    return {**{key: row[key] for key in ("sample_id", "question", "split", "counterfactual_group", "variant",
                                       "task_family", "difficulty", "data_version", "image_sha256")},
            "image_path": relative(image, destination), "target": target, "target_source": "verified_program_v1"}


def prepare_sft(dataset, output_dir, *, acceptance=None):
    dataset, root = Path(dataset).resolve(), Path(output_dir).resolve()
    if root.exists():
        raise FileExistsError(f"SFT output already exists: {root}")
    # Rebuild and verify PNGs, programs, group-level splits and all held-out views first.
    validate_dataset(dataset, progress=lambda message: print(message, flush=True))
    source_hashes, payloads = {}, {}
    for split in ("train", "validation"):
        manifest = dataset / "splits" / f"{split}.jsonl"
        source_hashes[relative(manifest, root)] = sha256_file(manifest)
        rows = read_rows(manifest)
        if not rows or any(row["split"] != split for row in rows):
            raise ValueError(f"Expected nonempty {split} split")
        payloads[split] = [trajectory(row, manifest, root) for row in rows]
    for key in ("sample_id", "counterfactual_group", "image_sha256"):
        if {r[key] for r in payloads["train"]} & {r[key] for r in payloads["validation"]}:
            raise ValueError(f"Train/validation leakage: {key}")
    root.mkdir(parents=True)
    for split, rows in payloads.items():
        write_rows(root / f"{split}.jsonl", rows)
    info = {"schema": "stage5-sft-v1", "dataset": relative(dataset, root), "source_manifests": source_hashes,
            "files": {f"{split}.jsonl": sha256_file(root / f"{split}.jsonl") for split in payloads},
            "counts": {split: {"records": len(rows), "groups": len({r['counterfactual_group'] for r in rows}),
                               "tasks": dict(Counter(r["task_family"] for r in rows))} for split, rows in payloads.items()},
            "acceptance": acceptance or {"max_accuracy_drop": 0.01, "min_format_rate": 0.95, "min_evidence_f1": 0.9,
                                          "min_image_drop": 0.05, "max_truncation_rate": 0.01},
            "target_source": "verified_program_v1", "teacher_model_used": False}
    write_json(root / "sft_data.json", info)
    return info


def load_sft(root):
    root = Path(root).resolve()
    info = json.loads((root / "sft_data.json").read_text(encoding="utf-8"))
    if info.get("schema") != "stage5-sft-v1":
        raise ValueError("Unsupported SFT data")

    #校验文件完整性，确认数据准备完成后，相关文件没有被修改。
    for table in ("files", "source_manifests"):
        for filename, digest in info[table].items():
            if sha256_file(root / filename) != digest:
                raise ValueError(f"SFT manifest changed: {filename}")
    data = {split: read_rows(root / f"{split}.jsonl") for split in ("train", "validation")}
    for split, rows in data.items():
        if not rows or any(row["split"] != split for row in rows):
            raise ValueError(f"Invalid SFT split: {split}")
        for row in rows:
            row["image_path"] = str((root / row["image_path"]).resolve())
            if sha256_file(Path(row["image_path"])) != row["image_sha256"]:
                raise ValueError(f"SFT image changed: {row['sample_id']}")
    return info, data


def select_groups(rows, maximum):
    if maximum is None:
        return rows
    if type(maximum) is not int or maximum < 1:
        raise ValueError("max_groups must be positive or null")
    buckets = {}
    for row in rows:
        buckets.setdefault(row["task_family"], set()).add(row["counterfactual_group"])
    buckets = [sorted(buckets[key]) for key in sorted(buckets)]
    ordered = [group for i in range(max(map(len, buckets))) for bucket in buckets for group in bucket[i:i + 1]]
    selected = set(ordered[:maximum])
    return [row for row in rows if row["counterfactual_group"] in selected]


class SFTEncoder:
    def __init__(self, processor, config):
        self.processor, self.config = processor, config


        #这里row 是 一条训练或验证样本的 Python 字典
    def encode(self, row):
        import torch

        processor, config = self.processor, self.config
        messages = build_messages(Path(row["image_path"]), build_prompt(row["question"], config["prompt"]["template"]),
                                  config["prompt"].get("system"))
        full = copy.deepcopy(messages) + [{"role": "assistant", "content": [{"type": "text", "text": row["target"]}]}]
        kwargs = dict(tokenize=True, return_dict=True, return_tensors="pt", truncation=False, padding=False)
        prefix = processor.apply_chat_template(messages, add_generation_prompt=True, **kwargs)
        inputs = processor.apply_chat_template(full, add_generation_prompt=False, **kwargs)
        #inputs = {
        # "input_ids": tensor([[...]]),          # [1, L]（这里标的是shape不是值，因为这里设定的就是一次处理一条样本，所以是1）
        # "attention_mask": tensor([[1, ..., 1]]), # [1, L]
        # "pixel_values": tensor(...),           # [P, D]
        # "image_grid_thw": tensor([[1, H, W]]),  # [1, 3]
        # }

        metrics = visual_input_metrics(inputs, processor, expect_image=True)
        boundary = prefix["input_ids"].shape[1]     #提示部分的序列长度
        ids = inputs["input_ids"]
        if not torch.equal(prefix["input_ids"], ids[:, :boundary]):
            raise ValueError("Chat template generation prefix is not a token prefix of the SFT example")
        if boundary >= ids.shape[1]:
            raise ValueError("SFT example has no assistant tokens")
        labels = ids.clone()
        labels[:, :boundary] = -100
        labels[inputs["attention_mask"] == 0] = -100
         #即使 EOS（回答结束标记）和 PAD（补齐标记）使用同一个 token ID，也要保留真正 EOS 的 loss，让模型学会何时结束回答。.

        #让视觉相关的特殊 token 不参与 loss
        for special in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"):
            token_id = getattr(processor, special, None)
            if token_id is not None:
                labels[ids == token_id] = -100

        inputs["labels"] = labels
        metrics.update(sample_id=row["sample_id"], image_path=row["image_path"], total_tokens=ids.shape[1],
                       prompt_tokens=boundary, target_tokens=ids.shape[1] - boundary,
                       supervised_tokens=int((labels != -100).sum()), text_tokens=ids.shape[1] - metrics["visual_tokens"])
        if not metrics["supervised_tokens"]:
            raise ValueError("No supervised assistant tokens")
        return dict(inputs), metrics        #metrics 是当前样本的基本信息、序列长度和视觉输入统计


class SFTCollator:
    def __init__(self, encoder):
        self.encoder = encoder

    def __call__(self, rows):
        import torch
        examples = [self.encoder.encode(row)[0] for row in rows]
        maximum = max(e["input_ids"].shape[1] for e in examples)
        batch = {}
        allowed = {"input_ids", "attention_mask", "labels", "pixel_values", "image_grid_thw", "mm_token_type_ids", "token_type_ids"}
        #对于"mm_token_type_ids", "token_type_ids"这两个字段
        #它们都是给每个 token 附加的类型编号，通常与 input_ids 形状相同
        #mm_token_type_ids：区分 token 属于哪种模态
        #token_type_ids：通常区分文本属于哪一段（句子A全0，句子B全1）

        if any(set(example) - allowed for example in examples):     #只要任意一个样本中包含 allowed 之外的字段，就报错
            raise ValueError("Unexpected processor fields; review multimodal collation for the locked version")

        #检查：同一个 batch 中，所有样本的字段名是否完全一致。只要某个样本与第一个样本不同，就报错
        if any(set(example) != set(examples[0]) for example in examples):
            raise ValueError("Inconsistent multimodal fields")
        for key in examples[0]:
            if key in ("pixel_values", "image_grid_thw"):
                batch[key] = torch.cat([example[key] for example in examples], dim=0)
            else:       #先把每个样本的序列在右侧补齐到相同长度，再拼成一个 batch。
                value = -100 if key == "labels" else self.encoder.processor.tokenizer.pad_token_id if key == "input_ids" else 0
                batch[key] = torch.cat([torch.nn.functional.pad(example[key], (0, maximum - example[key].shape[1]), value=value)
                                        for example in examples], dim=0)
        return batch


#在训练前完整编码每条样本，检查实际 token 长度，保存检查报告，再根据配置报错或返回筛选后的数据。整个过程不会截断样本。
def audit_lengths(data, encoder, output_dir):
    """Scan actual image-expanded tokens before allocating model weights; never truncate."""
    config, kept, audit, rejected = encoder.config["training"], {}, {}, []
    for split, rows in data.items():
        kept[split], stats = [], []
        for index, row in enumerate(rows):
            inputs, metrics = encoder.encode(row)
            too_long = metrics["total_tokens"] > config["max_total_tokens"] or metrics["target_tokens"] > config["target_max_tokens"]
            metrics["rejected"] = too_long
            stats.append(metrics)
            if too_long:
                rejected.append({"split": split, **metrics})
            else:
                kept[split].append(row)
            #保存改split第一条样本的预览
            if index == 0:
                write_json(Path(output_dir) / f"{split}_batch_preview.json", {**metrics,
                    "messages": build_messages(Path(row["image_path"]), build_prompt(row["question"], encoder.config["prompt"]["template"]), encoder.config["prompt"].get("system")),
                    "target": row["target"], "input_ids": inputs["input_ids"][0].tolist(), "labels": inputs["labels"][0].tolist()})

        #汇总当前 split 的统计
        audit[split] = {"scanned": len(rows), "kept": len(kept[split]), "rejected": len(rows) - len(kept[split]),
                        "max_total_tokens": max(r["total_tokens"] for r in stats), "max_target_tokens": max(r["target_tokens"] for r in stats),
                        "visual_tokens": sorted({r["visual_tokens"] for r in stats})}
        write_rows(Path(output_dir) / f"{split}_lengths.jsonl", stats)
    write_json(Path(output_dir) / "length_audit.json", {"policy": config["overlength_policy"], "splits": audit, "rejected": rejected})
    if rejected and config["overlength_policy"] == "error":
        raise ValueError(f"{len(rejected)} examples exceed token limits; see length_audit.json; no sample was truncated")
    if any(not rows for rows in kept.values()):
        raise ValueError("Length filtering produced an empty split")
    return kept
