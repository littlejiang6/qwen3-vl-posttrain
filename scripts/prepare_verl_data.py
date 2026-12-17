"""Export complete train/validation groups and check their real multimodal input lengths."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.inference_engine import build_messages, build_prompt, visual_input_metrics
from evaluation.record_baseline import read_jsonl, sha256_file
from training.stage7 import DATASET, PROMPT_LIMIT, new_directory, save_json, token_digest, verify_b1


#把 JSONL 里的一条图文样本检查一遍，整理成一条可以写入 Parquet、供 verl 训练使用的记录。
def encode_sample(row, manifest, prompt_config, processor, index):
    from PIL import Image
    image_path = (manifest.parent / row["image_path"]).resolve()
    pixels = image_path.read_bytes()
    if sha256(pixels).hexdigest() != row["image_sha256"]:
        raise ValueError("Image SHA256 mismatch")
    prompt = build_prompt(row["question"], prompt_config["template"])
    #一条样本的具体提示词

    if "<image>" in prompt or "<video>" in prompt:
        #是因为后面构造训练记录时，代码会自己用 "<image>" + prompt 加上图片占位符。如果原文已经带了 <image>，拼完就会有两个图片标记，而这条样本只提供了一张图。
        raise ValueError("Unexpected media placeholder in the question")
    messages = build_messages(image_path, prompt, prompt_config["system"])
    rendered = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    with Image.open(BytesIO(pixels)) as img:
        #`BytesIO(pixels)` 让 Pillow 可以像读文件一样读取这段内存，`Image.open(...)` 把它打开为图片对象 img

        inputs = processor(text=[rendered], images=[img.convert("RGB")], return_tensors="pt")
        #text=[rendered]：传入前面已经套好聊天模板的提示词。这里列表里只有一段文本。
        #images=[img.convert("RGB")]把这张图片统一转成 RGB 三通道格式，再放进列表传入。
        #返回的 inputs 里，`inputs["input_ids"]` 是这条图文输入的 token 编号序列，`inputs["pixel_values"]` 是预处理后的图像张量

        #inputs["input_ids"]	        一行 token 编号，包括文字、对话格式标记和图像占位 token。
        #inputs["attention_mask"]	    与 token 一一对应。`1` 表示有效位置，`0` 表示补齐位置。这条样本没有补齐时就全是 1。
        #inputs["pixel_values"]	        图片预处理后的数值。每行对应一个图像小块，
        #inputs["image_grid_thw"]		图像小块的排列方式，依次是时间、高、宽三个维度。


    ids = inputs["input_ids"].tolist()[0]
    visual = visual_input_metrics(inputs, processor, expect_image=True)
    #这行代码检查图片切成的小块数，和输入序列里预留的图像 token 数是否对得上，然后把统计结果存进 visual。
    # `expect_image=True` 表示这条样本应该包含一张图片，缺图或数量对不上就会报错。

    if len(ids) > PROMPT_LIMIT:
        raise ValueError(f"Expanded prompt has {len(ids)} tokens, budget {PROMPT_LIMIT}")
    gold = {k: row[k] for k in ("sample_id", "counterfactual_group", "variant", "split", "question",
            "answer", "evidence_object_ids", "task_family", "difficulty", "parent_sample_id")}
    gold["object_regions"] = list(row["object_regions"])
    metadata = {k: gold[k] for k in ("sample_id", "counterfactual_group", "variant", "parent_sample_id", "split", "difficulty")}
    metadata.update(index=index, prompt_tokens=len(ids), visual_tokens=visual["visual_tokens"],
                    prompt_sha256=token_digest(ids), image_sha256=row["image_sha256"],
                    pixels_sha256=sha256(inputs["pixel_values"].float().contiguous().numpy().tobytes()).hexdigest())
    return dict(data_source=row["task_family"], ability=row["task_family"],
                prompt=[{"role": "system", "content": prompt_config["system"]},
                        {"role": "user", "content": "<image>" + prompt}],
                images=[{"bytes": pixels}], extra_info=metadata,
                reward_model={"style": "rule", "ground_truth": json.dumps(gold, ensure_ascii=False)})

#export_dataset(...) 把训练集和验证集的 JSONL 样本整理成 verl 可以直接使用的 Parquet 数据集。

#它先检查样本 ID 是否重复、同一组是否跨越训练集和验证集，再把每组的 3 条图文样本编码成训练记录。如果其中一条图片读取失败或输入 token 超限，就跳过整组并记录原因。

#最后，它为训练集和验证集各生成一份全量文件和一份小规模测试文件，共 4 个 Parquet 文件。函数还会把导出报告保存为 dataset.json 并返回，
# 其中记录了合格组数、样本数、最长输入 token 数和跳过的原因。
def export_dataset(dataset, destination, prompt, processor, b1_hash):
    import pyarrow as pa
    import pyarrow.parquet as pq

    seen_ids, seen_groups = set(), set()
    audit = {"b1_binding_sha256": b1_hash, "splits": {}, "files": {}, "rejected": []}
    with new_directory(destination) as stage:       #as stage 接到的就是函数内部 yield stage 交出来的那个临时目录路径。
        for split in ("train", "validation"):
            manifest = dataset / "splits" / f"{split}.jsonl"        #manifest 保存的是当前这份样本清单的文件路径。
            #处理训练集时，`manifest` 指向 dataset/splits/train.jsonl。
            #处理验证集时，`manifest` 指向 dataset/splits/validation.jsonl。

            groups = defaultdict(list)
            rows = read_jsonl(manifest, split)
            for index, row in enumerate(rows):
                if row["split"] != split or row["sample_id"] in seen_ids:
                    raise ValueError(f"Split or sample ID conflict: {row['sample_id']}")
                seen_ids.add(row["sample_id"])
                groups[row["counterfactual_group"]].append((index, row))
            if seen_groups.intersection(groups):
                #当前数据集里的组 ID，有没有在之前的数据集里出现过？ 这里用它检查训练集和验证集是否包含同一个反事实组。
                raise ValueError("Counterfactual group crosses train/validation boundary")
            seen_groups.update(groups)

            # Hash ordering supplies a deterministic smoke subset across the mixed task pool.
            ordered = sorted(groups, key=lambda group: sha256(group.encode()).hexdigest())
            #把 groups 中的所有组 ID 按各自的 SHA-256 哈希值排序，得到一个列表 ordered。列表里装的仍然是组 ID，哈希值只用来决定先后顺序

            print(f"{split}: preparing {len(rows)} rows in {len(ordered)} groups", flush=True)
            smoke_limit = 40 if split == "train" else 8     #	小规模测试集最多收多少个合格组
            full_path = stage / f"{split}.parquet"      #当前 split 全量文件的写入路径，包含所有合格组
            small_path = stage / f"smoke_{split}.parquet"       #当前 split 小规模测试文件的写入路径，包含按 ordered 顺序最先通过的若干组
            accepted = maximum = 0      #accepted当前 split 到目前为止成功写入的组数
            #maximum	已写入样本中，单条图文输入最长有多少个 token

            with ExitStack() as stack:
            #后面打开的两个文件写入器，都交给 stack 管。离开这个 with 块时，`stack` 会自动关闭它们。
            #执行这行时，`stack` 还是空的。直到遇到第一个合格组，程序才用这一组的 table.schema（表的列名和数据类型）创建两个 Parquet 写入器：

                for group_index, group in enumerate(ordered, 1):
                    if group_index == 1 or group_index % 100 == 0:
                        print(f"{split}: checking group {group_index}/{len(ordered)}, "
                              f"accepted {accepted} groups", flush=True)
                    members = groups[group]
                    variants = {row["variant"]: row for _, row in members}
                    if len(members) != 3 or set(variants) != {"original", "relevant", "irrelevant"}:
                        raise ValueError(f"Invalid variant set in {group}")
                    if any(variants[v]["parent_sample_id"] != variants["original"]["sample_id"]
                           for v in ("relevant", "irrelevant")):
                        raise ValueError(f"Invalid parent sample in {group}")
                    try:
                        #encode_sample(...)，就得到一条训练记录
                        encoded = [encode_sample(row, manifest, prompt, processor, i) for i, row in members]
                    except (OSError, ValueError) as exc:
                        audit["rejected"].append({"split": split, "group": group, "reason": str(exc)})
                        continue
                    table = pa.Table.from_pylist(encoded)
                    #把 encoded 里的 3 个样本字典转成一张 PyArrow 表。每个字典对应一行，字典的键（如 prompt、`images`、`extra_info`）对应列名。

                    if not accepted:
                        #table.schema 描述表有哪些列，以及每列的数据类型。此时第一组合格样本已经转成了表，可以直接用它的结构创建文件。
                        #full_path 指定写到哪个文件。
                        #pq.ParquetWriter(full_path, table.schema) 用这个路径和表结构创建写入器。`stack.enter_context(...)`
                        # 负责在 with 块结束时关闭它，返回的写入器赋给 full
                        #这一行创建写入器，后面的 full.write_table(table) 才把当前组的数据写进去。
                        full = stack.enter_context(pq.ParquetWriter(full_path, table.schema))
                        small = stack.enter_context(pq.ParquetWriter(small_path, table.schema))
                    full.write_table(table)
                    if accepted < smoke_limit:
                        small.write_table(table)
                    accepted += 1
                    maximum = max(maximum, *(r["extra_info"]["prompt_tokens"] for r in encoded))
            if not accepted:
                raise ValueError(f"All {split} groups rejected: {audit['rejected'][:3]}")
            for path, n in [(full_path, accepted), (small_path, min(accepted, smoke_limit))]:
                if pq.ParquetFile(path).metadata.num_rows != n * 3:
                    #metadata.num_rows 读取文件实际写入的行数。因为每组有 3 条样本，每条占一行，所以预期行数是 n * 3
                    raise ValueError("Incomplete parquet write")
                audit["files"][path.name] = sha256_file(path)
                #计算当前文件的 SHA-256 摘要。`path.name` 取文件名，所以检查训练集全量文件时，这一行相当于把摘要存进
                # audit["files"]["train.parquet"]，方便以后核对文件内容是否发生变化。

            audit["splits"][split] = dict(source_sha256=sha256_file(manifest), source_rows=len(rows),
                                          accepted_groups=accepted, rows=accepted*3, max_prompt_tokens=maximum)
            print(f"{split}: wrote {accepted*3} rows, rejected {len(ordered)-accepted} groups", flush=True)
        save_json(stage / "dataset.json", audit)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--b1", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoProcessor
    b1 = verify_b1(args.b1)
    processor = AutoProcessor.from_pretrained(args.b1, local_files_only=True)

    #`b1["prompt"]` 可以理解为整套提示词配置
    report = export_dataset(args.dataset, args.output, b1["prompt"], processor, sha256_file(args.b1 / "stage7_b1.json"))
    print(json.dumps(report["splits"], indent=2), f"Rejected groups: {len(report['rejected'])}")
    print(f"Prepared dataset: {args.output}", flush=True)


if __name__ == "__main__":
    main()
