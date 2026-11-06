"""Read-only experiment collection, Chinese analysis, and split download archives.

Standard library only. Does not run inference, change checkpoints, source shell
files, read credentials, or replace any experiment report.
"""

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import tarfile
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATH_KEYS = ("TRAIN_DIR", "SMOKE_DIR", "PROTOCOL", "B0_DIR", "B1_DIR", "COMPARE_DIR",
             "VAL_DIR", "CKPT_VAL_DIR", "SFT_DATA")
CODE_DIRS = ("scripts", "training", "evaluation", "data_engine", "rewards", "configs", "tests", "docs", "reports", "assets")
WEIGHTS = {".pt", ".pth", ".safetensors", ".bin"}
OMIT_DIRS = {".git", ".cache", "__pycache__", ".venv", "venv", "secrets", ".secrets", ".swanlab"}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def get(obj, *keys, default=None):
    for key in keys:
        if not isinstance(obj, dict) or key not in obj:
            return default
        obj = obj[key]
    return obj


def pct(value):
    return f"{value:.2%}" if isinstance(value, (int, float)) and not isinstance(value, bool) else "缺失"


def num(value):
    return f"{value:.6g}" if isinstance(value, (int, float)) and not isinstance(value, bool) else str(value if value is not None else "缺失")


def cell(value):
    return str(value if value is not None else "缺失").replace("|", "\\|").replace("\n", " ")


def read_json(path, warnings, required=True):
    if path is None:
        return {}
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        if required:
            warnings.append(f"无法读取 {path}: {exc}")
        return {}


def read_rows(path, warnings):
    if path is None or not Path(path).is_file():
        warnings.append(f"缺少逐样本记录：{path}")
        return []
    try:
        return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError) as exc:
        warnings.append(f"无法读取逐样本记录 {path}: {exc}")
        return []


def resolve_paths(root, environ, warnings):
    paths = {}
    for key in PATH_KEYS:
        raw = environ.get(key)
        if not raw:
            warnings.append(f"环境变量 {key} 未设置；请先 source outputs/stage5_round1_session.env")
            continue
        path = Path(raw).expanduser()
        path = (path if path.is_absolute() else root / path).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"{key} 位于项目目录外，无法按项目结构归档：{path}")
        paths[key] = path
        if not path.exists():
            warnings.append(f"{key} 指向不存在的路径：{path}")
    return paths


def safe_file(path, root):
    rel = path.relative_to(root)
    if path.is_symlink() or not path.is_file() or any(p in OMIT_DIRS for p in rel.parts):
        return False
    name = path.name.lower()
    return not (name == ".env" or name.startswith(".env.") or name.endswith((".env", ".pem", ".key", ".p12", ".pfx", ".pyc"))
                or name in {"credentials.json", "service-account.json", "service-account.jsonl", "wandb-settings"})


def collect(root, paths, warnings):
    selected = set()
    directories = []
    for key, path in paths.items():
        directories.append(path.parent if key == "PROTOCOL" else path)
        if key in ("TRAIN_DIR", "SMOKE_DIR"):
            directories.extend(path.parent.glob(path.name + "*.log"))
    # All historical smoke/retry directories and their terminal logs are evidence.
    directories.extend((root / "outputs").glob("qwen3vl4b_sft*"))
    directories.extend((root / "outputs").glob("stage5*"))
    directories.extend(root / name for name in CODE_DIRS)
    directories.extend(root.glob("requirements*.txt"))
    directories.extend(root / name for name in ("README.md", "CHANGELOG.md", "pyproject.toml", ".gitignore", ".gitattributes"))
    if "SFT_DATA" in paths:
        card = read_json(paths["SFT_DATA"] / "sft_data.json", warnings)
        if card.get("dataset"):
            dataset = (paths["SFT_DATA"] / card["dataset"]).resolve()
            if not dataset.is_relative_to(root):
                raise ValueError("SFT 数据源位于项目目录外")
            directories.append(dataset)
    for entry in directories:
        if entry.is_symlink():
            warnings.append(f"未打包符号链接，需单独确认：{entry}")
            continue
        if entry.is_dir():
            for current, dirs, files in os.walk(entry, followlinks=False):
                base = Path(current)
                dirs[:] = [d for d in dirs if d not in OMIT_DIRS and not (base / d).is_symlink()]
                for name in files:
                    path = base / name
                    if path.is_symlink():
                        warnings.append(f"未打包符号链接：{path}")
                    elif safe_file(path, root):
                        selected.add(path)
        elif safe_file(entry, root):
            selected.add(entry)
    result = []
    for path in sorted(selected):
        relative = path.relative_to(root).as_posix()
        category = "datasets" if relative.startswith("datasets/") else "models" if path.suffix.lower() in WEIGHTS else "reports"
        stat = path.stat()
        result.append({"path": relative, "archive": category, "bytes": stat.st_size,
                       "sha256": digest(path), "mtime_ns": stat.st_mtime_ns})
    return result


def analyze(root, paths, warnings):
    def p(key, name=None):
        path = paths.get(key)
        return path / name if path and name else path
    report_paths = {"training": p("TRAIN_DIR", "run.json"), "trainer_state": p("TRAIN_DIR", "trainer_state.json"),
        "reload": p("TRAIN_DIR", "reload_check.json"), "smoke": p("SMOKE_DIR", "run.json"),
        "b0": p("B0_DIR", "report/metrics.json"), "b1": p("B1_DIR", "report/metrics.json"),
        "comparison": p("COMPARE_DIR", "comparison.json"), "budget": p("VAL_DIR", "report/metrics.json"),
        "checkpoint": p("CKPT_VAL_DIR", "report/metrics.json"), "protocol": p("PROTOCOL"),
        "data": p("SFT_DATA", "sft_data.json")}
    reports = {name: read_json(path, warnings) for name, path in report_paths.items()}
    if "TRAIN_DIR" in paths:
        final_step = reports["training"].get("global_step")
        needed = ["final_adapter/adapter_model.safetensors", "final_adapter/adapter_config.json",
                  "final_adapter/model_provenance.json", "training_binding.json", "config.json",
                  "gradient_audit.json", "parameter_scope.json", "length_audit.json", "requirements-lock.txt", "metrics.jsonl"]
        for step in sorted({100, final_step} - {None}):
            needed += [f"checkpoint-{step}/{name}" for name in ("adapter_model.safetensors", "adapter_config.json",
                        "model_provenance.json", "trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth")]
        for name in needed:
            if not (paths["TRAIN_DIR"] / name).is_file():
                warnings.append(f"训练归档所需文件缺失：{paths['TRAIN_DIR'] / name}")
    checks = []
    def check_hash(label, expected, path):
        actual = digest(path) if path and path.is_file() else None
        passed = bool(expected and actual and expected == actual)
        checks.append({"check": label, "passed": passed, "expected": expected, "actual": actual})
        if not passed:
            warnings.append(f"来源摘要检查未通过或缺少记录：{label}")
    comp = reports["comparison"]
    check_hash("compare -> training run", comp.get("training_run_sha256"), report_paths["training"])
    check_hash("compare -> protocol", comp.get("protocol_sha256"), report_paths["protocol"])
    for i, name in enumerate(("b0", "b1")):
        values = comp.get("report_hashes", [])
        check_hash(f"compare -> {name} report", values[i] if len(values) > i else None, report_paths[name])
    for key, name in (("VAL_DIR", "budget"), ("CKPT_VAL_DIR", "checkpoint")):
        check_hash(f"{name} report -> binding", reports[name].get("binding_sha256"), p(key, "binding.json"))
        binding = read_json(p(key, "binding.json"), warnings)
        for filename, expected in binding.get("files", {}).items():
            if key in paths:
                check_hash(f"{name} frozen file: {filename}", expected, paths[key] / filename)
    # Verify actual final weights against the B1 model snapshot, without importing ML libraries.
    for filename, expected in get(reports["b1"], "model_identity", "adapter", "files", default={}).items():
        if "TRAIN_DIR" in paths:
            check_hash(f"B1 adapter: {filename}", expected, paths["TRAIN_DIR"] / "final_adapter" / filename)
    for filename, expected in get(reports["training"], "binding", "source_hashes", default={}).items():
        current = (root / filename).resolve()
        if current.is_relative_to(root):
            check_hash(f"training source: {filename}", expected, current)
        else:
            warnings.append(f"训练来源路径超出项目，未读取：{filename}")
    histories = []
    for directory in sorted((root / "outputs").glob("qwen3vl4b_sft*")):
        if directory.is_dir():
            run = read_json(directory / "run.json", warnings, required=False)
            reload = read_json(directory / "reload_check.json", warnings, required=False)
            histories.append({"directory": str(directory), "status": run.get("status", "无 run.json；可能启动早期失败"),
                "global_step": run.get("global_step"), "failure": run.get("failure"),
                "reload_check": reload, "attempt_history_count": len(run.get("attempt_history", []))})
    b1_rows = read_rows(p("B1_DIR", "report/image.records.jsonl"), warnings)
    truncated = [r for r in b1_rows if get(r, "inference_record", "metrics", "truncated") is True]
    val_cases = read_rows(p("VAL_DIR", "report/cases.jsonl"), warnings)
    val_cases = [r for r in val_cases if get(r, "256", "metrics", "truncated") is True]
    train_counts = Counter()
    if "SFT_DATA" in paths:
        for row in read_rows(paths["SFT_DATA"] / "train.jsonl", warnings):
            train_counts[(str(row.get("task_family")), str(row.get("difficulty")), str(row.get("variant")))] += 1
    return {"reports": reports, "report_paths": {k: str(v) if v else None for k, v in report_paths.items()},
        "integrity_checks": checks, "run_history": histories,
        "test_truncated_records": truncated, "test_scored_record_count": len(b1_rows),
        "test_successful_record_count": sum(x.get("status") == "ok" for x in b1_rows),
        "validation_truncated_cases": val_cases,
        "training_coverage": [{"task_family": k[0], "difficulty": k[1], "variant": k[2], "records": v}
                              for k, v in sorted(train_counts.items())]}


def render(data, paths, warnings, generated):
    r = data["reports"]
    run, comparison, budget, checkpoint = (r[k] for k in ("training", "comparison", "budget", "checkpoint"))
    config = run.get("effective_config", {})
    lines = ["# 第一轮 LoRA 全流程归档与分析", "", f"生成时间：{generated}（UTC+08:00）", "",
        "本报告读取云端原始 JSON/JSONL 自动生成，不运行模型、不改验收阈值。数值来源见路径表；"
        "成因分析区分观察事实与待验证假设。缺失文件和来源不一致会列出，不能据此补造通过结论。", "",
        "## 1. 当前结论", "",
        f"- 正式训练状态：{run.get('status', '缺失')}；global_step：{run.get('global_step', '缺失')}。",
        f"- 阶段五自动验收：{comparison.get('stage5_complete', '缺失')}。",
        f"- 未通过项目：{', '.join(k for k, v in comparison.get('gates', {}).items() if v is False) or '无已记录失败项（仍需确认文件完整）'}。",
        "- 本轮工作选择：保留原 final_adapter，生成预算维持 256；checkpoint-100 和 512-token 结果作为诊断记录。"
        "这是当前实验决策，不代表统计上已经证明 final 全面优于 checkpoint-100。",
        "- 测试集验收与 validation 诊断相互独立；validation 截断率达标不能覆盖测试集未通过结果。", "",
        "## 2. 产物与来源路径", "", "| 名称 | 云端路径 |", "|---|---|"]
    lines += [f"| {key} | `{cell(path)}` |" for key, path in paths.items()]
    lines += ["", "### 报告来源一致性", "", "| 检查 | 结果 |", "|---|---|"]
    lines += [f"| {c['check']} | {'通过' if c['passed'] else '缺失或不一致'} |" for c in data["integrity_checks"]]
    lines += ["", "## 3. 训练配置、数据和工程验收", "",
        f"- 模型：{get(config, 'model', 'name_or_path', default='缺失')}；revision：{get(config, 'model', 'revision', default='缺失')}。",
        f"- dtype：{get(config, 'model', 'dtype', default='缺失')}；attention：{get(config, 'model', 'attn_implementation', default='缺失')}。",
        f"- LoRA：`{json.dumps(config.get('lora', {}), ensure_ascii=False)}`。",
        f"- 训练配置：`{json.dumps(config.get('training', {}), ensure_ascii=False)}`。",
        f"- 长度检查后样本数：`{json.dumps(run.get('counts_after_length_check', {}), ensure_ascii=False)}`。",
        f"- 数据卡规模：`{json.dumps(r['data'].get('counts', {}), ensure_ascii=False)}`。",
        f"- 参数有更新：{run.get('parameters_updated', '缺失')}；最终重载：`{json.dumps(r['reload'], ensure_ascii=False)}`。",
        f"- smoke 状态：{r['smoke'].get('status', '缺失')}；续训来源：{r['smoke'].get('resume_from_checkpoint', '缺失')}。",
        f"- 正式训练本次记录耗时：{num(run.get('wall_seconds'))} 秒；GPU 小时：{num(run.get('allocated_gpu_hours'))}。",
        "- 上述耗时不代表整个项目账单。下载、失败尝试、B0 历史推理和后续评测需分别计算；复用的 B0/final 预测不能重复计费。", "",
        "### 训练曲线", "", f"初始 validation loss：{num(get(run, 'initial_validation', 'eval_loss'))}；"
        f"最终 validation loss：{num(get(run, 'final_validation', 'eval_loss'))}。", "",
        "| step | validation loss |", "|---:|---:|"]
    history = r["trainer_state"].get("log_history", [])
    lines += [f"| {v.get('step')} | {num(v['eval_loss'])} |" for v in history if "eval_loss" in v]
    lines += ["", "末 10 条训练记录：", "", "| step | train loss | learning rate |", "|---:|---:|---:|"]
    lines += [f"| {v.get('step')} | {num(v.get('loss'))} | {num(v.get('learning_rate'))} |" for v in [x for x in history if "loss" in x][-10:]]
    lines += ["", "解释：本轮已观察到 loss 大幅下降，末期变化较小；学习率同时接近零，"
        "因此不能把末期变平单独解释为继续训练必然无效。token loss 以标准前文为条件计算，"
        "自由生成会使用自己先前的输出；低 loss 不保证错误证据后仍能正确收尾，也不直接证明数据泄漏或过拟合。", "",
        "## 4. B0 与 B1 正式测试", "",
        "主准确率、格式率、证据 F1 按 original 原题统计；截断率按各条件全部变体的成功推理统计。", "",
        "| 模型 | 条件 | 原题准确率 | 原题格式率 | 原题证据 F1 | 截断率 |", "|---|---|---:|---:|---:|---:|"]
    for model in ("b0", "b1"):
        for condition in ("image", "text_only", "random_image"):
            obj = get(r[model], "conditions", condition, default={}) or {}
            lines.append(f"| {model.upper()} | {condition} | {pct(get(obj, 'originals', 'accuracy', 'exact_match'))} | "
                         f"{pct(get(obj, 'originals', 'accuracy', 'format_valid_rate'))} | {num(get(obj, 'originals', 'evidence', 'evidence_f1'))} | "
                         f"{pct(get(obj, 'efficiency', 'truncation_rate'))} |")
    lines += ["", "| 测试范围 | B1−B0 原题准确率差 | 95% 成对区间 |", "|---|---:|---|"]
    for split, ci in comparison.get("b1_minus_b0_original_accuracy_ci95", {}).items():
        lines.append(f"| {split} | {pct(ci.get('estimate'))} | [{pct(ci.get('low'))}, {pct(ci.get('high'))}] |")
    lines += ["", "区间跨 0 时不能断言稳定提升或退化。难度源外结果需单独保留，不应被总体均值掩盖。"
        "无图条件截断增加也是实际负面现象；正常图与无图差值不能单独证明推理忠实性。", "",
        "### 正常图任务与难度切片", "", "| 模型 | 切片 | 原题数量 | 原题准确率 | 原题证据 F1 |",
        "|---|---|---:|---:|---:|"]
    for model in ("b0", "b1"):
        image = get(r[model], "conditions", "image", default={}) or {}
        for dimension in ("task_family", "difficulty"):
            for name, value in image.get("by_" + dimension, {}).items():
                lines.append(f"| {model.upper()} | {dimension}={cell(name)} | {get(value, 'originals', 'accuracy', 'count', default='缺失')} | "
                             f"{pct(get(value, 'originals', 'accuracy', 'exact_match'))} | {num(get(value, 'originals', 'evidence', 'evidence_f1'))} |")
    lines += ["", "### 视觉依赖与反事实指标", ""]
    for model in ("b0", "b1"):
        lines += [f"{model.upper()} 正常图−对照的成对差异：", "", "```json",
                  json.dumps(r[model].get("visual_dependence", {}), ensure_ascii=False, indent=2), "```", "",
                  f"{model.upper()} 正常图反事实指标（组内相关性由原评测口径处理）：", "", "```json",
                  json.dumps(get(r[model], "conditions", "image", "counterfactual", default={}), ensure_ascii=False, indent=2), "```", ""]
    lines += [
        "### 预先固定的验收门槛", "", f"`{json.dumps(comparison.get('thresholds', {}), ensure_ascii=False)}`", "",
        "| Gate | 结果 |", "|---|---|"]
    lines += [f"| {key} | {value} |" for key, value in comparison.get("gates", {}).items()]
    lines += ["", "### B0 复用说明", "",
        "本轮 B0 是历史预测的核验与重新评分，不是新推理。完整旧预测、旧协议和人工核验来源随 B0/source/ 归档；"
        "reuse.json 记录旧/新协议及原文件摘要。不能只复制准确率数字或手工改 hash 来复用。"
        f"本轮 B0 报告记录人工核验数：{get(r['b0'], 'manual_review', 'reviewed', default='缺失')}。", "",
        "## 5. 正式测试的截断分布", ""]
    trunc = data["test_truncated_records"]
    lines += [f"逐样本记录中共识别 {len(trunc)} 条 B1 正常图截断（记录缺失时不能视为零截断）。"]
    threshold = get(comparison, "thresholds", "max_truncation_rate")
    if isinstance(threshold, (float, int)) and data["test_successful_record_count"]:
        count = data["test_successful_record_count"]
        lines += [f"实际成功预测数：{count}；预定容限：{pct(threshold)}，对应最多 {int(threshold * count)} 条截断。"
                  "需同时确认 all_conditions_complete，不能删去失败样本后重新定义分母。"]
    for key in ("split", "task_family", "difficulty", "variant"):
        lines.append(f"- 按 {key}：`{json.dumps(dict(Counter(str(x.get(key)) for x in trunc)), ensure_ascii=False)}`。")
    lines += ["", "| 样本 | split | 任务 | 难度 | 变体 |", "|---|---|---|---:|---|"]
    lines += [f"| {cell(x.get('sample_id'))} | {cell(x.get('split'))} | {cell(x.get('task_family'))} | {cell(x.get('difficulty'))} | {cell(x.get('variant'))} |" for x in trunc]
    lines += ["", "## 6. validation：256 与 512 token", "",
        f"样本规模：`{json.dumps(budget.get('counts', {}), ensure_ascii=False)}`。", "",
        "| 预算 | 原题准确率 | 原题格式率 | 原题证据 F1 | 全变体截断率 | 截断数 | 平均输出 token |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for name, obj in budget.get("budgets", {}).items():
        lines.append(f"| {name} | {pct(get(obj, 'originals', 'exact_match'))} | {pct(get(obj, 'originals', 'format_valid_rate'))} | "
                     f"{num(get(obj, 'evidence', 'evidence_f1'))} | {pct(obj.get('truncation_rate'))} | {obj.get('truncated_count')} | {num(obj.get('mean_output_tokens'))} |")
    no_budget_fix = (get(budget, "transitions", "truncated_at_256", default=0) > 0 and
                     get(budget, "transitions", "finished_at_512") == 0)
    lines += ["", f"截断转移统计：`{json.dumps(budget.get('transitions', {}), ensure_ascii=False)}`。",
        ("本次已观察到增加预算没有修复原先截断案例，故不支持仅靠提高上限解决本轮问题；"
         "这不等于证明所有其他数据或任务都不需要更长输出。") if no_budget_fix else
        "本地报告未满足‘原截断在 512 下一个也未结束’的判断条件，请核对上表与缺失警告，不自动套用该结论。", "",
        "### validation 失败案例（原始回答，供人工复核）", ""]
    for case in data["validation_truncated_cases"]:
        lines += [f"#### {case.get('sample_id')}", "", f"- 任务：{case.get('task_family')}；难度：{case.get('difficulty')}。",
            f"- 问题：{case.get('question')}", f"- 标准答案：{case.get('gold_answer')}；标准证据：{case.get('gold_evidence')}。", "",
            "512-token 原始输出：", "", "````text", str(get(case, "512", "response", default="缺失")), "````", ""]
    lines += ["## 7. validation：checkpoint-100 与 final", "",
        "final 的 256-token 预测按原始字节复用；只对 checkpoint-100 新增推理。", "",
        "| 模型 | 原题准确率 | 原题格式率 | 原题证据 F1 | 全变体截断率 | 截断数 |",
        "|---|---:|---:|---:|---:|---:|"]
    for name, obj in checkpoint.get("models", {}).items():
        lines.append(f"| {name} | {pct(get(obj, 'originals', 'exact_match'))} | {pct(get(obj, 'originals', 'format_valid_rate'))} | "
                     f"{num(get(obj, 'evidence', 'evidence_f1'))} | {pct(obj.get('truncation_rate'))} | {obj.get('truncated_count')} |")
    ci = checkpoint.get("checkpoint100_minus_final_original_accuracy_ci95", {})
    lines += ["", f"checkpoint-100−final 原题准确率差：{pct(ci.get('estimate'))}；95% 区间：[{pct(ci.get('low'))}, {pct(ci.get('high'))}]。",
        f"逐题转移：`{json.dumps(checkpoint.get('changes', {}), ensure_ascii=False)}`。",
        "解释：少一条截断不等于整体更好，截断结束也不保证答对。现有结果不足以把 checkpoint-100 认定为更优候选；"
        "保留预先指定的 final，不继续遍历 checkpoint 来追逐测试分数。", "",
        "## 8. 现象与成因：事实、假设和边界", "",
        "### 已观察到的事实", "",
        "- 会话中查看的失败输出包含连续续写对象编号，以及选择错误证据后反复计算的两类行为；上方保留完整 validation 回答供复核。",
        "- 对应 validation 标准目标为有限证据列表和有限步计算，没有要求持续枚举编号或循环分析。",
        "- 训练数据并非完全缺少同类任务；实际任务/难度/变体覆盖已写入 summary.json 的 training_coverage。",
        "- 生成预算对照与 checkpoint 对照未提供足够依据替换当前 final/256 的选择。", "",
        "### 待验证的成因假设（不是已定位的代码故障）", "",
        "1. 模型在某些图像上选错或漏掉证据，随后沿自己的错误前文继续生成；标准前文下的低 loss 无法保证这类轨迹稳定。",
        "2. 编号列表的续写模式可能压过视觉约束；需要在 train 内检查同类自由生成，而非把 validation 失败样本加入训练。",
        "3. 图像读取、对象绑定或干扰对象排除能力可能仍有限；仅凭日志不能归因于分辨率、视觉模块冻结或 LoRA rank。",
        "4. 正确终止行为对少数错误轨迹不够稳健。多数样本能结束且停止 token 有记录，不能直接认定全局 EOS 配置错误。",
        "5. 不能仅凭这几例认定过拟合、训练不足或数据泄漏；需要独立证据，避免用单一 loss 或截断数解释一切。", "",
        "### 已检查、但不采用的直接做法", "",
        "- 单纯把预算从 256 加到 512：本次没有修复对应失败，不继续据此重跑全部正式测试。",
        "- 回退 checkpoint-100：存在准确率与截断的权衡，未显示稳定总体优势。",
        "- 直接改门槛、删失败样本或拿 validation 达标覆盖 test：会改变原验收口径，不采用。",
        "- 未经验证直接增加 epoch 或修改旧 resume 配置：不能保证解决循环，还会破坏原训练绑定；新实验必须独立记录。", "",
        "## 9. 下一步操作与决策顺序", "",
        "1. 下载本次归档全部报告、adapter/checkpoint 和必要数据；核验 SHA256，保留第一轮所有原始结果。",
        "2. 第一轮固定为 final_adapter + 256 token 的对照；保留阶段五未通过的原报告。",
        "3. 如开展第二轮，先在 train 切分内按任务、难度、反事实变体做错误挖掘，定位虚假 ID、漏证据和重复推理。"
        "不要把 validation/test 的题目、答案或模型输出当作训练样本。",
        "4. 将纠错方案作为待验证实验：用程序可验证、短且完整的正向目标，保留其他任务混合覆盖。"
        "不要把错误循环回答直接当 SFT 正标签；记录新增数据来源与去重/切分检查。",
        "5. 预先规定第二轮改变的因素、训练预算、验证指标和停止条件；当前尚未验证某个学习率、epoch 或数据配比最佳。",
        "6. 先 smoke、保存重载与续训验证，再正式训练；使用完整 validation 的生成准确率、证据、格式、截断和成对案例判断。",
        "7. 候选固定后再按原协议进行正式测试。若推理条件完全不变，核验后可继续复用 B0；"
        "若改提示词、生成预算或图像预处理，需另立可追踪协议并让 B0/B1 条件一致。",
        "8. 已多次分析的测试集应标注为已被查看；后续若据其诊断调整方法，尽可能另备未触碰的确认集，不能把反复筛选后的成绩当独立验证。",
        "9. 在既定 gate 和人工审查都完成前，不把阶段五标记通过，也不据此宣布可以进入 RL。", "",
        "## 10. 工程排障历史与运行记录", "",
        "以下排障脉络来自本次会话；当前云端可用的 run/日志另行归档。历史错误已经修复，不表示当前仍在报错：", "",
        "- pip/Hugging Face 下载缓慢：先解决下载与缓存，后续训练使用已下载的固定 revision。",
        "- SwanLab 0.8 与新版项目不兼容：升级到 0.9.0。",
        "- 缺少 Hugging Face Datasets，导入仓库同名目录后出现 Dataset 属性错误：补齐显式依赖。",
        "- 旧 smoke 重载 logits 最大误差曾为 0.625：修正比较两侧混合精度包装差异，保持原容差，并新增 adapter 字节摘要检查。",
        "- 输出目录已存在：保留历史，启动失败重试用新目录；真实续训使用完整 checkpoint。",
        "- 正式训练早期静默：全量多模态长度检查发生在模型加载/训练日志之前。",
        "- 旧 B0 报告身份字段/协议绑定不兼容：核验原始预测后复用并重新评分，没有把旧基线作废。", "",
        "### 云端现存历史目录", "", "| 目录 | 状态 | step | 失败记录 | 重载 |", "|---|---|---:|---|---|"]
    for h in data["run_history"]:
        lines.append(f"| {cell(h['directory'])} | {cell(h['status'])} | {cell(h['global_step'])} | {cell(h['failure'])} | {cell(h['reload_check'])} |")
    lines += ["", "## 11. 完整性与限制", "",
        "- 本文是规则化的实验整理与分析，不会自动验证每张图片的可读性，也不会伪造人工审查。",
        "- 未出现在日志或报告中的事实不补造；所有因果假设仍需实验。历史截图数值不会覆盖磁盘实测报告。",
        "- 归档保留云端绝对路径；在本地新目录解压后可查看报告，但直接续跑前仍需恢复相同目录布局或走受验证的迁移流程。",
        "- 基础模型缓存和账号凭证不在默认归档内；固定 base revision 需另行缓存或下载。源码快照是导出时状态，训练时状态由 binding/source_hashes 记录。", ""]
    lines += [f"- 警告：{cell(w)}" for w in dict.fromkeys(warnings)] or ["- 未发现已检查项目的缺失或摘要不一致。"]
    return "\n".join(lines) + "\n"


def export(root, environ, output, archives=True):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"归档输出目录已存在，请使用新目录：{output}")
    warnings = []
    paths = resolve_paths(root, environ, warnings)
    if not paths.get("TRAIN_DIR"):
        raise ValueError("请先 source outputs/stage5_round1_session.env，至少需要 TRAIN_DIR")
    if output.is_relative_to(root) and output.relative_to(root).parts[0] in {*CODE_DIRS, "outputs", "results", "datasets"}:
        raise ValueError("归档目录请放在 exports/ 下，避免与被收集的实验目录嵌套")
    print("[1/4] 读取报告与来源摘要...", flush=True)
    analysis = analyze(root, paths, warnings)
    git_info = {}
    for name, args in (("commit", ["rev-parse", "HEAD"]), ("status", ["status", "--short"])):
        try:
            result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True,
                                    encoding="utf-8", errors="replace", timeout=15, check=False)
            git_info[name] = result.stdout.strip() if result.returncode == 0 else "Git 信息不可用"
        except (OSError, subprocess.TimeoutExpired):
            git_info[name] = "Git 信息不可用"
    analysis["export_git_snapshot"] = git_info
    print("[2/4] 生成逐文件下载清单与 SHA256（含 checkpoint）...", flush=True)
    inventory = collect(root, paths, warnings)
    totals = {name: sum(x["bytes"] for x in inventory if x["archive"] == name) for name in ("reports", "models", "datasets")}
    output.mkdir(parents=True)
    generated = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    analysis["generated_at"] = generated
    analysis["warnings"] = list(dict.fromkeys(warnings))
    write_json(output / "summary.json", analysis)
    write_json(output / "inventory.json", {"project_root": str(root), "generated_at": generated, "totals_bytes": totals,
        "files": inventory, "warnings": analysis["warnings"],
        "excluded": ["HF base-model cache", "credentials/.env/API keys", ".git", "Python environments and caches"]})
    summary = render(analysis, paths, warnings, generated)
    (output / "ROUND1_SUMMARY.md").write_text(summary, encoding="utf-8")
    # A whitelist replaces copying arbitrary shell files, which may contain tokens.
    restore = ["# Generated path variables only; no account credentials. Run from the project root."]
    restore += [f"export {key}={shlex.quote(path.relative_to(root).as_posix())}" for key, path in paths.items()]
    revision = get(analysis, "reports", "training", "effective_config", "model", "revision")
    if isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision):
        restore.append(f"export REVISION={revision}")
    restore += ["export CUDA_VISIBLE_DEVICES=0", "export TOKENIZERS_PARALLELISM=false", "export HF_HUB_OFFLINE=1"]
    (output / "restore_paths.sh").write_text("\n".join(restore) + "\n", encoding="utf-8")
    download = ["# 下载与恢复说明", "", "下载本输出目录中的全部顶层文件。三个包保留同一个 qwen3-vl-posttrain/ 相对目录结构。", "",
        "| 包 | 内容 | 打包前大小 MiB |", "|---|---|---:|",
        f"| round1_reports_and_code.tar.gz | 所有选中实验目录中的报告、原始预测、日志、配置、processor 文件、源码及历史失败记录 | {totals['reports']/2**20:.1f} |",
        f"| round1_adapters_and_checkpoints.tar | 所有选中目录中的 adapter 权重、optimizer、scheduler、RNG 等二进制文件 | {totals['models']/2**20:.1f} |",
        f"| round1_datasets.tar.gz | 实际训练 SFT 发布及其源数据发布（图片、真值、切分等） | {totals['datasets']/2**20:.1f} |", "",
        "checkpoint 的 JSON/processor 文件在第一个包，权重及优化器状态在第二个包。必须解压到同一个新目录，才组成完整 checkpoint。", "",
        "```bash", "sha256sum -c SHA256SUMS", "mkdir -p round1_snapshot",
        "tar -xzf round1_reports_and_code.tar.gz -C round1_snapshot",
        "tar -xf round1_adapters_and_checkpoints.tar -C round1_snapshot",
        "tar -xzf round1_datasets.tar.gz -C round1_snapshot", "```", "",
        "Windows 可用 7-Zip 解压到同一个独立备份目录；不要直接覆盖正在开发的本地仓库。",
        "inventory.json 列出每个原始文件的相对路径、大小和 SHA256。restore_paths.sh 仅包含路径及非敏感开关，替代直接复制可能含密钥的 session.env。",
        "基础模型 Qwen3-VL-4B-Instruct 的固定 revision 见总结；本包不含 HF 缓存。若需要完全离线恢复，另行保存该快照及其实际权重文件，不能只复制失效的符号链接。",
        "SwanLab 日志属于本轮项目记录；不包含账号登录凭证或环境变量中的 API key。分享归档前仍应按自己的数据权限审阅原始日志。",
        "原始报告中的云端绝对路径不会被改写，完整备份不等于任意目录下无需调整就能续训。"]
    (output / "README_DOWNLOAD.md").write_text("\n".join(download) + "\n", encoding="utf-8")
    archive_info = []
    if archives:
        if shutil.disk_usage(output).free < sum(totals.values()) + 10 * 2**20:
            raise OSError(f"已生成总结与清单，但剩余空间不足以保守估计完整打包；需要约 {sum(totals.values())/2**30:.2f} GiB 额外空间")
        names = {"reports": ("round1_reports_and_code.tar.gz", "w:gz"),
                 "models": ("round1_adapters_and_checkpoints.tar", "w"),
                 "datasets": ("round1_datasets.tar.gz", "w:gz")}
        for category, (name, mode) in names.items():
            print(f"[3/4] 打包 {name} ...", flush=True)
            path = output / name
            with tarfile.open(path, mode, dereference=False) as tar:
                for row in inventory:
                    if row["archive"] != category:
                        continue
                    source = root / row["path"]
                    stat = source.stat()
                    if stat.st_size != row["bytes"] or stat.st_mtime_ns != row["mtime_ns"] or source.is_symlink():
                        raise ValueError(f"归档期间源文件变化，请在任务停止写入后重新导出：{source}")
                    tar.add(source, arcname="qwen3-vl-posttrain/" + row["path"], recursive=False)
                    after = source.stat()
                    if after.st_size != row["bytes"] or after.st_mtime_ns != row["mtime_ns"]:
                        raise ValueError(f"源文件在读取期间变化，请停止写入后使用新目录重新导出：{source}")
                if category == "reports":
                    for filename in ("ROUND1_SUMMARY.md", "summary.json", "inventory.json", "restore_paths.sh", "README_DOWNLOAD.md"):
                        tar.add(output / filename, arcname="round1_export/" + filename, recursive=False)
            archive_info.append({"filename": name, "bytes": path.stat().st_size, "sha256": digest(path)})
    write_json(output / "archives.json", archive_info)
    checksums = [f"{digest(p)}  {p.name}" for p in sorted(output.iterdir()) if p.is_file() and p.name != "SHA256SUMS"]
    (output / "SHA256SUMS").write_text("\n".join(checksums) + "\n", encoding="utf-8")
    print(f"[4/4] 完成。下载整个目录：{output}", flush=True)
    print(f"详细总结：{output / 'ROUND1_SUMMARY.md'}")
    for item in archive_info:
        print(f"{item['filename']}: {item['bytes']/2**20:.2f} MiB")
    print(f"完整性/缺失警告：{len(analysis['warnings'])}（详见总结末尾）")
    return analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-archives", action="store_true", help="Only create summary/inventory; do not package payloads")
    args = parser.parse_args()
    try:
        export(ROOT, os.environ, args.output_dir, archives=not args.no_archives)
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"error: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
