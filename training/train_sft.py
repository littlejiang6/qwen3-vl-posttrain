"""Single-GPU Qwen3-VL language-only LoRA SFT with auditable supervision."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from evaluation.inference_engine import PROJECT_ROOT, environment_snapshot
from evaluation.stage4_protocol import write_json
from training.sft_data import SFTCollator, SFTEncoder, audit_lengths, load_sft, select_groups
from training.sft_runtime import (check_adapter_reload, gradient_audit, load_processor, load_sft_config, lora_targets,
                                  parameter_scope, require_revision, run_binding, trainable_digest)
from training.sft_logging import SFTMetricsLogger


def train(data_root, output_dir, config, *, dry_run=False, preflight_only=False, resume=None):
    info, data = load_sft(data_root)
    t = config["training"]      #训练配置字典
    data = {split: select_groups(rows, t[f"{split}_max_groups"]) for split, rows in data.items()}
    #data = {
#     "train": [row1, row2, ...],
#     "validation": [row3, row4, ...],
# }
    #每个 row 是一条样本字典，包含 sample_id、`image_path`、`question`、`target`、`counterfactual_group` 等字段


    if dry_run:
        return {"status": "data_check_only", "model_loaded": False, "processor_loaded": False,
                "token_lengths_checked": False, "counts": {k: len(v) for k, v in data.items()},
                "config": config, "acceptance": info["acceptance"]}
    require_revision(config)
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:     #当前训练的分布式进程总数是否为 1
        raise ValueError("Stage 5 initial training supports one CUDA GPU; launch with python, without torchrun")
    root = Path(output_dir).resolve()
    resume_path = Path(resume).resolve() if resume else None
    resume_step = 0
    if resume_path:
        if resume_path.parent != root or not (resume_path / "trainer_state.json").is_file():
            raise ValueError("Resume must name a complete Trainer checkpoint within this output directory")
        for filename in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "model_provenance.json"):
            if not (resume_path / filename).is_file():
                raise ValueError(f"Resume checkpoint is incomplete: {filename}")
        state = json.loads((resume_path / "trainer_state.json").read_text(encoding="utf-8"))
        resume_step = state["global_step"]
        if t["max_steps"] > 0 and state["global_step"] >= t["max_steps"]:
            raise ValueError("Checkpoint already reached max_steps; use an earlier checkpoint for the resume check")
    elif root.exists():
        raise FileExistsError(f"Output already exists; use a new directory or --resume-from-checkpoint: {root}")
    root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()       #记录当前的计时器读数，用来计算后续操作耗时
    metrics = SFTMetricsLogger(root, started, initial_step=resume_step)     #记录器
    trainer = None
    run = {"schema": "stage5-training-v1", "status": "starting", "started_at": datetime.now(timezone.utc).isoformat(),
           "effective_config": config, "resume_from_checkpoint": str(resume_path) if resume_path else None,
           "acceptance": info["acceptance"], "model_effectiveness_verified": False}
    previous = root / "run.json"
    record_attempt = not resume_path    #true代表是新训练，false表示不是
    if resume_path:
        prior = json.loads(previous.read_text(encoding="utf-8"))        #读取之前的 run.json，解析成字典 prior
        run["attempt_history"] = prior.get("attempt_history", []) + [{k: v for k, v in prior.items() if k != "attempt_history"}]
    try:
        processor = load_processor(config)
        binding = run_binding(config, data_root, processor) #生成一个 记录当前训练条件的“指纹字典”，赋给 binding，主要用于断点续训时检查条件是否一致。
        if resume_path:
            if json.loads((root / "training_binding.json").read_text(encoding="utf-8")) != binding:
                raise ValueError("Resume configuration, data, code or processor template changed")
            if json.loads((resume_path / "model_provenance.json").read_text(encoding="utf-8"))["training_binding"] != binding:
                raise ValueError("Resume checkpoint belongs to another training binding")
        else:
            write_json(root / "training_binding.json", binding)
        record_attempt = True       #用在最后finally那里，try没成功且是续训运行就会保持原来的run，try成功或是新训练就会保存新的run
        write_json(root / "config.json", config)
        run["binding"] = binding
        encoder = SFTEncoder(processor, config)
        data = audit_lengths(data, encoder, root)
        run["counts_after_length_check"] = {k: len(v) for k, v in data.items()}
        if preflight_only:
            run["status"] = "processor_preflight_passed"
            return run

        import torch
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model
        from transformers import Qwen3VLForConditionalGeneration, set_seed
        from training.sft_trainer import make_trainer

        if not torch.cuda.is_available():
            raise ValueError("Real SFT requires a cloud CUDA GPU; use --dry-run locally or --preflight-only for processor checks")
        if torch.cuda.device_count() != 1:
            raise ValueError("Expose exactly one GPU for initial SFT, e.g. CUDA_VISIBLE_DEVICES=0 python scripts/stage5.py train ...")
        if config["model"]["dtype"] == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise ValueError("This GPU does not support BF16; choose a BF16-capable cloud GPU or explicitly use float32")
        set_seed(t["seed"])
        run["environment"] = environment_snapshot()

        #读取当前 Python 环境中安装的 peft 库版本，并保存到运行记录 run 中。
        run["environment"]["packages"]["peft"] = importlib.metadata.version("peft")

        #初始化训练指标记录系统，并告诉它本次是否属于断点续训
        metrics.start(config, resumed=bool(resume_path))
        run["swanlab"] = metrics.metadata
        if metrics.run is not None:
            run["environment"]["packages"]["swanlab"] = importlib.metadata.version("swanlab")
        #执行 Git 状态查询，把当前项目的文件改动情况保存到 run["git_status"]，作为本次训练的环境记录。
        run["git_status"] = subprocess.run(["git", "status", "--short"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False).stdout
        #导出当前 Python 环境中已安装的包及版本，保存到本次运行目录下的 requirements-lock.txt
        (root / "requirements-lock.txt").write_text(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout, encoding="utf-8")
        m = config["model"]
        model = Qwen3VLForConditionalGeneration.from_pretrained(m["name_or_path"], revision=m["revision"],
            dtype=getattr(torch, m["dtype"]), attn_implementation=m["attn_implementation"],
            cache_dir=m.get("cache_dir"), local_files_only=m.get("local_files_only", False), trust_remote_code=False)
        #local_files_only 控制的是：加载模型时，是否只使用本地文件，禁止联网下载。

        if getattr(model.config, "_commit_hash", None) != m["revision"]:
            raise ValueError("Resolved base model commit differs from requested revision")
        targets = lora_targets(model, config["lora"]["target_modules"])     #得到的是所有需要lora微调的模块名
        model.requires_grad_(False) #在 LoRA 微调中，经常先冻结整个模型，再让新增的 LoRA 参数参与训练
        if resume_path:
            #如果是续训，就把之前保存的 LoRA 等 PEFT 适配器加载到基础模型上，并允许继续训练
            #适配器权重主要就是各目标层的 A、B 矩阵；配置记录它们的大小、插入位置和缩放方式
            model = PeftModel.from_pretrained(model, str(resume_path), is_trainable=True)
        else:
            lora = config["lora"]

            #按照给定配置，在基础模型的指定模块中创建 LoRA 的 A、B 矩阵，并返回可用于微调的 PEFT 模型。
            #get_peft_model(...) 执行后，每个被选中的目标模块都会拥有自己的 A、B 矩阵；按这份LoraConfig配置，基础模型参数被冻结，
            # 主要训练新增的 A、B。默认初始化时，A 随机初始化，B 初始化为零
            model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, target_modules=targets,
                r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"], bias="none", revision=m["revision"]))
        scope = parameter_scope(model)      #统计各类别参数的数量量和总参数量
        write_json(root / "parameter_scope.json", {"target_modules": targets, **scope})

        #这两句是在关闭模型默认使用的 KV cache
        #KV cache 主要用于加速自回归推理
        model.config.use_cache = False
        model.config.text_config.use_cache = False

        model.to("cuda")

        #如果配置中开启了梯度检查点，就让模型通过“反向传播时重新计算部分中间结果”来节省显存
        if t["gradient_checkpointing"]:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        collator = SFTCollator(encoder)

        #probe是从训练集中取出的一个固定小 batch，经过预处理后放到 GPU 上，用来做模型自检
        probe = {k: v.to("cuda") for k, v in collator(data["train"][:t["micro_batch_size"]]).items()}
        model.train()
        loss = model(**probe).loss
        if not torch.isfinite(loss):    #这段是在检查损失 loss 是否为有限数值；如果出现 NaN 或无穷大，就报错并停止当前流程。
            raise ValueError("Nonfinite single-batch SFT loss")
        loss.backward()

        #反向传播之后检查模型梯度是否正常，并返回一份梯度检查报告
        write_json(root / "gradient_audit.json", {"loss": float(loss.detach()), **gradient_audit(model)})
        model.zero_grad(set_to_none=True)       #这里清零是因为到这里为止只是正式训练前的梯度自检
        del loss
        initial_digest = trainable_digest(model)    #模型所有可训练参数的名称和权重数值，计算成一个 SHA-256“指纹”，用于判断训练前后参数是否发生了变化。
        provenance = {"schema": "stage5-adapter-v1", "model": {k: m[k] for k in ("name_or_path", "revision")},
                      "processor": config["processor"], "prompt": config["prompt"], "training_binding": binding}
        #provenance 是这个 LoRA 适配器的“来源记录”，用来说明：它基于哪个模型、使用什么预处理和提示词、在什么训练条件下得到。

        def save_provenance(destination):
            write_json(Path(destination) / "model_provenance.json", provenance)

        trainer = make_trainer(model, processor, data, collator, config, root, save_provenance=save_provenance,
                               started=started, metrics_logger=metrics)
        trainer.state.global_step = resume_step
        run["status"] = "training"
        write_json(root / "run.json", run)
        run["initial_validation"] = trainer.evaluate()
        torch.cuda.reset_peak_memory_stats()    #这行代码会重置当前 CUDA 设备上，PyTorch 记录的显存峰值统计
        result = trainer.train(resume_from_checkpoint=str(resume_path) if resume_path else None)

        #result.metrics保存训练耗时、吞吐量、训练 loss 等信息的字典。
        run["train_metrics"], run["final_validation"] = result.metrics, trainer.evaluate()
        run["global_step"] = trainer.state.global_step
        run["parameters_updated"] = trainable_digest(model) != initial_digest
        if not run["parameters_updated"]:
            raise ValueError("Training did not update LoRA parameters")
        # Transformers 5.3 saves the final step even if it is off save_steps.
        #最后一个训练步对应的 checkpoint 中，是否存在优化器状态文件 optimizer.pt。不存在就报错
        if not (root / f"checkpoint-{trainer.state.global_step}" / "optimizer.pt").is_file():
            raise ValueError("Trainer did not save a resumable final checkpoint")

        final = root / "final_adapter"

        #这句会把训练好的 LoRA 适配器权重和配置保存到 final 目录，方便以后重新加载使用
        #safe_serialization=True表示使用 .safetensors 格式保存权重。这个选项控制文件格式，权重数值及其 dtype 按现有张量保存
        model.save_pretrained(final, safe_serialization=True)
        processor.save_pretrained(final)    #会把配套的分词器、图像预处理等配置也保存进去
        save_provenance(final)  #save_provenance(final) 会保存“这个适配器是怎么得到的”
        trainer.save_state()    #会把 trainer.state 保存成 JSON 文件。它保存到 root 下
        #trainer.save_state() 只写入训练器状态 JSON

        #trainer.accelerator这是 Trainer 内部创建的 Accelerator 实例，用来协调设备放置、混合精度、多卡训练、反向传播等操作
        model, run["reload_check"] = check_adapter_reload(model, final, probe, accelerator=trainer.accelerator)
        write_json(root / "reload_check.json", run["reload_check"])
        if not run["reload_check"]["passed"]:
            raise ValueError("Adapter save/reload weights or logits differ; see reload_check.json")
        run["status"] = "completed"
        return run
    except BaseException as exc:
        run["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        run["failure"] = {"type": type(exc).__name__, "message": str(exc), "oom": "out of memory" in str(exc).lower()}
        raise
    finally:
        if record_attempt and not preflight_only:
            if trainer is not None:
                metrics.step = trainer.state.global_step
            metrics.finish(run["status"], run.get("failure"))
            run["swanlab"] = metrics.metadata
        run["ended_at"] = datetime.now(timezone.utc).isoformat()
        run["wall_seconds"] = time.perf_counter() - started
        run["allocated_gpu_hours"] = run["wall_seconds"] / 3600 if "environment" in run else None
        if record_attempt:
            write_json(root / "run.json", run)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/sft/lora.yaml")
    parser.add_argument("--revision")
    parser.add_argument("--model")

    #进入训练前的两种检查模式
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="CPU data/config checks; no model or processor downloads")
    mode.add_argument("--preflight-only", action="store_true", help="Load processor and audit real lengths/masks without weights")


    parser.add_argument("--resume-from-checkpoint", type=Path)      #这个参数用于 断点续训：从已保存的 checkpoint 恢复训练
    args = parser.parse_args(argv)
    try:
        result = train(args.data, args.output_dir, load_sft_config(args.config, args.revision, args.model),
                       dry_run=args.dry_run, preflight_only=args.preflight_only, resume=args.resume_from_checkpoint)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
