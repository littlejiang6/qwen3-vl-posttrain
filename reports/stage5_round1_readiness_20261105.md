# 阶段五第一轮 LoRA 训练准备检查

检查日期：2026-11-05。结论：当前本地代码和数据可进入云端短跑；真实 4B processor、GPU 反向、显存和云端续训仍需按下列命令验证，通过后启动一轮正式训练。

## 本地已验证

- 全量 `unittest`：120 项全部通过，无失败、错误或跳过，耗时 103.896 秒。包含随机小型 Qwen3-VL 的 processor/mask、LoRA 梯度与更新、保存重载、Trainer checkpoint 续训，以及实际 SwanLab 离线日志。日志：`tmp/stage5_round1_readiness_tests_20261105.log`。
- 当前 `stage5_sft_v002` 正式配置 dry-run：train 7,200 条、validation 600 条通过；读取并核对轨迹、源清单及每张引用图片的 SHA256。
- smoke 配置 dry-run：train 24 条、validation 12 条通过。
- 正式配置：Qwen3-VL-4B-Instruct、BF16、SDPA、仅语言模型 attention 的 q/k/v/o LoRA，r=16、alpha=32、dropout=0.05；学习率 5e-5、1 epoch、micro batch 1、梯度累积 64，约 113 次参数更新。每 10 步验证、每 100 步及结束保存 checkpoint，预先选择 final adapter。
- 当前 Transformers 5.3.0 接受 `warmup_steps=0.03` 作为比例；113 步对应 4 步 warmup。
- `git diff --check` 通过。保留原有工作区改动，本次仅新增此检查与操作记录。

## 尚需准备或验证

1. 同步当前工作区的代码与配置。检查过程中发现训练/推理文件有未提交改动，仅在云端 `git pull` 未必获得当前版本。短跑、续训、正式训练之间保持训练及推理源码一致；代码注释也参与来源摘要。
   后续云端验证发现训练依赖漏列 Hugging Face Datasets，已在 `requirements-sft.txt` 补充 `datasets==4.7.0`。缺失该包时仓库同名数据目录会被识别为空命名空间，Trainer 的初始验证报 `module 'datasets' has no attribute 'Dataset'`；已有环境需安装该包并检查导入路径。
2. 同时上传 `datasets/generated/stage3_train7200_v002/` 和 `datasets/generated/stage5_sft_v002/`，保留相对位置。两个目录分别约 174.3 MiB 和 5.8 MiB，均被 Git 忽略。训练轨迹依赖前一目录的图片和源清单。
3. 配置仍写 `revision: main`，真实加载时必须通过 `--revision` 指定完整 commit。已有 B0 使用的版本为 `ebb281ec70b05090aa6165b016eac8ec08e71b17`，本轮继续使用。
4. 云端 CUDA、BF16、实际 processor 长度/mask、真实 4B 反向、adapter 重载与续训尚未在本次检查中执行。旧 B0 记录的服务器为单张 RTX 4090 24 GB、Python 3.12.3、Torch 2.10.0/CUDA 12.8；这是历史环境记录，当前服务器状态需重新检查。未测量本轮训练的显存峰值或运行时长。
5. 默认开启 SwanLab online，先登录；新版云端项目要求 SDK >=0.9.0，当前依赖已固定为 `swanlab==0.9.0`。已有环境可单独执行 `python -m pip install swanlab==0.9.0` 更新。离线运行可改设 `SWANLAB_MODE=offline`，项目原始 JSONL 日志仍会保存。
6. 现有 B0 已完成三种条件推理，报告记录人工核验 100/100，但绑定旧 `stage3_2000` 训练清单。旧协议的四个评测源码摘要也已变化，当前加载明确报 `Evaluation source changed after freezing`。本轮应在云端当前源码上冻结新协议，使用同一协议重新运行 B0/B1；保留旧结果。

## 云端执行：环境和数据检查

以下为 Bash 命令，从实际仓库根目录执行；示例沿用旧 B0 的 `/root/qwen3-vl-posttrain` 路径。先激活用于本轮训练的 Python 环境。不要用 `torchrun`。

```bash
cd /root/qwen3-vl-posttrain
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export REVISION=ebb281ec70b05090aa6165b016eac8ec08e71b17
export SFT_DATA=datasets/generated/stage5_sft_v002
export SMOKE_DIR=outputs/qwen3vl4b_sft_smoke_round1_20261105
export TRAIN_DIR=outputs/qwen3vl4b_sft_lora_round1_20261105
export PROTOCOL_DIR=results/stage4_protocol_round1_20261105
export B0_DIR=results/b0_stage5_round1_20261105
export B1_DIR=results/b1_sft_round1_20261105

python -m pip install -r requirements-sft.txt
python -m pip check
nvidia-smi
python - <<'PY'
import torch
from importlib.metadata import version
for name in ('torch', 'torchvision', 'transformers', 'accelerate', 'peft', 'swanlab'):
    print(name, version(name))
assert torch.cuda.is_available(), 'CUDA unavailable'
assert torch.cuda.device_count() == 1, 'Expose exactly one GPU'
assert torch.cuda.is_bf16_supported(), 'BF16 unsupported'
print(torch.cuda.get_device_name(0), 'torch CUDA:', torch.version.cuda)
PY

swanlab login
export SWANLAB_MODE=online
# 离线运行时用 export SWANLAB_MODE=offline 替换上两行。

python scripts/stage5.py train --data "$SFT_DATA" \
  --config configs/sft/lora.yaml --revision "$REVISION" \
  --output-dir outputs/stage5_round1_data_check_20261105 --dry-run

# 真实 processor 的小批量预检，不加载模型权重。
python scripts/stage5.py train --data "$SFT_DATA" \
  --config configs/sft/lora_smoke.yaml --revision "$REVISION" \
  --output-dir outputs/stage5_round1_processor_check_20261105 --preflight-only

# 在任何参数训练之前冻结本轮测试协议；输出目录必须不存在。
python scripts/stage4.py prepare \
  --dataset datasets/generated/stage3_train7200_v002 \
  --revision "$REVISION" --output-dir "$PROTOCOL_DIR"
```

如新建环境且尚未安装 CUDA 版 PyTorch，先根据驱动选择 wheel。沿用旧 B0 的 CUDA 12.8 组合时，可在上述 `requirements-sft.txt` 安装命令之前执行：

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128
```

此版本与 CUDA wheel 组合已核对 [PyTorch 官方安装记录](https://pytorch.org/get-started/previous-versions/#v2100)。已有匹配版本时直接使用原环境。

如果上传数据后想额外检查跨平台重绘一致性，可执行下面的只读验证；它不重新生成数据。跨平台 PNG 编码可能不同，因此使用项目支持的像素比较：

```bash
python scripts/generate_stage3.py \
  --output-dir datasets/generated/stage3_train7200_v002 \
  --validate-only --image-comparison pixels
```

## 云端执行：短跑、续训、正式训练

在同一终端继续执行，保持上述变量。先完整跑完 3 步，再从 checkpoint-1 重放后两步，以验证优化器、调度器和 RNG 恢复。所有命令成功才会继续。

```bash
python scripts/stage5.py train --data "$SFT_DATA" \
  --config configs/sft/lora_smoke.yaml --revision "$REVISION" \
  --output-dir "$SMOKE_DIR"

python scripts/stage5.py train --data "$SFT_DATA" \
  --config configs/sft/lora_smoke.yaml --revision "$REVISION" \
  --output-dir "$SMOKE_DIR" \
  --resume-from-checkpoint "$SMOKE_DIR/checkpoint-1"

python - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ['SMOKE_DIR'])
run = json.loads((root / 'run.json').read_text())
grad = json.loads((root / 'gradient_audit.json').read_text())
reload = json.loads((root / 'reload_check.json').read_text())
assert run['status'] == 'completed'
assert run['global_step'] == 3
assert run['resume_from_checkpoint']
assert run['parameters_updated']
assert grad['frozen_parameters_have_no_grad']
assert grad['nonzero_lora_gradients'] > 0
assert reload['passed']
print('Smoke, parameter update, reload and resume passed')
PY

python scripts/stage5.py train --data "$SFT_DATA" \
  --config configs/sft/lora.yaml --revision "$REVISION" \
  --output-dir "$TRAIN_DIR"
```

正式训练入口会在加载 4B 权重前对全部 7,200/600 条样本检查真实 token 长度和 mask；超过 4,096 总 token 或 512 目标 token 会停止，查看 `length_audit.json`。不需要额外重复执行全量 processor 预检。

每个新实验输出目录必须不存在；失败后保留目录，重新试跑用新名称。正式训练中断后，指定同一输出目录内完整的 `checkpoint-步数` 续训，保持代码、配置、数据与模型版本一致；`final_adapter` 不能用于续训。若 SSH 会断开，可在已安装的 tmux 会话内执行训练。

## 云端执行：本轮 B0/B1 验收

新协议已在训练前冻结。以下 B0 也可以安排在正式 SFT 开始之前执行。两者均使用本轮新结果目录，B1 固定使用本轮 final adapter。

```bash
python scripts/stage4.py run --protocol "$PROTOCOL_DIR/protocol.json" \
  --output-dir "$B0_DIR"
python scripts/stage4.py score --protocol "$PROTOCOL_DIR/protocol.json" \
  --predictions-dir "$B0_DIR" --output-dir "$B0_DIR/report"

python scripts/stage4.py run --protocol "$PROTOCOL_DIR/protocol.json" \
  --adapter "$TRAIN_DIR/final_adapter" --output-dir "$B1_DIR"
python scripts/stage4.py score --protocol "$PROTOCOL_DIR/protocol.json" \
  --predictions-dir "$B1_DIR" --output-dir "$B1_DIR/report"

python scripts/stage5.py compare --protocol "$PROTOCOL_DIR/protocol.json" \
  --b0-report "$B0_DIR/report" --b1-report "$B1_DIR/report" \
  --training-dir "$TRAIN_DIR" --smoke-dir "$SMOKE_DIR" --data "$SFT_DATA" \
  --output-dir results/stage5_comparison_round1_20261105
```

比较命令返回 1 表示生成了有效报告但仍有门槛未通过；返回 2 表示数据或身份校验失败。另需按阶段四流程人工核验新报告中的样本，并查看 loss 曲线、缩放后图片和失败案例。训练完成本身不表示阶段五效果验收通过。
