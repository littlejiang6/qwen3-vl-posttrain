# 阶段五：Qwen3-VL LoRA SFT 冷启动

本阶段交付可运行代码、配置与检查入口。真实 4B 权重的训练、显存/吞吐测量和 B0/B1 效果验收由 Linux CUDA 云服务器完成。本地随机小模型测试只验证接口和参数更新，不代表 4B 模型成绩。

## 环境与配置

使用 Python 3.11 独立环境，先按云服务器的 CUDA 环境安装匹配的 PyTorch wheel，再安装：

```bash
python -m pip install -r requirements-sft.txt
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
```

固定候选环境为 Torch 2.10.0、Transformers 5.3.0、Accelerate 1.13.0、PEFT 0.18.1。代码使用 Transformers Trainer；本阶段不依赖 TRL、vLLM 或 DeepSpeed。首次训练限定**一张可见 CUDA GPU**，不使用 `torchrun` 或 `device_map=auto`。BF16 支持、显存预算和完整权重兼容性需在目标 GPU 验证。

- `configs/sft/lora.yaml`：1 epoch、学习率 5e-5、micro batch 1、有效 batch 64、r=16/alpha=32/dropout=0.05。
- `configs/sft/lora_smoke.yaml`：3 个 optimizer step，有效 batch 1，最多 8 个训练组与 4 个验证组，轮询覆盖四个任务族。
- 提示词和像素预算继承 `configs/inference/base.yaml`，与阶段四一致。
- 只匹配 `model.language_model.layers.<层号>.self_attn.{q,k,v,o}_proj` 的完整路径；全部原始权重、视觉编码器、主 merger、DeepStack merger 均冻结。参数范围变化会报错。

先在同一 revision 上完成阶段一的图片可读性与推理验收，再填写已验收的完整 40 位小写 commit。下面所有命令从仓库根目录执行；`main` 不能用于实际 processor/模型加载：

```bash
# 可先查询候选 SHA，再在该版本完成模型验收；不要直接把查询当作验收。
python -c "from huggingface_hub import HfApi; print(HfApi().model_info('Qwen/Qwen3-VL-4B-Instruct').sha)"
export REVISION="替换为已验收的完整40位模型commit"
```

## 1. 准备可验证轨迹

已有阶段三发布时直接使用；没有数据时先运行 `python scripts/generate_stage3.py --output-dir datasets/generated/stage3_2000`。

```bash
python scripts/stage5.py prepare \
  --dataset datasets/generated/stage3_2000 \
  --output-dir datasets/generated/stage5_sft_v001 \
  --max-accuracy-drop 0.01 --min-format-rate 0.95 \
  --min-evidence-f1 0.90 --min-image-drop 0.05 --max-truncation-rate 0.01
```

准备时完整复核阶段三 PNG、场景图、答案程序、证据、反事实组和全部切分；只输出 `train.jsonl`、`validation.jsonl` 及 `sft_data.json`。标准 2,000 组发布得到 **3,600 条训练轨迹（1,200 组）和 600 条验证轨迹（200 组）**，各含三种变体。其余 1,800 条测试记录不会进入训练或 validation loss。

目标由受限程序按后序生成简短解题说明，再重新执行程序、校验答案与证据，并通过三段解析器。无需教师模型。模型的 system/user 输入只有图像和固定问题；答案、程序与场景图不会作为输入提示。规则推理是监督目标，可包含读取结果、对象依赖和运算。

默认训练量小于计划建议的 5,000–10,000 条。先用当前发布跑通；需要扩大时另建阶段三发布，例如 4,000 组可产生 7,200 条训练轨迹，并为新发布重新建立 B0/评测协议。不要从测试集补训练量。验收阈值在准备时保存，随后绑定到训练记录，不能看测试结果后改动。

已有输出目录均拒绝覆盖。数据和轨迹通过相对路径引用图片，上传时保留仓库目录结构，或直接在云端生成。不要只搬运轨迹 JSONL。

## 2. CPU 检查和 processor 预检

```bash
# 不加载 processor 或模型，不下载权重；不能检查实际 token 长度。
python scripts/stage5.py train \
  --data datasets/generated/stage5_sft_v001 \
  --config configs/sft/lora_smoke.yaml \
  --output-dir outputs/stage5_data_check --dry-run

# 只加载 processor，检查实际图片展开后的长度和 loss mask，不加载模型权重。
python scripts/stage5.py train \
  --data datasets/generated/stage5_sft_v001 \
  --config configs/sft/lora_smoke.yaml --revision "$REVISION" \
  --output-dir outputs/stage5_processor_smoke --preflight-only
```

`train_batch_preview.json` / `validation_batch_preview.json` 保存输入消息、目标、token IDs、labels、实际图片尺寸、视觉 token 和 `image_grid_thw`。system/user、assistant 头、padding 及视觉特殊 token 的 label 为 `-100`；assistant 内容及结尾 EOS 接受监督。即使 PAD 与 EOS 共用 ID，也只按 attention mask 屏蔽 padding。

程序分别生成推理前缀和完整训练会话，检查前缀 token 完全相同后确定监督起点，不依赖模板自动提供 assistant mask。`pixel_values` 与网格随 batch 完整保留。完整文本+视觉长度限制 4,096，目标限制 512；不调用截断。默认遇超限报错，查看 `length_audit.json`；显式配置 `overlength_policy: filter` 可以逐条过滤并保存拒绝清单，过滤后为空会报错。

## 3. 云端短跑、重载和续训

```bash
python scripts/stage5.py train \
  --data datasets/generated/stage5_sft_v001 \
  --config configs/sft/lora_smoke.yaml --revision "$REVISION" \
  --output-dir outputs/qwen3vl4b_sft_smoke

# 从第 1 步恢复到原定第 3 步，确认优化器、调度器和 RNG 恢复。
# 保持配置、代码、数据及输出目录一致；该命令重放后两步。
python scripts/stage5.py train \
  --data datasets/generated/stage5_sft_v001 \
  --config configs/sft/lora_smoke.yaml --revision "$REVISION" \
  --output-dir outputs/qwen3vl4b_sft_smoke \
  --resume-from-checkpoint outputs/qwen3vl4b_sft_smoke/checkpoint-1
```

短跑先做一次真实 batch 反向，确认 LoRA 梯度非零且冻结权重没有梯度；LoRA A 初始梯度为零可能正常，不要求所有单个梯度非零。训练后验证 LoRA 参数发生变化，保存适配器，再在同一 base 上卸载并重载适配器，比较 logits。无需额外持有第二份 4B 权重。

短跑完成且 `gradient_audit.json`、`reload_check.json` 正常后运行正式训练：

```bash
python scripts/stage5.py train \
  --data datasets/generated/stage5_sft_v001 \
  --config configs/sft/lora.yaml --revision "$REVISION" \
  --output-dir outputs/qwen3vl4b_sft_lora_v001
```

正式训练先对全部 3,600/600 条实际编码预检，再加载权重。默认预先规定选择 1 epoch 的 final adapter；每 100 步和训练结束保存完整 Trainer checkpoint，最后单独评估 validation loss。默认约 57 个 optimizer step，因此 validation loss 会在训练前后测量；扩大数据后定期验证也生效。需要调整 epoch、学习率或选择其他 checkpoint 时使用 validation，重新建立独立实验配置；不要按测试成绩选 checkpoint。`compare` 默认绑定该次训练的 `final_adapter`。

产物包括：

```text
outputs/qwen3vl4b_sft_lora_v001/
  config.json, training_binding.json, requirements-lock.txt
  run.json, metrics.jsonl, trainer_state.json
  train_lengths.jsonl, validation_lengths.jsonl, length_audit.json
  train_batch_preview.json, validation_batch_preview.json
  parameter_scope.json, gradient_audit.json, reload_check.json
  checkpoint-*/        adapter、processor、优化器、调度器、RNG、Trainer 状态及来源
  final_adapter/       用于 B1 推理；不含优化器，不能作为 --resume-from-checkpoint
```

日志包含 train/eval loss、学习率、梯度范数、每个 optimizer step 耗时、GPU 峰值显存；`run.json` 保存环境、Git 状态、输入/源码/模板摘要、开始结束时间、耗时与失败原因。NaN/Inf 立即报错；OOM 记录失败。续训必须指定完整 checkpoint，配置/数据/源码/模板漂移会拒绝；历史尝试保留。GPU 小时按本次一张 GPU 分配时长估算，各次历史成本需一并计入。

## 4. 同一协议运行 B0 / B1

先按 [阶段四说明](stage4_evaluation.md) 冻结协议并跑完 B0。该协议须来自相同阶段三发布、相同模型 commit。评测源码随本次适配器支持发生变化；如果之前已冻结旧协议，旧协议会按设计拒绝运行。请在当前代码上建立新协议并重跑 B0，保留旧结果。

```bash
python scripts/stage4.py prepare --dataset datasets/generated/stage3_2000 \
  --revision "$REVISION" --output-dir results/stage4_protocol_v002
python scripts/stage4.py run --protocol results/stage4_protocol_v002/protocol.json \
  --output-dir results/b0_stage5
python scripts/stage4.py score --protocol results/stage4_protocol_v002/protocol.json \
  --predictions-dir results/b0_stage5 --output-dir results/b0_stage5/report

python scripts/stage4.py run --protocol results/stage4_protocol_v002/protocol.json \
  --adapter outputs/qwen3vl4b_sft_lora_v001/final_adapter \
  --output-dir results/b1_sft --dry-run
python scripts/stage4.py run --protocol results/stage4_protocol_v002/protocol.json \
  --adapter outputs/qwen3vl4b_sft_lora_v001/final_adapter \
  --output-dir results/b1_sft
python scripts/stage4.py score --protocol results/stage4_protocol_v002/protocol.json \
  --predictions-dir results/b1_sft --output-dir results/b1_sft/report
```

B0 可在 SFT 开始前完成；上面集中展示评测命令。B1 继承全部固定测试、无图和随机图对照，只增加 adapter 身份。推理与评分均绑定 adapter 字节摘要、base commit、训练模板、提示词与图片预算，拒绝混用 B0/B1 结果目录或修改后的适配器。独立推理入口也支持 `scripts/run_inference.py --adapter ...`。

```bash
python scripts/stage5.py compare \
  --protocol results/stage4_protocol_v002/protocol.json \
  --b0-report results/b0_stage5/report --b1-report results/b1_sft/report \
  --training-dir outputs/qwen3vl4b_sft_lora_v001 \
  --smoke-dir outputs/qwen3vl4b_sft_smoke \
  --data datasets/generated/stage5_sft_v001 \
  --output-dir results/stage5_comparison_v001
```

比较输出 `comparison.json` 和 `summary.md`，包含五种测试的 B1−B0 原题准确率成对区间。验收要求完整对照、真实参数更新、重载与续训、验证 loss 改善、格式率 >95%、证据 F1 达标、正常图相对无图差值达标、截断率达标。总体、IID 和模板源外的准确率差区间下界均需不低于预定退化容限的负值；区间跨越容限表示证据不足，不自动判为通过。默认 image-drop 需至少 5 个百分点且差值区间下界 >0。门槛可在准备阶段按研究方案预定。

自动 gate 通过仍需人工查看 loss 曲线、缩放后图片和失败案例；阶段四的 100 条人工核验继续按阶段四报告执行。比较命令的退出码：通过为 0、有效报告但有未通过项为 1、数据/身份错误为 2。未通过或尚未验证时不要进入 RL。

## 本地测试和接口依据

```bash
python -m unittest discover -s tests -v
```

只安装数据依赖时会跳过小模型检查；安装推理依赖后检查真实 processor 的图文 batch 与 mask，安装 `requirements-sft.txt` 后进一步检查随机小型 Qwen3-VL 的 LoRA 反向、更新、保存重载及续训参数一致性。不会下载预训练模型。实际本地结果见 [阶段五实现记录](../reports/stage5_summary.md)。

接口参考：[Transformers 5.3 Trainer](https://huggingface.co/docs/transformers/v5.3.0/en/main_classes/trainer)、[Qwen3-VL](https://huggingface.co/docs/transformers/model_doc/qwen3_vl)、[PEFT LoRA](https://huggingface.co/docs/peft/en/package_reference/lora)。实现同时按本地固定版本源码和小模型测试核对；完整云端组合仍需实测。
