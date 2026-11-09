# 阶段五：Qwen3-VL LoRA SFT 冷启动

截至 2026-11-09，五轮独立 LoRA 训练及对应诊断已完成，阶段五实验收尾。正式验收未通过，后续先开展阶段六 CPU 离线奖励验证。各轮结果、模型保留用途与下一步见 [阶段五总报告](../reports/stage5_sft_final_report.md)，第五轮明细见 [validation 评分](../reports/stage5_round5_results.md)。下文保留训练与复现实验的操作流程。

本阶段交付可运行代码、配置与检查入口。真实 4B 权重的训练、显存/吞吐测量和 B0/B1 效果验收由 Linux CUDA 云服务器完成。本地随机小模型测试只验证接口和参数更新，不代表 4B 模型成绩。

## 环境与配置

使用 Python 3.11 独立环境，先按云服务器的 CUDA 环境安装匹配的 PyTorch wheel，再安装：

```bash
python -m pip install -r requirements-sft.txt
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
```

固定候选环境为 Torch 2.10.0、Transformers 5.3.0、Accelerate 1.13.0、PEFT 0.18.1、Datasets 4.7.0、SwanLab 0.9.0。代码使用 Transformers Trainer；本阶段不依赖 TRL、vLLM 或 DeepSpeed。首次训练限定**一张可见 CUDA GPU**，不使用 `torchrun` 或 `device_map=auto`。BF16 支持、显存预算和完整权重兼容性需在目标 GPU 验证。

`datasets==4.7.0` 是训练环境的显式依赖：仓库的 `datasets/` 只是存放数据的目录，未安装 Hugging Face Datasets 包时，Python 会把它识别为空的同名命名空间；Transformers Trainer 随后访问 `datasets.Dataset` 会报错。云端安装依赖后可执行 `python -c "import datasets; from datasets import Dataset; print(datasets.__version__, datasets.__file__)"` 检查，路径应指向环境中的 `site-packages/datasets/__init__.py`。无需改名或重新生成数据目录。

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

当前使用只扩充训练集的新发布；如本机已存在以下目录，无需重复生成。云端可使用同一配置重建：

```bash
python scripts/generate_stage3.py --config configs/data/stage3_train7200.yaml \
  --output-dir datasets/generated/stage3_train7200_v002
```

```bash
python scripts/stage5.py prepare \
  --dataset datasets/generated/stage3_train7200_v002 \
  --output-dir datasets/generated/stage5_sft_v002 \
  --max-accuracy-drop 0.01 --min-format-rate 0.95 \
  --min-evidence-f1 0.90 --min-image-drop 0.05 --max-truncation-rate 0.01
```

准备时完整复核阶段三 PNG、场景图、答案程序、证据、反事实组和全部切分；只输出 `train.jsonl`、`validation.jsonl` 及 `sft_data.json`。当前 3,200 组发布得到 **7,200 条训练轨迹（2,400 组）和 600 条验证轨迹（200 组）**，各含三种变体。其余 1,800 条测试记录不会进入训练或 validation loss。

目标由受限程序按后序生成简短解题说明，再重新执行程序、校验答案与证据，并通过三段解析器。无需教师模型。模型的 system/user 输入只有图像和固定问题；答案、程序与场景图不会作为输入提示。规则推理是监督目标，可包含读取结果、对象依赖和运算。

当前训练量已达到计划建议的 5,000–10,000 条：保留旧发布的 3,600 条训练轨迹，再追加 3,600 条新轨迹。原有验证集和五个测试集的题目、图片及规模保持不变；新发布须绑定新的 B0/评测协议。旧 `stage3_2000` 和 `stage5_sft_v001` 目录保留。验收阈值在准备时保存，随后绑定到训练记录，不能看测试结果后改动。

已有输出目录均拒绝覆盖。数据和轨迹通过相对路径引用图片，上传时保留仓库目录结构，或直接在云端生成。不要只搬运轨迹 JSONL。

## 2. CPU 检查和 processor 预检

```bash
# 不加载 processor 或模型，不下载权重；不能检查实际 token 长度。
python scripts/stage5.py train \
  --data datasets/generated/stage5_sft_v002 \
  --config configs/sft/lora_smoke.yaml \
  --output-dir outputs/stage5_data_check_v002 --dry-run

# 只加载 processor，检查实际图片展开后的长度和 loss mask，不加载模型权重。
python scripts/stage5.py train \
  --data datasets/generated/stage5_sft_v002 \
  --config configs/sft/lora_smoke.yaml --revision "$REVISION" \
  --output-dir outputs/stage5_processor_smoke_v002 --preflight-only
```

`train_batch_preview.json` / `validation_batch_preview.json` 保存输入消息、目标、token IDs、labels、实际图片尺寸、视觉 token 和 `image_grid_thw`。system/user、assistant 头、padding 及视觉特殊 token 的 label 为 `-100`；assistant 内容及结尾 EOS 接受监督。即使 PAD 与 EOS 共用 ID，也只按 attention mask 屏蔽 padding。

程序分别生成推理前缀和完整训练会话，检查前缀 token 完全相同后确定监督起点，不依赖模板自动提供 assistant mask。`pixel_values` 与网格随 batch 完整保留。完整文本+视觉长度限制 4,096，目标限制 512；不调用截断。默认遇超限报错，查看 `length_audit.json`；显式配置 `overlength_policy: filter` 可以逐条过滤并保存拒绝清单，过滤后为空会报错。

## 3. 云端短跑、重载和续训

```bash
python scripts/stage5.py train \
  --data datasets/generated/stage5_sft_v002 \
  --config configs/sft/lora_smoke.yaml --revision "$REVISION" \
  --output-dir outputs/qwen3vl4b_sft_smoke_v002

# 从第 1 步恢复到原定第 3 步，确认优化器、调度器和 RNG 恢复。
# 保持配置、代码、数据及输出目录一致；该命令重放后两步。
python scripts/stage5.py train \
  --data datasets/generated/stage5_sft_v002 \
  --config configs/sft/lora_smoke.yaml --revision "$REVISION" \
  --output-dir outputs/qwen3vl4b_sft_smoke_v002 \
  --resume-from-checkpoint outputs/qwen3vl4b_sft_smoke_v002/checkpoint-1
```

短跑先做一次真实 batch 反向，确认 LoRA 梯度非零且冻结权重没有梯度；LoRA A 初始梯度为零可能正常，不要求所有单个梯度非零。训练后验证 LoRA 参数发生变化，保存适配器，再在同一 base 上卸载并重载适配器，比较 logits。无需额外持有第二份 4B 权重。

重载检查会先移除 Trainer/Accelerate 留下的混合精度 forward 包装，两侧都在关闭 autocast 的推理环境下比较，并核对 adapter 张量的名称、形状、dtype 和原始字节摘要；logits 的 `rtol=1e-3`、`atol=1e-3` 保持不变。旧版直接比较被 Trainer 包装的模型与未包装的重载模型，BF16 路径差异可能导致 `Adapter save/reload logits differ`。2026-11-05 已用 CPU/CUDA 小型随机 Qwen3-VL 复现并验证修复，详见 [重载精度检查](../reports/reload_precision_validation_20261105.json)。云端 4B 仍需使用修复代码重跑 smoke；源码摘要发生变化，旧失败目录和 checkpoint 保留，重试使用新目录。

短跑完成且 `gradient_audit.json`、`reload_check.json` 正常后运行正式训练：

```bash
python scripts/stage5.py train \
  --data datasets/generated/stage5_sft_v002 \
  --config configs/sft/lora.yaml --revision "$REVISION" \
  --output-dir outputs/qwen3vl4b_sft_lora_v002
```

正式训练先对全部 7,200/600 条实际编码预检，再加载权重。默认预先规定选择 1 epoch 的 final adapter；每 10 个 optimizer step 和训练结束保存完整 Trainer checkpoint，仅保留最新 3 个，保存新 checkpoint 时自动清理更早的 checkpoint。约 113 步的一轮训练结束后保留 `checkpoint-100`、`checkpoint-110`、`checkpoint-113`，另行导出的 `final_adapter` 不计入这 3 个。**每 10 个 optimizer step 评估一次 validation loss**，另外在训练前后评估；约 113 步的一轮训练会在第 0、10、20、…、110、113 步产生验证点。旧版 3,600 条训练数据约 57 步，也会保留 0、10、20、…、50、57 的验证点。smoke 仍每步验证和保存，同样最多保留 3 个 checkpoint。这里 step 指完成梯度累积后的一次参数更新。需要调整 epoch、学习率或选择其他 checkpoint 时使用 validation，重新建立独立实验配置；不要按测试成绩选 checkpoint。`compare` 默认绑定该次训练的 `final_adapter`。

产物包括：

```text
outputs/qwen3vl4b_sft_lora_v002/
  config.json, training_binding.json, requirements-lock.txt
  run.json, metrics.jsonl, trainer_state.json
  swanlab.json, swanlab_runs.jsonl, swanlog/
  train_lengths.jsonl, validation_lengths.jsonl, length_audit.json
  train_batch_preview.json, validation_batch_preview.json
  parameter_scope.json, gradient_audit.json, reload_check.json
  checkpoint-*/        adapter、processor、优化器、调度器、RNG、Trainer 状态及来源
  final_adapter/       用于 B1 推理；不含优化器，不能作为 --resume-from-checkpoint
```

日志包含 train/eval loss、学习率、梯度范数、每个 optimizer step 耗时、图文/视觉/监督 token 长度、GPU 当前占用/每步峰值/全程峰值；`run.json` 保存环境、Git 状态、输入/源码/模板摘要、开始结束时间、耗时与失败原因。NaN/Inf 立即报错；OOM 记录失败。续训必须指定完整 checkpoint，配置/数据/源码/模板漂移会拒绝；历史尝试保留。GPU 小时按本次一张 GPU 分配时长估算，各次历史成本需一并计入。

### SwanLab 实时曲线与原始日志

云服务器首次使用时登录 SwanLab，然后运行上面的训练命令即可。默认项目为 `evigrpo-vl`，实验名使用输出目录名：

2026-11-05 云端检查发现，新版 SwanLab 项目拒绝 0.8.0 SDK，并要求版本 >=0.9.0；当前依赖已固定为 0.9.0。如果已有环境安装了旧版，执行 `python -m pip install swanlab==0.9.0`，随后以新输出目录重新启动尚未开始训练的 smoke。已安装的 Torch 和模型缓存可继续使用；无需重建评测协议。

```bash
swanlab login
export SWANLAB_MODE=online
```

无人值守服务器可由运行环境设置 `SWANLAB_API_KEY` 完成认证，不需要把密钥写进 YAML。`tracking.workspace` 可指定团队空间，`tracking.experiment_name` 可自定义实验名。启动后终端给出实验链接，`swanlab.json` 和 `run.json` 也保留链接与 run ID。`--dry-run`、`--preflight-only` 不会初始化 SwanLab 或上传指标。

| SwanLab 指标组 | 内容 |
|---|---|
| `loss` | `train`、`validation`；可在看板把两项选入同一折线图对比 |
| `train` | 学习率、梯度范数、epoch |
| `performance` | optimizer step 耗时、验证耗时；验证和保存不计入 step 计时 |
| `memory` | 当前 allocated/reserved、每步峰值、全程峰值，单位 MiB |
| `tokens` | 每步实际样本数、图文总长度/视觉长度/监督长度的均值和最大值 |
| `length_distribution` | 实际保留的 train/validation 样本总长度、目标长度、视觉长度直方图 |
| `events` | 非有限数值、OOM 异常事件 |

横轴统一使用真实 optimizer step。每步的显存峰值会重置后重新测量，全程峰值另行累计。token 统计累计该步全部梯度累积 micro batch，最后一个不足有效 batch 的 step 按实际样本数统计。

`metrics.jsonl` 总是先追加写入本地，再将相同数值交给 SwanLab；不额外平滑、插值或覆盖旧日志。训练 loss 保留 Trainer 的日志口径，即 `logging_steps` 区间内聚合的 loss，默认每步记录。每条 JSONL 带 `step`、`event`、`attempt_id`、UTC 时间和本次尝试耗时；`optimizer_step` 记录长度/耗时/显存，`trainer_log` 记录 loss/学习率/梯度等，`failure` 记录异常。NaN/Inf 以明确字符串保存，异常标志以 0/1 画图，不产生非法 JSON 数字。`train_lengths.jsonl`、`validation_lengths.jsonl` 继续保留逐样本长度供复核。

初始化认证错误会在加载模型权重前报错；运行中指标同步抛异常时，记录 `tracking_errors.jsonl` 并继续保留本地指标、训练与 checkpoint。可按需使用以下模式：

```bash
export SWANLAB_MODE=offline   # 保存 SwanLab 本地日志，不连接云端
# 稍后上传某次实验（具体目录见启动信息）：
swanlab sync outputs/实验目录/swanlog/run-实际目录名

export SWANLAB_MODE=disabled  # 只保留项目 JSONL，不初始化 SwanLab
```

正常在线续训在 checkpoint step 不早于看板已记录 step 时，继续原 SwanLab run；回退较早 checkpoint 重放时新建实验，实验名带 `resume-步数`，避免覆盖已有曲线。offline/local 模式的续训也建立新实验。JSONL 始终追加，并通过 `attempt_id` 区分各次尝试；`swanlab_runs.jsonl` 保留实验历史。SDK 自带的终端日志采集和后台系统监控关闭，曲线由本项目明确记录的指标生成。

接口依据：[SwanLab init](https://docs.swanlab.cn/api/py-init.html)、[SwanLab log](https://docs.swanlab.cn/api/py-log.html)。首次实现使用固定 0.8.0 SDK 验证离线标量、直方图和结束流程；2026-11-05 在隔离依赖目录中使用 0.9.0 重新运行 7 项日志测试，全部通过，包含真实 SDK 离线标量、图表和结束状态检查，详见 [版本兼容验证](../reports/swanlab_090_validation_20261105.json)。新版 SDK 的在线认证及实际 GPU 曲线仍由云服务器运行验证。

## 4. 同一协议运行 B0 / B1

先按 [阶段四说明](stage4_evaluation.md) 冻结协议并取得 B0。该协议须来自相同阶段三发布、相同模型 commit。评测源码随本次适配器支持发生变化，旧协议可能拒绝在当前代码上直接运行；这不代表旧预测必须重新生成。仅扩充训练集、测试和推理条件未变时，先按下方流程验证复用。已有本轮协议时直接使用，不重复 `prepare`。

### 复用阶段四已完成的 B0

`scripts/reuse_stage4_b0.py` 不加载模型：严格比较旧/新测试真值、图片字节摘要、随机图供体、各条件输入及完整推理配置，验证全部预测和原始模型/processor/停止配置记录。缺失或不一致时拒绝复用，不补造模型身份。旧数据目录无需再次上传，旧协议里的冻结图片摘要必须与新协议已验证的实际图片一致。

```bash
python scripts/reuse_stage4_b0.py \
  --old-protocol results/stage4_protocol_v001/protocol.json \
  --protocol "$PROTOCOL" \
  --predictions-dir results/b0_base_model \
  --reviews results/b0_base_model/report_v001/b1_review_filled.csv \
  --output-dir results/b0_reused_round1
```

可先加 `--check-only` 只验证。成功后新目录含 `report/`，无需再执行 B0 的 `run` 或 `score`；后续 `compare --b0-report` 指向此报告。`source/` 保存旧协议、原始预测、sidecar 和人工核验 CSV，`reuse.json` 保存来源摘要。仅新副本的文件路径及对应输入清单摘要重定位，回答、模型快照、时间和成本保持历史值。旧源码摘要保留在归档中，不宣称它们等于当前源码；原始回答由当前评分器重新评分。不要手改旧协议、预测或报告的 hash。

人工核验应使用实际已填写的 CSV。本项目已填写的是 `report_v001/review.csv`；后续生成的 `report_reviewed_v001/review.csv` 是新的空白模板。2026-11-05 本地已验证 5,400 条真实历史预测和 100 条核验可以复用到由 v002 数据建立的新协议；云端仍须对其实际协议执行此检查。完成复用后只运行下方 B1 推理和最终比较。

### 没有可复用 B0 时运行完整评测

```bash
python scripts/stage4.py prepare --dataset datasets/generated/stage3_train7200_v002 \
  --revision "$REVISION" --output-dir results/stage4_protocol_v003
python scripts/stage4.py run --protocol results/stage4_protocol_v003/protocol.json \
  --output-dir results/b0_stage5_v002
python scripts/stage4.py score --protocol results/stage4_protocol_v003/protocol.json \
  --predictions-dir results/b0_stage5_v002 --output-dir results/b0_stage5_v002/report

python scripts/stage4.py run --protocol results/stage4_protocol_v003/protocol.json \
  --adapter outputs/qwen3vl4b_sft_lora_v002/final_adapter \
  --output-dir results/b1_sft_v002 --dry-run
python scripts/stage4.py run --protocol results/stage4_protocol_v003/protocol.json \
  --adapter outputs/qwen3vl4b_sft_lora_v002/final_adapter \
  --output-dir results/b1_sft_v002
python scripts/stage4.py score --protocol results/stage4_protocol_v003/protocol.json \
  --predictions-dir results/b1_sft_v002 --output-dir results/b1_sft_v002/report
```

B0 可在 SFT 开始前完成；上面集中展示评测命令。B1 继承全部固定测试、无图和随机图对照，只增加 adapter 身份。推理与评分均绑定 adapter 字节摘要、base commit、训练模板、提示词与图片预算，拒绝混用 B0/B1 结果目录或修改后的适配器。独立推理入口也支持 `scripts/run_inference.py --adapter ...`。

```bash
python scripts/stage5.py compare \
  --protocol results/stage4_protocol_v003/protocol.json \
  --b0-report results/b0_stage5_v002/report --b1-report results/b1_sft_v002/report \
  --training-dir outputs/qwen3vl4b_sft_lora_v002 \
  --smoke-dir outputs/qwen3vl4b_sft_smoke_v002 \
  --data datasets/generated/stage5_sft_v002 \
  --output-dir results/stage5_comparison_v002
```

比较输出 `comparison.json` 和 `summary.md`，包含五种测试的 B1−B0 原题准确率成对区间。验收要求完整对照、真实参数更新、重载与续训、验证 loss 改善、格式率 >95%、证据 F1 达标、正常图相对无图差值达标、截断率达标。总体、IID 和模板源外的准确率差区间下界均需不低于预定退化容限的负值；区间跨越容限表示证据不足，不自动判为通过。默认 image-drop 需至少 5 个百分点且差值区间下界 >0。门槛可在准备阶段按研究方案预定。

自动 gate 通过仍需人工查看 loss 曲线、缩放后图片和失败案例；阶段四的 100 条人工核验继续按阶段四报告执行。比较命令的退出码：通过为 0、有效报告但有未通过项为 1、数据/身份错误为 2。未通过或尚未验证时不要进入 RL。

## 截断问题的 validation 诊断

第一轮测试若仅截断率未达标，保留既有测试结果。使用固定 final adapter 在全部 validation 样本上比较 256/512 token，不调整测试协议、提示词或验收阈值：

```bash
export VAL_DIR="results/validation_budget_$(date +%Y%m%d_%H%M%S)"
python scripts/validate_generation_budget.py prepare \
  --data "$SFT_DATA" --training-dir "$TRAIN_DIR" \
  --protocol "$PROTOCOL" --output-dir "$VAL_DIR"
python -u scripts/validate_generation_budget.py run --dir "$VAL_DIR" && \
python scripts/validate_generation_budget.py score --dir "$VAL_DIR"
cat "$VAL_DIR/report/summary.md"
```

prepare 验证训练完成、adapter 来源、SFT 与协议数据来源一致，只从 validation 创建输入；`inputs.jsonl` 仅包含 ID、问题和图片路径，真值单独存放。两份配置只有 `max_new_tokens` 不同。所有 validation 原题及反事实变体均参与，当前为 600 条 × 2 个预算，共 1,200 次生成。推理使用独立进程逐个预算运行，自动跳过已成功记录；中断后复用原目录执行 run，再执行 score，不重建 prepare。

report/summary.md 区分原题准确率、原题格式率、原题证据 F1，以及全部变体的截断率和平均输出长度。metrics.json 同时保留全部变体准确率；cases.jsonl 保存截断或答案正确性变化的成对原始输出。统计 256 截断样本在 512 下仍截断、正常结束、正常结束且答案正确且格式合法的数量，正常结束本身不视为解决。评分拒绝缺失或仍失败的样本，保留重试记录并只计算最终成功结果。输入、图片、adapter 或评测代码变动时拒绝继续。

这是 validation 诊断，不自动将阶段五标记完成。后续生成预算或第二轮训练方案在 validation 上决定；若改变正式评测预算，须另建明确标记的新协议并使 B0/B1 使用相同预算，原 256-token 结果保留。

## 对比 checkpoint-100 与 final 的 validation 生成

已有上面的预算诊断结果时，使用独立脚本复用 final 的 256-token 原始预测，只新增 checkpoint-100 的推理：

```bash
export CKPT_VAL_DIR="results/validation_checkpoint100_$(date +%Y%m%d_%H%M%S)"
python scripts/validate_checkpoint.py prepare \
  --validation-dir "$VAL_DIR" --training-dir "$TRAIN_DIR" \
  --output-dir "$CKPT_VAL_DIR"
python -u scripts/validate_checkpoint.py run --dir "$CKPT_VAL_DIR" && \
python scripts/validate_checkpoint.py score --dir "$CKPT_VAL_DIR"
cat "$CKPT_VAL_DIR/report/summary.md"
```

prepare 检查原预算实验绑定、final 预测完整性、训练 run 摘要、checkpoint 的 global_step=100 与训练来源一致。旧输入、真值、final 预测和 sidecar 按原始字节复制，新配置仅替换 adapter 身份；每次 run/score 验证图片、配置、模型文件和源码。原 `validate_generation_budget.py` 保持不变，避免破坏已有实验的脚本摘要。

当前只新增 600 次正常图 validation 生成。run 支持自动续跑；中断后复用同一目录，不重复 prepare。比较输出原题准确率/格式率/证据 F1、全部变体截断率、原题准确率配对区间、修复与新增截断数量，以及 cases.jsonl 成对输出。此探索性验证不自动选模型、不改预先指定的 final_adapter、不把阶段五标记通过；不要按测试集表现筛选 checkpoint。

## 第一轮完整归档与自动总结

完成训练、B0/B1、预算诊断和 checkpoint 诊断后，从包含各目录变量的会话环境运行：

```bash
source outputs/stage5_round1_session.env
export EXPORT_DIR="exports/stage5_round1_$(date +%Y%m%d_%H%M%S)"
python -u scripts/export_round1.py --output-dir "$EXPORT_DIR"
cat "$EXPORT_DIR/ROUND1_SUMMARY.md"
```

工具只依赖 Python 标准库，不运行推理，也不修改已有产物。生成中文详细分析、机器可读汇总、逐文件 SHA256 清单及三个包：`round1_reports_and_code.tar.gz`（原始预测、报告、日志、源码、processor 和 checkpoint 元数据）、`round1_adapters_and_checkpoints.tar`（模型/优化器/调度器/RNG 二进制文件）、`round1_datasets.tar.gz`（本轮 SFT 和源发布）。完整 checkpoint 跨前两个包，解压到同一个独立备份目录。打包全部现存历史 smoke/retry 目录，来源摘要不一致或关键文件缺失会在总结末尾明确列出，不补造验收结果。

默认不采集基础模型缓存、Python 环境、Git 数据库或登录凭证；使用白名单生成 `restore_paths.sh` 替代复制可能含密钥的 session.env。基础模型按固定 revision 单独缓存。默认归档保留云端绝对路径，跨机器恢复时仍须遵守既有来源校验。包目录内 `SHA256SUMS` 校验下载文件，`inventory.json` 校验包内原始文件；先验证下载和本地备份，再考虑释放云端空间。若只要报告可加 `--no-archives`，但这不生成完整备份。

## 本地测试和接口依据

```bash
python -m unittest discover -s tests -v
```

只安装数据依赖时会跳过小模型检查；安装推理依赖后检查真实 processor 的图文 batch 与 mask，安装 `requirements-sft.txt` 后进一步检查随机小型 Qwen3-VL 的 LoRA 反向、更新、保存重载及续训参数一致性。不会下载预训练模型。实际本地结果见 [阶段五实现记录](../reports/stage5_summary.md)。

接口参考：[Transformers 5.3 Trainer](https://huggingface.co/docs/transformers/v5.3.0/en/main_classes/trainer)、[Qwen3-VL](https://huggingface.co/docs/transformers/model_doc/qwen3_vl)、[PEFT LoRA](https://huggingface.co/docs/peft/en/package_reference/lora)。实现同时按本地固定版本源码和小模型测试核对；完整云端组合仍需实测。
