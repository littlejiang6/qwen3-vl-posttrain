# EviGRPO-VL

基于证据可验证奖励与反事实课程学习的多模态推理强化学习后训练项目。

项目以 `Qwen/Qwen3-VL-4B-Instruct` 为基础模型，构建视觉数学、几何和空间关系等可程序验证的数据，依次开展 SFT、GRPO/DAPO 训练，并比较答案、证据、反事实与动态课程奖励对源外准确率、视觉依赖性和训练效率的影响。

## 核心研究问题

- 模型答对时是否真正使用了图像？
- 模型引用的视觉证据是否与答案相关且足够精简？
- 关键视觉条件改变后，模型答案是否随之正确改变？

## 仓库结构

```text
configs/        SFT、GRPO、DAPO 与 DeepSpeed 配置
data_engine/    场景图、数据生成、渲染、反事实和验证模块
datasets/       数据清单、生成图片和元数据
rewards/        答案、证据、反事实、格式与长度奖励
training/       SFT、GRPO、DAPO 训练及课程采样
evaluation/     推理、准确率、证据、反事实和置信区间评测
tests/          单元测试与集成测试
scripts/        数据、训练和评测入口脚本
reports/        阶段总结、数据报告与实验分析
```

## 当前状态

更新于 2026-11-13。阶段七选用第二轮 final LoRA 作为各实验共同的 SFT 起点。训练集采样诊断完成 64 道原题的 256 次生成，15 道题出现组内答案奖励差异。阶段七提供 B1 合并、Parquet 导出、verl 单卡 GRPO、续训和结果核验入口，在线更新与同步待云端实测。[阶段七云端执行指南](docs/stage7_grpo.md)

阶段六已完成五项奖励的 CPU 离线验收。7,200 条标准回答全部取得 M2 满分，6,912 条构造回答通过正误排序及投机对照，并回放了 450 条真实 SFT 回答。阶段五正式效果验收记录为未通过。[阶段六报告与复现命令](reports/stage6_reward_report.md) · [阶段五总报告](reports/stage5_sft_final_report.md)

五轮均从固定 revision `ebb281ec70b05090aa6165b016eac8ec08e71b17` 的 Qwen3-VL-4B-Instruct 新建语言侧 LoRA，冻结视觉侧；每轮训练 7,200 条、1 epoch，约 113 次更新。依次对照标准轨迹、缩短计数分析、单对象换色、证据按类排序、类别换行。

| 已实测结果 | 数值与口径 |
|---|---|
| B0 → 第一轮正式正常图原题准确率 | 390/600 → 456/600，65% → 76% |
| 第一轮 → 第二轮正式截断 | 36/1,800 → 19/1,800，门槛最多 18 条 |
| 第五轮 validation 原题准确率 | 167/200，低于候选初筛线 168/200 |
| 第五轮计数原题答案与证据同时正确 | 31/50，第二轮 29/50、第四轮 31/50 |
| 第五轮全变体截断 | 1/600 |

第一轮保留为正式 SFT 基线，第二轮保留为紧凑写法对照，第三至第五轮记录 validation 结果。阶段六已验证漏列、多列、重复 ID、等差漏报和书面小计矛盾。逐类小计支持性和证据完整性单独记录。第五轮详细评分与离线核验汇总已随仓库归档，模型、图片、完整预测和云端压缩包存放于本地或云端实验目录。[第五轮评分](reports/stage5_round5_results.md) · [阶段六评分汇总](reports/stage6_reward_validation.json)

SFT 已实现程序验证轨迹、assistant-only 图文监督、LLM-only LoRA、梯度/长度审计、JSONL 与 SwanLab 指标、保存重载与续训，以及同协议 B0/B1 评测和成对验收。操作命令见 [阶段五 SFT 指南](docs/stage5_sft.md)，代码实现历史见 [阶段五实现记录](reports/stage5_summary.md)。

当前 SFT 数据为 `datasets/generated/stage5_sft_v002`：训练轨迹已从 3,600 条扩到 **7,200 条（2,400 个反事实组）**，验证集仍为 600 条，五个测试集合计仍为 1,800 条。旧题目与图片保留，只追加训练组；生成配置见 [stage3_train7200.yaml](configs/data/stage3_train7200.yaml)，复核记录见 [训练集扩容报告](reports/training_expansion_v002.md)。新轨迹引用 `datasets/generated/stage3_train7200_v002` 中的图片，上传云端时需要一并保留。

阶段四已完成真实 B0，以及第一轮 B1 的正常图、纯文字和随机图对照。第一轮 100 条已填核验中，6 条由用户核验、94 条由 Codex 辅助核验，核验来源按实际记录解释。评测支持冻结协议、答案/证据/反事实指标、组级置信区间、分层报告与效率/截断统计。操作命令见 [阶段四评测说明](docs/stage4_evaluation.md)，云端结果见 [第一轮完整复盘](reports/stage5_round1_diagnostic_retrospective.md)。

阶段 3 的 CPU 数据链路已实现：四个任务族、难度 1–5、组级切分、四种源外测试、文本先验诊断和质量报告。默认发布为 2,000 道原题及其两个反事实，共 6,000 条图片记录。真实模型的有图/text-only 对照需要在有模型权重的环境运行，完成后才能确认视觉依赖验收。阶段 2 的原入口和数据格式继续可用。

## 阶段 3 操作入口

完整设计、难度定义、切分配额和云端操作见 [阶段三操作说明](docs/stage3_data_engine.md)，本次实际结果见 [阶段三总结](reports/stage3_summary.md) 和 [数据质量报告](reports/data_report_stage3_v001.md)。

```bash
python scripts/generate_stage3.py --output-dir datasets/generated/stage3_smoke_80 --num-base-samples 80
python scripts/generate_stage3.py --output-dir datasets/generated/stage3_2000
python scripts/generate_stage3.py --output-dir datasets/generated/stage3_2000 --validate-only
python scripts/run_inference.py --input-jsonl datasets/generated/stage3_2000/splits/test_iid.jsonl --dry-run
python scripts/run_inference.py --input-jsonl datasets/generated/stage3_2000/text_only/test_iid.jsonl --text-only --dry-run
```

已有输出目录不会被覆盖；本地若已有本次生成的数据，直接运行 `--validate-only`，再次生成请换目录。Windows 终端遇到中文或数学符号编码问题时使用 `python -X utf8 ...`。计数单位为原始问题/反事实组，默认每类 500 组；难度 5 的 100 组全部保留在 `test_difficulty`，不会进入训练或调参集。

## 数据生成（阶段 2，CPU 即可）

只生成数据时，无需安装模型和 GPU 依赖：

```bash
python -m pip install -r requirements-data.txt
```

先生成 10 个原始样本做检查，再生成 100 个原始样本：

```bash
python scripts/generate_data.py --output-dir datasets/generated/stage2_smoke_10 --num-base-samples 10
python scripts/generate_data.py --output-dir datasets/generated/stage2_100 --num-base-samples 100
```

`--num-base-samples` **只计算原始样本**。每个原图另带一个相关反事实和一个无关反事实，因此上述两次运行分别输出 **30 条、300 条记录及对应 PNG**。输出目录必须不存在；已有数据不会被覆盖，重跑时请使用新的目录。默认配置为 `configs/data/stage2.yaml`，可用 `--config`、`--seed` 覆盖。第一版支持难度 1、2，暂不做阶段三的源外切分。

| 任务族 | 答案来源 | 最小证据 | 相关反事实 |
| --- | --- | --- | --- |
| `count_by_color_shape` | 按颜色和形状筛选后计数 | 所有匹配对象 | 新增一个匹配对象 |
| `spatial_relation` | 比较目标与参照物的坐标 | 目标及参照物 | 交换两者位置 |
| `supplementary_angle` | `180 - 图中已知角度` | 已知角、直线 | 改变已知角并重新绘图 |

三个任务的无关反事实均改变背景颜色，答案及证据保持不变。图中显示对象 ID，供模型引用。角度数值仅出现在图片中；空间关系只使用明确的水平/垂直布局。计数原图含 1–5 个目标，相关变体含 2–6 个目标，暂不包含零计数题，保持证据集合非空。

每次生成得到：

```text
datasets/generated/stage2_100/
├── images/                  每条记录一张 PNG
├── samples.jsonl            场景图、问题、答案、证据、答案程序及反事实组
├── run.json                 有效配置、种子、数据版本、Git 状态、环境和运行状态
└── validation_report.json   数量/答案分布及逐项一致性验证结果
```

`samples.jsonl` 中 `image_path` 相对于清单文件所在目录。真值字段既位于记录顶层，也复制到 `metadata`，以便现有推理流程保留真值；`scene_graph` 可独立重新渲染，`object_regions` 保存对象及 ID 标签的图像区域，`image_sha256` 用于检测图片变化。答案程序是受限操作列表，不执行任意代码。完整字段及设计见 [阶段二说明](docs/stage2_data_engine.md)。

生成时立即验证每条样本及每个反事实组，保存后还会读回全部 PNG，与场景图重新渲染的像素逐一比对。可以独立复核已有数据：

```bash
python scripts/generate_data.py --output-dir datasets/generated/stage2_100 --validate-only
```

接入现有推理入口，先执行无需模型的检查：

```bash
python scripts/run_inference.py --input-jsonl datasets/generated/stage2_100/samples.jsonl --dry-run
```

实际模型推理时去掉 `--dry-run`，添加 `--output-jsonl results/stage2_base_model.jsonl`。测试使用标准库 `unittest`，无需额外安装 pytest：

```bash
python -m unittest discover -s tests -v
```

固定配置和种子可复现相同 JSONL 和 PNG；像素级复现需保持 Pillow 版本及字体一致，`run.json` 的运行时间不参与复现比较。生成目录已被 Git 忽略。程序验证通过率表示数据内部一致性，不能替代模型评测准确率和人工图片检查。

## 推理环境

本地代码检查使用 Conda 环境 `D:\anaconda\envs\pytorch`。云服务器应创建独立环境，并根据服务器 CUDA 版本选择对应的 PyTorch 安装源，再安装其余依赖：

```bash
python -m pip install -r requirements.txt
```

当前依赖固定为 PyTorch 2.10.0、Transformers 5.3.0 和 Accelerate 1.13.0；已核验本地 AutoModel 映射为 `Qwen3VLForConditionalGeneration`。正式 4B 基线与五轮 SFT 已在 Linux CUDA 环境执行。复现实验使用固定 revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`，并核对各轮配置与环境快照。

默认图片预算为 262,144–1,048,576 像素，对应约 256–1024 个视觉 token；这是面积而非边长，Qwen3-VL 按 `16 × 2 = 32` 像素单元处理图片。程序直接设置实际 image processor 的 `size`，在生成前校验图像 patch、网格与视觉占位 token 一致性。推理结果包含实际 `visual_tokens`、`image_grid_thw`、`processed_image_sizes`；运行快照记录 processor/tokenizer 类型、有效图片预算和模板哈希。抽查缩放后的数字、ID 和细线，不能只看原图。

迁移详情及云端复验见 [Qwen3-VL 迁移说明](docs/qwen3_vl_migration.md)。默认 4B Instruct；低成本调试可传 `--model Qwen/Qwen3-VL-2B-Instruct`，使用独立输出目录并重建该模型的基线。

## 单图推理

先检查配置、图片和最终提示词，不加载模型：

```bash
python scripts/run_inference.py \
  --image path/to/image.png \
  --question "图中有多少个红色圆形？" \
  --dry-run
```

运行模型并保存结构化结果：

```bash
python scripts/run_inference.py \
  --image path/to/image.png \
  --question "图中有多少个红色圆形？" \
  --sample-id count_circle_000001 \
  --output-jsonl results/qwen3vl4b_single_image.jsonl
```

## JSONL 批量推理

输入清单中的相对图片路径以清单文件所在目录为基准：

```json
{"sample_id":"count_circle_000001","image_path":"../images/count_circle_000001.png","question":"图中有多少个红色圆形？","metadata":{"answer":"3"}}
```

运行批量推理：

```bash
python scripts/run_inference.py \
  --input-jsonl datasets/manifests/manual_10.jsonl \
  --output-jsonl results/qwen3vl4b_base_model_10.jsonl
```

中断后继续时使用 `--resume`。程序会跳过已有的成功样本，并重新尝试失败样本。模型或像素预算变化时会拒绝续跑；本次迁移请使用新的 `qwen3vl4b_` 结果文件：

```bash
python scripts/run_inference.py \
  --input-jsonl datasets/manifests/manual_10.jsonl \
  --output-jsonl results/qwen3vl4b_base_model_10.jsonl \
  --resume
```

默认配置位于 `configs/inference/base.yaml`。每次运行会为每个样本保存回答、耗时、输入/输出 token 数和各 GPU 峰值显存，并在结果旁生成 `.log` 与 `.run.json` 文件，记录有效配置、Git commit、模型 revision、Python/CUDA/GPU 和核心依赖版本。

## 输出解析（阶段 1.3）

新推理结果的每条 JSONL 记录包含 `parsed`：

```json
{"evidence":["object_1","object_3"],"analysis":"简短推理","answer":"65","answer_raw":"65 度","answer_unit":"度","parse_success":true,"errors":[]}
```

解析器要求 `<evidence>`、`<analysis>`、`<answer>` 各出现一次且顺序正确。缺少/重复标签、空字段、多答案及标签外多余文字会返回 `parse_success=false` 和错误代码；原始 `response` 始终保留。带单位的数值答案会去掉单位作为标准答案，同时保存 `answer_raw` 与 `answer_unit`。

已有推理结果无需重新运行模型，可单独解析：

```bash
python scripts/parse_outputs.py \
  --input-jsonl results/qwen3vl4b_base_model_10.jsonl \
  --output-jsonl results/qwen3vl4b_base_model_10.parsed.jsonl
```

也可以使用 `--text` 解析单条输出。这个解析器只检查结构与答案唯一性，不判断答案是否正确；准确率与证据真值比较在后续评测阶段实现。

## 基线行为记录（阶段 1.4）

在云端完成推理后，用同一份带 `answer`（顶层或 `metadata.answer`）的清单与推理结果离线生成记录，无需再次加载模型：

```bash
python scripts/record_baseline.py \
  --manifest datasets/manifests/manual_10.jsonl \
  --inference-jsonl results/qwen3vl4b_base_model_10.jsonl \
  --output-dir results/baseline_10_report
```

输出目录必须不存在；会生成 `records.jsonl`（保留完整推理记录和重新解析结果）、`table.csv`（方便人工检查）和 `summary.json`（计数、严格准确率、有效答案准确率及输入 SHA256）。清单中的 `sample_id` 必须唯一，推理结果允许失败后重试，但拒绝多次成功或混入清单外样本。缺失、推理异常、格式错误、答案错误分别记录，不能混为“答错”。`strict_accuracy` 以清单全体为分母；`valid_answer_accuracy` 只以格式有效的答案为分母。已有推理文件里若带 `parsed`，会与原文重新解析的结果核对，防止旧解析结果混入。

可选的人工观察清单每行形如：

```json
{"sample_id":"count_circle_000001","visual_use_observation":"apparent_reference","notes":"提到了图中对象的颜色"}
```

通过 `--annotations-jsonl path/to/review.jsonl` 传入。观察值为 `apparent_reference`、`no_visible_reference`、`uncertain`；未标注为 `not_assessed`。表中的 `image_dependence_assessment` 始终为 `not_determined`：这些观察只描述输出文本的表象，**不能证明模型真的看图**。后续应通过图像移除/文本对照及反事实配对实验评估视觉依赖性。阶段 1 的 10 张人工图片目前尚未随仓库提供；本脚本不生成虚构图像、真值或模型结果。相同记录程序可复用于后续批量推理。
