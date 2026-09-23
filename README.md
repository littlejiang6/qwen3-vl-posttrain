# EviGRPO-VL

基于证据可验证奖励与反事实课程学习的多模态推理强化学习后训练项目。

项目以 `Qwen2.5-VL-3B-Instruct` 为基础模型，构建视觉数学、几何和空间关系等可程序验证的数据，依次开展 SFT、GRPO/DAPO 训练，并比较答案、证据、反事实与动态课程奖励对源外准确率、视觉依赖性和训练效率的影响。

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

阶段 1.3：已提供面向云端 GPU 的推理入口和结构化输出解析器。

## 推理环境

本地代码检查使用 Conda 环境 `D:\anaconda\envs\pytorch`。云服务器应创建独立环境，并根据服务器 CUDA 版本选择对应的 PyTorch 安装源，再安装其余依赖：

```bash
python -m pip install -r requirements.txt
```

当前推理基线版本为 PyTorch 2.10.0、Transformers 5.3.0 和 Accelerate 1.13.0。正式评测前还应将 `model.revision` 从 `main` 改为验证过的 Hugging Face commit hash，并生成 `requirements-lock.txt`。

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
  --output-jsonl results/single_image.jsonl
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
  --output-jsonl results/base_model_10.jsonl
```

中断后继续时使用 `--resume`。程序会跳过已有的成功样本，并重新尝试失败样本：

```bash
python scripts/run_inference.py \
  --input-jsonl datasets/manifests/manual_10.jsonl \
  --output-jsonl results/base_model_10.jsonl \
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
  --input-jsonl results/base_model_10.jsonl \
  --output-jsonl results/base_model_10.parsed.jsonl
```

也可以使用 `--text` 解析单条输出。这个解析器只检查结构与答案唯一性，不判断答案是否正确；准确率与证据真值比较在后续评测阶段实现。
