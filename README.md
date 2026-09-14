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

阶段 1.1：已提供 Qwen2.5-VL 单图推理入口和基础配置。

## 单图推理

使用 Python 3.11 创建环境并安装依赖：

```bash
pip install -r requirements.txt
```

先验证配置、图片和最终提示词，不加载模型：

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
  --output-json results/example.json
```

默认配置位于 `configs/inference/base.yaml`。首次正式运行后，应记录实际的 Python、CUDA、PyTorch 和 Transformers 版本，并生成 `requirements-lock.txt`。
