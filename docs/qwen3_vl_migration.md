# Qwen3-VL 已实现功能迁移

日期：2026-10-29。默认模型为 `Qwen/Qwen3-VL-4B-Instruct`。

## 实现范围

- `configs/inference/base.yaml`：切换模型；图片预算设为 262,144–1,048,576 像素，约 256–1024 个视觉 token。
- `evaluation/inference_engine.py`：保留 AutoModel 加载路径，本地 Transformers 5.3.0 已确认其映射为 `Qwen3VLForConditionalGeneration`。processor 跟随模型解析后的 commit，直接设置 image processor 的有效 `size`。
- 生成前检查 `pixel_values`、`image_grid_thw` 与展开的图像占位 token 数量；有图缺少图片张量、patch 数不符、无图条件混入视觉输入时明确报错。
- 每条结果的 `metrics` 新增 `visual_tokens`、`image_grid_thw`、`processed_image_sizes`。总输入 token 数仍为 `input_tokens`，包含模板标记和视觉 token。
- 模型快照增加实际架构、processor/tokenizer 类型、有效图片预算、patch/merge 配置和聊天模板哈希。有图/无图两种条件仍使用相同提示词及输出协议。
- CLI、README、阶段三云端命令与变更记录已同步，结果文件使用 `qwen3vl4b_` 前缀；配置指纹检查继续拒绝混入旧模型或旧图片预算的结果。

CPU 数据引擎、数据协议及已生成的原图继续复用，现有未提交数据代码改动保留。此次没有重写数据集、伪造模型结果或扩展尚为占位文件的 SFT/GRPO 入口。

`min_pixels` / `max_pixels` 是面积，不是图片边长。Qwen3-VL 使用 patch size 16、merge size 2，对齐单元为 32 像素。processor 的 `size.shortest_edge` / `size.longest_edge` 在这个模型中保存面积预算；不按名称当作边长使用。[官方图片处理说明](https://github.com/QwenLM/Qwen3-VL)、[官方预处理配置](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/blob/main/preprocessor_config.json)

## 已完成验证

|检查|结果|
|---|---|
|完整标准库 unittest 测试|73 项通过，含 6 项迁移回归|
|原有数据与评测测试|随全量测试通过|
|阶段三 80 组数据的七种切分 × 两种模态 dry-run|14 个条件全部通过，共检查 240 条有图、240 条无图记录|
|本地实际 Transformers 接口|微型随机初始化 Qwen3-VL 保存/重载、有图与无图生成通过|
|实际图片预算处理|2,000×1,500 图片处理为宽 1,152×高 864，面积在预算内|
|实际图文对齐|64×64 测试图放大到 512×512，网格 `[1,32,32]`，256 个视觉 token；无图为 0|

机器记录分别位于 `reports/qwen3_vl_dry_run.json` 和 `reports/qwen3_vl_interface_smoke.json`。

接口检查使用本地 PyTorch 2.10.0+cu126、Transformers 5.3.0、Accelerate 1.13.0、Pillow 12.0.0，在 CPU 上加载微型随机权重和本地构造的测试 tokenizer/模板，不下载预训练权重。它验证真实类与现有引擎的接口，不验证官方模型模板、4B 显存/速度、答案准确率、训练或奖励效果。JSON 中的延迟也只是微型模型接口测试耗时。

## 云端复验

先安装已有依赖，并将 `configs/inference/base.yaml` 中的 revision 固定为准备验收的 Hugging Face 权重 commit。图片预算、模板和生成设置在有图/无图两组中保持相同。

```bash
python -m pip install -r requirements.txt
python scripts/run_inference.py --input-jsonl datasets/generated/stage3_2000/splits/test_iid.jsonl --limit 10 --dry-run
python scripts/run_inference.py --input-jsonl datasets/generated/stage3_2000/text_only/test_iid.jsonl --text-only --limit 10 --dry-run

python scripts/run_inference.py --input-jsonl datasets/generated/stage3_2000/splits/test_iid.jsonl --limit 10 --output-jsonl results/qwen3vl4b_smoke10_image.jsonl
python scripts/run_inference.py --input-jsonl datasets/generated/stage3_2000/text_only/test_iid.jsonl --text-only --limit 10 --output-jsonl results/qwen3vl4b_smoke10_text.jsonl
```

检查记录中的实际架构、processor 类型、网格/视觉 token、解析结果、GPU 峰值显存和截断情况。抽查 resize 后图像中的小数字、对象 ID 与细线，不能用原图检查代替。

10 条 smoke test 通过后，按 `docs/stage3_data_engine.md` 跑完整有图/无图对照。全量评测使用新的输出文件；不要把 10 条 smoke 输出当作完整测试集结果。`--resume` 只用于相同配置和输入条件，不能承接 Qwen2.5-VL 的历史结果。

2B 调试可用 `--model Qwen/Qwen3-VL-2B-Instruct`，并使用独立输出文件。正式 4B 仍需单独完成验收和 B0 基线。

## 后续阶段

完整 4B 权重推理、有图/无图能力对照、SFT 前向/反向、LoRA 保存/重载与在线 rollout 尚待目标环境执行；本次迁移不把这些项目标记为已完成。训练入口当前仍是占位文件，后续按修订执行计划实施。
