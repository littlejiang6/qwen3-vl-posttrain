# 阶段五代码实现记录

2026-11-09 进度更新：五轮独立 LoRA SFT 实验已完成并收尾，正式效果验收未通过。云端实测与结论见 [阶段五总报告](stage5_sft_final_report.md)。下文为 2026-10-30 的实现与本地验证历史，其中待办以文末更新为准。

日期：2026-10-30。

SFT 冷启动代码已实现，真实 4B 训练与模型效果验收尚未执行。云端完整流程见 [阶段五操作说明](../docs/stage5_sft.md)。

后续训练集已单独扩容为 7,200 条轨迹，当前发布为 `stage5_sft_v002`，详见 [训练集扩容报告](training_expansion_v002.md)。下文 3,600/600 条及测试数量描述的是首次代码实现时的历史检查；旧发布保留。

## 已实现

- `scripts/stage5.py prepare/train/compare`，独立 smoke 与正式 LoRA 配置，固定 PEFT 候选依赖。
- 完整复核阶段三发布；从 train/validation 生成程序验证的简短轨迹，保持原反事实组切分；预先保存验收阈值。
- 真实 processor 编码、视觉网格对齐、助手内容监督与 padding/视觉 token mask；先扫描长度再加载权重，超限报告或显式过滤，不截断。
- 只在 LLM attention 完整模块路径注入 LoRA，冻结视觉编码器、主 merger、DeepStack merger；保存可训练参数全名、分组和梯度审计。
- 单 GPU Trainer 训练，保存 train/eval loss、学习率、梯度范数、step 耗时、显存、环境与代码/数据/模板摘要；记录 NaN/Inf/OOM 等失败。
- 完整 checkpoint 与来源校验、优化器/RNG 续训、adapter 保存重载及 logits 比较。
- 阶段四/独立推理接入 SFT adapter，绑定 base commit 与 adapter 字节；保持原测试和对照不变；B0/B1 分 split 成对区间和验收报告。

## 实际本地检查

机器可读记录见 [stage5_cpu_validation.json](stage5_cpu_validation.json)。

| 项目 | 结果 |
|---|---|
| 全量测试 | 107 项通过，0 失败、0 错误、0 跳过 |
| 版本 | Torch 2.10.0+cu126、Transformers 5.3.0、Accelerate 1.13.0、PEFT 0.18.1 |
| 原有回归 | 原有 94 项全部通过 |
| 新增数据/身份/比较测试 | 9 项通过 |
| 随机小模型检查 | 4 项通过；真实 Qwen3-VL processor/model 接口，人工小词表，无预训练权重 |
| 完整阶段三发布复核 | 2,000 个原题组、6,000 张图片及切分复核通过 |
| SFT 输出 | 训练 3,600 条/1,200 组；验证 600 条/200 组；四类任务均衡 |
| CPU dry-run | smoke 24/12 条与完整 3,600/600 条检查通过；不加载 processor/模型 |
| 语法与空白 | Python 编译检查、`git diff --check` 通过 |

PEFT 仅安装在被 Git 忽略的项目缓存 `.cache/stage5_test_deps`，未修改已有 Conda 环境；验证时通过进程内 `PYTHONPATH` 使用。云端正常安装 `requirements-sft.txt`。

随机小模型检查实际执行了 LoRA 反向和优化，确认冻结参数无梯度、LoRA 参数变化；保存重载后 logits 完全一致；中途 checkpoint 续训后参数摘要与不中断训练一致。另检查 PAD/EOS 共用 ID 时 EOS 仍受监督、padding 被屏蔽，以及模板前缀漂移和超长输入被拒绝。

数据准备结果位于被 Git 忽略的 `datasets/generated/stage5_sft_v001`，JSONL 使用相对图片路径。同步到云端时一并上传阶段三数据，或在云端按文档重新生成。

## JSONL 与 SwanLab 指标更新（2026-10-30）

训练指标先追加到 `metrics.jsonl`，再同步到 SwanLab。曲线包括 train/validation loss、学习率、梯度范数、优化器步耗时、显存和 token 长度；另提供训练/验证集长度分布，记录 NaN/Inf、OOM 失败事件。正式训练每 10 个优化器步验证一次，保留训练前和结束后的验证；smoke 每步验证。

本次全量回归 **116 项通过，0 失败、0 错误、0 跳过**，详见 [sft_tracking_validation.json](sft_tracking_validation.json)。实际测试了 SwanLab 0.8.0 离线标量、长度分布图和结束状态写入，以及随机小模型的梯度累积指标、保存重载和续训。在线续训身份和上传异常处理使用模拟 SDK 测试；没有执行线上上传或预训练 4B 模型训练。Python 编译与 `git diff --check` 也通过。

云端安装 `requirements-sft.txt` 后先执行 `swanlab login`，其余运行命令和离线选项见 [阶段五指南](../docs/stage5_sft.md)。

## 首次实现时的云端待办（2026-10-30）

1. 在固定 4B commit 上验收实际图片缩放可读性和 processor 长度/mask。
2. 三步 LoRA smoke、保存重载及 checkpoint-1 续训检查。
3. 正式一轮 SFT，检查 loss 曲线、NaN/OOM、显存与实际耗时。
4. 当前代码下重新冻结阶段四协议，完成 B0/B1 正常图、无图、随机图评测及人工核验。
5. 按预先保存的阈值执行成对比较；证据不足或任一 gate 未通过时不进入 RL。

现有旧阶段四协议会因评测源码摘要变化而拒绝使用；保留旧结果，在当前代码上建立新协议及 B0。本地检查没有测量真实 4B 的准确率、证据 F1、视觉依赖、训练吞吐或显存需求，也没有宣告阶段五实验验收通过。

## 云端完成情况与后续工作（2026-11-09）

五轮均已完成真实 4B 语言侧 LoRA 训练。第一轮归档包含三步短跑、checkpoint 恢复、正式训练、参数更新及 adapter 重载，以及 B0/B1 三种输入条件的正式评测。第二轮完成正式正常图对照，第三至第五轮完成 validation 和相应诊断。

第一轮原题准确率为 456/600，截断 36/1,800；第二轮为 442/600，截断 19/1,800。第五轮 validation 原题答对 167/200，未过 168/200 的初筛线。阶段五实验收尾，完整验收仍未通过。100 条已填核验中，6 条来自用户、94 条来自 Codex 辅助核验。

下一步在训练切分开展 CPU 离线奖励验证，检查答案、证据完整性和按所列 ID 复算的小计一致性。已查看的 validation 回答用于回归检查，另用新样本验证排序泛化。正式 GRPO 启动前仍需固定候选并完成原协议验收。[五轮总报告](stage5_sft_final_report.md) · [第五轮详细评分](stage5_round5_results.md)
