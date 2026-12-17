# EviGRPO-VL

**基于证据可验证奖励与反事实一致性的多模态推理强化学习后训练（Qwen3-VL-4B-Instruct）**

> **项目交付状态（2026-11-25 · 全部实验已闭环）**：本项目已完成从自研可验证场景图数据引擎（9,600 张图）、5 轮 SFT 冷启动诊断、离线反投机奖励验收、`verl + FSDP2 + vLLM` 大 Batch GRPO 消融训练（`B3-triple` / `M1` / `M2`，等 45 万回答 token 预算）、完整内部 **Stage 10 评测（27,000 条三条件预测）** 到外部真实多步基准 **We-Math 1.0 `testmini` 评测（8,700 条预测）** 的全链路闭环，全部权重与评测产物均已通过 **100% 本地逐文件 SHA-256 校验归档**。

---

## 核心交付文档导航

| 交付物 | 路径 | 内容概要 |
|---|---|---|
| **最终技术报告（13 节完整版）** | [`reports/final_technical_report_qwen3vl_posttrain.md`](reports/final_technical_report_qwen3vl_posttrain.md) | 覆盖研究问题、数据引擎、工程诊断、奖励设计、35,700 条内外评测主表与 95% CI、失败案例、算力账本与局限性 |
| **高分辨率主图与离线复现脚本** | [`scripts/stage11_analyze_and_plot.py`](scripts/stage11_analyze_and_plot.py) · [`reports/figures/`](reports/figures/) | 纯离线一键生成全部 5 张 300-DPI 主图（训练动力学、Stage 10 主结果、视觉依赖与任务分解、We-Math 泛化、真实图文案例展板）与汇总 JSON |
| **数据卡（Data Card）** | [`docs/data_card.md`](docs/data_card.md) | 场景图 Schema、3,200 组 / 9,600 张反事实三元组、4 类 OOD 隔离切分、防泄漏核验与 We-Math 固定版本说明 |
| **模型卡（Model Card）** | [`docs/model_card.md`](docs/model_card.md) | `B1 / B3-triple / M1 / M2` 冻结策略、15 个 LoRA 保存点 SHA-256 指纹、线性投影补丁与重载指南 |
| **三版本面试包装材料** | [`docs/interview_prep.md`](docs/interview_prep.md) | 90 秒电梯陈述版 / 5 分钟完整讲解版 / 22 题深度硬核追问 Q&A（含真实系统踩坑与统计边界） |
| **执行手册与阶段报告** | [`docs/项目一执行计划_Qwen3-VL修订版.md`](docs/项目一执行计划_Qwen3-VL修订版.md) · [`reports/stage11_delivery_handoff_20261125.md`](reports/stage11_delivery_handoff_20261125.md) | 完整 0–11 阶段执行路线、阶段 5 SFT、阶段 6 奖励验收与阶段 7/8 调参演进历史 |

---

## 核心研究问题与四大发现

本项目面向 `Qwen/Qwen3-VL-4B-Instruct`（固定 revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`），在严格对齐的 **45 万生成回答 token 预算**与统一 GRPO 协议下，系统验证三个核心问题：*模型答对时是否真的看了图？引用的视觉证据是否精简且抗投机？关键视觉条件反事实改变后答案是否随之正确翻转？*

1. **系统优化与训练动力学双突破**：
   - 将 PyTorch 2.9 + cu128 下卡顿的 Qwen3-VL `Conv3d` 视觉投影等价替换为线性矩阵乘 `qwen3_vl_patch_embed_linear_v1`（fp64 最大误差 `4.44e-16`），实测推理提速 **6.51×–8.88×**，将 27,000 条 Stage 10 评测压至 **38.51 GPU-h**（节省 >115 GPU-h）；
   - 通过 144 层 LoRA 有效范数 $\text{mean}\,\|2BA\|_F$ 定位首轮 `lr=1e-6, batch=3` 严重欠更新（仅 `0.0061–0.0071`，全零优势步 `47%–59%`），升级为 `batch=12, lr=2e-5 cosine, kl_coef=0.005, T=1.0` 后，将全零步压至 **`5.8%–13.4%`**、更新范数放大 **5.5×–5.9×**（`0.0382–0.0415`）且全过程 $\text{Max KL} < 0.02$，新版三臂训练总计仅耗 **22.03 GPU-h**。
2. **Evidence GRPO（`M1`）全面修复 SFT 遗忘并占据域内帕累托前沿**：
   - 相对 SFT 合并底座 `B1`，`M1` 在 1,800 题（600 组）上实现全变体准确率 **`+7.22pp*`**（`73.39% → 80.61%`）、Triplet Accuracy **`+8.33pp*`**（`63.33% → 71.67%`）、Evidence F1 **`+0.0239*`**（`0.9082 → 0.9320`）与零训练难度外推 `test_difficulty` **`+12.67pp*`**（`39.33% → 52.00%`，反超原始 `B0` `48.67%`）；
   - 相对仅答案基线 `B3-triple`，`M1` 在准确率略优（`+1.44pp`）的同时显著提升总体与 3 项 OOD 切分的 Evidence F1（总差 **`+0.0161*`**）、把幻觉未知 ID 率压低 **57%**（`2.06% → 0.89%`），并录得全场最高视觉依赖降幅（`image − text_only = +70.83pp*`，`image − random_image = +70.44pp*`）。
3. **Counterfactual Reward（`M2`）揭示“域内最优化 vs 域外多步泛化”互补权衡**：
   - 域内 Stage 10 上，`M2` 受同下标单 rollout 跨样本配对噪声影响较 `M1` 回落 **`-2.17pp*`**；
   - 但在完全独立的外部多步基准 **We-Math 1.0 `testmini`**（1,740 题 / 525 复合题）上，`M2` 反而在三组 RL 中表现最优——多步复合题显著击败 `M1`（**`+2.67pp*`**）与 `B3-triple`（**`+2.86pp*`**），泛化不足率 `IG` 显著低于 `M1`（**`-2.67pp*`**），`Score(Loose)` 达全场最高 **`59.14%`**，并将 SFT 丢失的 3 步难题 `S3` 从 `40.00%` 完整恢复至 **`46.06%`**；同时全部后训练模型均将 We-Math 均长压缩 **41%**（`211 → 123–125 tok`）、截断率压低 5–6 倍。
4. **诚实边界**：密集双类计数任务（`count_by_color_shape`）经 RL 拉回至 `62.67%` 但尚未追平 `B0`（`79.33%`）；单随机种子复验、修复阈值的新版 `B4` 以及将 `M2` 改为跨 rollout 期望配对均列入后续改进方向。

---

## 核心实验总表

### 1. Stage 10 内部正式评测（5 模型 × 3 条件 × 1,800 题 = 27,000 条）

| 模型 | 原题 Acc (600) | 全变体 Acc (1,800) | Evidence F1 / EvEM | Pair / Triplet Acc | `test_difficulty` (D5) | 视觉依赖 (`img−txt` / `img−rnd`) |
|---|---:|---:|---:|---:|---:|---:|
| **`B0`**（冻结口径 / 去 `deg/°` 诊断） | `65.50%` / `80.50%` | `67.17%` / `82.00%` | `0.7813` / `43.56%` | `60.42%` / `57.17%` | `48.67%` | `+56.28pp*` / `+62.44pp*` |
| **`B1`**（SFT Round 2 合并底座） | `73.17%` | `73.39%` | `0.9082` / `66.11%` | `67.83%` / `63.33%` | `39.33%` | `+65.50pp*` / `+63.00pp*` |
| **`B3-triple`**（仅答案 GRPO） | `79.00%` | `79.17%` | `0.9160` / `67.89%` | `74.33%` / `70.50%` | `50.00%` | `+69.50pp*` / `+68.72pp*` |
| **`M1`**（`+Evidence` GRPO） | **`80.50%`** | **`80.61%`** | **`0.9320`** / **`73.56%`** | **`75.58%`** / **`71.67%`** | **`52.00%`** | **`+70.83pp*`** / **`+70.44pp*`** |
| **`M2`**（`+Ev+CF` GRPO） | `78.33%` | `78.44%` | `0.9282` / `72.33%` | `73.00%` / `69.50%` | `46.67%` | `+69.17pp*` / `+67.61pp*` |

![Stage 10 主结果与帕累托前沿](reports/figures/fig2_stage10_main_results.png)

### 2. We-Math 1.0 `testmini` 外部正式评测（5 模型 × 1,740 题 = 8,700 条）

| 模型 | 解析率 / 截断率 / 均长 | `Score (Strict)` | `Score (Loose)` | 全 1,740 Acc | `S1` / `S2` / **`S3`** | `CM` ↑ / `IK` ↓ / `IG` ↓ / `RM` ↓ |
|---|---|---:|---:|---:|---:|---:|
| **`B0`** | `86.7%` / `13.3%` / `211 tok` | `43.62%` | `58.29%` | `66.38%` | `71.6%` / `58.1%` / `46.1%` | `37.0%` / `32.4%` / `13.3%` / `31.9%` |
| **`B1`** | **`97.9%`** / **`2.1%`** / **`123 tok`** | **`44.19%`** | `58.48%` | **`67.36%`** | **`73.7%`** / **`58.3%`** / `40.0%` | `36.2%` / **`31.4%`** / `16.0%` / **`31.2%`** |
| **`B3-triple`** | `97.6%` / `2.4%` / `125 tok` | `41.90%` | `56.57%` | `66.03%` | `72.8%` / `54.2%` / `41.8%` | `33.5%` / `33.0%` / `16.8%` / `33.3%` |
| **`M1`** | `97.5%` / `2.5%` / `124 tok` | `41.81%` | `58.00%` | `66.55%` | `73.5%` / `53.6%` / `43.6%` | `33.0%` / `31.8%` / `17.7%` / `34.7%` |
| **`M2`** | `97.8%` / `2.2%` / `125 tok` | `42.38%` | **`59.14%`** | `67.07%` | `73.1%` / `56.4%` / **`46.1%`** | `34.9%` / `31.8%` / **`15.0%`** / `34.4%` |

![We-Math 外部评测与域内域外权衡](reports/figures/fig4_wemath_external_eval.png)

---

## 仓库目录结构

```text
qwen3-vl-posttrain/
├── configs/                # 数据生成、推理、SFT 与 verl GRPO 配置文件
├── data_engine/            # 场景图、4类任务生成器、Pillow渲染器、反事实干预与一致性校验
├── datasets/               # 生成数据（本地 9,600 图）与固定版本 We-Math 外部数据集
├── rewards/                # 五项可验证奖励单一真相源（answer / evidence / cf / format / length）
├── training/               # SFT 训练器与 verl GRPO 多模态/反事实配对适配模块
├── evaluation/             # 输出解析器、多条件推理引擎、反事实指标与组级 Bootstrap CI
├── scripts/
│   ├── generate_stage3.py             # 阶段 3 场景图与反事实数据生成及 --validate-only 校验
│   ├── stage6.py                      # 阶段 6 CPU 离线奖励压力测试与投机对照
│   ├── stage10.py                     # Stage 10 评测与配对评分入口
│   └── stage11_analyze_and_plot.py    # 阶段 11 纯离线分析、案例抽取与全套 5 张 300-DPI 主图生成
├── tests/                  # 158+ 项单元测试与集成测试
├── docs/                   # 执行手册、数据卡、模型卡、面试材料及各阶段操作文档
├── reports/
│   ├── final_technical_report_qwen3vl_posttrain.md   # 13 节最终技术报告
│   └── figures/                                      # 全套 5 张高清主图与分析汇总 JSON
└── artifacts/              # 本地已通过 SHA-256 校验的训练权重备份与 35,700 条评测产物（Git 忽略大文件）
```

---

## 快速本地离线复现命令（无需 GPU）

```bash
# 1. 一键复现阶段 11 全套 5 张 300-DPI 主图与分析汇总 JSON（纯离线，~10 秒）
python -X utf8 scripts/stage11_analyze_and_plot.py

# 2. 运行全量单元测试（覆盖数据引擎、输出解析、奖励防投机、评测与训练适配）
python -X utf8 -m unittest discover -s tests -v

# 3. 离线验证阶段 3 正式 9,600 张图像数据一致性（不覆盖既有数据）
python -X utf8 scripts/generate_stage3.py --output-dir datasets/generated/stage3_train7200_v002 --validate-only

# 4. 离线复现阶段 6 五项奖励压力测试与反投机审计（CPU ~1.5 万条/秒）
python -X utf8 -m unittest discover -s tests -p test_stage6_rewards.py -v
```

> 详细的云端 SFT、verl GRPO 与线性加速推理复现命令请参阅 [`docs/stage5_sft.md`](docs/stage5_sft.md)、[`docs/stage7_grpo.md`](docs/stage7_grpo.md)、[`docs/model_card.md`](docs/model_card.md) 与 [`reports/stage11_delivery_handoff_20261125.md`](reports/stage11_delivery_handoff_20261125.md)。
