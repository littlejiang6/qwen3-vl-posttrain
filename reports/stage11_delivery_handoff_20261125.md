# 阶段 11 项目交付与面试包装交接文档 · 2026-11-25

**新对话直接从纯本地离线执行“阶段 11：最终交付与面试包装”开始（零 GPU 费用，无需连接云端实例）。**  
截至 2026-11-25 08:46（北京时间），本项目全部训练与评测实验已圆满闭环并完成 **100% 本地逐文件 SHA-256 校验备份**：
- 新版大 Batch 正式消融主线（`batch=12, lr=2e-5 cosine, kl_coef=0.005, T=1.0`，45 万 token 等预算）：`B3-triple`、`M1`、`M2` 三臂全部完跑并校验归档；
- 完整内部 **Stage 10 线性评测**（5 模型 × 3 条件 × 1,800 题 = **27,000 条**）：全部完跑、拉回本地、通过 34/34 SHA-256 校验并产出全部 600 组配对 bootstrap 95% CI；
- 完整外部 **We-Math 1.0 `testmini` 线性评测**（5 模型 × 1,740 题 = **8,700 条**，固定版本 `527c44d4...`）：全部完跑、拉回本地、通过 34/34 SHA-256 校验并产出全部 525 组配对 bootstrap 95% CI；
- 全部 5 台云端 GPU 实例均可安全释放，后续阶段 11 全部在本地 `d:\practice-project\qwen3-vl-posttrain` 离线完成。

---

## 一、本地已校验完整产物索引（全部可离线直接读取）

| 类别 | 本地目录 / 核心文件 | 规模与校验状态 |
|---|---|---|
| **执行计划与历史交接** | [项目一执行计划_Qwen3-VL修订版.md](../docs/项目一执行计划_Qwen3-VL修订版.md) · [stage8_m2_b12_handoff_20261124.md](stage8_m2_b12_handoff_20261124.md) · [stage7_8_formal_acceptance_20261122.md](stage7_8_formal_acceptance_20261122.md) · [stage5_sft_final_report.md](stage5_sft_final_report.md) · [stage6_reward_report.md](stage6_reward_report.md) | 完整决策链与历史对照 |
| **新版 `B3-triple` 训练备份** | `artifacts/stage78_20261122/b3_triple_b12_lr2e5_20261124/`（[backup_manifest.json](../artifacts/stage78_20261122/b3_triple_b12_lr2e5_20261124/backup_manifest.json) · [training-result.json](../artifacts/stage78_20261122/b3_triple_b12_lr2e5_20261124/training-result.json) · [gate-report.json](../artifacts/stage78_20261122/b3_triple_b12_lr2e5_20261124/gate-report.json)） | **847/847 文件 SHA-256 OK**（`316.77 MB`，含 5 个 LoRA 保存点，最终 `step 119`） |
| **新版 `M1` 训练备份** | `artifacts/stage78_20261122/m1_b12_lr2e5_20261124/`（[backup_manifest.json](../artifacts/stage78_20261122/m1_b12_lr2e5_20261124/backup_manifest.json) · [training-result.json](../artifacts/stage78_20261122/m1_b12_lr2e5_20261124/training-result.json) · [gate-report.json](../artifacts/stage78_20261122/m1_b12_lr2e5_20261124/gate-report.json)） | **853/853 文件 SHA-256 OK**（`317.00 MB`，含 5 个 LoRA 保存点，最终 `step 121`） |
| **新版 `M2` 训练备份** | `artifacts/stage78_20261122/m2_b12_lr2e5_20261123/`（[backup_manifest.json](../artifacts/stage78_20261122/m2_b12_lr2e5_20261123/backup_manifest.json) · [training-result.json](../artifacts/stage78_20261122/m2_b12_lr2e5_20261123/training-result.json) · [gate-report.json](../artifacts/stage78_20261122/m2_b12_lr2e5_20261123/gate-report.json)） | **853/853 文件 SHA-256 OK**（`332.40 MB`，含 5 个 LoRA 保存点，最终 `step 121`） |
| **Stage 10 内部正式评测（27,000 条）** | `artifacts/stage10_b12_linear_20261124/`（[backup_manifest.json](../artifacts/stage10_b12_linear_20261124/backup_manifest.json) · [paired-image.json](../artifacts/stage10_b12_linear_20261124/scores/paired-image.json) · [paired-text_only.json](../artifacts/stage10_b12_linear_20261124/scores/paired-text_only.json) · [paired-random_image.json](../artifacts/stage10_b12_linear_20261124/scores/paired-random_image.json) · [visual-dependence.json](../artifacts/stage10_b12_linear_20261124/scores/visual-dependence.json)） | **34/34 文件 SHA-256 OK**（`41.86 MB`，15 份 `predictions.jsonl`，`selection_sha256 = 1d0681509a6e...`） |
| **We-Math 外部正式评测（8,700 条）** | `artifacts/wemath_b12_linear_20261124/`（[backup_manifest.json](../artifacts/wemath_b12_linear_20261124/backup_manifest.json) · [wemath-paired.json](../artifacts/wemath_b12_linear_20261124/scores/wemath-paired.json)）与固定原始数据 `datasets/external/wemath_testmini_527c44d4/` | **34/34 文件 SHA-256 OK**（`24.34 MB`，5 份 `predictions.jsonl` + 官方格式 JSON，`selection_sha256 = 5537327f8ebd...`） |
| **冻结协议与共享底座** | `artifacts/stage78_20261122/stage10_kit/`（[protocol.json](../artifacts/stage78_20261122/stage10_kit/protocol/protocol.json)） · 首轮欠更新 5 组归档 `artifacts/stage78_20261122/{B3,B3-triple,B4,M1,M2}/` | 可直接用于“欠更新诊断 → 大 batch 突破”前后对比图与案例抽取 |

### 最终正式 LoRA 权重 SHA-256 指纹（均基于同一合并底座 `B1`，`r=16, alpha=32`, 144 模块）
- **`B3-triple`（`global_step_119`）**: `df7fa2f78fa32a7b30bb8fa183b688527b65d41a41405d2918fa506c46da7e6c`
- **`M1`（`global_step_121`）**: `25adc1523f658955379ca31b130543d528ff6aec3ed80322355de6d6565ef424`
- **`M2`（`global_step_121`）**: `9ed6ab557fd102f8665bb131b3b769fa31c0d1c499082a06c9d96917568db468`

---

## 二、已验收的核心实验总表（直接用于主报告与画图）

### 1. 训练动力学与算力账本（新版 `batch=12, lr=2e-5 cosine, kl_coef=0.005, T=1.0`）

| 臂 | 奖励公式 | 步数 / 回答 tok | 全零步 / 有效题组 | `mean \|\|2BA\|\|_F` | 末 10 步 KL / Max KL | 训练步耗时 |
|---|---|---:|---:|---:|---:|---:|
| **`B3-triple`** | `answer (1.0)` | `119` / `450,157` | `13.4%` (`16/119`) · `24.0%` | `0.03820` | `0.00485` / `0.00717` | `7.86` GPU-h (vGPU-32G) |
| **`M1`** | `answer + 0.05 fmt - 0.10 len + 0.30 ev` | `121` / `451,233` | `6.6%` (`8/121`) · `35.3%` | `0.04147` | `0.00766` / `0.01504` | `6.31` GPU-h (RTX 4080S) |
| **`M2`** | `M1 + 0.20 counterfactual` | `121` / `451,132` | `5.8%` (`7/121`) · `43.0%` | `0.03991` | `0.00798` / `0.01929` | `7.86` GPU-h (vGPU-32G) |

- **实测 GPU 总账本**：
  - 新版三臂训练合计：**`22.03` GPU-h**（单臂仅 6.3–7.9h，较首轮 5 组 `lr=1e-6` 的 ~72 GPU-h 更高效且更新幅度放大 5.5×）；
  - Stage 10 线性评测（27,000 条）：**`38.51` GPU-h**（`image 11.47h + text_only 16.20h + random_image 10.87h`；若无 `qwen3_vl_patch_embed_linear_v1` 6.5×–8.9× 提速，原版 Conv3d 仅 `image+random_image` 就需 ~150 GPU-h）；
  - We-Math 1.0 `testmini` 线性评测（8,700 条）：**`14.85` GPU-h**（五机并行墙钟仅 ~3.7h）。

### 2. Stage 10 内部 1,800 题（600 组）正式主表（`image` 条件）

| 模型 | 原题 Acc (600) | 全变体 Acc (1,800) | Evidence F1 | Pair Acc | Triplet Acc | 格式有效 | 截断率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`B0`**（冻结口径） | `65.50%` | `67.17%` | `0.7813` | `60.42%` | `57.17%` | `94.78%` | `5.22%` |
| `B0`（去 `deg/°` 诊断口径） | `80.50%` | `82.00%` | `0.7813` | — | — | `94.78%` | `5.22%` |
| **`B1`**（SFT 合并底座） | `73.17%` | `73.39%` | `0.9082` | `67.83%` | `63.33%` | `98.50%` | `0.94%` |
| **`B3-triple`** | `79.00%` | `79.17%` | `0.9160` | `74.33%` | `70.50%` | `98.11%` | `1.11%` |
| **`M1`**（`+Evidence`） | **`80.50%`** | **`80.61%`** | **`0.9320`** | **`75.58%`** | **`71.67%`** | `98.22%` | `1.00%` |
| **`M2`**（`+Ev+CF`） | `78.33%` | `78.44%` | `0.9282` | `73.00%` | `69.50%` | **`98.67%`** | `1.00%` |

**核心配对 Bootstrap 95% CI（600 组，2,000 次，seed 42；`*` 为显著）**：
- `B3-triple − B1`: All **`+5.78pp*`** `[+3.9, +7.7]` · Triplet **`+7.17pp*`** `[+4.8, +9.7]` · F1 **`+0.0078*`** `[+0.0006, +0.0148]`
- `M1 − B1`: All **`+7.22pp*`** `[+5.1, +9.3]` · Triplet **`+8.33pp*`** `[+5.8, +11.0]` · F1 **`+0.0239*`** `[+0.0171, +0.0311]` · `test_difficulty` All **`+12.67pp*`**
- `M2 − B1`: All **`+5.06pp*`** `[+3.1, +7.1]` · Triplet **`+6.17pp*`** `[+4.0, +8.5]` · F1 **`+0.0201*`** `[+0.0135, +0.0271]`
- `M1 − B3-triple`: All `+1.44pp` `[-0.06, +2.94]` · F1 **`+0.0161*`** `[+0.0088, +0.0236]`（`template / style / parameter` 三项 OOD F1 全部单独显著）
- `M2 − M1`: All **`-2.17pp*`** `[-3.56, -0.72]` · Pair **`-2.58pp*`** `[-4.33, -0.92]` · Triplet **`-2.17pp*`** `[-4.17, -0.33]` · `test_difficulty` All **`-5.33pp*`**

**分切分（全变体 Acc / F1）与分任务族**：
- `test_iid` (600): `B1 83.3% / 0.941` → `B3-triple 88.3% / 0.950` → **`M1 89.2% / 0.957`** → `M2 86.8% / 0.958`
- `test_template` (300): `B1 82.7% / 0.935` → `B3-triple 86.3% / 0.934` → **`M1 89.0% / 0.957`** → `M2 88.3% / 0.954`
- `test_style` (300): `B1 82.7% / 0.947` → `B3-triple 87.3% / 0.949` → `M1 86.7% / 0.965` → `M2 86.7% / 0.962`（Trip `78%` 最高）
- `test_parameter` (300): `B1 69.0% / 0.911` → `B3-triple 74.7% / 0.902` → **`M1 77.7% / 0.932`** → `M2 75.3% / 0.918`
- `test_difficulty` (300): `B0 48.7%` · `B1 39.3% / 0.776` → `B3-triple 50.0% / 0.810` → **`M1 52.0% / 0.824`** → `M2 46.7% / 0.821`
- 分任务族（450/族）：`supplementary_angle` (`B0 19.8%` → `B1 76.7%` → `B3-triple 92.0%` → **`M1 92.9%` F1 `0.989`** vs `M2 88.0%`)；`spatial_relation` (`B0 69.6%` → `B1 62.2%` → **`M1 67.6%` F1 `0.863`**)；`count_by_color_shape` (`B0 79.3%` → `B1 56.0%` → **`M1 62.7%` F1 `0.876`**)；`visual_arithmetic` (`98.7%–100%`, F1 `1.000`)。

### 3. Stage 10 三条件视觉依赖防伪总表（1,800 题 / 600 组）

| 模型 | `image` Acc | `text_only` Acc（`image − text_only`） | `random_image` Acc（`image − random_image`） |
|---|---:|---:|---:|
| **`B0`** | `67.17%` | `10.89%` (`+56.28pp` `[+52.8, +59.9]`) | `4.72%` (`+62.44pp` `[+58.9, +65.9]`) |
| **`B1`** | `73.39%` | `7.89%` (`+65.50pp` `[+61.8, +69.1]`) | `10.39%` (`+63.00pp` `[+59.4, +66.6]`) |
| **`B3-triple`** | `79.17%` | `9.67%` (`+69.50pp` `[+65.9, +73.1]`) | `10.44%` (`+68.72pp` `[+65.0, +72.4]`) |
| **`M1`** | **`80.61%`** | `9.78%` (**`+70.83pp`** `[+67.3, +74.3]`) | `10.17%` (**`+70.44pp`** `[+66.7, +74.1]`) |
| **`M2`** | `78.44%` | `9.28%` (`+69.17pp` `[+65.6, +72.8]`) | `10.83%` (`+67.61pp` `[+63.9, +71.3]`) |

*(注：无图条件下 SFT/RL 模型因找不到视觉对象 ID 而在 `<evidence>` 中触发 16.8%–30.0% 截断复读，进一步佐证强视觉绑定而非文本捷径。)*

### 4. We-Math 1.0 `testmini` 外部正式总表（1,740 题 / 525 复合题，官方 Strict/Loose 口径）

| 模型 | 解析率 / 截断率 / 平均长度 | `Score (Strict)`（诊断） | `Score (Loose)` | 全 1,740 Acc | `S1` / `S2` / **`S3`** | `CM` ↑ / `IK` ↓ / `IG` ↓ / `RM` ↓ |
|---|---|---:|---:|---:|---:|---:|
| **`B0`** | `86.7%` / `13.3%` / `211 tok` | `43.62%` (`44.95%`) | `58.29%` | `66.38%` | `71.6%` / `58.1%` / `46.1%` | `37.0%` / `32.4%` / `13.3%` / `31.9%` |
| **`B1`** | `97.9%` / `2.1%` / `123 tok` | **`44.19%`** (`44.29%`) | `58.48%` | **`67.36%`** | `73.7%` / `58.3%` / `40.0%` | `36.2%` / `31.4%` / `16.0%` / `31.2%` |
| **`B3-triple`** | `97.6%` / `2.4%` / `125 tok` | `41.90%` (`42.29%`) | `56.57%` | `66.03%` | `72.8%` / `54.2%` / `41.8%` | `33.5%` / `33.0%` / `16.8%` / `33.3%` |
| **`M1`** | `97.5%` / `2.5%` / `124 tok` | `41.81%` (`42.00%`) | `58.00%` | `66.55%` | `73.5%` / `53.6%` / `43.6%` | `33.0%` / `31.8%` / `17.7%` / `34.7%` |
| **`M2`** | `97.8%` / `2.2%` / `125 tok` | `42.38%` (`42.76%`) | **`59.14%`** | `67.07%` | `73.1%` / `56.4%` / **`46.1%`** | `34.9%` / `31.8%` / **`15.0%`** / `34.4%` |

**525 组配对 Bootstrap 95% CI 关键显著项**：
- 相对 `B0`：**全部后训练模型无任何指标显著退化**（且推理长度压缩 41%、截断率从 `13.3%` 降至 `2.1%–2.5%`、解析率从 `86.7%` 升至 `97.5%–97.9%`）；
- **`M2 − M1`**：多步复合题 `Multi(S2+S3)` **`+2.67pp*`** `[+0.19, +5.14]`；
- **`M2 − B3-triple`**：多步复合题 `Multi(S2+S3)` **`+2.86pp*`** `[+0.19, +5.33]`，`Score(Loose)` **`+2.57pp*`** `[+0.19, +4.86]`；
- **`M1 − B1`**：`CM (Strict)` **`-3.24pp*`** `[-6.10, -0.19]`（轻微域特化回调），而 `M2 − B1` 全部不显著且 `S3` 从 `40.0%` 完整拉回 `46.1%`。

---

## 三、阶段 11 的四大核心故事线（技术报告与面试主轴）

1. **工程诊断与系统调优硬实力**：
   - 发现 PyTorch 2.9 + cu128 下 Qwen3-VL `Conv3d` 视觉投影卡顿，等价替换为线性投影 `qwen3_vl_patch_embed_linear_v1`（fp64 最大误差 `4.44e-16`），实测推理提速 **6.5×–8.9×**，把 27,000+ 条评测从 ~150+ GPU-h 压到 38.5 GPU-h；
   - 通过计算 144 层 LoRA 有效范数 `mean ||2BA||_F`（仅 `0.006–0.007` vs SFT `0.224`）定位首轮 5 组 `lr=1e-6` 欠更新，并通过两轮短探针升级到 `batch=12, lr=2e-5 cosine, kl=0.005`，将全零步从 `47%` 压到 `5.8%–6.6%`、LoRA 范数提升 5.5× 至 `0.038–0.041`、KL 稳控 `< 0.02`。
2. **SFT 遗忘与 Evidence GRPO (`M1`) 的全面修复**：
   - SFT（`B1`）建立三段证据格式（F1 `0.781 → 0.908`）但造成计数/空间/难题遗忘（`test_difficulty` `48.7% → 39.3%`）；
   - `M1` 在 1,800 题上相对 `B1` 实现全题 `+7.22pp*`、Triplet `+8.33pp*`、F1 `+0.0239*`、`test_difficulty` `+12.67pp*`（正式反超原始 `B0`），同时相对 `B3-triple` 在 3 个 OOD 切分上显著提升 Evidence F1（`+0.0161*`）且不牺牲准确率（`+1.44pp`），视觉依赖降幅达全场最高的 `+70.83pp / +70.44pp`。
3. **Counterfactual Reward (`M2`) 的双面效应（高价值研究亮点）**：
   - 域内 Stage 10 上，`M2` 相对 `M1` 回落 `-2.17pp*`（尤其 `test_difficulty -5.33pp*`），根因是**同下标单 rollout 跨样本配对引入的 credit-assignment 噪声**；
   - 但在外部真实多步基准 We-Math 上，`M2` 反而在三组 RL 中表现最优——多步复合题显著击败 `M1`（`+2.67pp*`）与 `B3-triple`（`+2.86pp*`），并将 SFT 丢失的 3 步难题 `S3` 完整恢复至 `46.06%`，揭示了反事实奖励作为**跨变体正则化项**的“域内最优化 vs 域外多步泛化”权衡！
4. **诚实局限性与明确下一步**：
   - `count_by_color_shape` 在 SFT 阶段从 `B0 79.3%` 掉至 `56.0%`，RL 拉回至 `62.7%` 但尚未追平 `B0`；
   - 单随机种子与未补跑修复阈值的新版 `B4`（以及阶段 9 课程/DAPO）如实归入局限性与后续工作（如将 `M2` 改为跨 rollout 期望配对或降低权重 `0.05–0.10`、多随机种子复验）。

---

## 四、阶段 11 待交付物清单（按执行计划 11.1–11.6）

1. **高质量可视化主图**（写入 `reports/figures/`，由纯离线 Python 脚本从已校验本地 JSON/JSONL 生成，确保可一键复现）：
   - 图 1：训练动力学四联图（`B3-triple / M1 / M2` 的 KL、梯度范数、有效题组率/全零步、5 个 checkpoint LoRA `mean ||2BA||_F` 轨迹，附旧版 `lr=1e-6` 欠更新对照）；
   - 图 2：Stage 10 1,800 题五模型全切分（All / IID / Template / Style / Parameter / Difficulty）准确率 + Evidence F1 柱状图（带 95% CI 误差棒）；
   - 图 3：Stage 10 视觉依赖防伪对照图（`image` vs `text_only` vs `random_image` 三条件降幅）+ 分任务族雷达/分组图（展现 `B0 → B1 → M1` 的 SFT 遗忘与 RL 修复）；
   - 图 4：We-Math 1.0 `testmini` 四维指标堆叠图（`CM / IG / IK / RM`）+ `S1 / S2 / S3` 多步折线图（直观展现 `M1` 域内领先 vs `M2` 域外多步领先的互补权衡）；
   - 图 5：典型失败案例与正误翻转对比展板（从本地 `predictions.jsonl` 抽取真实样本：SFT 计数退步、M1 修复难题、M2 配对噪声导致的难题失分、无图复读防伪案例）。
2. **正式技术报告**（`reports/final_technical_report_qwen3vl_posttrain.md`，对应计划 11.5 的 13 节完整结构：摘要 → 研究问题 → 相关方法 → 数据与反事实设计 → 模型与训练 → 奖励函数 → 实验设置 → 主结果 → 消融与外部评测 → 失败案例与诊断 → 算力与成本 → 局限性 → 结论）。
3. **数据卡、模型卡与仓库 README 更新**（`docs/data_card.md`、`docs/model_card.md`、更新根 `README.md` 与复现入口，清理/归档零散临时说明）。
4. **面试包装材料**（`docs/interview_prep.md`）：
   - **90 秒电梯陈述版**；
   - **5 分钟完整项目讲解版**（含完整数字与起承转合）；
   - **深度技术追问 Q&A（20+ 高频硬核追问）**，覆盖计划 11.6 全部必答问题 + 本项目真实踩坑（Conv3d 线性等价优化、欠更新范数诊断、FSDP+vLLM pageable sleep OOM、Evidence vs Counterfactual 域内/域外权衡）。

---

## 五、可直接粘贴到新对话的启动提示词

> 请先读 `reports/stage11_delivery_handoff_20261125.md`。本项目全部训练（`B3-triple / M1 / M2` 新版 `batch=12, lr=2e-5`）、Stage 10 内部 1,800 题三条件（27,000 条）以及 We-Math 1.0 `testmini` 外部评测（8,700 条）均已完跑并通过本地 SHA-256 校验，不再需要任何云端 GPU 操作。  
> 接下来请你按交接文档第四节的清单，纯本地离线推进 **阶段 11 项目交付与面试包装**：  
> 1. 编写可复现的本地分析与出图脚本，从本地已校验产物生成阶段 11 全套高分辨率主图（保存至 `reports/figures/`）并抽取典型正误翻转与失败案例；  
> 2. 撰写结构完整的最终技术报告 `reports/final_technical_report_qwen3vl_posttrain.md`（覆盖计划 11.5 全部 13 节，所有数字与 95% CI 严格对齐本地校验 JSON）；  
> 3. 整理数据卡 `docs/data_card.md`、模型卡 `docs/model_card.md` 并更新根 `README.md`；  
> 4. 产出三版本面试材料 `docs/interview_prep.md`（90 秒版 / 5 分钟版 / 深度追问版）。
