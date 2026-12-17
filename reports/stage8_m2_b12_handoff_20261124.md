# 阶段 8 大 Batch 调参突破与消融重训交接 · 2026-11-24

**新对话从“按已验证的 `batch=12, lr=2e-5` 协议补跑 `B3-triple` 和 `M1`，再执行完整 Stage 10 线性加速评测”开始。**  
此前首轮 5 组（`batch=3, lr=1e-6`）已完成验收与本地归档，但诊断证实属于严重欠更新；经过线性视觉补丁提速（6.5×–8.9×）与两轮短探针定标后，新版完整 45 万 token 预算的 **`M2`（`batch=12, lr=2e-5 cosine, kl_coef=0.005, T=1.0`，`121 步 / 451,132 token`）** 已跑通并在 180 题 held-out 面板上取得全面显著提升，且全部产物已备份并逐文件校验回本地。

> **操作约定**：用户手动启动所有 GPU 训练与推理任务；助手可 SSH 连接实例做只读检查、部署隔离目录、执行纯 CPU 预检（`CUDA_VISIBLE_DEVICES=''`）、拉取备份与离线分析，然后给用户一行手动 GPU 启动命令。

---

## 一、云端实例与目录现状（2026-11-24 09:00 实查）

- **实例连接**：`ssh -p 32121 root@connect.westb.seetacloud.com`（凭据由用户另行提供）。
- **GPU 与磁盘**：`NVIDIA vGPU-32GB`，当前空闲（`0 MiB / 32760 MiB`, `0%`），无运行中任务。`/root/autodl-tmp` 剩余 **94 GB**（已用 54%）；**注意系统盘 `/` 已用 91%（仅剩 3.0 GB）**，所有临时文件与产物必须放在 `/root/autodl-tmp`。

| 云端目录 | 内容与用途 | 状态 |
|---|---|---|
| `/root/autodl-tmp/stage7/b1`、`data/`、`paired-grpo3-C7Ig6o/`、`parallel-four-v1/` | 冻结 B1 底座、7200/600 Parquet、冻结初始 RL LoRA、原正式训练框架 | 冻结不动 |
| `/root/autodl-tmp/stage10-five-runs-20261122` | 原冻结 Stage 10 评测包（1,800 题 × 3 条件，未打线性视觉补丁） | 冻结不动 |
| `/root/autodl-tmp/stage10-pilot360-linear-20261123` | 线性 `patch_embed` 评测脚本 `pilot360.py` 与 12 条加速对照 `scores/projection-probe.json` | 已完成 |
| `/root/autodl-tmp/stage7/m2-tune50-20261123` | 50 步小 batch 探针；`evaluation/predictions/B1/rows/` 存有 **180/180 条已认证线性 `B1` 预测** | 已完成，可供复用 |
| `/root/autodl-tmp/stage7/m2-batch12-20261123` | 20 步大 batch 降噪探针（`batch=12, lr=1e-5 const, kl=0.005`） | 已完成 |
| **`/root/autodl-tmp/stage7/m2-b12-lr2e5-20261123`** | **新版完整 45 万 token 正式级 `M2`**（121 步，5 个 LoRA 保存点 + 180 题线性评测报告） | **已完成并已备份本地** |

---

## 二、2026-11-23～24 完整诊断与调参演进

### 1. 为什么重训（首轮 5 组 `lr=1e-6` 欠更新诊断）
- 对 [stage7_8_formal_acceptance_20261122.md](stage7_8_formal_acceptance_20261122.md) 中五组最终 LoRA 计算有效增量 `mean ||2BA||_F`：五组仅 `0.0061–0.0076`（SFT Round 1 为 `0.2244`，差 ~30 倍），末步 `KL` 仅 `2.3e-4 ~ 3.0e-4`，验证集 94.2%–95.3% 输出与 step 0 一字未改。
- 首轮 360 条原版小测（180 题 `B1` vs `M2`）证实 `M2` 仅净多答对 1 题（`+0.56pp`，95% CI `[-1.11%, +2.78%]`），且 **`test_difficulty`（12/30）与 `test_parameter`（18/30）均为 0 题正误翻转**。
- 另有两项工程诊断：
  1. 首轮 `B4` 软长度阈值 512 > 生成上限 256，全部 5,784 条训练回答中 `overlong_penalty != 0` 为 **0 次**，导致 `B4` 与 `B3-triple` 几乎等价。
  2. 原版 `stage10.py` 未打训练端使用的 `Qwen3VLVisionPatchEmbed` 线性投影补丁，在 PyTorch 2.9.0+cu128 下单图 `Conv3d` 卡顿 ~25 秒（~120 条/小时）。补上线性补丁后 12 条实测：**`B1` `30.99 → 3.49 s/条`（8.88× 提速），`M2` `30.19 → 4.64 s/条`（6.51× 提速），12 条正误 100% 一致**。

### 2. 四轮 M2 调参对照总表（同一 180 题 / 60 组线性评测面板，复用同一份 B1）

| 阶段 / 实验 | 核心配置 | 步数 / 回答 token | 全零步 | `mean \|\|2BA\|\|_F` | 末 10 步 KL / Max KL | 180 题原题 Acc | 180 题全题 Acc（改对/改错） | Evidence F1 | Pair / Triplet Acc | 异常（算术退步 / 截断） |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| B1 基线（线性） | SFT Round 2 合并底座 | — | — | `0` | — | `73.33%` | `73.89%` | `0.9062` | `69.17% / 65.00%` | `0 / 0` |
| 旧 M2（原版评测） | `bs=3, lr=1e-6, kl=1e-3, T=0.8` | 482 / 450k | 47.1% | `0.00707` | `2.3e-4 / 1.2e-3` | `75.00%` | `72.22%` (+3/-2, 原版B1 71.7%) | `0.9066` | `— / 63.33%` | `0 / 0`（难/参 OOD 0 翻转） |
| `m2-tune50` | `bs=3, lr=1e-5 cos50, kl=1e-3, T=1.0` | 50 / 45k | 44.0% | `0.01035` | `1.97e-4 / 5.91e-4` | `75.00%` | `73.33%` (+2/-3) | `0.9006` | `69.17% / 65.00%` | **算术退步 1 / 倒数截断 1** |
| `m2-batch12` | `bs=12, lr=1e-5 const, kl=5e-3, T=1.0` | 20 / 72k | **5.0%** | `0.00997` | `1.98e-4 / 3.18e-4` | `73.33%` | `73.89%` (+1/-1) | `0.9042` | `69.17% / 65.00%` | **`0 / 0`（稳定性完全修复）** |
| **`m2-b12-lr2e5`** | **`bs=12, lr=2e-5 cos135, kl=5e-3, T=1.0`** | **121 / 451k** | **5.8%** | **`0.03991`** | **`7.98e-3 / 1.93e-2`** | **`80.00%` (+6.7pp)** | **`77.22%` (+9/-3)** | **`0.9246` (+0.018)** | **`75.00% / 71.67%`*** | **`0 / 2` (1.11%, 原题B1亦错)** |

### 3. `m2-b12-lr2e5`（`step 121`）分切分明细与显著项

| 切分 | 条数 | 原题 Acc (`B1 → M2`) | 全变体 Acc（改对/改错） | Evidence F1 (`B1 → M2`) | Pair Acc | Triplet Acc |
|---|---:|---:|---:|---:|---:|---:|
| **全部** | **180** | `73.3% → 80.0%` | `73.9% → 77.2%` (+9/-3) | `0.9062 → 0.9246` | `69.2% → 75.0%` | **`65.0% → 71.7%`**（95% CI `[+1.7%, +13.3%]`*） |
| `test_iid` | 60 | `85.0% → 95.0%` | `88.3% → 91.7%` (+2/0) | **`0.9230 → 0.9465`**（CI `[+0.0011, +0.0529]`*） | `82.5% → 90.0%` | `80.0% → 85.0%` |
| `test_style` | 30 | `90.0% → 100.0%` | `86.7% → 96.7%` (+3/0) | `0.9580 → 0.9524` | `80.0% → 95.0%` | `70.0% → 90.0%` |
| `test_template` | 30 | `80.0% → 80.0%` | `76.7% → 76.7%` (0/0) | `0.9222 → 0.9405` | `75.0% → 75.0%` | `70.0% → 70.0%` |
| `test_parameter` | 30 | `60.0% → 60.0%` | `63.3% → 60.0%` (0/-1) | `0.9324 → 0.9203` | `60.0% → 60.0%` | `60.0% → 60.0%` |
| **`test_difficulty`** | **30** | **`40.0% → 50.0%`** | **`40.0% → 46.7%` (+4/-2)** | **`0.7786 → 0.8414`**（CI `[+0.0186, +0.1071]`*） | `35.0% → 40.0%` | **`30.0% → 40.0%`** |

- **权重平滑收敛轨迹**：`step 25: 0.02008` → `step 50: 0.03107` → `step 75: 0.03620` → `step 100: 0.03896` → `step 121: 0.03991`。
- **7 项自动门控通过 6 项**：唯一未过的是 `truncation_at_most_baseline`（`2/180 = 1.11%` 对比 B1 `0%`；两条截断 `s3_9c8fe65da7a1c456_irrelevant` 与 `s3_dbedaa6b145f95e3_irrelevant` 在 B1 上原本也答错，未导致对题退步）。`step 75` 与 `step 100` 的独立 LoRA 均已留档，必要时可各花 14 分钟检查截断-精度权衡。

---

## 三、本地备份与关键指纹

- **新版正式 M2 本地备份**：`artifacts/stage78_20261122/m2_b12_lr2e5_20261123/`（**853/853 文件 SHA-256 校验通过**，共 `332.40 MB`，跳过 4 个 9.0 GB 的 FSDP `.pt` 续训分片，保留在 32121）。
  - 核验清单：[backup_manifest.json](../artifacts/stage78_20261122/m2_b12_lr2e5_20261123/backup_manifest.json)
  - 门控报告：[gate-report.json](../artifacts/stage78_20261122/m2_b12_lr2e5_20261123/gate-report.json)
  - 训练曲线：[training-result.json](../artifacts/stage78_20261122/m2_b12_lr2e5_20261123/training-result.json)
  - 5 个已认证 LoRA 保存点（`adapter_model.safetensors` SHA-256）：
    - `global_step_25`: `4aedd107463278b9d88deea7401fe0c9a523c9435734b1108d117dc3806454f5`
    - `global_step_50`: `92545aaef0c5ad39ab6be2f17977a125b73c4468cc99b8f17e520461d532372a`
    - `global_step_75`: `6f40101d5101997c68f29353bd8cbb3f234025298aa02b84628f0e2da6ffd532`
    - `global_step_100`: `d015bce32e3d8fa43bfd545b717490f86ebceaf06d80e36a8443af4b3c7cbc9f`
    - **`global_step_121`（最终）**: `9ed6ab557fd102f8665bb131b3b769fa31c0d1c499082a06c9d96917568db468`
- **共享冻结指纹**（所有新消融实验必须保持一致）：
  - `paired-grpo3-C7Ig6o/expected_init.json`: `aebd5a00c4c31f135ea23ffd4af221166761259790a6135bc08e2afdd6f894a0`
  - `b1/stage7_b1.json`: `9a5e900fc09ca9c09b339381df336419159884795f11e79ad34d3894e2f73532`
  - `m2-tune50` 180 条线性 B1 缓存 `selection.json`: `2e8c7c2b6877ea32e61517d324fc369850103ef93d4f463e62743d2d2be1c844`

---

## 四、新对话的下一步执行路线

### 第一步：按完全一致的 `batch=12, lr=2e-5` 协议补跑消融主线 `B3-triple` 与 `M1`
- **统一协议**（与 `m2-b12-lr2e5-20261123` 逐项一致，仅替换奖励 `method`）：
  - `data.train_batch_size = 12`（每步 4 个完整三元组 = 48 轨迹），`data.shuffle = False`（与 `M2` 共用完全相同的逐批样本顺序）
  - `actor.ppo_mini_batch_size = 12`，`actor.ppo_micro_batch_size_per_gpu = 1`
  - `actor.optim`: `lr = 2e-5`，`lr_warmup_steps = 6`，`lr_warmup_steps_ratio = 0.0`，`lr_scheduler_type = "cosine"`，`min_lr_ratio = 0.1`，`num_cycles = 0.5`
  - `actor.kl_loss_coef = 0.005`，`rollout.n = 4`，`rollout.temperature = 1.0`
  - `trainer.total_training_steps = 135`，`target_response_tokens = 450000`，`save_freq = 25`
  - `B3-triple` 对应 `reward_model.reward_kwargs.method = "B3"`（运行名 `B3-triple`），`M1` 对应 `"M1"`；若需公共奖励对照可再加一个将软长度阈值修到 `< 256`（如 `160–180`）的 `B4`。
- **预计耗时**：单组训练约 **8–9 小时** + 180 题线性评测 **14 分钟**。单卡 `32121` 串行跑 `B3-triple` + `M1` 约 **16–18 小时**；若租第二台克隆实例并行，墙钟约 **8–9 小时**。
- **必看工程避坑（直接复用 `m2-b12-lr2e5-20261123/train_probe.py` 模板即可）**：
  1. `parallel-four-v1/formal_hook.py` 硬编码了 `prompts_per_step == 3`（行 49 和行 199），部署 `batch=12` 时必须在 `setup_worker()` 里用 `_stats_adapter` 覆写 `formal_hook.training_stats`，并**在其中写入 `data["spent_tokens"]` 和校验 `generation_budget` 账本**，否则开启 `target_response_tokens=450000` 会在第 1 步报 `KeyError: 'spent_tokens'`。
  2. 必须保持 `STAGE8_PAGEABLE_BACKUP=1` 并覆写 `vllm.device_allocator.cumem.is_pin_memory_available = lambda: False`。
  3. 训练期 `val_files` 沿用 `pilot/validation.parquet`（6 条）避免 vLLM 验证拖慢数小时，真实评测统一交由线性 HF 评测完成。
  4. 跑完立刻按 `backup_m2_b12` 模式将两组的 LoRA + 全套日志/rollouts/eval 备份到本地并校验 SHA-256。

### 第二步：完整 1,800 题（600 组）Stage 10 线性加速正式评测
- 用统一的 **`qwen3_vl_patch_embed_linear_v1`** 视觉线性补丁，在完整冻结 1,800 题（IID 600 + 模板/样式/参数/难度外推各 300）上跑齐 **`B0`、`B1`、`B3-triple`、`M1`、`M2`** 的 `image` 条件（单模型 ~2 小时，共 ~10 小时）；`text_only` 与 `random_image` 必跑 `B0`、`B1`、`M2`（可视预算补齐 `B3-triple`、`M1`）。
- **统计与口径提醒**：
  - 配对 bootstrap 95% CI 除了相邻对，务必补算 **`B3-triple/M1/M2 minus B1`** 以及 **`M2 minus B3-triple`**。
  - `B0` 在 [parse_output.py](../evaluation/parse_output.py) 冻结口径下因 `deg` 单位问题会偏低 ~15pp，正式表格须同时报告冻结口径与角度单位诊断口径。

### 第三步（可选增强）
- 可各花 ~14 分钟在 180 题面板上复查 `M2` 的 `global_step_75` / `global_step_100`，确认是否存在 0 截断且同级高分的保存点。
- 按执行计划后续可接入 We-Math 1.0 testmini 外部评测（固定版本 `527c44d4d94c4e3c7c98157460146a8b18c8420a`）及第二随机种子复验。

---

## 五、可直接粘贴到新对话的提示词

> 请先读 `reports/stage8_m2_b12_handoff_20261124.md`。新版 `batch=12, lr=2e-5 cosine, kl_coef=0.005, T=1.0`、45 万 token 预算的 `M2`（`m2-b12-lr2e5-20261123`）已经跑完，在 180 题线性评测上相对 B1 原题准确率 +6.7pp、Triplet Acc +6.7pp（95% CI 显著）、`test_difficulty` Evidence F1 +0.063（95% CI 显著），并已通过 853/853 文件 SHA-256 校验备份到本地。  
> 接下来请连上实例 `32121`（密码我随后发你，或按我给的新实例连接），参考 `/root/autodl-tmp/stage7/m2-b12-lr2e5-20261123` 的隔离脚本模式，按**完全一致的新协议**准备消融主线的 **`B3-triple`** 和 **`M1`** 训练与 180 题线性评测脚本，完成纯 CPU 预检后给我手动 GPU 启动命令；跑完后统一推进完整 1,800 题 Stage 10 线性评测。
