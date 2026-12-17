# EviGRPO-VL 模型卡（Model Card）

**最后更新**：2026-11-25  
**模型家族**：基于 `Qwen/Qwen3-VL-4B-Instruct` 的多模态证据可验证强化学习后训练系列（`B1` / `B3-triple` / `M1` / `M2`）  
**状态**：全部正式模型权重与 5 个阶段保存点已通过 100% 本地逐文件 SHA-256 校验归档。

---

## 1. 模型族总览与选型建议

本项目在同一冻结底座与统一 45 万回答 token 预算下交付了四个核心后训练模型，建议按应用场景选用：

| 模型代号 | 训练阶段与核心奖励 | 本地已校验目录 | 适用场景与定位 |
|---|---|---|---|
| **`B1`** | SFT Round 2（7,200 条精简计数轨迹，FP32 合并至 `B0`） | `artifacts/stage78_20261122/B3/shared_b1_data.tar.gz` | 共享冷启动合并底座；所有 RL 臂的严格同一出发点 |
| **`B3-triple`** | Answer-only GRPO（`batch=12, lr=2e-5 cosine`） | `artifacts/stage78_20261122/b3_triple_b12_lr2e5_20261124/` | 仅答案奖励强化学习对照基线（119 步） |
| **`M1`（域内推荐）** | **Evidence GRPO**（`answer + 0.05 fmt − 0.10 len + 0.30 ev`） | `artifacts/stage78_20261122/m1_b12_lr2e5_20261124/` | **域内综合与视觉忠实性最优**：Stage 10 全变体 `80.61%`、F1 `0.9320`、Triplet `71.67%`、D5 难题 `52.00%` |
| **`M2`（域外多步推荐）** | **Evidence + Counterfactual GRPO**（`M1 + 0.20 cf`） | `artifacts/stage78_20261122/m2_b12_lr2e5_20261123/` | **外部多步数学泛化最优**：We-Math `Score(Loose) 59.14%`、`S3 46.06%`，多步复合题显著击败 `M1`（`+2.67pp*`）与 `B3-triple`（`+2.86pp*`） |

*(注：首轮 `lr=1e-6, batch=3` 欠更新 5 组模型 `B3 / B3-triple / B4 / M1 / M2` 亦保留于 `artifacts/stage78_20261122/{B3,B3-triple,B4,M1,M2}/` 供训练动力学对照，不作为正式交付权重。)*

---

## 2. 基础架构与参数冻结策略

- **基础模型**：`Qwen/Qwen3-VL-4B-Instruct`（HuggingFace 固定 commit：`ebb281ec70b05090aa6165b016eac8ec08e71b17`）；
- **视觉编码器与多模态桥接**：**全程冻结**（`vision_encoder`、主 `merger` 与 `DeepStack mergers` 均不更新参数，`requires_grad=False`）；
- **可训练参数范围（LLM-only LoRA）**：仅挂载于语言侧 36 层 Transformer Decoder 的自注意力投影矩阵 `q_proj, k_proj, v_proj, o_proj`（共 **144 个 LoRA 模块**，`r = 16, alpha = 32`，缩放系数 $\alpha/r = 2.0$，RL 阶段 `dropout = 0.0`）；
- **SFT → RL 衔接**：SFT Round 2 LoRA 经 **FP32 精确合并**到 `B0` 并完成 BF16 回载一致性核验，生成冻结底座 `B1`（`stage7_b1.json` SHA-256: `9a5e900fc09ca9c09b339381df336419159884795f11e79ad34d3894e2f73532`）；三组正式 RL 均从同一份冻结初始 RL LoRA（`expected_init.json` SHA-256: `aebd5a00c4c31f135ea23ffd4af221166761259790a6135bc08e2afdd6f894a0`）与冻结 `B1` 参考模型启动。

---

## 3. 完整 LoRA 权重 SHA-256 校验清单（新版 `batch=12, lr=2e-5`）

每个正式 RL 臂均保存了 5 个 LoRA 保存点（`adapter_model.safetensors`），全部通过 100% 本地逐文件 SHA-256 校验：

| 训练臂 | 保存点 | 累计回答 tok | `mean \|\|2BA\|\|_F` | `adapter_model.safetensors` SHA-256 |
|---|---|---:|---:|---|
| **`B3-triple`** | `global_step_25` | `92,232` | `0.01905` | `dfaca6635c938086fbc6ef890971b346124d7382c6d6b322cb4613ddc289111c` |
| `B3-triple` | `global_step_50` | `189,657` | `0.02969` | `835693472198730b001fc5de65060baff5a662b76eff34d0fcc642c79075a28c` |
| `B3-triple` | `global_step_75` | `280,847` | `0.03495` | `48ef59b285fdc464cf152699e5315864bc6215259a6169bd495aaf13a3a06a3e` |
| `B3-triple` | `global_step_100` | `379,249` | `0.03750` | `7f7ccb70e998f7e86eedc77cb383ad31296bae1a417f0320257a8b97d9ff9429` |
| **`B3-triple`（最终）** | **`global_step_119`** | **`450,157`** | **`0.03820`** | **`df7fa2f78fa32a7b30bb8fa183b688527b65d41a41405d2918fa506c46da7e6c`** |
| **`M1`** | `global_step_25` | `91,564` | `0.01932` | `2f3e7061418b570a6e6dc31f87298c11005489d2657237743e15a4798833c0dd` |
| `M1` | `global_step_50` | `187,466` | `0.03123` | `c1fedfc58bf6b1ef9f486b65ab0c82a2e39316aab2035d39e8e8b6b82b033420` |
| `M1` | `global_step_75` | `276,674` | `0.03761` | `173d6acaee18459aa8576dc59d603eafe0f7c7fd823e7fe9788274cb4a57a9de` |
| `M1` | `global_step_100` | `372,366` | `0.04054` | `d0af025f43031aa74758e64f3bda3e2d1d0880888d4e6dae9a8b6d85d71b3f84` |
| **`M1`（最终）** | **`global_step_121`** | **`451,233`** | **`0.04147`** | **`25adc1523f658955379ca31b130543d528ff6aec3ed80322355de6d6565ef424`** |
| **`M2`** | `global_step_25` | `91,791` | `0.02008` | `4aedd107463278b9d88deea7401fe0c9a523c9435734b1108d117dc3806454f5` |
| `M2` | `global_step_50` | `187,693` | `0.03107` | `92545aaef0c5ad39ab6be2f17977a125b73c4468cc99b8f17e520461d532372a` |
| `M2` | `global_step_75` | `276,916` | `0.03620` | `6f40101d5101997c68f29353bd8cbb3f234025298aa02b84628f0e2da6ffd532` |
| `M2` | `global_step_100` | `372,389` | `0.03896` | `d015bce32e3d8fa43bfd545b717490f86ebceaf06d80e36a8443af4b3c7cbc9f` |
| **`M2`（最终）** | **`global_step_121`** | **`451,132`** | **`0.03991`** | **`9ed6ab557fd102f8665bb131b3b769fa31c0d1c499082a06c9d96917568db468`** |

---

## 4. 训练超参数与运行时环境

- **RL 框架与核心依赖**：`verl 0.7.0`、`vLLM 0.12.0`、`PyTorch 2.9.0+cu128`、`Transformers 4.57.3`、`FSDP2`；
- **关键训练超参数（三臂完全一致，仅切换 `reward_kwargs.method`）**：
  - `data.train_batch_size = 12`（每步 4 个完整反事实三元组 × `G = 4` 条采样 = 48 条轨迹/步），`data.shuffle = False`；
  - `actor.ppo_mini_batch_size = 12`，`actor.ppo_micro_batch_size_per_gpu = 1`；
  - `actor.optim.lr = 2e-5`，`lr_warmup_steps = 6`，`lr_scheduler_type = cosine`，`min_lr_ratio = 0.1`；
  - `actor.kl_loss_coef = 0.005`，`rollout.temperature = 1.0`，`max_new_tokens = 256`；
  - 预算硬停止阈值：`target_response_tokens = 450,000`（实耗 `450,157–451,233` tokens），单臂步耗时 `6.31–7.86` GPU-h；
  - 工程补丁：`STAGE8_PAGEABLE_BACKUP=1`（防止 FSDP2 + vLLM 内存休眠 OOM）与 `qwen3_vl_patch_embed_linear_v1`（数学等价替换 `Conv3d` 视觉投影，fp64 最大误差 `4.44e-16`，推理提速 `6.51×–8.88×`）。

---

## 5. 核心评测表现汇总（Stage 10 内部 + We-Math 外部）

| 模型 | Stage 10 全变体 Acc (1,800) | Stage 10 Evidence F1 / EvEM | Stage 10 Triplet Acc | Stage 10 D5 难题 Acc | 视觉依赖降幅 (`img−txt` / `img−rnd`) | We-Math Strict / Loose | We-Math `S3` / 均长 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`B0`** | `67.17%` *(diag `82.00%`)* | `0.7813` / `43.56%` | `57.17%` | `48.67%` | `+56.3pp` / `+62.4pp` | `43.62%` / `58.29%` | `46.06%` / `211 tok` |
| **`B1`** | `73.39%` | `0.9082` / `66.11%` | `63.33%` | `39.33%` | `+65.5pp` / `+63.0pp` | **`44.19%`** / `58.48%` | `40.00%` / `123 tok` |
| **`B3-triple`** | `79.17%` | `0.9160` / `67.89%` | `70.50%` | `50.00%` | `+69.5pp` / `+68.7pp` | `41.90%` / `56.57%` | `41.82%` / `125 tok` |
| **`M1`** | **`80.61%`** | **`0.9320`** / **`73.56%`** | **`71.67%`** | **`52.00%`** | **`+70.8pp`** / **`+70.4pp`** | `41.81%` / `58.00%` | `43.64%` / `124 tok` |
| **`M2`** | `78.44%` | `0.9282` / `72.33%` | `69.50%` | `46.67%` | `+69.2pp` / `+67.6pp` | `42.38%` / **`59.14%`** | **`46.06%`** / `125 tok` |

详细 600 组 / 525 组配对 Bootstrap 95% 置信区间见 [`reports/final_technical_report_qwen3vl_posttrain.md`](../reports/final_technical_report_qwen3vl_posttrain.md)。

---

## 6. 推理加载与干净进程重载规范

1. **三段输出提示词协议**：域内推理须使用统一 `<evidence>` / `<analysis>` / `<answer>` 系统提示词，处理器像素预算锁定 `shortest_edge = 262,144`、`longest_edge = 1,048,576`；
2. **推荐线性视觉投影补丁**：在 PyTorch 2.9 + cu128 环境下加载推理时，建议启用 [`artifacts/stage10_b12_linear_20261124/stage10_linear.py`](../artifacts/stage10_b12_linear_20261124/stage10_linear.py) 中的 `qwen3_vl_patch_embed_linear_v1` 补丁以获得 6.5×–8.9× 加速且不改变数值精度；
3. **重载顺序**：先从固定 revision `ebb281ec...` 与 `B1` 合并权重加载基础模型，再通过 `peft.PeftModel.from_pretrained(base_model, lora_adapter_dir)` 挂载 `B3-triple` / `M1` / `M2` 对应保存点的 `lora_adapter`。

---

## 7. 已知局限性与安全边界

- **计数能力边界**：高密度双类计数题（`count_by_color_shape`）在 SFT 阶段出现格式遗忘，RL 后仍低于原始 `B0`（`62.67%` vs `79.33%`），极端密集场景偶发 `<evidence>` 编号递增循环截断（~1.0%）；
- **单种子训练**：当前正式 `batch=12` 三臂均在 `seed=42` 下训练，跨种子方差尚待追加算力复验；
- **非商业与学术研究用途**：本项目微调权重继承基础模型 Qwen3-VL 许可协议，We-Math 评测数据遵循 `CC BY-NC 4.0`，仅用于科研与技术演示，不适用于高风险自动化决策场景。
