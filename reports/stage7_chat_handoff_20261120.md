# 阶段 7 对话交接 · 单步 GRPO 提速 9.8 倍后的接手位置

更新于 2026-11-20。本文件记录到用户返回 `LINEAR_GRPO1_COMPLETED=/root/autodl-tmp/stage7/linear-grpo1-38IA8T` 为止。较早文档中的“先准备提速短测”“先跑 baseline”均已完成。

**从这里继续：** 已经用真实 GRPO 一步证明，替换训练端视觉 patch 投影后，训练步耗时从 1351.78 秒降到 137.99 秒。下一项是用**同一份初始 RL LoRA 权重**做数值和任务表现的成对核验，再做短程多步训练。线性实现目前只用于隔离实验；正式 B3/B4 尚未启动。

## 项目路线与操作约定

- 阶段 7 用 GRPO 做 B3（仅答案奖励）和 B4（增加公共格式、长度项）；阶段 8 在相同 GRPO 协议下做 M1（增加证据奖励）、M2（再增加反事实奖励），各组独立从同一 B1 初始化。阶段 8 后直接进入阶段 10 的消融、源外评测和统计。
- 阶段 9 的 DAPO 和动态课程采样是可选扩展。生成之后按组内得分差异过滤并补采样，与生成之前按历史难度加权选题，是两个可分别检验的因素。本次讨论曾考虑把 DAPO 提前，最终撤回。未验收的原型保存在 [阶段 9 草稿](../experimental/stage9_drafts/README.md)，当前使用 GRPO 入口。
- 正式首轮计划为 B3/B4 各最多 100 步，显式指定 `--steps 100`，在 0、50、100 步用同一 600 题验证。现有入口缺省为 500 步。是否续训由收益与成本决定。阶段 8/10 如按共同生成 token 预算作正式比较，仍需实现并验收相应停止规则。见[执行计划](../docs/项目一执行计划_Qwen3-VL修订版.md)。
- **用户手动启动 GPU 训练和推理。** 助手可以 SSH 查看日志、做 CPU 检查、准备隔离入口。长脚本放服务器上，给用户一行启动命令。用户管理实例开关机和产物下载。

## 环境与证据位置

本地仓库为 `D:/practice-project/qwen3-vl-posttrain`。当前实例为 `ssh -p 50680 root@connect.westb.seetacloud.com`。早期的 49121、19892 是此前实例。凭据由用户另行提供。

云端工作区为 `/root/autodl-tmp/stage7`，下表中相对路径均从这里算起。环境脚本为 `/root/autodl-tmp/stage7-code/stage7-env.sh`，smoke4 使用的代码位于 `/root/autodl-tmp/stage7-smoke4-code`。单卡 RTX 4080 SUPER，实例报告 32760 MiB，PyTorch 2.9.0+cu128、verl 0.7.0、vLLM 0.12.0、Transformers 4.57.3。B1 来自第二轮 SFT LoRA 的固定 revision 合并导出。

| 云端路径 | 内容 |
|---|---|
| `b1/`、`data/` | 共同初始化和 Parquet。正式训练池 7200 条、验证 600 条；smoke 为 120/24 条 |
| `benchmark-B3-c9sM4j/runs/B3/` | 早期 B3 五步测速、step 5 adapter 配置修复及同步诊断。实例克隆和逐次回放见[历史交接](stage7_progress_handoff_20261117.md) |
| `runs/smoke4/attempt_20261118T064309503338Z/` | 100 步 smoke4 的实际配置、训练日志和指标。checkpoint、rollout、validation 在其上一级 |
| `runs/smoke4/live_sync_probes/20261120T034342154960Z/` | step 100 checkpoint 恢复后，权重到请求的直接核验 |
| `speed_trials/20261120_grpo_mb/baseline/` | 原卷积三步训练，含 `metrics.jsonl`、`summary.json`、`sync_events/`。GPU 采样在 `speed_trials/baseline_dmon.log` |
| `speed_trials/20261120_grpo_mb/oom-oldref2-bApvHD/` | old/ref micro batch 同时调为 2 的单步显存探针 |
| `visual-profile-5fbBSz/profile_visual.py`、`patch-ab-1Y55hs/patch_ab.py` | 裸模型视觉分段计时、同图 Conv3d/linear 算子与视觉输出对照 |
| `patch-bc-u5dMn9/check_bc.py`、`patch-bc-u5dMn9/check_bc.log` | 裸模型、FSDP2 包装、offload/reload 三种状态下的固定回答 logprob 对照 |
| **`linear-grpo1-38IA8T/`** | **最新完成的一步实验**。实施见 `linear_trial_hook.py`、`probe.yaml`、`run.sh`、`verify.py`；证据见 `metrics.jsonl`、`console.log`、`sync_events/`、`rollouts/` 和 `validation/`。本次关闭了 checkpoint 保存 |

本地已编写[短测入口](../scripts/stage7_speed.py)、[训练同步 hook](../training/verl_speed_sync.py)、[CPU 检查](../tests/test_stage7_speed.py)和[短测指南](../docs/stage7_speed.md)。云端 7 项 CPU 检查通过。最新线性投影实现以表中**云端实验目录**为准，接手时勿假定它已进入仓库的正式启动器。

## smoke4 回答了什么

smoke4 对标 B3，使用答案奖励、每步 4 个 prompt、每题 4 个回答、prompt/回答上限 1024/256、学习率 1e-6、KL 系数 0.001。100 步共生成 1600 个回答、121252 个回答 token，总墙钟时间约 43 小时 13 分钟。

- 400 个问题组中，287 组全对、21 组全错、92 组有对有错（23%）。这说明该 smoke 集上的二值答案奖励经常同分。阶段 8 组合奖励的组内方差需要另测。
- 每 10 步验证，含初始共 11 轮，全部 17/24，格式 24/24，无截断。第 0 和 100 步的完整生成 token 逐题相同，第 90 步仅一题序列改变。最终 144 个 LoRA B 矩阵非零，梯度与 logprob 有变化。结论是参数更新已发生，小验证集上未观察到准确率提升。
- 修复过 adapter 配置中 `target_modules` 被序列化成字符列表的问题；修复前后权重哈希一致。原 `sync_check.json` 的绝对数值阈值通过、相对判据失败，保留 `passed=false`。step 100 恢复回放中 288 个传输张量、144 个加载模块和 24 个实际请求通过核验。它证明恢复路径；后续提速实验才采集了训练更新后的同期证据。

## 如何定位到视觉 patch 投影

1. 排除首步及每 10 步验证/保存节点，smoke4 的 89 个普通步平均 **1547.72 秒**。生成 44.32 秒，old logprob 496.97 秒，ref logprob 500.82 秒，actor 更新 505.13 秒。后三段占 97.1%。原测速的 500 步工时估算基于旧实现，正式预算应按多步新实测重算。
2. old/ref/actor micro batch 从 `1/1/1` 改为 `2/2/1`，一步成功、未 OOM。用同套新探针比较同样本首步，baseline 1351.78 秒，`2/2/1` 为 1391.13 秒，old 基本持平，ref 更慢。此前对历史 smoke4 首步算出的约 3.5% 提速未在这个对照中复现。当前搁置独立的 old_mb2/ref_mb2 两组。
3. 原卷积 baseline 完成 3 步，退出码 0，墙钟 75 分 15 秒。三次更新分别改变 144、288、288 个张量，按 actor 版本记录的请求数为 40/16/16/24，同步审计通过。GPU 采样的 SM 中位数为 17%。历史 smoke4 中每步 4 张全小图与 4 张全大图时，old 均值为 422.1 与 585.0 秒，ref 和 actor 也同步增长。由此转向单图模块计时。
4. **计时口径勘误：** 当前 verl 日志把末步验证单列在 `timing_s/testing`。本地短测汇总脚本生成的 `steady_step_seconds` 又扣了一遍验证时间，baseline 摘要的 1307.94 秒不宜使用；按原始第 2、3 步取均值应为 **1373.54 秒**。本文件的单步对比直接使用 `metrics.jsonl` 的 `timing_s/step`。
5. 裸模型也复现了约 25 秒/图。单图分段测得视觉塔 24.4904 秒，其中 **patch_embed 24.4312 秒（99.76%）**、24 个视觉 block 合计仅 0.0503 秒。早期 B 探针因绕过 FSDP2 顶层入口触发混用 Tensor/DTensor；改为从顶层前向后 B、C 都跑通。

## 改动、速度与精度

实例上的 Qwen3-VL 将每个展平的 patch 恢复为 `[3,2,16,16]`，再用核及步幅均为 `[2,16,16]` 的 Conv3d 投影，每个 patch 产生一个位置。隔离实验在训练端的 HF `Qwen3VLVisionPatchEmbed.forward` 中改用 `F.linear(pixels, conv.weight.flatten(1), conv.bias)`（输入按权重 dtype 转换）。沿用原权重、偏置和 patch 顺序，数学运算等价；BF16 内核的舍入不同。vLLM rollout 仍走原实现。

- 同一张大图的稳态完整视觉前向从 **24.547 秒降至 0.05335 秒**。patch 输出 99.906% 元素逐位相同，主视觉输出相对 L2 差异达到 **5.53%**；此数字描述特征差，不能换算为准确率损失。
- 两道验证题、141 个固定回答位置的 B/C 对照中，FSDP2 和 offload/reload 后的完整前向均由约 19–24 秒降到 0.177–0.256 秒。两种状态下与原卷积比较，所有位置首选 token 相同；小/大图 logprob MAE 分别为 0.000125、0.001747，大图单位置最大差 0.05376。裸 HF 大图的最大差为 0.20995。这是有限样本的教师强制对照。

**真实 GRPO 首步对照**（单位为秒，micro batch 均为 1/1/1）：

| 项目 | 原卷积 baseline | 训练端线性投影 |
|---|---:|---:|
| vLLM 生成 | 42.28 | 61.20 |
| old logprob | 443.57 | 13.64 |
| ref logprob | 416.65 | 14.23 |
| actor 更新 | 448.76 | 48.43 |
| **训练步合计** | **1351.78** | **137.99** |

两支的 4 道题、16 条回答文本、931 个回答 token 完全一致。线性组末步 24 题验证另耗 171.44 秒。更新改变 144 个 LoRA 张量，更新后的 24 次请求通过同步审计。验证前后都是 17/24，1 题生成序列有变、正误不变。actor 峰值 allocated 均约 24.09 GiB。梯度范数 0.2106 → 0.2186，rollout 概率差均值 0.00252 → 0.00348。两支初始 LoRA 的 **144 个 A 矩阵指纹不同，B 矩阵一致**，所以训练数值差异不能全部归因于算子。一步 9.8 倍是已实测的训练步加速，长期吞吐、完整验证成本和模型能力仍待验收。

## 接手后按什么顺序做

1. **先准备严格配对的初始化。** 固定 B1，实际保存一份新建 RL LoRA 的初始权重，卷积、线性两支均加载同一份；训练前核对全部 A/B 指纹、样本 ID、图像及 prompt 指纹。只设相同 seed 在此前实验中未保证权重相同。
2. **检验算子对策略和任务表现的影响。** 同一 checkpoint、同一图文输入和回答前缀，覆盖两种图像尺寸、四类任务及反事实变体。比较逐 token logprob、首选 token 改变数、尾部最大误差。用各自 HF 实现生成并比较答案准确率、证据 F1、反事实配对与逐题变化；只比较原 vLLM 的验证结果无法隔离训练端算子差异。正式采用前预先说明接受口径。
3. **再做短程多步端到端对照。** 对齐初始权重、采样与预算；记录稳态分段耗时、显存、梯度、KL、rollout 概率差、更新后同步及验证变化。基于实测重新估计 GPU 小时，并决定是否把训练端线性投影作为明确可配置、可回退的正式实现。若采用，B3/B4/M1/M2 全部固定同一后端协议。
4. 以上通过后再开始正式 B3/B4 有限预算首轮。已完成的 smoke4、恢复回放、三步 baseline、单步 OOM 探针、单图 A/B/C 和线性一步实验均可直接引用。

## 可复制到新对话

> 请先读 `reports/stage7_chat_handoff_20261120.md`。阶段 7/8 用 GRPO，随后直接进阶段 10，阶段 9 可选。训练端 patch_embed 的线性实现已经跑通真实 GRPO 一步，1351.78 秒降到 137.99 秒。请从“固定同一份初始 LoRA 的成对数值与任务核验”继续，先核对 50680 实例上现有产物、准备隔离代码和 CPU 预检，给我一行手动启动 GPU 的命令。
