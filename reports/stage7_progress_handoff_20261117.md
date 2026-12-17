# 阶段 7 交接 · 单卡 B3 五步测速完成（2026-11-17）

> **续篇（2026-11-20 晚）**：baseline、视觉 A/B/C 和真实 GRPO 一步提速实验已完成。新对话请从[最新交接：单步提速 9.8 倍后的接手位置](stage7_chat_handoff_20261120.md)继续。下文保留当时的操作与证据。

> **最新接手位置（2026-11-20 最终决定，优先于下方全部历史步骤）**：阶段 7/8 保持 GRPO，B3/B4/M1/M2 后直接进入阶段 10；阶段 9 为可选扩展。取消之前提前对照动态采样及 DAPO 主线迁移。smoke4 100 步、CPU audit、step 100 恢复回放检查已完成，验证仍为 17/24；原相对判据为 false，历史逐步同步未被证明。下一步恢复 GRPO 计算提速短测与新更新同步检查，再做 B3/B4 各最多 100 步首轮，不自动追加到 500 步。详见[计划 7.2a](../docs/项目一执行计划_Qwen3-VL修订版.md#72a-grpo-计算提速与学习信号检查2026-11-20-最终修订)。用户仍手动启动训练和 GPU 推理。

**接手位置**　G=4 的五步测速和 CPU 审计已完成。下一项工作是处理 step 5 导出的 LoRA 配置并核验 rollout 权重同步。普通工作区只有 `runs/smoke2`；计划中的 `smoke4`、正式 B3 和 B4 均未启动。用户手动启动训练和 GPU 推理；助手可 SSH 检查日志、运行 CPU 审计。实例开关机由用户操作，下载产物由用户另行决定。

## 本次运行与证据

| 项目 | 已核实内容 |
|---|---|
| 本地仓库 | `D:/practice-project/qwen3-vl-posttrain` |
| 当前云实例 | `ssh -p 49121 root@connect.westc.seetacloud.com`。克隆或重开后以控制台为准；凭据由用户提供。 |
| 运行环境 | RTX 4080，32760 MiB，驱动 580.105.08；PyTorch 2.9.0+cu128、NCCL 2.27.5、verl 0.7.0、vLLM 0.12.0。单卡 NCCL broadcast、all_reduce 及退出实测通过。运行后数据盘剩余 128 GiB。 |
| 代码与数据 | 环境脚本 `/root/autodl-tmp/stage7-code/stage7-env.sh`；普通工作区 `/root/autodl-tmp/stage7`，其下 `b1/` 和 `data/` 已核对。训练池 7200 条，验证 600 条，最大图文 prompt 995 token。 |
| 本次测速目录（下称 BENCH） | `/root/autodl-tmp/stage7/benchmark-B3-c9sM4j`，其中 `code/` 保存了本次训练代码和调优配置；`b1/`、`data/` 链接到普通工作区。保留原云端代码目录，测速副本也引用其中的脚本。 |
| 日志与产物 | 相对于 BENCH，运行目录为 `runs/B3/`。其下的 `attempt_20261117T053009210797Z/` 包含 `resolved.yaml`、`metrics.jsonl`、`console.log`、`finished.json`；`validation/{0,5}.jsonl`、`rollouts/{1..5}.jsonl`（各步各一份）、`audit.json` 和 `checkpoints/global_step_5/` 均在该运行目录。 |
| 启动配置 | 从 B1 独立启动，5 步，4 个 prompt/步，G=4；prompt/回答上限 1024/256，初始及结束验证，常规验证间隔 50 步，保存间隔 10 步。旧实例克隆过来的 `benchmark-B3-D00O6f` 是初始化失败的记录。 |

## 实际耗时与正式实验预算

| 项目 | 实测 |
|---|---:|
| 第 1 至 5 步，各步纯训练时间 | 22:03、27:22、25:59、27:10、26:09（分:秒） |
| 五步训练合计 | 2 小时 08 分 43 秒 |
| 第 2–5 步均值 | 1599.80 秒，即 26 分 40 秒/步 |
| 第 5 步后的 600 题验证、checkpoint 保存 | 47 分 38 秒、约 25 秒 |
| 从 attempt 创建至写出完成标记 | 3 小时 41 分 48 秒，含初始化、首末验证、训练和保存 |

第 2–5 步中，旧策略 logprob、参考策略 logprob 和 actor 更新合计占训练步时间 **97.4%**。旧 smoke2 每题生成 2 个回答，本次生成 4 个，且训练样本不同。现有计时可以用于排期；单独量化缩短 padding 的收益需要相同 G 和样本的对照。

按当前单卡估算，计算式为 `(步数 × 1599.80 + 全量验证轮数 × 2858.03) / 3600`。每 50 步验证一次并含初始验证，100 步共 3 轮，500 步共 11 轮。

| 预算 | 单组预计时间 | B3、B4 同卡依次运行 |
|---|---:|---:|
| 首轮各 100 步 | 46.82 小时 | 约 93.64 小时，即 3.9 天 |
| 各 500 步，一次连续运行 | 230.93 小时 | 约 19.2 天 |

以上未计启动、存盘、独立同步检查和 smoke4。B4 沿用 B3 的速度估算；B4 实测后更新。分段续训还要计入重启和可能重复的验证。

## 学习信号与验证结果

CPU 审计返回 0。20 个训练问题组共生成 80 个回答、6526 个回答 token。13 组全对，2 组全错，5 组内有对有错。即 **25%** 的组提供了区分回答的答案奖励，**75%** 组内奖励相同。每步有奖励差异的组数依次为 0、1、1、1、2（每步均为 4 组）。5 步的关键指标均为有限值，梯度范数最大 0.2010，KL loss 最大 0.000840。已保存 288 个 LoRA 张量，144 个 B 矩阵均非零；模型、优化器、额外状态和 dataloader 的恢复文件均在。

| 同一批 600 题 | 初始 B1（step 0） | Step 5 |
|---|---:|---:|
| 答案正确 | 503/600（83.83%） | 501/600（83.50%） |
| 格式合规 | 599/600（99.83%） | 598/600（99.67%） |
| 截断 | 0/600 | 1/600 |
| 平均证据 F1 | 0.94432 | 0.94440 |

按 sample ID 配对，2 题由错变对、4 题由对变错，23 题生成 token 序列改变。验证正确率净降 0.33 个百分点。五步记录表明有参数更新和组内奖励差异，尚不足以判断正式 B3 的效果。B4 的格式指标在这批题的起点已接近满分，后续需要看具体格式错误和答案得失。

## 2026-11-17 历史接手顺序（已由文末新计划替代）

1. **先处理本次 step 5 的 adapter 元数据。** 已实查 `BENCH/runs/B3/checkpoints/global_step_5/actor/lora_adapter/adapter_config.json` 的 `target_modules` 为字符列表，内容恰好等于本次 `resolved.yaml` 中目标正则逐字符拆分的结果。交接时保留了导出原件。按[上次交接中的修复流程](stage7_progress_handoff_20261115.md)操作，将其中的 `run` 显式指定为本次 BENCH 下的 `runs/B3`。先备份原 JSON、记录 adapter 权重 SHA256；只在字符列表精确匹配本次目标正则时恢复字符串，改后复核权重哈希。后续 smoke4 和正式 checkpoint 也须检查实际导出类型。
2. **用户手动核验此次 G=4 的 rollout 同步。** 本次还没有 `runs/B3/sync_check.json`。修好配置后，在云端运行下面命令。它使用本次测速的初始/末次记录和 checkpoint；默认工作区中的 `runs/B3` 留给正式实验。

   ```bash
   (
     set -e
     source /root/autodl-tmp/stage7-code/stage7-env.sh
     BENCH=/root/autodl-tmp/stage7/benchmark-B3-c9sM4j
     cd /root/autodl-tmp/stage7-code
     python scripts/check_stage7_sync.py B3 --work "$BENCH" --limit 24
   )
   ```

   读取 `$BENCH/runs/B3/sync_check.json` 的逐题误差和 `post_update_closer_to_trained`。旧 smoke2 恢复后验证的 live probe 已确认当时 24 次请求使用了加载的 adapter，但旧 HF 相对判据为 false。当前五步的 CPU 审计也不覆盖 GPU 权重同步。若本次相对判据仍不满足，保留报告并按[同步诊断交接](stage7_progress_handoff_20261116.md)定位。
3. **按项目计划完成 smoke4。** smoke4 为小样本 G=4、100 步、120 条训练池和 24 题验证。通过 audit、同步检查并核对正式实验前置验收后，再进入 B3/B4。执行时注意：云端原 `stage7-code/configs/verl/stage7.yaml` 实测仍是 **3840/每 10 步验证**，本次已验证的 **1024/每 50 步验证** 在 `$BENCH/code/configs/verl/stage7.yaml`。可以从该代码副本启动，工作区指回普通 `stage7`，使用不同 profile 留存独立输出。以下为预览命令：

   ```bash
   (
     set -e
     source /root/autodl-tmp/stage7-code/stage7-env.sh
     cd /root/autodl-tmp/stage7/benchmark-B3-c9sM4j/code
     export STAGE7_WORK=/root/autodl-tmp/stage7
     bash scripts/run_verl.sh smoke4 --print-command
   )
   ```

   核对 config-dir 指向上面的 `code/configs/verl`、数据为 smoke Parquet、输出为普通工作区 `runs/smoke4`。用户决定启动后去掉 `--print-command`；结束后从相同目录执行 `bash scripts/run_verl.sh audit smoke4`，核对 adapter 元数据后再执行 `bash scripts/run_verl.sh sync smoke4`。
4. **正式首轮 B3、B4 各 100 步。** 延用相同代码目录和普通工作区，用户依次手动执行 `bash scripts/run_verl.sh B3 --steps 100`、`bash scripts/run_verl.sh B4 --steps 100`，两组独立从 B1 启动。显式填写步数，省略时启动器默认 500。测试目录的 step 5 不并入正式预算。各组完成后执行对应的 audit、同步检查。比较同一 600 题在 0、50、100 步的准确率、格式合规率和逐题得失，并观察训练组内奖励差异。两组是否从各自 checkpoint 续到累计 500 步，按[项目计划 §7.6](../docs/项目一执行计划_Qwen3-VL修订版.md#76-b3b4-正式对照与续训决策)决定。

**新对话开场可直接粘贴**

> 请先读 `reports/stage7_progress_handoff_20261117.md`。G=4 五步测速和 CPU audit 已完成，下一步是核对并修复该 run 的 adapter 配置，给我 GPU 同步核验命令。训练和推理由我启动；请保留既有 run、配置绑定和验收阈值。

## 2026-11-18 续接结果与当前阻塞

当前克隆实例入口为 `ssh -p 19892 root@connect.westb.seetacloud.com`。GPU 显示 NVIDIA vGPU-32GB，驱动 550.120，CUDA Driver API 12040。凭据由用户提供。

- Step 5 adapter 配置已恢复为目标正则字符串，原件备份为 `adapter_config.json.bak-20261117-172636-918604`。权重 SHA256 在修复前后及克隆后均为 `97a208300a9c5bf21dba921400a54373a327098483197a1b401b156c3fb039f4`。
- 本次 B3 的 `sync_check.json` 已生成，step 0、5 各 24 题。最低 token 一致率 0.982143、最大单题平均误差 0.014023，绝对阈值通过。Step 5 对 B1 / trained 的平均误差为 0.002714 / 0.003218，9/24 题更接近 trained，原相对判据未通过。
- HF 逐 token 诊断位于 BENCH 下 `runs/B3/sync_diagnostics/20261118T051004773657Z`。21 题序列相同，另 3 题取共同前缀，共 2095 token；加载的 288 个 LoRA 张量为 FP32。更新向量余弦 -0.126508，零更新 / HF 更新解释误差为 0.001658 / 0.002715。单看 21 题完整同序列的余弦仍为 -0.236692。源文件校验一致。
- vLLM 对照位于 `runs/B3/vllm_sync_diagnostics/20261118T053259332181Z`。zero 与 trained 的各自重复结果完全一致；adapter 改变了 1/24 题的生成序列。在相同的 20 题上，历史 step 5 对 zero / trained 的平均误差为 0.002180 / 0.002494，12/20 题更接近 trained。四路同序列的 19 题、1864 token 的变化向量余弦为 0.110757。源文件校验一致。
- 验证专用 live probe 位于 `runs/B3/live_sync_probes/20261118T054327273215Z`。报告 `completed=false`、返回码 1，权重加载事件、更新事件、生成请求及验证记录均为 0。Worker 5170 在 FSDP 初始化附近 SIGSEGV，尚未进入同步核验。原始文件校验一致。

已在云端部署独立启动器 `/root/autodl-tmp/stage7-code/scripts/probe_stage7_live_sync_b3.py`，SHA256 为 `198b18afa176a05a803c996fe606a8dc77ba48c65aa3384f10b8ec117c18285b`。本地 `scripts/probe_stage7_live_sync.py` 已增加 profile、step、code-root 和 limit 参数。此次配置使用 BENCH/code 的原绑定代码、step 5 和按 ID 排序的相同 24 题，CPU 配置解析及子集逐行一致性检查通过。

### 单卡通信自检的故障证据

助手执行了不加载模型的小张量通信测试。PyTorch 2.9.0+cu128、NCCL 2.27.5 下，CUDA 张量创建和进程组创建成功，但第一次 NCCL broadcast 发生 SIGSEGV，退出码 139。日志包含 `Retrieve cuGetErrorString failed with 0 status 1` 和 `CUDA some PFN functions not found in the library`。检查时内存控制组 OOM kill 计数为 0。

同版本 NVIDIA 官方 CUDA 12.4 构建已解包至 `/root/autodl-tmp/stage7/nccl-cu124-Iy6OWr/extracted/usr/lib/x86_64-linux-gnu/libnccl.so.2.27.5`，SHA256 为 `1bc53f5cfb5ca83faa3188e258aa50afc3f3ba479b1fff4a670ddcd3ed4b7fcc`。仅在独立测试进程中用 LD_PRELOAD 加载，广播仍以同样日志和退出码 139 失败。系统 NCCL 2.21.5 的独立加载测试则因缺少 `ncclGroupSimulateEnd` 无法导入 PyTorch。没有修改环境脚本或替换已安装动态库。

以上故障发生在 vGPU-32GB 实例。用户随后换到下述实例并重新执行回放。

### RTX 4080 SUPER 实例与 step 5 回放结果

新实例入口为 `ssh -p 50680 root@connect.westb.seetacloud.com`。GPU 为 RTX 4080 SUPER，显存 32760 MiB，驱动 595.71.05。PyTorch 2.9.0+cu128、NCCL 2.27.5 的单卡广播、归约与退出全部通过，退出码为 0。克隆后按上次 provenance 核对的 17 个文件 SHA256 全部一致，包括完整 checkpoint。

2026-11-18 的成功回放位于 BENCH 下 `runs/B3/live_sync_probes/20261118T062211252489Z`。报告为 `completed=true`、返回码 0，耗时约 6 分 12 秒。按单调时钟排序，6 批均先完成权重加载和更新，再发出 4 次带 adapter ID 123 的请求。每批传输的 288 个 FP32 张量均与 step 5 权重精确一致；vLLM 加载对象的 144 个模块、288 个 BF16 张量及缩放系数均与磁盘参考一致。全部 24 次请求使用了该 adapter。

同一批 24 题的历史 step 5 与回放分别答对 21 题和 20 题，格式均为 24/24，无截断。22 题生成 token 序列完全一样，另两题分别在共有 69、13 个 token 后分叉。共同前缀合计 2155 个 token，平均绝对 logprob 差为 0.0021935。

回放确认了从 step 5 恢复后的同步。历史训练各步未采集这些事件，原数值验收仍为 `passed=false`。下一步由用户决定是否采用本次直接证据推进探索性 smoke4。已在新实例预览 smoke4，确认从 B1 独立启动，G=4、100 步、使用 smoke Parquet，写入普通工作区的 `runs/smoke4`。预检时该目录尚未创建，GPU 空闲。正式 B3/B4 待 smoke4 审计和同步结果后再决定。

用户将 smoke4 的验证间隔改为 10 步。云端启动和续训使用 `/root/autodl-tmp/stage7-smoke4-code`，并设置 `STAGE7_WORK=/root/autodl-tmp/stage7`。该目录复制自 BENCH/code，启动器为 smoke4 传入 `trainer.test_freq=10`，每轮 24 题，100 步在第 0、10、…、100 步验证。BENCH/code 仍供测速回放和正式 B3/B4 使用，正式验证间隔为 50 步。

## 2026-11-20 smoke4 已完成与提速基线

用户已完成 smoke4 100 步。实例仍为 50680 端口的 RTX 4080 SUPER。运行目录为 `/root/autodl-tmp/stage7/runs/smoke4`，attempt 为 `attempt_20261118T064309503338Z`。完成标记 steps=100、resumed_from=null，latest=100，完整模型、优化器、额外状态、dataloader 和 adapter 均在。原运行代码绑定校验通过，实际配置为 FSDP2、G=4、prompt 上限 1024、验证间隔 10。

助手运行 CPU audit 成功。100 份 rollout、11 轮验证完整，288 个 LoRA 张量、144 个非零 B 矩阵。关键训练指标均有限，梯度范数最大 0.312263，KL loss 最大 0.000907。400 个训练问题组生成 1600 个回答、121252 个回答 token，92 组有奖励差异，占 23%，其余 77% 组内同分。

全部 11 轮验证均答对 17/24，格式均为 24/24，无截断。第 0 与 100 步的逐题正误及生成 token 序列全部一致，Evidence F1 均为 0.945617；第 90 步 Evidence F1 为 0.935200。已观察到参数更新，最终验证效果持平。

| 耗时项目 | 实测 |
|---|---:|
| 从 attempt 命名时间到完成标记写入 | 43.2126 小时 |
| 100 步 timing_s/step 合计 | 42.6961 小时 |
| 排除第 1 步及每 10 步验证/保存节点后的 89 步均值 | 1547.72 秒，约 25 分 48 秒 |
| 同一 89 步的 old_log_prob / ref / update_actor 均值 | 496.97 / 500.82 / 505.13 秒 |
| 同一 89 步的生成均值 | 44.32 秒 |
| 日志记录的训练后 10 轮验证合计 | 1245.27 秒，约 20 分 45 秒，另有初始验证 |
| 10 次保存合计 | 287.92 秒，约 4 分 48 秒 |
| actor 记录的最大 allocated / reserved 显存 | 24.75 / 25.61 GiB |

Step 100 的 adapter 配置再次出现逐字符 target_modules，已核对本次 resolved.yaml、备份并恢复正则字符串。备份名 `adapter_config.json.bak-20261120-100401-114898`，权重修改前后 SHA256 一致，为 `63682df8446c21104d52f7c60221d69ccdb7256db2eceddd2bbaef548c98e940`。

末尾控制台在最终验证后记录 EngineCore 退出错误。本次完成标记、最终 checkpoint 与 CPU audit 均齐全，检查时 GPU 空闲。同步报告尚未生成，GPU 核验由用户手动执行 `bash scripts/run_verl.sh sync smoke4 --limit 24`，工作目录为上述 smoke4 代码目录，STAGE7_WORK 指向普通工作区。

用户决定完整 smoke4 跑完后再做提速测试。提速基线以此次计时为准。首选短测固定 G=4、样本和种子，将旧策略及参考策略 logprob micro batch 从 1 改为 2，比较整步耗时、各段计时和峰值显存。提速训练尚未启动。

## 2026-11-20 历史计划：动态采样提前（已被最终决定替代）

用户在检查 smoke4 效果后要求修改计划。复核发现：287/400 个问题组全对、21/400 全错、92/400 有对有错；120 个训练 sample ID 与验证 sample ID 无交集。相对第 0 步，第 10～80、100 步的完整验证 token 序列均相同，第 90 步仅 1 题改变；第 100 步 token logprob 平均绝对差约 0.001089。参数或 logprob 变化不替代本轮同步验收。

修订后的执行顺序与边界：

1. 先完成 smoke4 step 100 同步核验；数值判据不充分时诊断本轮，不借用旧 step 5 结果。
2. 实现独立 B3-pilot 与 B3-DS-pilot。均从 B1 初始化，固定 smoke 数据、G=4、种子、KL、学习率、clipping、token-mean 和 micro batch。DS 仅新增最终任务奖励同分组过滤与补采样，不能命名为完整 DAPO。
3. 每支工程短测预算为 12,000 个训练生成 token、10 次更新或 6 GPU 小时，任一先到即停；每次更新最多 10 个候选批。丢弃、补采样、重试均计费，验证及安全退出成本单列。边界超额和共同 token 检查点规则见计划 7.2a。预算为新计划参数，尚未执行。
4. 比较有效问题组/GPU 小时和同生成预算结果；过滤后接近 100% 的有效率本身不是收益证据。两支至少 2 次更新且工程验收通过后，才根据结果进入完整训练池、600 题验证的有限预算复核；不足时记录为证据不足，不自动加长训练。
5. 若采用 DS，正式 B3-DS/B4-DS/M1-DS/M2-DS 在共同采样路线与 token 预算下独立从 B1 启动。M1/M2 按最终任务奖励过滤，M2 先配对评分再按完整反事实组处理，并补齐匹配采样规则的奖励对照。完整 DAPO 与课程增量留在阶段 9。

此次仅更新本地执行计划、阶段七说明和交接文档。没有修改云端运行、训练脚本或配置，也没有执行新 GPU 任务。独立 micro batch 提速仍可后续进行，但不与这次算法对照同时更改；采用后需统一各正式方法的硬件配置。正式预算待实测后冻结，旧 step-only 命令不视为已支持新预算停止。

## 2026-11-20 smoke4 同步检查结果与后续诊断

用户已执行 `sync smoke4 --limit 24`。SSH 读取的 `runs/smoke4/sync_check.json` 修改时间为 2026-11-20 03:07:48 UTC，包含第 0 与 100 步各 24 条记录。`passed=false`，`post_update_closer_to_trained=false`。

|指标|结果|
|---|---:|
|全部 48 条记录最低 greedy token agreement|0.9896907|
|全部记录最大单题平均 logprob 误差|0.0047091|
|第 100 步对 B1 的平均误差|0.00117881|
|第 100 步对 trained 的平均误差|0.00121093|
|第 100 步更接近 trained 的题数|9/24|

绝对阈值通过，但更新辨别条件未通过。这个结果不能证明更新已正确同步，也不能单凭此断定同步失败。原报告和阈值保留，效率对照尚不启动。

助手部署了独立 `/root/autodl-tmp/stage7-code/scripts/probe_stage7_live_sync_smoke4.py`，SHA256 为 `198b18afa176a05a803c996fe606a8dc77ba48c65aa3384f10b8ec117c18285b`，与本地通用脚本一致。复用的 hook SHA256 为 `03a2bd16234039fb71641f3b117a33071d97142ed10975ad3a4a05cf4850eb62`。回放显式绑定普通工作区 smoke4、step 100、原 smoke4 代码目录与 24 题；所有新输出隔离，禁止 optimizer 更新，保留原 checkpoint 和 sync 报告。回放只证明恢复后的同步路径，不能追溯证明历史每一步均同步正确。

CPU `--prepare-only` 已通过，输出为 `runs/smoke4/live_sync_probes/20261120T032438421445Z`。配置解析与源文件指纹检查成功，`val_only=true`、恢复步数 100、验证 24 题、`optimizer_updates_allowed=false`，未产生 GPU hook 事件。下一步由用户手动执行：

```bash
(
  set -e
  source /root/autodl-tmp/stage7-code/stage7-env.sh
  cd /root/autodl-tmp/stage7-smoke4-code
  export STAGE7_WORK=/root/autodl-tmp/stage7
  python scripts/probe_stage7_live_sync_smoke4.py \
    --work "$STAGE7_WORK" --profile smoke4 --step 100 \
    --code-root /root/autodl-tmp/stage7-smoke4-code --limit 24
)
```

完成后检查新 `LIVE_SYNC_PROBE_OUTPUT` 的 summary、每批权重加载/更新/请求顺序与实际 tensor 比对，不能只看 completed 字段。此命令创建新的回放目录，不复用 prepare-only 输出。

## 2026-11-20 smoke4 step 100 live sync 回放完成

用户执行的回放目录为 `/root/autodl-tmp/stage7/runs/smoke4/live_sync_probes/20261120T034342154960Z`。SSH 核对 summary、provenance、全部事件及逐题验证记录，`completed=true`、返回码 0、恢复步数 100；从 provenance 到 summary 写入约 348 秒（5 分 48 秒）。

- 6 批均各有一次权重加载、一次更新完成、4 次请求，逐批按单调时钟核验加载 → 更新 → 请求顺序通过。
- 每批输入的 288 个 FP32 LoRA 张量均与最终 adapter 精确一致；vLLM 实际加载对象的 144 个模块、288 个 BF16 张量和缩放系数与独立磁盘参考一致。
- 24 次独立请求均使用已加载的 adapter ID 123；无 probe_error 或 forbidden_update，原始文件指纹未改变。
- 回放仍为 17/24，格式 24/24，无截断；与历史第 100 步相比，24 题完整 token 序列及逐题正误全部一致。相同序列共 1670 token，历史与回放 logprob 平均绝对差为 0.00130174。
- 最终验证指标输出后控制台记录 EngineCore 退出错误；进程返回码为 0，完整 24 题验证、权重事件及源文件一致性检查均已完成。记录此退出日志，不将其隐去或视作训练更新证据。

**结论范围：** 第 100 步 checkpoint 恢复后的验证确实使用了该 LoRA，且没有在这 24 题上得到准确率增益。原数值相对判据仍为 `passed=false`，不改写报告或阈值；本次直接证据不能追溯证明历史 100 步逐次同步正确，也不能单独确定跨后端 logprob 差异的原因。

下一步可准备动态采样对照代码与 CPU 验收。新训练需增加“更新后 actor 权重 → rollout 加载 → 实际请求”的同期证据，不能直接使用禁止更新、固定最终 adapter 参照的验证 hook 训练；适配后保持两支同一检查口径。先验收最初更新与同步，再扩大到已约定短测预算。当前尚未实现或启动 B3-pilot/B3-DS-pilot，不重复跑已有 100 步 smoke4，也不启动正式 B3/B4。


## 2026-11-20 最终决定：GRPO 主线，阶段 9 可选

用户决定按原算法路线完成阶段 7/8，然后直接进入阶段 10；阶段 9 的 DAPO 与课程采样仅为扩展。本节替代上述所有提前开展动态采样对照的待办，历史实测证据不变。

1. 先准备 GRPO 计算提速短测和新更新在线同步检查；固定样本及算法，独立比较 old/ref logprob micro batch 1 与 2，必要时另测 actor。不得直接使用禁止训练更新的验证 hook。
2. 验收后统一配置，B3/B4 从 B1 独立启动各最多 100 步首轮，验证频率为 50 步；smoke4 的 10 步频率及历史结果保留。继续训练取决于验证收益与成本，不自动跑到 500 步。
3. 阶段 8 在相同 GRPO 协议下做 M1/M2，再进入阶段 10；M2 的完整反事实组采样必须有匹配采样的奖励对照。正式共同 token 预算停止尚未实现，不能将当前 step 入口称为已具备该能力。
4. 未完成的 13 个 pilot/DAPO 代码、配置和测试文件移至 `experimental/stage9_drafts/`，默认 `run_verl.sh` 恢复 GRPO，`train_dapo.py` 明确为延期占位。草稿导入未重写、不可直接运行。早期 9 项 CPU 检查只覆盖当时版本，后续恢复、审计和 DAPO 改动没有完成最终验收。
5. 本次只更新本地项目与计划，没有启动 GPU 训练。云端 `/root/autodl-tmp/stage7-pilot-code` 隔离副本停用，未同步本次归档调整；原 smoke4 结果和模型保留。

答案奖励混合组 23% 仅是 smoke4 的观察，不代表完整候选池或 M1/M2 的组合奖励也只有 23%。主线研究证据与反事实奖励的增量，不将 DAPO 或课程的收益写入未执行的结论。


## 2026-11-20 GRPO 提速短测：CPU 准备完成

新增 `scripts/stage7_speed.py`、`training/verl_speed_sync.py` 和 `tests/test_stage7_speed.py`，未改正式 GRPO 入口。三组为 baseline（old/ref/actor=1/1/1）、old_mb2（2/1/1）、ref_mb2（1/2/1），各 3 步，初始/末步各验证 24 题。不保存训练 checkpoint、不支持续训，失败保留目录并另建新短测。

云端独立目录为 `/root/autodl-tmp/stage7/speed_trials/20261120_grpo_mb`，源代码来自 `/root/autodl-tmp/stage7-smoke4-code` 的完整复制；B1 和 smoke 数据只读复用。原目录与历史绑定不改。CPU 检查覆盖 7 项，包括真实 vLLM TensorLoRA 加载及破坏张量的负对照；三份 Hydra 配置已解析。最终输入/版本由 manifest 绑定，GPU 尚未启动。

新 hook 允许训练，检查 actor 更新、传输、vLLM 加载与请求顺序；额外核对各组初始 LoRA 和实际训练样本序列一致。它独立于阶段九草稿与旧验证专用 hook。GPU 行为尚未验收，不能据 CPU 检查宣布在线训练同步已通过。下一步由用户只跑 baseline，结束后先检查结果，再启动两个候选组。具体命令见[提速操作说明](../docs/stage7_speed.md)。
