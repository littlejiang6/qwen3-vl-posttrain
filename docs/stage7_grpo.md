# 阶段七单卡 GRPO

> **50680 当前入口（2026-11-21）**　B3 和 B4 各跑 500 步 GRPO，依次占用单卡。两组独立加载同一份冻结的初始 RL LoRA。下一阶段为 GRPO 的 M1/M2，再进入阶段 10。阶段 9 可选。[手动启动与曲线](#50680-正式训练与曲线)

阶段七使用第二轮 final LoRA 与指定 revision 合并得到 B1。每个实验各自从 B1 新建语言 decoder 的 q/k/v/o LoRA。计算 KL 时，verl 在同一个 actor 上禁用新 LoRA，得到固定 B1 的参考概率。阶段五原协议的正式验收结果为未通过。此次选择依据是第二轮的正式正常图评测和训练切分采样诊断。当前交付以云端实测验证这套初始化、训练和同步流程。

历史记录（2026-11-15，不作为当前待办）：固定 revision 的本地快照加载已通过禁网验证。直接 BF16 合并最大 logit 差为 0.65625；改为 FP32 累加、单次舍入后，BF16 端到端最大差为 0.75，四类探针的前 16 个贪心 token 仍全部一致。独立全 FP32 对照覆盖四类探针的 64 个生成位置，最大差为 0.000206，最高概率 token 全部一致。用户已确认改用下述分层数值验收，原 BF16 0.5 指标保留为诊断记录。新协议 B1 导出和重载验收已通过：64 个生成位置的 FP32 最大差为 0.000206，BF16 重载全部短生成 logits 完全一致，三份完整模型状态指纹一致；实测显存峰值约 25.65 GiB。B1 位于 `$STAGE7_WORK/b1`。Parquet 已导出训练 7200 条、验证 600 条，拒绝组为 0。后续 `smoke2 --steps 2` 已完成并通过 audit，保存了 `global_step_2`；默认 12 题同步检查的 token/logprob 数值条件通过，但更新辨别条件未通过，因此同步结论仍不充分。24 题检查已给出命令，尚未收到执行结果；累计 20 步续训和正式 B3/B4 对照尚无执行证据。最新交接、云端手动补丁、实例拷贝清单与下一步命令见[阶段 7 进度交接](../reports/stage7_progress_handoff_20261115.md)。旧诊断分别归档为 `$STAGE7_WORK/export_failure_report.json`、`merge_precision_diagnostic.json`、`fp32_merge_control.json`。

当时用户补充确认（历史状态，已被后续交接更新）：24 题同步检查及后续汇总两段命令均未执行。继续使用当前实例或其完整克隆时，先按交接文档恢复环境、核对文件、进程和 step 2 检查点，再运行 24 题检查；下面的环境准备段用于新建空环境，不应在已有成功运行环境上从头重做。

## 准备云端环境

以下命令适用于单卡 Linux、Python 3.12 和现有 AutoDL 实例。上传本地交付包 `stage7_cloud.zip` 到数据盘。代码解压到独立目录，旧项目提供训练数据和第二轮权重。

```bash
cd /root/autodl-tmp
unzip stage7_cloud.zip -d stage7-code
cd stage7-code
export STAGE7_SOURCE=/root/qwen3-vl-posttrain
export STAGE7_WORK=/root/autodl-tmp/stage7
mkdir -p "$STAGE7_WORK/tmp"
export TMPDIR="$STAGE7_WORK/tmp"
python -m venv "$STAGE7_WORK/venv"
source "$STAGE7_WORK/venv/bin/activate"
python -m pip install --no-cache-dir -r requirements-stage7.txt
python -m pip check
python -c 'import numpy, pyarrow, pyarrow.parquet; print(numpy.__version__, pyarrow.__version__)'
python -c 'import torch, verl, vllm; print(torch.__version__, torch.cuda.get_device_name(0))'
df -h "$STAGE7_WORK"
```

从更新后的完整仓库运行时，在仓库根目录激活同一套依赖即可。重开终端后需恢复工作目录、两个 STAGE7 环境变量并激活 venv。固定的主要版本为 verl 0.7.0、vLLM 0.12.0、PyTorch 2.9.0、Transformers 4.57.3，实际解析出的完整依赖会随每次运行归档。vLLM 该版本的 CUDA wheel 使用 PyTorch 2.9.0。保留原 SFT 环境供阶段五复现。[verl 发布说明](https://github.com/verl-project/verl/releases/tag/v0.7.0) · [vLLM CUDA 依赖](https://github.com/vllm-project/vllm/blob/v0.12.0/requirements/cuda.txt)

数据依赖固定为 NumPy 1.26.4 与 PyArrow 21.0.0。云端曾自动安装 PyArrow 26.0.1，其导入要求 NumPy 2，导致数据导出失败且没有生成 `dataset.json`。当前组合已通过真实 Parquet 内存读写检查；仅运行 `pip check` 不能发现这个二进制导入问题。[PyArrow 21 构建依赖](https://github.com/apache/arrow/blob/apache-arrow-21.0.0/python/pyproject.toml)

实例上次的数据盘可用空间约 50 GB。环境、B1、完整训练 checkpoint 都占用数据盘。每个实验只保留最近一次完整 checkpoint，各实验目录独立保留。运行后续实验前检查剩余空间，已完成实验可归档到其他存储。

## 导出模型与数据

```bash
bash scripts/run_verl.sh export
bash scripts/run_verl.sh data
```

默认从 `$STAGE7_SOURCE/outputs/qwen3vl4b_sft_round2_lora_v001/final_adapter` 读取权重。基础模型从现有 HF 缓存离线加载：先将固定 revision 解析为本地 snapshot 目录，再从该目录加载 processor 和模型，避免自动处理器探测可选配置文件时访问 Hub。revision 和 adapter SHA256 与已归档探针一致。LoRA 增量在 FP32 中与基础权重相加，再恢复原模型精度；其余参数和缓冲区不做精度转换。

2026-11-15 经用户确认，B1 使用 `fp32-merge-bf16-reload-v1` 协议验收：

- 数学合并：独立 FP32 模型在四个训练任务的实际短生成前缀上，对比合并前后全部词表 logits；最大绝对差不超过 0.001，所有位置最高概率 token 一致。当前每题最多 16 个生成位置，合计最多 64 个位置。
- 权重对应：实际 BF16 导出状态必须逐字节等于已验证 FP32 合并状态恢复原精度后的结果；保存、重载后的完整模型状态 SHA256 也必须相同。
- BF16 重载：相同图文输入下，重载前后首位置和全部短生成位置的 logits 必须完全一致，最大差为 0。
- 行为和输入：合并前、合并后内存模型、磁盘重载模型的短贪心 token 序列一致，输入 token 与处理后的图像指纹一致。

原 BF16 未合并与已合并模型之间的首位置 logit 差仍写入 `legacy_bf16_max_logit_error`，旧 0.5 判定写入 `legacy_bf16_passed`，作为量化/计算路径差异的诊断，不再单独阻断新协议。FP32 对照会额外占用显存，运行峰值随导出报告保存。所有新协议检查通过后，才写入 `b1/stage7_b1.json` 并发布导出目录；数据准备、训练和同步检查都会重新核验协议、数值证据和文件校验值。

数据入口读取 `datasets/generated/stage3_train7200_v002/splits` 下的 train 和 validation。Parquet 内嵌图像字节，模型消息只含系统提示、图像占位符及问题。导出按组校验源 PNG SHA256、父样本、变体和 split，使用 B1 processor 核对真实图像 token。超长或坏图对应的整个组三条记录进入拒绝统计。查看 `data/dataset.json` 中的分母和拒绝原因。短跑分别抽取 40 个训练组和 8 个验证组，合计 120 和 24 条。完整协议使用全部合格组。

数据导出每 100 组打印一次进度；全部完成后打印 `Prepared dataset: ...`，再统一发布 `data/dataset.json` 与四个 Parquet 文件。数据目录尚未出现时不要启动训练。若训练提示缺少 `data/dataset.json`，先让 `bash scripts/run_verl.sh data` 成功结束，再重跑训练命令。

## 首次更新和恢复

```bash
bash scripts/run_verl.sh smoke2 --steps 2
bash scripts/run_verl.sh smoke2 --resume --steps 20
bash scripts/run_verl.sh audit smoke2
bash scripts/run_verl.sh sync smoke2
```

首个命令会真正更新权重并在训练结束时保存 checkpoint。第二个命令恢复到累计 20 步，启动器检查模型、优化器、额外状态与 dataloader 文件以及模型、数据和代码指纹。直接执行 `smoke2` 默认跑 20 步。首次失败且尚未写出可恢复 checkpoint 时，可给本次失败的 run 目录改名留档，再以原 profile 启动。所有配置均可用 `--print-command` 在加载权重前预览。

正式入口每步采样 4 道 prompt，每题生成 4 个回答，micro batch 为 1，使用 1 次 PPO epoch 和 1e-6 学习率。图文输入上限为 1024 token，回答上限为 256。训练按温度 0.8 采样，验证用贪心生成。B3 只使用二值答案奖励。B4 另加 0.05 倍格式分并扣除 0.10 倍超长惩罚。软长度阈值为 512，当前 256 的回答上限下，该项通常为零。两组分别记录实际生成 token。阶段 8/10 的共同 token 预算另行验收。

verl 0.7.0 的 `HFModelConfig.target_modules` 类型为字符串，因此配置使用仅匹配语言 decoder 的 q/k/v/o 正则表达式，不能写成 YAML 列表。云端已通过实际 dataclass 转换，并核对其覆盖 B1 记录的全部 144 个语言侧 LoRA 模块。[verl 0.7.0 模型配置](https://github.com/verl-project/verl/blob/v0.7.0/verl/workers/config/model.py)

同版本的异步 vLLM server 会读取 HF 配置顶层的 `max_position_embeddings`。Qwen3-VL 将原字段放在 `text_config` 内，所以运行时通过 `model.override_config.max_position_embeddings: 4096` 补齐顶层字段。训练轨迹按 1024 个 prompt 位置和 256 个回答位置填充。[verl 异步 server 实现](https://github.com/verl-project/verl/blob/v0.7.0/verl/workers/rollout/vllm_rollout/vllm_async_server.py)

原生文件日志器无法直接序列化验证指标中的 NumPy `int32`。配置通过 Ray worker setup hook 调用 `training.verl_runtime.setup_worker`，仅在写入 FileLogger 前将 NumPy 标量、数组转换为等值的 Python 数值、列表，并逐条刷新 JSONL。全部指标继续保存，未改动训练奖励或数值；云端已通过实际日志器及 hook 加载测试。[Ray RuntimeEnv setup hook](https://docs.ray.io/en/latest/ray-core/api/doc/ray.runtime_env.RuntimeEnv.html)

## 50680 正式训练与曲线

在 50680 实例终端执行以下命令。B3 完成后，脚本自动从共同初始权重启动 B4。

```bash
bash /root/autodl-tmp/stage7/grpo500-VLp13s/run.sh
```

终端打印 SwanLab 实验链接。项目 `qwen3vl_stage7` 分别保存 B3/B4 曲线。`overview/active_groups` 是本步四道题中出现组内奖励差异的题数。`signal/all_zero_steps_total` 统计四组全部同分的累计步数。`overview/validation_accuracy` 在第 0、100、250、500 步使用同一份 600 题验证集，终端每完成 100 题报告一次进度。

控制台日志为入口同目录的 `console.log`，逐步数据在 `B3/attempt_*/metrics.jsonl` 或 `B4/attempt_*/metrics.jsonl`。验证集逐题预测在对应 attempt 的 `validation/`。每 25 步保存 LoRA，各组保留最新的完整训练检查点。训练进程中断后，重新执行同一命令可恢复并回放已提交的曲线点。两组结束后，`comparison.json` 汇总验证结果、生成量和两组逐步采样题目的一致性。[入口源码](../scripts/stage7_formal/formal.py)

历史 smoke4 的 step 100 恢复回放通过了 6 批权重与 24 次请求检查，原相对数值判据保留为 `passed=false`。后续线性投影实验使用独立的逐步同步检查。[提速短测说明](stage7_speed.md) · [历史交接](../reports/stage7_chat_handoff_20261120.md)

## 查看和判断结果

每次启动将解析的 Hydra 配置、依赖版本、命令、终端日志与原始 verl 指标放在 `$STAGE7_WORK/runs/PROFILE/attempt_*`。训练和验证生成分别保存在同一 run 的 `rollouts/` 和 `validation/`。每条带有样本 ID、原始 GRPO UID、采样时分配的 completion ID、奖励分项、截断及 token 计数。每个完整组按 UID 统计，反事实变体各自作为一题。有效输出最后一个 token 承载标量奖励。

- `audit.json` 回放奖励，记录每一步的全对、全错、有奖励差异和零标准差组比例，比较初始与末次验证准确率，检查 KL、梯度、熵和 rollout/actor 概率差是否有缺失或非有限值。实际吞吐、各阶段计时和显存见同一次的 verl 指标。生成预算统计覆盖成功记录的 token，失败进程内尚未落盘的生成量无法重建。
- `checkpoints/global_step_N/actor/lora_adapter/` 是评测用 RL adapter，需要与本次 B1 一起加载。audit 检查语言侧 LoRA 名称和从零初始化的 B 矩阵是否更新。续训使用其上层完整 checkpoint。
- `sync_check.json` 用初始与最终验证时保存的实际 vLLM 输出 token、逐 token logprob，对比同图、同前缀下 HF B1 和最终 RL adapter。默认抽 12 题，检查贪心 token 一致率至少 90%、平均绝对 logprob 误差至多 0.15，且更新后的 rollout 整体更接近已训练 actor。它是数值诊断，更新幅度很小时可能无法区分两组权重。可用 `bash scripts/run_verl.sh sync smoke2 --limit 24` 查看整个短跑验证集。
- 阶段七效果需结合奖励、长度和 KL 曲线、更新后的验证结果及原始回答判断。若验证准确率下降，报告实际变化以及计数、空间、补角、视觉算术的错误样本。

Windows 本地的 CPU 测试覆盖 Hydra 配置、真实图文 Parquet 导出、阶段六奖励回放、重排后身份匹配、EOS/截断区分与 padding 上的奖励位置。云端 B1 合并、显存是否足够、实际 GRPO 更新、重载和 rollout 同步需在上述命令运行后确认。
