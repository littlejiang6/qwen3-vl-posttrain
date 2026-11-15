# 阶段七单卡 GRPO

阶段七使用第二轮 final LoRA 与指定 revision 合并得到 B1。每个实验各自从 B1 新建语言 decoder 的 q/k/v/o LoRA。计算 KL 时，verl 在同一个 actor 上禁用新 LoRA，得到固定 B1 的参考概率。阶段五原协议的正式验收结果为未通过。此次选择依据是第二轮的正式正常图评测和训练切分采样诊断。当前交付以云端实测验证这套初始化、训练和同步流程。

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
python -c 'import torch, verl, vllm; print(torch.__version__, torch.cuda.get_device_name(0))'
df -h "$STAGE7_WORK"
```

从更新后的完整仓库运行时，在仓库根目录激活同一套依赖即可。重开终端后需恢复工作目录、两个 STAGE7 环境变量并激活 venv。固定的主要版本为 verl 0.7.0、vLLM 0.12.0、PyTorch 2.9.0、Transformers 4.57.3，实际解析出的完整依赖会随每次运行归档。vLLM 该版本的 CUDA wheel 使用 PyTorch 2.9.0。保留原 SFT 环境供阶段五复现。[verl 发布说明](https://github.com/verl-project/verl/releases/tag/v0.7.0) · [vLLM CUDA 依赖](https://github.com/vllm-project/vllm/blob/v0.12.0/requirements/cuda.txt)

实例上次的数据盘可用空间约 50 GB。环境、B1、完整训练 checkpoint 都占用数据盘。每个实验只保留最近一次完整 checkpoint，各实验目录独立保留。运行后续实验前检查剩余空间，已完成实验可归档到其他存储。

## 导出模型与数据

```bash
bash scripts/run_verl.sh export
bash scripts/run_verl.sh data
```

默认从 `$STAGE7_SOURCE/outputs/qwen3vl4b_sft_round2_lora_v001/final_adapter` 读取权重。基础模型从现有 HF 缓存离线加载，revision 和 adapter SHA256 与已归档探针一致。导出在四个任务上分别对比合并前与磁盘重载后的输入 token、最多 16 个贪心输出 token 和首个生成位置的 logits。当前诊断容差为 BF16 最大绝对 logit 差 0.5 且短贪心序列一致。写入 `b1/stage7_b1.json` 后发布导出目录。已成功的导出可直接复用。

数据入口读取 `datasets/generated/stage3_train7200_v002/splits` 下的 train 和 validation。Parquet 内嵌图像字节，模型消息只含系统提示、图像占位符及问题。导出按组校验源 PNG SHA256、父样本、变体和 split，使用 B1 processor 核对真实图像 token。超长或坏图对应的整个组三条记录进入拒绝统计。查看 `data/dataset.json` 中的分母和拒绝原因。短跑分别抽取 40 个训练组和 8 个验证组，合计 120 和 24 条。完整协议使用全部合格组。

## 首次更新和恢复

```bash
bash scripts/run_verl.sh smoke2 --steps 2
bash scripts/run_verl.sh smoke2 --resume --steps 20
bash scripts/run_verl.sh audit smoke2
bash scripts/run_verl.sh sync smoke2
```

首个命令会真正更新权重并在训练结束时保存 checkpoint。第二个命令恢复到累计 20 步，启动器检查模型、优化器、额外状态与 dataloader 文件以及模型、数据和代码指纹。直接执行 `smoke2` 默认跑 20 步。首次失败且尚未写出可恢复 checkpoint 时，可给本次失败的 run 目录改名留档，再以原 profile 启动。所有配置均可用 `--print-command` 在加载权重前预览。

单卡按每步 4 道 prompt、每题 G 个 completion、micro batch 1、1 次 PPO epoch 和学习率 1e-6 配置。每个 prompt 展开后的图文上限为 3840 token，回答上限 256。正常图按温度 0.8 采样，验证集贪心生成。B3 只使用二值答案奖励。B4 另加 0.05 倍格式分并扣除 0.10 倍超长惩罚。阶段六的软长度阈值为 512，当前 256 的生成预算下通常为零，截断另行记录。

## G=4 短跑与 B3/B4 对照

```bash
bash scripts/run_verl.sh smoke4
bash scripts/run_verl.sh audit smoke4
bash scripts/run_verl.sh sync smoke4
bash scripts/run_verl.sh B3
bash scripts/run_verl.sh audit B3
bash scripts/run_verl.sh sync B3
bash scripts/run_verl.sh B4
bash scripts/run_verl.sh audit B4
bash scripts/run_verl.sh sync B4
```

smoke4 默认 100 步。B3 和 B4 默认各 500 步，使用相同初始 B1、全量 train/validation、G=4、批大小、种子与更新参数。修改步数时应给两个对照相同的预算。训练中断后用同一 profile 的 `--resume --steps 总步数` 继续。

## 查看和判断结果

每次启动将解析的 Hydra 配置、依赖版本、命令、终端日志与原始 verl 指标放在 `$STAGE7_WORK/runs/PROFILE/attempt_*`。训练和验证生成分别保存在同一 run 的 `rollouts/` 和 `validation/`。每条带有样本 ID、原始 GRPO UID、采样时分配的 completion ID、奖励分项、截断及 token 计数。每个完整组按 UID 统计，反事实变体各自作为一题。有效输出最后一个 token 承载标量奖励。

- `audit.json` 回放奖励，记录每一步的全对、全错、有奖励差异和零标准差组比例，比较初始与末次验证准确率，检查 KL、梯度、熵和 rollout/actor 概率差是否有缺失或非有限值。实际吞吐、各阶段计时和显存见同一次的 verl 指标。生成预算统计覆盖成功记录的 token，失败进程内尚未落盘的生成量无法重建。
- `checkpoints/global_step_N/actor/lora_adapter/` 是评测用 RL adapter，需要与本次 B1 一起加载。audit 检查语言侧 LoRA 名称和从零初始化的 B 矩阵是否更新。续训使用其上层完整 checkpoint。
- `sync_check.json` 用初始与最终验证时保存的实际 vLLM 输出 token、逐 token logprob，对比同图、同前缀下 HF B1 和最终 RL adapter。默认抽 12 题，检查贪心 token 一致率至少 90%、平均绝对 logprob 误差至多 0.15，且更新后的 rollout 整体更接近已训练 actor。它是数值诊断，更新幅度很小时可能无法区分两组权重。可用 `bash scripts/run_verl.sh sync smoke2 --limit 24` 查看整个短跑验证集。
- 阶段七效果需结合奖励、长度和 KL 曲线、更新后的验证结果及原始回答判断。若验证准确率下降，报告实际变化以及计数、空间、补角、视觉算术的错误样本。

Windows 本地的 CPU 测试覆盖 Hydra 配置、真实图文 Parquet 导出、阶段六奖励回放、重排后身份匹配、EOS/截断区分与 padding 上的奖励位置。云端 B1 合并、显存是否足够、实际 GRPO 更新、重载和 rollout 同步需在上述命令运行后确认。
