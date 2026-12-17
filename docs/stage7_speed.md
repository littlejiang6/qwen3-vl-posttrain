# 阶段七 GRPO 计算提速短测

2026-11-20：只准备和执行保持 GRPO 不变的计算对照，不启用 DAPO、动态过滤或课程采样。当前已完成 CPU 准备，GPU 效果尚待用户手动验证。

## 当前实例的准备结果

独立目录：`/root/autodl-tmp/stage7/speed_trials/20261120_grpo_mb`。

源配置为已完成 smoke4 的 `attempt_20261118T064309503338Z/resolved.yaml`。准备时核对历史代码、B1、数据绑定和文件校验值，将训练代码复制到独立目录；使用原 smoke 的 120 条训练、24 条验证记录。每组从同一 B1 新建 RL LoRA，固定 G=4、种子、学习率、奖励、KL、clipping、padding 与 actor micro batch。候选组结束后核验实际训练样本序列及初始 LoRA 张量与基线一致。

| 组别 | old logprob micro batch | ref logprob micro batch | actor micro batch |
|---|---:|---:|---:|
| baseline | 1 | 1 | 1 |
| old_mb2 | 2 | 1 | 1 |
| ref_mb2 | 1 | 2 | 1 |

每组 3 次更新，训练开始和第 3 步结束时验证。每组 48 条训练回答、48 条验证回答。关闭训练 checkpoint 保存，短测不支持续训，不作为正式模型交付；中断或失败的组保留证据，通过新建短测目录重试，不能覆盖重跑。

CPU 检查覆盖配置仅改一个计算因素、拒绝陈旧/缺失/重复的同步证据、张量指纹、真实 verl 0.7.0 / vLLM 0.12.0 的 CPU TensorLoRA 加载、BF16 转换和缩放。CPU 通过不代表 GPU 运行已通过，也不代表提速有效。

## 用户手动启动：先只跑基线

```bash
(
  set -e
  source /root/autodl-tmp/stage7-code/stage7-env.sh
  SUITE=/root/autodl-tmp/stage7/speed_trials/20261120_grpo_mb
  cd "$SUITE/code"
  python scripts/stage7_speed.py run --suite "$SUITE" --variant baseline
)
```

成功后打印 `SPEED_TRIAL_COMPLETED=.../baseline`。按 smoke4 普通一步约 26 分钟估计，基线 3 步加启动、验证约 80～100 分钟；这只是历史估算，新同步检查的开销尚未 GPU 实测。

先查看基线的 `summary.json`、`exit.json` 和 `console.log`。确认同步与训练指标正常后，依次将命令末尾改为 `--variant old_mb2`、`--variant ref_mb2`；不并行运行。入口会锁定整个短测目录，并要求候选组之前有成功的基线审计。

## 输出与判断

- `manifest.json`：源 attempt、环境版本、样本 ID、代码/配置/数据/B1 校验值；每次运行前后复核。
- `configs/*.yaml` 和各组 `resolved.yaml`：准备后的三份完整配置及 CPU 解析记录。
- 各组 `sync_events/`：更新后 actor 指纹 → 传输指纹 → vLLM 加载张量 → 实际请求。采用适配训练的新 hook，不调用禁止更新的旧验证探针。
- 各组 `rollouts/`、`validation/`、`metrics.jsonl`：生成身份、奖励回放、准确率、长度、梯度、KL、熵、阶段耗时及 verl 记录的显存指标。
- 各组 `summary.json` 保存完整性检查、阶段耗时和相对基线的时间比。当前版本直接对首步以后的 `timing_s/step` 取平均，末步验证已单列在 `timing_s/testing`。历史三步基线按此口径为 1373.54 秒。

所有组使用相同同步检查，其开销包含在计时中；事件另记指纹检查开销和加载加检查开销。verl 的 allocator 显存指标并不等同于整张卡所有进程的显存总和。只有 2 个去掉首步后的计时点，结果适合筛选候选配置，不能当作长期吞吐保证。若输出长度发生变化，应结合阶段耗时及实际 token 数判断，不能把生成量减少全归因于计算提速。

`passed=true` 只表示此短测的身份、奖励、有限数值与同步完整性检查通过。是否采用候选配置，仍需比较速度、显存余量、梯度/KL 与验证表现；若两个独立改动均有效，组合配置需再独立短测，不能直接推断叠加效果。

## 在另一个克隆实例上重新准备

在包含新入口及 hook 的独立代码目录运行下面的 CPU 命令，输出目录必须不存在。不会启动 Ray 训练或加载模型推理。

```bash
python scripts/stage7_speed.py prepare \
  --work /root/autodl-tmp/stage7 \
  --source-code /root/autodl-tmp/stage7-smoke4-code \
  --output /root/autodl-tmp/stage7/speed_trials/NEW_NAME \
  --steps 3
```

完成后用新目录中的 `code/scripts/stage7_speed.py` 启动相应组。旧 smoke4 原结果、数值同步判据和恢复回放报告保持原样。
