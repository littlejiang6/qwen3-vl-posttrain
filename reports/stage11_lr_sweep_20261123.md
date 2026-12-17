# 阶段 11 · B3-triple 学习率扫描 · 2026-11-23

## 为什么做

阶段 7/8 五组 RL 从 step 0 到末步验证持平（原题 167–172/200），B1/M2 小测差 +0.56pp 且 CI 跨零。根因是策略几乎没动：

- RL actor 学习率 `1e-6`，而 SFT 阶段同一套 LoRA（q/k/v/o，r=16，α=32）用的是 `5e-5`；
- 482 步后 `kl_loss` ≈ 2e-4，最终 LoRA 的 ΔW 每元素 RMS ≈ 3e-6（B3 / M2），step 100 仅 9.2e-7；
- 另外 B1 熵 ≈ 0.035，4 个采样常常完全相同，47–59% 的训练步整步无梯度信号。

本扫描只回答一个问题：**把 LoRA 学习率提到合理量级后，策略能不能动、验证有没有超出噪声的变化。** 温度、采样数、难题过滤留到下一步。

## 设计

| 项 | 设定 |
|---|---|
| 基线 | 正式 B3-triple 协议：B1 + 冻结初始 LoRA，7200/600 parquet，确定性三元组顺序，B3 奖励，每步 3 题 × 4 回答，温度 0.8，KL 0.001 |
| 变化 | 学习率 `3e-5`、`1e-4`、`1e-5`（按此顺序跑），每档 100 步，只在第 100 步做 600 条验证 |
| 对照 | 正式 B3-triple 第 100 步（lr 1e-6）：全题 501/600，原题 168/200，ΔW RMS 9.2e-7 · [reference_lr1e-6.json](../scripts/stage11_lr_sweep/reference_lr1e-6.json) |
| 保存 | 每 25 步保存 LoRA（25/50/75/100） |
| 预计耗时 | 约 70 秒/步 + 每次 600 条验证约 1.2 小时，三档合计约 10–11 小时 |

CPU 预检已在 32121 通过：原正式包全部检查、三元组与组奖励检查，以及三份扫描配置与正式 B3-triple 逐键比对，只允许 `optim.lr`、`total_training_steps`、`val_before_train` 三项不同。

## 运行（用户在 32121 手动执行）

```bash
cd /root/autodl-tmp/stage7/lr-sweep-20261123 && bash sweep.sh
```

先跑 2 步 pilot（lr 1e-4，6 条验证），再依次跑三档；中断后重跑同一命令会从最近 checkpoint 续跑。只跑部分档位：`bash sweep.sh --only 3e-5`。启动前脚本会检查 GPU 是否空闲。全部结束后自动生成 `sweep_report.json`；也可随时 `bash sweep.sh report`。

## 怎么读结果

报告对每档给出：与 1e-6 对照的逐题配对差值及按三元组 bootstrap 的 95% CI、改对/改错数、与对照回答全文一致条数、训练前后段 `kl_loss`/熵/奖励均值、最终 ΔW 范数，以及训练 prompt 是否与对照前 100 步逐步一致。

- **策略动起来了**：`kl_loss` 升到 1e-3–1e-2 量级，ΔW RMS 比 9.2e-7 高 1–2 个数量级，回答全文一致数明显低于 ~570。
- **有提升**：配对 CI 下界 > 0。只动不涨，说明下一步瓶颈在信号（熵、组内方差、题目难度），而不是步长。
- **太大**：熵塌缩或暴涨、格式有效率下降、截断增多、准确率下滑，通常会先出现在 1e-4。

代码：[scripts/stage11_lr_sweep/](../scripts/stage11_lr_sweep/)，相对正式 B3-triple 代码（`scripts/stage7_formal/`）只改了 `formal.py`、`formal_hook.py`、`swan_curves.py` 中按 protocol 读取 lr 与验证步的几行，新增 `sweep.py`、`sweep.sh`、`make_reference.py`。
