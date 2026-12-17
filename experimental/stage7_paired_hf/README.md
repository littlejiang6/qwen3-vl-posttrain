# 阶段 7 训练端视觉投影的成对核验

50680 上的实验目录为 `/root/autodl-tmp/stage7/paired-hf-iLuZMv`。在实例终端运行下面一行会后台启动两支 HF 推理，打印本次的 PID、日志和报告路径。

```bash
bash /root/autodl-tmp/stage7/paired-hf-iLuZMv/run.sh
```

## 固定的比较条件

- `frozen/adapter/` 是从已核验 B1 新建并保存的 PEFT adapter，rank 16、alpha 32，目标为 36 层语言自注意力的 q/k/v/o 投影。两个独立进程加载同一份权重，在第一次前向前逐一复核 288 个张量的名称、形状、dtype 和 SHA-256。
- `frozen/panel.json` 从 600 道验证题中按任务和视觉 token 数分层，在每层取组 ID 的 SHA-256 排序首组。共 8 组、24 题，保留原题、相关干预和无关干预。每支重新核对原图、处理后像素、prompt token 和样本 ID。
- 固定回答取自第二轮 SFT 的历史验证输出。CPU 用已绑定 B1 的 tokenizer 对回答正文重新编码，冻结 1,723 个 token。两支沿同一回答前缀计算各位置目标 token 的 logprob 和词表首选 token。任务核验另用各自的 HF 前向贪心生成，每题最多 256 个新 token，并检查每个生成 token 的确为当步最高分。

## 如何读结果

每次运行独立写入一个 `gpu-*` 目录。两支的 `cases.jsonl` 保存原始逐 token 结果和完整回答。顶层 `summary.json` 保存逐题变化、各组三元组结果、汇总和判据。`exit_code` 为 0 表示小样本核验通过，为 2 且有完整报告表示需要复核。其他异常见同目录的 `console.log`。

本轮预设 logprob 绝对误差 MAE ≤ 0.01、P99 ≤ 0.10、最大值 ≤ 0.25（单位为 nat），首选 token 变化率 ≤ 0.5%。线性支须保住卷积支已答对的题、格式有效的题及已通过的反事实指标，不出现新增截断，平均证据 F1 降幅 ≤ 0.01。通过后可继续短程多步 GRPO 对照。24 题的结果只用于这次筛查。

## 在 50680 新目录重建

将这里的三个 Python 文件和 `run.sh` 放入新目录。复制原实验 `linear-grpo1-38IA8T/linear_trial_hook.py` 到同目录。依赖快照 `deps/` 可以从上述已准备的实验目录复制。它包含原测速代码的 `training/stage7.py` 和评测代码，以及原项目的 `evaluation/evaluate_counterfactual.py`。随后依次运行 `bash run.sh prepare` 和 `bash run.sh preflight`。两步均隐藏 CUDA。预检还会用真实 B1 和一张面板图，在每支上执行 2 个固定位置的打分及 1 个 token 的生成。
