# 四台实例并行训练

50680 负责原 B3，三台独立实例分别负责 B4、M1、M2。三台均使用相同 B1、冻结的初始 RL LoRA、线性 patch 投影和同一份数据。每台实例使用自己的输出目录和 SwanLab 实验。此安排允许 M1 与 M2 同期试验，M1 的证据质量与投机诊断在解释 M2 时复核。

## 安装与 CPU 预检

程序包为 `artifacts/stage8_parallel_20261121.tar.gz`。每台实例都需要同路径的原阶段七环境和数据，包括 `/root/autodl-tmp/stage7`、`/root/autodl-tmp/stage7-code/stage7-env.sh` 与 `/root/miniconda3/bin/python` 的 SwanLab 环境。复制新实例时核对数据盘。仅复制程序包无法恢复 B1、训练集或冻结的 LoRA。

将包传至各实例的 `/root/autodl-tmp/stage7/`，首次部署到新目录后运行 CPU 预检。

```bash
cd /root/autodl-tmp/stage7 && test ! -e parallel-four-v1 && tar -xzf stage8_parallel_20261121.tar.gz
bash /root/autodl-tmp/stage7/parallel-four-v1/parallel.sh prepare
```

预检会核对冻结输入、实际 Parquet 中 2400/200 个完整三元组、带 padding 和乱序的真实 verl DataProto 奖励张量、四组 Hydra 配置、worker hook、检查点恢复与 SwanLab 离线写入。成功标记为 `PARALLEL_CPU_PASSED`。每台机器单独执行，记录保存在本机；SwanLab 在线账号可用性也需在新实例单独核对。

## 手动启动

前三台新实例各执行对应的一行。默认先跑两步真实 GRPO，验证最终 LoRA、两次更新和最终的六次验证请求，再从初始 LoRA 独立启动完整训练。短跑与长训练分别记录。

```bash
bash /root/autodl-tmp/stage7/parallel-four-v1/parallel.sh B4 --tokens 450000
bash /root/autodl-tmp/stage7/parallel-four-v1/parallel.sh M1 --tokens 450000
bash /root/autodl-tmp/stage7/parallel-four-v1/parallel.sh M2 --tokens 450000
```

450000 是本轮三支的建议共同训练回答 token 目标，依据约 75 token/回答、12 个回答/步、500 步估算。每支最多 500 步，达到任一条件后在整批边界完成末次验证和检查点。查 `finished.json` 的 `target_reached`、`measured_training_tokens`、`steps`。若有实验先达到步数上限，报告各自预算和差异。省略 `--tokens` 可选定固定 500 步模式。每支续跑必须沿用相同设置。验证与短跑 token 单列。训练生成中断且无法恢复准确 token 数时，等预算模式会提示缺失的记录。

另外在原 50680 上执行下行，把原 B3 和新机 B4 的归属分开。

```bash
bash /root/autodl-tmp/stage7/parallel-four-v1/b3-source.sh
```

如果旧的 B3→B4 串行进程已经停止，这个入口只从原 B3 最近经过校验的检查点恢复。若旧进程仍在工作，入口独占创建原串行目录下名为 `B4` 的文本标记，B3 继续使用原来的进程。旧进程会先写出 `B3/finished.json`，在尝试创建 B4 目录时以 `FileExistsError` 结束；这种接管方式下 B3 完成凭据为原目录中的 `B3/finished.json`，总体串行退出码无法代表 B3 的结果。若原目录已有真正的 B4 产物，入口会退出并保留它们。

## 实验口径

原 B3 保留。第五组 `B3-triple` 在实例 32015 上从同一份冻结的初始 LoRA 独立启动，沿用 B4 的三元组顺序、每图 4 个回答、三处单卡 micro batch 1、45 万训练回答 token 目标和 500 步上限，只用答案奖励优化。比较原 B3 与 B1 可衡量原协议下答案奖励 GRPO 的效果；比较三元组 B3 与 B4 可衡量增加格式和软长度奖励的效果。

在实例 32015 上手动执行以下命令。两步 GPU 短测通过后，从初始权重重新开始正式训练。SwanLab 中的分组为 `B3-triple`。

```bash
bash /root/autodl-tmp/stage7/b3-triple-8ONnSu/parallel.sh B3-triple --tokens 450000
```

- B3 保持原协议，每步随机抽 4 道题、每题生成 4 个回答。B4/M1/M2 使用原 Parquet 中按组哈希排序的完整三元组，每步 3 道题、每题 4 个回答，三支共用题目顺序。B3 与其余三支的差异包含采样和每步回答数。
- B4 使用答案、格式、软长度项。M1 另加 0.30 倍证据奖励，M2 再加 0.20 倍反事实奖励。每个回答在分发前获得采样批次和序号。控制端在完整批次上核对身份，并将所得标量写入该回答的最后一个有效 token。GRPO 仍在每张图自己的四个回答之间计算优势。
- 各支保留初始、第 100、250 步及末步的验证结果，可在 SwanLab 查看验证准确率、证据 F1、成对答对率及反事实分数在题内有差异的题组数。训练套件按实例独立保留最新完整检查点和各保存步的 LoRA。将各实例的结果按实验名汇总，核对真实样本、实际生成量和运行时长。
