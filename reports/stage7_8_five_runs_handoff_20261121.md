# 阶段 7/8 五组 GRPO 训练交接 · 2026-11-21

**新对话从“五组正式训练完跑验收”开始。** 本轮运行原 B3、三元组 B3、B4、M1、M2。先把五台的正式结果、权重和逐题记录对应起来，再做预算匹配的奖励比较，随后进入阶段 10 的消融、源外评测和统计。阶段 9 的 DAPO 与课程采样可选。用户手动启动 GPU 训练和推理；助手可连接实例做只读检查、准备隔离代码和 CPU 预检，然后给用户一行 GPU 启动命令。

## 五台实例及正式结果位置

2026-11-21 **18:12 左右（北京时间）**对五台做了只读核验。表中步数取自当时已经写出的 `stats/<step>.json`，只用于标记交接时点。SSH 用户均为 `root`。云端统一前缀为 `/root/autodl-tmp/stage7/`，下表列的是前缀下的**正式实验目录**。换机后以用户给出的新连接和数据盘为准。

| 实验 | SSH 主机 | 端口 | 正式实验目录 | 交接快照 |
|---|---|---:|---|---|
| 原 B3 | `connect.westb.seetacloud.com` | 32121 | `parallel-four-v1/B3` | 短测通过，正式第 1 步已落盘 |
| 三元组 B3 | `connect.westc.seetacloud.com` | 32015 | `b3-triple-8ONnSu/B3-triple` | 两步短测第 1 步已落盘 |
| B4 | `connect.weste.seetacloud.com` | 33289 | `parallel-four-v1/B4` | 短测通过，正式第 8 步已落盘 |
| M1 | `connect.westb.seetacloud.com` | 43217 | `parallel-four-v1/M1` | 短测通过，正式第 3 步已落盘 |
| M2 | `connect.weste.seetacloud.com` | 31721 | `parallel-m2-pageable-v1/M2` | 两步短测已启动，尚待首步记录 |

各组的启动器均在运行。短测写入同一套件下的 `pilot/<实验名>/`；两步通过后，启动器从同一份初始 LoRA 独立开启正式训练。**完成标记是表中正式目录下的 `finished.json`。** 32121 盘上的 `grpo500-VLp13s/B3` 属于早期运行；31721 盘上的 `parallel-four-v1/pilot/M2` 留有旧失败记录。旧交接中 50680、34588 的连接和这两份历史产物均已被本表取代。

## 比较谁，回答什么问题

五组从相同的 B1 和冻结的初始 RL LoRA 独立启动，采用 GRPO、训练端线性视觉 patch 投影。五台当时的实际配置均为 old log-prob、ref log-prob、actor 更新的单卡 micro batch **1/1/1**，数据种子和 actor 加载种子均为 42。训练池 7,200 张图，验证集 600 张图，对应 2,400 和 200 个完整三元组。

| 实验 | 每步训练采样 | 写入优化的任务奖励 | 停止条件 |
|---|---|---|---|
| 原 B3 | 随机 4 道题 × 每题 4 个回答，16 条轨迹 | 仅答案 | 500 步，共 8,000 个训练回答 |
| 三元组 B3 | 同一原题的原图、相关改图、无关改图，各 4 个回答，12 条轨迹 | 仅答案，运行名 `B3-triple`，奖励名 `B3` | 45 万训练回答 token 或 500 步，先到者 |
| B4 | 同三元组 B3 | 答案 + 0.05 × 格式 − 0.10 × 软长度惩罚 | 同三元组 B3 |
| M1 | 同 B4 | B4 + 0.30 × 证据奖励 | 同三元组 B3 |
| M2 | 同 B4 | M1 + 0.20 × 反事实奖励 | 同三元组 B3 |

四个三元组实验共用按组哈希排序的取样顺序。GRPO 在**每张图自己的 4 个回答内**计算优势；M2 另用三张图上对应采样序号的回答计算反事实奖励。三元组 B3 仍记录证据、反事实等诊断指标，其优化分数只含答案项。部署时已用 60 条真实历史回答逐条回放核对。

- **B1 → 原 B3** 衡量原采样协议下答案奖励 GRPO 相对 SFT 起点的效果。**原 B3 → 三元组 B3** 可比较采样协议的整体影响，两者每步轨迹数与停止规则也有变化。
- **三元组 B3 → B4 → M1 → M2** 是奖励消融主线，依次衡量格式与软长度、证据、反事实奖励的增量。报告每一对的真实训练预算、匹配的评测题目及配对差值。
- 原 B3 与 B4 直接比较同时改变了奖励和采样。四个三元组实验最多各生成 6,000 个正式训练回答，整批停止会使 token 数略有超出，先到 500 步也可能未达 45 万。最终以实测值填表。

## 完跑后先做的三件事

**1. 在每台核验正式报告和最新 checkpoint。** 进入表中对应的正式实验目录，在该实例执行以下只读检查。它核对组别、停止原因、轨迹数、预算、验证里程碑、adapter 路径和末次完整 checkpoint 的文件哈希。大分片逐个读取，五台可以并行检查。

```bash
/root/autodl-tmp/stage7/venv/bin/python - <<'PY'
import hashlib
import json
from pathlib import Path

root = Path.cwd().resolve()
def read(path):
    return json.loads(path.read_text())

if not (root / "finished.json").is_file():
    raise SystemExit(f"尚缺正式完成报告，请查本组 console、stats 和 latest.json：{root}")
report = read(root / "finished.json")
latest = read(root / "latest.json")
cp = Path(latest["path"]).resolve()
state = read(cp / "formal.json")
p = report["protocol"]
n = report["steps"]
assert root.name == report["arm"] == state["arm"] and not p["pilot"]
assert cp.parents[2] == root and n == latest["step"] == state["step"]
assert Path(report["last_attempt"]).resolve() == cp.parents[1]
assert Path(report["final_adapter"]).resolve() == cp / "actor/lora_adapter"
width = 4 if root.name == "B3" else 3
target = None if root.name == "B3" else 450000
assert (p["prompts_per_step"], p["answers_per_prompt"], p["max_steps"]) == (width, 4, 500)
assert p["target_response_tokens"] == target and 0 < n <= 500
assert report["prompt_groups"] == n * width and report["completions"] == n * width * 4
spent = report["measured_training_tokens"]
assert spent == state["spent_tokens"] and (n == 500 or (target and spent >= target))
assert report["target_reached"] == (None if target is None else spent >= target)
expected_val_steps = {step for step in (0, 100, 250, 500) if step <= n} | {n}
assert set(map(int, report["validation"])) == expected_val_steps
for name, expected in state["hashes"].items():
    with (cp / name).open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == expected, name
print("VERIFIED", root.name, n, "steps", spent, "tokens", report["final_adapter"])
PY
```

若缺正式报告，先看套件根目录的 `<实验名>-console.log`、相应 `attempt_*/stats/`、`metrics.jsonl` 和 `latest.json`。训练中的验证或保存阶段可能暂时没有新步数。若中断，按已认证的 checkpoint、`start.json` 和 `generation_budget/` 追查已花 token；将失败尝试、短测和正式成绩分开登记。先说明可恢复的步数和预算，再给用户手动续跑命令。

**2. 归档能复核结果的文件。** 每组记录主机、端口、套件、实验名、正式 `finished.json`、`latest.json` 和原始远端路径。克隆实例上的绝对路径可能完全相同，下载时按实验名分目录保存。在释放实例前核对副本的大小、哈希和最终 adapter 的可读性。交接当时五组正式产物仍在各自云盘。

| 保留内容 | 用途 |
|---|---|
| 套件的 `manifest.json`、`parallel-ready.sha256`、`validation_ids.json`；共享的 `data/dataset.json`、`b1/stage7_b1.json`、`paired-grpo3-C7Ig6o/expected_init.json` | 固定代码、数据、B1 与初始 LoRA 身份 |
| 每次正式尝试的 `start.json`、`job.yaml`、`resolved.yaml`、`metrics.jsonl`、`stats/`、`val_stats/`、`rollouts/`、`validation/`、`sync_events/`、`patch_used_*.txt`；分组实验的 `generation_budget/` | 恢复尝试链、样本顺序、实际 token、回答、验证和训练更新证据 |
| `latest.json` 指向的完整 checkpoint；各保存点已有的 `actor/lora_adapter/`、`formal.json`、`fingerprints.json` | 最终权重、继续训练和同预算 checkpoint 比较。配置每 25 步保存，旧 checkpoint 的完整分片可被轮换 |
| 套件 console 与各次尝试的 `swanlab.json`、`swanlog/` | 定位日志及曲线。项目为 `qwen3vl_stage7`，按实验名和 `train` 选择，断点重启可能产生多个 run |

五台实查相同的 SHA-256 文件指纹为：

```text
paired-grpo3-C7Ig6o/expected_init.json  aebd5a00c4c31f135ea23ffd4af221166761259790a6135bc08e2afdd6f894a0
b1/stage7_b1.json                      9a5e900fc09ca9c09b339381df336419159884795f11e79ad34d3894e2f73532
```

**3. 产出一张五组验收表和一张同题效果表。** 验收表记录正式步数、终止原因、题组数、回答数、实耗训练回答 token、有效题组比例、整步全零比例、GPU 小时、最终 adapter 与校验结果。有效题组比例取 `totals.active_groups / prompt_groups`，全零步比例取 `totals.zero_steps / steps`。正式预算取 `measured_training_tokens`；另列短测、验证和中断开销。GPU 小时注明计时范围，验证、初始化与保存均可能产生开销。

沿最终 `last_attempt/start.json` 的 checkpoint 链重建有效步区间；仅沿该链汇总训练与验证指标，已消耗的 token 则对照所有正式生成账本。逐步核对四个三元组实验共有前缀的 `stats/<step>.json` 中 `sample_ids`。验证比较取各组共同到达的里程碑及各自末步，检查每次正式验证的 600 个唯一 ID 和 B1/step 0；末步预算不同则并列标注。效果表至少含答案准确率、Evidence F1、Pair Accuracy、格式有效率和截断率。原 B3 缺失的成对诊断可从同题评测输出统一评分，缺项记为待测。实现参考[正式训练验收](../scripts/stage7_formal/formal.py)、[验证与 checkpoint](../scripts/stage7_formal/formal_hook.py)、[断点曲线拼接](../scripts/stage7_formal/swan_curves.py)。

## 已解决的工程问题

- 训练端视觉 patch 线性投影、冻结初始 LoRA 的核对和多步 GRPO 已进入本轮协议。更早的一步提速记录见[上一份交接](stage7_chat_handoff_20261120.md)。本轮实例上保留 `paired-grpo3-C7Ig6o/` 作为冻结输入。
- M2 曾在 vLLM 显存休眠备份时遇到 pinned CPU 内存错误。31721 的正式入口是 `STAGE8_PAGEABLE_BACKUP=1 bash /root/autodl-tmp/stage7/parallel-m2-pageable-v1/parallel.sh M2 --tokens 450000`；32015 的 `B3-triple` 入口也启用了该备份修复。这些是恢复所需的配置记录，在已有任务运行时只读检查。
- 实例 4 的 M2 测速结果随克隆保存在 `m2-microbatch-KKgW1s/summary.json`。每组真实跑 5 步，计第 2–5 步。micro batch 1 和 2 的平均整步为 67.19 和 64.04 秒，采样整卡峰值分别为 15,531 和 15,513 MiB，生成量相差 1.31%。整步缩短 4.69%，低于预定的 10% 门槛，五组正式实验统一使用 1。

## 阶段 10 的第一项工作

五组验收后，先冻结各模型的 checkpoint 选择和同题评测清单。将 B0、B1 与五个 RL 结果对齐到同一模型 revision、样本、prompt、解析规则和解码设置；仅在已有 B0/B1 记录与本轮协议匹配时复用。先用 CPU 核对 adapter 与底座绑定、预测 ID 和评分入口，再给用户手动 GPU 推理命令。

优先完成内部与模板、样式等源外切分，保留逐题预测。主准确率按原题统计，另报变体、整组三元组的 Pair Accuracy、Evidence F1、正常图与图片干预条件。按原题或反事实组对齐两模型，对差值作配对 bootstrap 并报告 95% 区间。随后接入一个可复现的外部评测。五组是本轮单种子结果；项目计划要求 B3、B4、M2 至少两个种子，安排复验时明确 B3 对应的采样协议。参考[阶段四评测协议](stage4_summary.md)、[准备/推理/评分入口](../scripts/stage4.py)、[配对 bootstrap](../evaluation/bootstrap_ci.py)及[执行计划第 10 章](../docs/项目一执行计划_Qwen3-VL修订版.md)。

## 可直接粘贴到新对话

> 请先读 `reports/stage7_8_five_runs_handoff_20261121.md`。五组 GRPO 现已跑完，请先逐台只读核验正式 finished.json、最新 checkpoint、初始 LoRA、实际训练 token 和验证覆盖，按实验名整理产物及校验清单。请区分原 B3 与三元组 B3，用三元组 B3 → B4 → M1 → M2 做奖励比较，输出五组验收表和同题效果表。然后准备阶段 10 的统一评测配置与 CPU 预检，GPU 推理仍由我手动启动。若实例已更换，我会提供新连接或本地产物路径。
