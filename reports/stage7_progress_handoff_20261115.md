**阶段 7 进度与新对话交接记录 · 2026-11-15**

> 2026-11-16 续接更新：旧实例已删除，当前实例已重建并完成累计 20 步续训及 audit；step 20 的 24 题同步检查仅相对更新判据未通过。最新状态、下载操作约束和扩容重启步骤请先看 [2026-11-16 交接](stage7_progress_handoff_20261116.md)。下文保留 2026-11-15 的历史记录。

用途：在新对话中恢复阶段 7 的工作上下文，并继续使用当前云端实例或其完整拷贝。本文依据本次对话、用户贴出的云端输出和本地代码整理；整理本文时没有登录云端，也没有启动训练或推理。

**给新对话的开场白，可以直接复制**

> 请先完整阅读 `D:/practice-project/qwen3-vl-posttrain/reports/stage7_progress_handoff_20261115.md`。我会提供当前云端实例或其拷贝的最新信息。阶段 7 已完成 B1 分层验收、数据准备和 smoke2 两步真实训练，audit 已通过。12 题同步检查的 token/logprob 数值条件通过，但“更新后的 rollout 更接近训练后模型”未通过，因此同步结论仍不充分。我已明确确认：上次提供的扩展到 24 题的检查及其结果汇总，两段命令均未执行。请先确认克隆后的环境、实际文件、进程和 checkpoint，再由我执行 24 题检查。云端任务由我手动运行，你提供命令，不要自行启动训练或推理；不要从头导出 B1 或重训两步，不要覆盖云端已修复的代码，也不要擅自修改验收阈值。

**当前结论与交接边界**

| 项目 | 交接时的状态 | 证据或限制 |
|---|---|---|
| 固定模型与第二轮 SFT adapter | 已确定 | 下文记录 revision 和 SHA256 |
| B1 合并、保存、重载 | 已通过用户批准的分层验收 | `b1/stage7_b1.json` |
| 全量和短跑 Parquet | 已完成 | train 7200、validation 600、smoke train 120、smoke validation 24；拒绝组 0 |
| `smoke2 --steps 2` | 已完成真实训练 | 最终完整检查点 `global_step_2`，两步耗时约 21 分钟 |
| `audit smoke2` | 已通过 | 288 个 LoRA 张量、144 个非零 B 矩阵、观测到参数更新 |
| 默认 12 题同步检查 | 总体 `False`，数值条件通过，更新辨别条件未通过 | 详见下文；不能写成“同步已通过”或“已确认同步失效” |
| 24 题同步检查及其汇总命令 | 用户已明确确认两段均未执行 | 克隆后先检查环境和文件，再执行检查和汇总 |
| 恢复到累计 20 步 | 尚无已执行或完成的证据 | 不应直接视为已开始 |
| smoke4、正式 B3/B4 对照 | 尚无已启动或完成的证据 | 当前还在验证训练与同步流程 |
| 模型效果提升 | 尚未证明 | 两步短跑 validation accuracy change 为 0.0 |

所有“当前状态”均为上述交接时点的记录。用户可能在两次对话之间继续操作；新对话必须以实例中的最新 checkpoint、attempt 和报告核对，不能把后来产生的状态回退到本文记录。

**协作方式与已经作出的决定**

- 用户明确要求：“你直接给我云端命令，你别自己启动。”继续提供可复制的 Linux Bash 命令，由用户手动执行。不要把历史 SSH 授权解释为可以自行启动新任务。
- 用户会继续提供当前实例或其拷贝。新的 SSH 地址、端口以用户提供为准；本文不保存密码，也不假定旧连接仍有效。
- 已有训练结果必须保留。当前存在可恢复的 step 2 完整 checkpoint，不应再把 `runs/smoke2` 当作无 checkpoint 的失败目录改名后重训。
- 用户明确批准过 **B1 合并验收的分层协议**，批准内容见下文。该批准没有自动扩展到放宽同步验收条件。
- 不得把 `sync_check.json` 中的 `False` 直接改成 `True`，也不得用“audit 通过”代替“rollout 同步已得到验证”。
- 当前阶段 7 从第二轮 SFT 模型继续，并不代表阶段五原定正式验收已经通过。此前阶段五原协议的最终结果为未通过，阶段 7 的初始化选择有独立的实验依据。

**路径、模型身份与环境**

| 用途 | 路径或取值 |
|---|---|
| Windows 本地项目 | `D:/practice-project/qwen3-vl-posttrain` |
| 云端实际运行代码 | `/root/autodl-tmp/stage7-code` |
| 云端旧项目，提供原始数据与第二轮 adapter | `/root/qwen3-vl-posttrain` |
| 阶段 7 工作目录 | `/root/autodl-tmp/stage7` |
| 阶段 7 Python 环境 | `/root/autodl-tmp/stage7/venv` |
| 临时目录 | `/root/autodl-tmp/stage7/tmp` |
| 已验证 B1 | `/root/autodl-tmp/stage7/b1` |
| 已准备数据 | `/root/autodl-tmp/stage7/data` |
| 当前实验 | `/root/autodl-tmp/stage7/runs/smoke2` |
| 当前完整检查点 | `/root/autodl-tmp/stage7/runs/smoke2/checkpoints/global_step_2` |
| 当前 RL adapter | 上述检查点的 `actor/lora_adapter/` |
| 原始数据集 | `/root/qwen3-vl-posttrain/datasets/generated/stage3_train7200_v002` |
| 第二轮 SFT adapter | `/root/qwen3-vl-posttrain/outputs/qwen3vl4b_sft_round2_lora_v001/final_adapter` |
| 基础模型 | `Qwen/Qwen3-VL-4B-Instruct` |
| 固定 revision | `ebb281ec70b05090aa6165b016eac8ec08e71b17` |
| 第二轮 adapter 权重 SHA256 | `88b13925da21bd030024aa0554fc784dd2deb087825c5a5762c787b1540098b1` |
| 已记录 B1 元数据文件 SHA256 | `93369b915486b0561cbde5073cd83eb2e14c9d3a8fc39a343584cbf5f12a84ac` |

B1 元数据 SHA256 来自已经验证的数据准备记录，指 `b1/stage7_b1.json` 文件本身，不是某一个模型权重文件的哈希。数据元数据和运行绑定引用它，不能随意重写。

云端曾确认的版本如下；新实例以当前 `attempt_*/environment.txt` 和实际安装为准，不要为了匹配本地旧文件而盲目升级依赖。

| 组件 | 版本 |
|---|---|
| Python | 3.12 |
| PyTorch / torchvision | 2.9.0 / 0.24.0 |
| verl / vLLM | 0.7.0 / 0.12.0 |
| Transformers / PEFT | 4.57.3 / 0.18.1 |
| NumPy / PyArrow | 1.26.4 / 21.0.0 |
| pandas / datasets / Ray | 3.0.6 / 5.0.1 / 2.60.0 |

GPU 曾报告为 RTX 4080 SUPER，显存约 32 GB；CPU 16 核，实例分配内存约 62 GB。这是历史环境记录，拷贝或更换实例后用 `nvidia-smi` 等重新核对。宿主机 `free -h` 曾显示远大于实例配额的内存，不能据此判断 Ray 可用内存。系统盘剩余空间曾只有约 3.3 GB；主要文件已放在数据盘。空间必须重新查看，不沿用旧数值。

**B1 已完成的验收及其来由**

导出最初遇到 Hugging Face 访问超时。已改成先通过 `snapshot_download(..., revision=固定值, local_files_only=True)` 解析本地快照，再从该本地目录加载 processor 和模型。已做过禁网加载验证。当前不是需要重新下载基础模型的问题。

直接 BF16 合并的最大 logit 差约 0.65625；改为 FP32 累加、最后单次恢复原精度后，BF16 未合并与已合并计算路径的端到端差仍最大为 0.75，但短贪心生成 token 相同。用户已经选择并批准下列分层协议：

| 条件 | 实测或要求 |
|---|---|
| 协议名 | `fp32-merge-bf16-reload-v1` |
| 独立全 FP32 合并前后比较 | 最大绝对 logit 差 ≤0.001；实测最大 `0.00020599365234375` |
| FP32 检查范围 | 四类任务探针，各 16 个生成位置，共 64 个位置；比较全部词表 logits |
| FP32 最高概率 token | 所有检查位置一致 |
| BF16 导出权重 | 逐字节等于已验证 FP32 合并后恢复原精度的完整模型状态 |
| 完整模型状态 SHA256 | FP32 舍入结果、保存前 BF16、重载后 BF16 三者相同 |
| BF16 保存重载 | 同输入下短生成各位置 logits 最大差为 0，完全一致 |
| 输入和生成行为 | 输入 token、像素指纹一致；未合并、内存合并、磁盘重载的短贪心生成 token 一致 |
| 旧 BF16 最大差 ≤0.5 | 保留原始差异及判定记录，不再单独作为新协议的阻断项 |
| 实测导出显存峰值 | 26269.97 MiB，约 25.65 GiB |

`training/stage7.py::verify_b1` 会检查协议、四类探针、数值证据、状态指纹以及 B1 文件校验值。数据准备、训练和同步检查均会调用它。**不要向 B1 目录随意添加文件或修改 tokenizer/config 来消除警告**：当前校验会比较整个导出文件集合及 SHA256。

本地已有证据：

- `D:/practice-project/qwen3-vl-posttrain/artifacts/stage7_cloud/stage7_b1_verified_20261115.json`
- `D:/practice-project/qwen3-vl-posttrain/artifacts/stage7_cloud/merge_numeric_review_20261115.json`
- `D:/practice-project/qwen3-vl-posttrain/artifacts/stage7_cloud/data_readiness_20261115.json`

云端历史诊断包括工作目录下的 `export_failure_report.json`、`merge_precision_diagnostic.json`、`fp32_merge_control.json`、`merge_numeric_review_20261115.json`；若拷贝后存在可继续查阅，实际 B1 身份以 `b1/stage7_b1.json` 为准。

**数据与当前训练配置**

完整训练集 7200 条、2400 个反事实组；验证集 600 条、200 个组。每组包含 original、relevant、irrelevant 三条记录。短跑取训练 40 组共 120 条、验证 8 组共 24 条。实际最大展开 prompt 为 995 token，拒绝组为 0。

`data/` 已包含 `dataset.json`、`train.parquet`、`validation.parquet`、`smoke_train.parquet`、`smoke_validation.parquet`。Parquet 内嵌图像字节，但同步脚本仍需要旧项目中的原始 validation manifest 和图片，因此不能只拷贝 Parquet 而丢失旧数据目录。

B1 是基础模型与第二轮 SFT adapter 合并后的固定参考模型。阶段 7 再从 B1 新建 RL LoRA，限定 36 层语言 decoder 的 q/k/v/o 投影，共 144 个模块；冻结视觉塔。参考概率通过禁用新 RL adapter 得到。

| 配置 | 当前取值 |
|---|---|
| 当前 profile / 奖励 | `smoke2` / B3 答案奖励 |
| GRPO 每题 completion 数 G | smoke2 为 2；smoke4、B3、B4 为 4 |
| 每步 prompt 数 / micro batch | 4 / 1 |
| LoRA rank / alpha | 16 / 32 |
| 学习率 / PPO epoch | `1e-6` / 1 |
| prompt / response / 总上下文上限 | 3840 / 256 / 4096 token |
| 训练采样 / 验证 | temperature 0.8 / 贪心 |
| actor 策略 | FSDP2，BF16，参数与优化器 CPU offload |
| KL | `use_kl_loss: true`，系数 0.001 |
| rollout | vLLM async，TP=1，eager，关闭 prefix caching |
| 验证和保存间隔 | 每 10 步；本次两步末尾实际已验证并保存 |
| 完整 actor checkpoint 保留数 | 每实验最近 1 个 |

代码中的默认总步数为 smoke2=20、smoke4=100、B3=500、B4=500。本次 smoke2 显式传了 `--steps 2`，不等于默认 20 步已跑完。

**已解决的问题与后续复发点**

| 问题 | 已采取的处理 | 后续注意事项 |
|---|---|---|
| processor 访问 Hugging Face 超时 | 固定 revision，解析本地快照后加载 | 当前模型已导出；不需要因旧报错重新下载 |
| BF16 原始合并差超 0.5 | 用户批准上述分层验收并保留旧指标 | 只适用于 B1 验收，不代表同步条件也已改动 |
| `data/dataset.json` 缺失 | 排查出 PyArrow 26.0.1 要求 NumPy 2，改为 PyArrow 21.0.0 搭配 NumPy 1.26.4，完成真实 Parquet 读写及导出 | `pip check` 曾不能发现该导入兼容问题，应结合真实 import |
| verl `target_modules` 不能接收 YAML 列表 | 使用精确限制语言层的正则字符串，核验覆盖 144 个模块 | 不要随意改回列表 |
| Qwen3-VL 顶层没有 `max_position_embeddings` | 在运行时 override_config 补 4096 | 不修改 B1 文件及原嵌套 text_config |
| FileLogger 不能 JSON 序列化 NumPy 类型 | `training/verl_runtime.py` 经 Ray worker hook 转成 Python 值并 flush | 本地已有该部分 |
| FileLogger 随后不能 JSON 序列化 Tensor | 用户在云端补充 Tensor 转换，之后两步训练成功完成 | 本地同名文件尚未同步此补丁，见下文 |
| 多次失败后 Ray 残留占满内存 | 用户清理旧 Ray worker 后重跑成功 | 不要在旧重进程仍占内存时重复启动；`ray stop --force` 会影响该节点的其他 Ray 任务 |
| `scripts` 被其他已安装包遮蔽 | 添加 `scripts/__init__.py` | 当前本地为未跟踪新增文件，不要漏带 |
| 同步加载报目标模块是单个字符 | 修复当前 step 2 adapter 的 `adapter_config.json` 中的 `target_modules`，原文件已按命令备份 | 只改了导出配置，权重未重训；后续新 checkpoint 仍可能复发 |

当前配置中的模块选择器是：

```text
^model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$
```

verl 0.7 的保存逻辑对 `target_modules` 直接调用 `list(...)`，当它是正则字符串时便拆成字符列表。此前的报错中出现 `{'r', '+', 'f', ...}` 正是这个问题。已修复的 step 2 adapter 后来能够成功加载，证明当次加载阻塞已解除；**尚未对 verl 安装包实施永久导出修复**。[相关保存代码](https://github.com/verl-project/verl/blob/v0.7.0/verl/workers/fsdp_workers.py#L990)

**云端代码与本地代码不是完全相同的快照**

整理本文时，本地 `training/verl_runtime.py` 只有 NumPy 处理；成功训练所用的云端版本还按用户手动执行的补丁增加了：

```python
import torch

# 在 json_values 内、NumPy 判断之前：
if isinstance(value, torch.Tensor):
    return json_values(value.detach().cpu().tolist())
```

因此，新对话不能用本地旧文件或 `artifacts/stage7_cloud/stage7_cloud*.zip` 覆盖正在使用的云端代码。现有 zip 不是当前成功训练实例的完整快照。本文整理没有修改训练代码，也没有重新打包交付 zip。

本地当前分支为 `main`，HEAD 短哈希为 `34ba415`，但阶段 7 有多项未提交修改和新增文件，**仅凭这个提交号不能重建当前工作状态**。涉及配置、B1 导出、数据准备、启动器、共享逻辑、runtime hook 和测试。`leetcode-practice.py` 是原有无关未跟踪文件，不属于阶段 7 交接。

云端续训会比较 `runs/smoke2/binding.json` 中的 B1、数据及代码指纹。覆盖或编辑以下文件可能导致 `Resume binding differs from the original run`，即使只是改注释也可能触发：

- `configs/verl/*.yaml`
- `training/verl_*.py`、`training/train_grpo.py`、`training/stage7.py`
- `rewards/*.py`
- `evaluation/parse_output.py`、`evaluation/evaluate_accuracy.py`、`evaluation/evaluate_evidence.py`

不要为绕过错误而直接修改 binding 文件。`scripts/check_stage7_sync.py` 不在上述运行代码指纹列表中，但任何诊断改动仍应备份并说明。本文及其他 Markdown 文档也不在该列表中。

**两步训练的已知证据**

用户贴出的 `audit smoke2` 成功输出如下。完整逐步奖励和验证统计以云端 `audit.json` 为准，本地尚无这次 run 的完整归档。

```json
{
  "profile": "smoke2",
  "steps": 2,
  "checkpoint": "/root/autodl-tmp/stage7/runs/smoke2/checkpoints/global_step_2",
  "update": {
    "tensors": 288,
    "nonzero_B_matrices": 144,
    "parameter_update_observed": true
  },
  "resumed_from": null,
  "generated_train_tokens": 1221,
  "validation_accuracy_change": 0.0
}
```

| 指标 | min | max | mean |
|---|---:|---:|---:|
| actor/grad_norm | 0.000045829248847439885 | 0.21720100939273834 | 0.10862341932079289 |
| actor/kl_loss | 0.0 | 0.00017004009614440818 | 0.00008502004807220409 |
| actor/entropy | 0.029362400993704796 | 0.06920961290597916 | 0.049286006949841976 |
| training/rollout_probs_diff_mean | 0.0018257331103086472 | 0.004138822667300701 | 0.002982277888804674 |

两步进度曾显示 `100% 2/2`，耗时约 21 分钟。之后出现过 `Engine core proc EngineCore_DP0 died unexpectedly, shutting down client`。不能仅靠该行判训练成败；本次后续 audit 实际成功，已验证完成标记、最终检查点、奖励回放、有限指标和 adapter 更新。这个结论只适用于这次有后续证据的运行，不应将所有类似错误一概忽略。

**默认 12 题同步检查的准确结论**

报告路径：`/root/autodl-tmp/stage7/runs/smoke2/sync_check.json`。

脚本从 step 0 和最终 step 的 validation JSONL 各抽同一排序规则下的前 12 题，在相同图文和生成前缀下比较 vLLM 保存的 token/logprob 与 HF B1、HF 最终 adapter。原始判定要求同时满足：

1. 每题 token 一致率 ≥0.90。
2. 每题 mean absolute logprob error ≤0.15。
3. 最终 step 中，平均 `trained_error` 严格小于平均 `b1_error`。

第三项目前没有满足，前两项均满足。用户贴出的精确汇总为：

| 指标 | step 0，12 题 | step 2，12 题 |
|---|---:|---:|
| 最低 token 一致率 | 0.9999999403953552 | 0.9999999403953552 |
| 最大单题平均 logprob 误差 | 0.004388647619634867 | 0.0043332818895578384 |
| 平均 B1 误差 | 0.0007186838776457686 | 0.00094244231392319 |
| 平均训练后误差 | 0.0007530609527748311 | 0.0009676453710198984 |

总体 `passed=False`，`post_update_closer_to_trained=False`。step 2 的训练后误差比 B1 高约 `0.0000252030570967084`。两步更新幅度小、HF/vLLM 数值路径差异可能使该相对判据无法辨别，但目前只是解释假设，不能排除真实权重同步问题。

本次默认 12 题覆盖以下四个反事实组，每组均有 irrelevant、original、relevant 三个版本：

- `s3_116aeed7f571b211`
- `s3_164f49d615d5b9a2`
- `s3_1e9af636dfd69516`
- `s3_4c5e22dd9fd7c866`

逐样本数值和 token trace 应保留在云端 `sync_check.json`、`validation/0.jsonl`、`validation/2.jsonl`，后续诊断以这些原始文件为准。截图中的 tokenizer regex、`torch_dtype` deprecated、PEFT `runtime_config` ignored 警告不是此次输出 `passed=False` 的直接触发条件；这不等于已单独证明 tokenizer 警告可以永久忽略。若进一步核验，应保留原始模型、输入指纹和运行绑定。

**新对话先执行的检查：只读状态，不启动训练或模型**

用户在交接后明确补充：24 题同步检查及后续汇总两段命令均未执行。克隆实例后的顺序为：恢复环境并读取状态 → 确认 B1、数据、原始图片和 step 2 完整 checkpoint 已复制 → 确认没有相关任务正在运行 → 备份 12 题报告并执行 24 题检查 → 读取新的汇总。当前不应首先执行 `export`、`data`、重训两步或累计 20 步续训。

下列命令由用户在云端执行。确认使用正确实例和路径后恢复环境：

```bash
cd /root/autodl-tmp/stage7-code
source /root/autodl-tmp/stage7/venv/bin/activate
export STAGE7_SOURCE=/root/qwen3-vl-posttrain
export STAGE7_WORK=/root/autodl-tmp/stage7
export TMPDIR="$STAGE7_WORK/tmp"

python --version
nvidia-smi
df -h /root/autodl-tmp /root
ps -eo pid,ppid,rss,stat,args --sort=-rss | head -n 20
```

随后读取文件状态和报告：

```bash
python - <<'PY'
import json
from collections import Counter
from pathlib import Path

work = Path('/root/autodl-tmp/stage7')
run = work / 'runs/smoke2'
manifest = Path('/root/qwen3-vl-posttrain/datasets/generated/stage3_train7200_v002/splits/validation.jsonl')
for path in (work / 'b1/stage7_b1.json', work / 'data/dataset.json', run / 'binding.json', manifest):
    print('存在：' if path.is_file() else '缺失：', path)
if manifest.is_file():
    samples = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    missing_images = [str(manifest.parent / row['image_path']) for row in samples
                      if not (manifest.parent / row['image_path']).is_file()]
    print('原始 validation 图片缺失数：', len(missing_images))
    if missing_images:
        print('缺失示例：', missing_images[:3])
step = int((run / 'checkpoints/latest_checkpointed_iteration.txt').read_text())
checkpoint = run / f'checkpoints/global_step_{step}'
print('实际最新 checkpoint step：', step)
for name in ('data.pt', 'actor/model_world_size_1_rank_0.pt',
             'actor/optim_world_size_1_rank_0.pt', 'actor/extra_state_world_size_1_rank_0.pt',
             'actor/lora_adapter/adapter_config.json', 'actor/lora_adapter/adapter_model.safetensors'):
    print('存在：' if (checkpoint / name).is_file() else '缺失：', name)
attempts = sorted(run.glob('attempt_*'))
if attempts:
    print('最新 attempt：', attempts[-1])
    finished = attempts[-1] / 'finished.json'
    print('完成标记：', finished.read_text() if finished.is_file() else '尚无')
report = run / 'sync_check.json'
if report.is_file():
    d = json.loads(report.read_text())
    print('同步报告修改时间戳：', report.stat().st_mtime)
    print('passed：', d['passed'])
    print('post_update_closer_to_trained：', d['post_update_closer_to_trained'])
    print('每个 step 的检查题数：', dict(Counter(r['step'] for r in d['checks'])))
PY
```

注意：旧默认报告的 `checks` 总数是 24，因为 step 0 和 step 2 各 12 题。**检查总数 24 不代表已完成每个 step 24 题的检查**。扩展检查应显示 `{0: 24, 2: 24}`，合计 48 条。

如果最新 step 已超过 2，或发现仍有训练进程，就先读取新日志确认用户的后续操作，不能重复启动，也不要自动执行 `ray stop --force`。本次交接没有承诺实例在未来始终无进程。

**紧接着要做的任务：24 题检查**

上次已提供以下检查及汇总命令，用户已明确确认两段均未执行。克隆后完成上面的只读核对，再由用户执行。若用户后来已操作、报告显示各 step 24 题，则直接分析已有报告，不重复运行：

```bash
cd /root/autodl-tmp/stage7-code
source /root/autodl-tmp/stage7/venv/bin/activate
export STAGE7_SOURCE=/root/qwen3-vl-posttrain
export STAGE7_WORK=/root/autodl-tmp/stage7

cp -n "$STAGE7_WORK/runs/smoke2/sync_check.json" \
      "$STAGE7_WORK/runs/smoke2/sync_check.limit12.json"

bash scripts/run_verl.sh sync smoke2 --limit 24
```

这会加载模型并运行推理对照，不做训练；不是上面的只读文件检查。结束后，即使打印 `passed=False`，也继续读取已经生成的报告：

```bash
python - <<'PY'
import json
from pathlib import Path
from statistics import mean

d = json.loads(Path('/root/autodl-tmp/stage7/runs/smoke2/sync_check.json').read_text())
print('总体通过：', d['passed'])
print('更新后更接近训练模型：', d['post_update_closer_to_trained'])
for step in sorted({r['step'] for r in d['checks']}):
    rows = [r for r in d['checks'] if r['step'] == step]
    print(f'\nstep {step}，题数 {len(rows)}')
    print('最低一致率：', min(r['greedy_token_agreement'] for r in rows))
    print('最大单题误差：', max(r['mean_abs_logprob_error'] for r in rows))
    print('平均 B1 误差：', mean(r['b1_error'] for r in rows))
    print('平均训练后误差：', mean(r['trained_error'] for r in rows))
PY
```

后续判断顺序：

1. 若 24 题满足原判据，再讨论从 step 2 恢复到累计 20 步，验证断点续训和更长短跑。
2. 若仅第三项仍未满足，保留“数值条件通过，更新同步证据不足”的结论，继续检查实际 vLLM LoRA 加载、更新与前后 token/logprob 变化；不要无限重复同一个检查或直接宣布权重同步失效。
3. 若前两项也出现失败，按具体样本排查输入、processor、token、概率记录和加载配置，不先放宽阈值。
4. 若需要改变同步验收方案，先明确新证据及理由，再由用户作决定。此前 B1 的批准不能替代这一步。

条件满足后的续训命令是 `bash scripts/run_verl.sh smoke2 --resume --steps 20`。这里 20 是**累计总步数**，从当前 step 2 追加 18 步；它还没有在本次交接中被执行。只保留最近一个完整 checkpoint 的配置可能在后续训练时删除旧 step，若需要继续保留 step 2 对照，应先确认完整实例拷贝或独立归档包含它。

按当前两步约 21 分钟的观测，后续可能需要数小时，不能用进度条短时间未变化判断卡死。恢复后先核对实际 `resumed_from`、开始 step、进程、内存和日志，再判断进度。

**后续新 checkpoint 若再次出现字符集合报错**

该问题是 adapter 导出元数据错误，不应直接触发重训。可以复用以下已采用的修复方式：只在确认 `target_modules` 恰好是预期正则的字符列表时备份并恢复。新对话先读取实际配置，不要把它当作当前必须再做一次的动作。

```bash
python - <<'PY'
import json
import shutil
from datetime import datetime
from pathlib import Path

run = Path('/root/autodl-tmp/stage7/runs/smoke2')
step = int((run / 'checkpoints/latest_checkpointed_iteration.txt').read_text())
path = run / f'checkpoints/global_step_{step}/actor/lora_adapter/adapter_config.json'
config = json.loads(path.read_text())
pattern = r'^model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$'
old = config.get('target_modules')
if old == pattern:
    print('配置已经正确，无需修改。')
elif isinstance(old, list) and old == list(pattern):
    backup = path.with_name('adapter_config.json.bak-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    shutil.copy2(path, backup)
    config['target_modules'] = pattern
    path.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    print('备份：', backup)
    print('修复成功：', path)
else:
    raise SystemExit(f'配置不符合已确认的错误形式，已停止修改：{old!r}')
PY
```

**拷贝云端实例时必须保留的内容**

用户计划在新对话继续使用当前云端实例或其拷贝。需要核对拷贝是否同时包含数据盘、系统盘中的旧数据和 Python 基础环境；实例镜像、代码压缩包和完整运行快照不是同一个东西。

| 内容 | 为什么要保留 |
|---|---|
| `/root/autodl-tmp/stage7-code/` 实际当前文件 | 含成功运行所用的配置、Tensor 日志补丁和运行脚本；不能只拿本地旧 zip |
| `/root/autodl-tmp/stage7/b1/` 全部文件 | 已通过验收的完整初始模型、processor/tokenizer 和身份报告 |
| `/root/autodl-tmp/stage7/data/` | 已绑定 B1 的 Parquet 和数据审计元数据 |
| `/root/autodl-tmp/stage7/runs/smoke2/` 整个目录 | 包含完整 checkpoint、binding、attempt 日志、奖励轨迹、validation、audit 和 sync 报告 |
| `checkpoints/global_step_2/data.pt` | dataloader 恢复状态 |
| `checkpoints/global_step_2/actor/model_world_size_1_rank_0.pt` | 完整 actor 恢复状态 |
| `checkpoints/global_step_2/actor/optim_world_size_1_rank_0.pt` | 优化器恢复状态 |
| `checkpoints/global_step_2/actor/extra_state_world_size_1_rank_0.pt` | 额外训练恢复状态 |
| `/root/qwen3-vl-posttrain/datasets/generated/stage3_train7200_v002/`，含 splits 和图片 | 同步脚本还要读取原始验证数据和图片 |
| 第二轮 `final_adapter/` 全部文件 | 保留初始化来源和复现证据 |
| `/root/autodl-tmp/stage7/venv/` 及兼容的基础 Python/Linux/CUDA 环境 | 保持成功运行的依赖组合；venv 可能引用其目录外的基础解释器 |
| 原有固定 revision 的 HF cache（若希望保留重导出能力） | B1 已自包含主要运行文件，续训不要求重新下载基础模型；复现 B1 导出时仍有用 |
| 本交接文档 | 让新对话知道已验证事实、未完成任务及操作边界 |

只有 `actor/lora_adapter/` 不足以完整续训。只复制 Git 仓库也不足以保留这些内容：权重、数据、运行结果和 zip 多数被 `.gitignore` 排除。

若使用完整拷贝，尽量保持上述绝对路径。`binding.json` 里的身份和代码字节内容应保持一致。若环境路径变化，先读取并解释差异，不通过覆盖配置、重写 binding 或重新导出来“消除”差异。

**可供新对话参考的本地入口**

- 本文：`D:/practice-project/qwen3-vl-posttrain/reports/stage7_progress_handoff_20261115.md`
- 阶段 7 指南：`D:/practice-project/qwen3-vl-posttrain/docs/stage7_grpo.md`
- 启动入口：`D:/practice-project/qwen3-vl-posttrain/scripts/run_verl.sh`
- 训练、指纹与恢复逻辑：`D:/practice-project/qwen3-vl-posttrain/training/train_grpo.py`
- B1 验证逻辑：`D:/practice-project/qwen3-vl-posttrain/training/stage7.py`
- 审计逻辑：`D:/practice-project/qwen3-vl-posttrain/scripts/audit_stage7.py`
- 同步判定逻辑：`D:/practice-project/qwen3-vl-posttrain/scripts/check_stage7_sync.py`
- 实际 rollout 身份与奖励记录：`D:/practice-project/qwen3-vl-posttrain/training/verl_agent.py`、`D:/practice-project/qwen3-vl-posttrain/training/verl_reward.py`

此前本地和云端曾对原有阶段 7、合并验证、runtime hook 等共 10 项测试做过通过检查，但这些不能替代当前真实云端同步证据；云端随后手动增加的 Tensor 兼容补丁也没有在本文整理中同步回本地。此次交接工作仅更新文档，没有新启动测试、训练、推理或 SSH 会话。
