# 阶段 7 续接与扩容重启记录 · 2026-11-16

本文更新 2026-11-15 的历史交接。以下状态来自本次实际 SSH 核查、云端 audit 和同步报告；不代表后续 G=4 或正式 B3/B4 已运行。

## 用户最新操作约束

- 训练和模型推理由用户手动执行；助手可以读取日志、核查文件并运行不含模型推理的 audit。
- **后续从云端下载文件时，只提供云端源路径、本地目标路径和下载命令，由用户自行下载。不要自动下载。** 先前约 50 MB 归档有单独授权，其下载已完成，不扩展为未来下载授权。
- 扩容及关机、开机由用户在控制台操作。按保留同一实例、扩容数据盘的情况提供恢复步骤；若需要新建或迁移实例，先重新核对完整数据迁移范围。
- 不修改验收阈值，不重写 binding，不用 audit 代替 rollout 同步证据。

## 已核对的当前状态

- 原完成两步 smoke2 的旧实例已删除，当前实例的数据盘最初为空。本次已重建环境、重新导出并验收 B1、准备数据，运行了一个新 smoke2 实验。
- 代码：`/root/autodl-tmp/stage7-code`；环境恢复入口：`/root/autodl-tmp/stage7-code/stage7-env.sh`。
- 工作目录：`/root/autodl-tmp/stage7`；原始数据及第二轮 SFT adapter 仍来自 `/root/qwen3-vl-posttrain`。
- 7200 条训练、600 条验证，拒绝组 0，最大 prompt 995 token。
- 已从 step 2 成功续训到**累计 step 20**。最新完成记录为 `attempt_20261116T064543238804Z/finished.json`，`steps=20`，`resumed_from` 指向 `global_step_2`。
- `checkpoints/latest_checkpointed_iteration.txt` 为 `20`。`global_step_20` 下 dataloader、actor 模型、优化器、额外状态和 RL adapter 均存在。
- 20 步 audit 已通过。288 个 LoRA 张量、144 个非零 B 矩阵。另在 CPU 比较 step 2 与 step 20，全部 144 个 A 和 144 个 B 张量均改变，最大绝对变化约 `1.22845e-5`。
- 20 步累计使用 80 个不同 prompt，每步 4 个；续训部分未重复最初两步的样本。
- step 0/2/10/20 的短跑验证均为 17/24（70.83%），贪心生成文本及 token 全部一致，尚未观察到效果提升。20 步平均组内零奖励标准差率为 88.75%。
- 最后出现 EngineCore 退出错误；本次有完成标记、最终完整 checkpoint 和通过的 audit，已确认训练完成。不能据此忽略其他运行中的同类错误。

## step 20 同步检查：原判据未通过

云端报告：`/root/autodl-tmp/stage7/runs/smoke2/sync_check.json`，修改时间为 2026-11-16 20:14:44（云端 CST）。step 0、20 各 24 题，共 48 条。

| 指标 | step 0 | step 20 |
| --- | --- | --- |
| 最低 token 一致率 | 0.9999999403953552 | 0.9896906614303589 |
| 最大单题平均 logprob 误差 | 0.003598551731556654 | 0.005133725702762604 |
| 平均 B1 误差 | 0.0010745611134552746 | 0.0011404850394380144 |
| 平均训练后模型误差 | 0.0012798694003019289 | 0.001193023757574944 |

`passed=False`、`post_update_closer_to_trained=False`。token 一致率 ≥0.90 和绝对误差 ≤0.15 两项均通过；最后一步更接近训练后模型的相对判据未通过。结论是**同步证据仍不充分**，尚不能直接宣布同步失效。此前 step 2 的 24 题检查为 True，不能替代 step 20 的结果。

step 20 adapter 再次出现 verl 0.7 将正则拆成字符列表的已知导出问题。已核对错误形式、备份并恢复 `target_modules` 字符串；权重 SHA256 在修改前后相同：`34446b3f4f5189493634e794c83d5e5d2ec2fdebfaba54f793b28ad97ed54b77`。

备份文件为 `global_step_20/actor/lora_adapter/adapter_config.json.bak-20261116-191449-475376`。新同步报告是在此修复后运行的，不应通过重复修复元数据或直接重跑来假定能够通过。

## 已有备份与下载边界

- 云端 step 2 运行归档：`/root/autodl-tmp/stage7/backups/smoke2_step2_before_resume20.tar`，约 8.5 GiB。
- 云端 step 2 通过的同步报告另存为 `runs/smoke2/sync_check.step2.limit24.before_step20.json`。
- 本地已获单独授权并下载：`D:/practice-project/qwen3-vl-posttrain/artifacts/stage7_cloud/smoke2_step20_review_20261116.zip`。
- 该 ZIP 大小 52631924 字节，SHA256 为 `1c89d50a3448fe910b71dcd9c6475519ce1294c39f9491a6a7c4d04f9346c2d9`；内部 111 个 payload 校验通过，旁边有 `.verified.json` 和 `.zip.sha256`。
- ZIP 含实际代码、日志、20 步 audit、元数据及 step 20 RL adapter；不含完整 actor/optimizer checkpoint、B1 权重或 venv。创建于本次 step 20 同步检查之前，包内同步报告仍为旧 step 2 结果。
- 新报告若需用户自行下载，云端源为 `.../runs/smoke2/sync_check.json`，本地建议目标为 `D:/practice-project/qwen3-vl-posttrain/artifacts/stage7_cloud/sync_check_step20_limit24_20261116.json`。

## 扩容重启后的恢复

停机前已确认：无训练、同步推理或 GPU 计算进程。数据盘当时约 50 GB，总用量约 45 GB，剩余约 5.9 GB；实际扩容后重新检查。

正常开关机保留同一实例的系统盘与数据盘内容：[AutoDL 数据保留说明](https://www.autodl.com/docs/instance_data/)。开机后从控制台获取当前 SSH 命令登录，然后执行以下只读状态核查；无需重装依赖、重导出 B1 或重训已有 20 步。

```bash
(
set -euo pipefail
source /root/autodl-tmp/stage7-code/stage7-env.sh
mkdir -p "$TMPDIR"
python --version
nvidia-smi
df -h /root /root/autodl-tmp
python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('PyTorch:', torch.__version__)"

RUN="$STAGE7_WORK/runs/smoke2"
CKPT="$RUN/checkpoints/global_step_20"
cat "$RUN/checkpoints/latest_checkpointed_iteration.txt"
ls -lh "$STAGE7_WORK/b1/stage7_b1.json" "$STAGE7_WORK/data/dataset.json" \
  "$CKPT/data.pt" "$CKPT/actor/model_world_size_1_rank_0.pt" \
  "$CKPT/actor/optim_world_size_1_rank_0.pt" "$CKPT/actor/extra_state_world_size_1_rank_0.pt"
bash scripts/run_verl.sh audit smoke2
)
```

预期 latest step=20，audit 仍通过，数据盘容量显示为扩容后的值。恢复后继续分析 step 20 同步相对判据失败的原因，保留原始 token/logprob、adapter 权重和报告。**暂不启动 smoke4 或正式 B3/B4，不直接重复 `--resume --steps 20`**（当前已达 20）。

## 扩容后 SSH 核查与待执行诊断

2026-11-16 再次 SSH 核查：数据盘 240 GiB、可用约 196 GiB；系统盘可用约 3.3 GiB。GPU 显存占用 1 MiB、利用率 0%，无 GPU 计算进程。两个 attempt 的完成记录、latest=20 和 step 20 adapter SHA256 与上文一致。用户提供的恢复后 audit 截图仍显示通过；本次助手没有重新启动训练或模型推理。

进一步读取原始验证记录：step 0、2、10、20 各 24 条，生成 token 全部一致，但 logprob 并非完全相同。step 20 的 24 题中，12 题更接近训练后 HF 模型。相对误差均值失败主要受 `s3_ef3dc6be4114de71_irrelevant` 影响，该题 trained_error−b1_error 约为 `0.00338828`；其余 23 题的平均差约为 `−0.0000924933`。这些只是定位信息，不构成剔除样本或宣布同步通过的理由。

已新增独立脚本 `scripts/diagnose_stage7_sync.py`，本地与云端 `/root/autodl-tmp/stage7-code/scripts/diagnose_stage7_sync.py` 内容一致，SHA256 为 `07f8c33c46ba39382cb7fe7f47dcfcfa3941f275fc8bb4987d6d42425e0527ef`。已通过本地语法、向量计算及非法输入检查，云端语法、CLI 和 24 题前缀配对预检通过；**GPU 诊断尚未执行**。

该脚本沿用原同步脚本的 HF 加载与计算方式，保存 B1/最终 adapter 和 vLLM 初始/最终的逐 token logprob，并比较两侧概率变化，记录 adapter dtype、输入与源文件指纹。它只输出诊断指标，不设置新通过阈值，也不替换原验收。结果另存于 `runs/smoke2/sync_diagnostics/UTC时间戳/`。原 `sync_check.json` 保持不变，其本次核查 SHA256 为 `87d03a7510f9439c897515d8540c81b0a7ee9cb39e7c9edb04a40964302cc84a`。

下一步由用户手动执行（会进行 GPU 前向推理，不训练）：

```bash
(
set -euo pipefail
source /root/autodl-tmp/stage7-code/stage7-env.sh
python -u scripts/diagnose_stage7_sync.py smoke2 --work "$STAGE7_WORK" --limit 24
)
```

完成后读取打印的 `DIAGNOSTIC_OUTPUT` 目录内的 `summary.json` 和 `tokens.jsonl`，判断概率变化是否与更新方向一致、误差集中在哪些 token；如仍不能区分，再准备同一 vLLM 后端内的 B1/最终 adapter 对照。现有报告仍为同步证据不足，暂不进入 smoke4 或 B3/B4。

## 已读取首轮逐 token 诊断，下一步为 vLLM 内对照

用户已手动完成上述 GPU 诊断，目录为 `/root/autodl-tmp/stage7/runs/smoke2/sync_diagnostics/20261116T131026500759Z`。助手 SSH 读取了 `summary.json`、`provenance.json` 和逐 token 记录，没有下载文件。

- 24 题、1670 个生成 token；`source_files_unchanged=true`。
- HF 实际加载的 288 个 LoRA 张量为 FP32；原 rollout 配置为 BF16。这是需要排查的计算差异，尚未证明它是相对判据失败的原因。
- token 加权的 rollout 概率变化平均绝对值（零更新对照误差）为 `0.0010561051571172642`；用 HF 更新解释变化的平均绝对误差为 `0.0016147265361916453`，反向更新误差为 `0.0018297575508969155`。
- 两侧更新向量的余弦相似度为 `0.09766217750731923`，拟合比例为 `0.06525098722390343`。这些诊断量没有验收阈值，不用于替代原判据；当前仍不能确认同步正确。
- 最差样本的第 6 个生成 token（索引 5，ID 19）在 vLLM 中 logprob 变化约 `+0.03404`，在 HF 中约 `−0.25079`。不能仅用“文本没变化”或“差异都很小”结束排查。

已新增并部署 `scripts/diagnose_stage7_vllm.py`，SHA256 为 `4949ade275c9a9126626ce4f6b78e3f571307e6e4109409a97fa06086f57aa36`。独立于原运行绑定和同步脚本；沿用已安装 vLLM 0.12.0 的显式 `LoRARequest` 接口。原 API 说明：[vLLM 0.12.0 LoRA 文档](https://docs.vllm.ai/en/v0.12.0/features/lora/)。已通过本地语法、匹配/不匹配序列统计检查，以及云端 24 题 CPU 输入预检；新脚本的 GPU 生成尚未启动。

新脚本在同一 vLLM 引擎内依次生成零 B 矩阵 adapter、step 20 adapter、step 20 重复、零 B 重复，使用原 BF16、TP=1、eager、禁用 prefix cache、贪心和 256 token 预算。零增量 adapter 仅写入新的诊断目录；原权重、binding、验收和报告保持不变。它核对原 Parquet 的图像及完整 prompt 校验值、vLLM 处理后的 prompt token，并保留序列不一致的样本清单及完整原始结果，不把不同前缀的 logprob 混算。

下一步由用户手动执行：

```bash
(
set -euo pipefail
source /root/autodl-tmp/stage7-code/stage7-env.sh
cd /root/autodl-tmp/stage7-code
python -u scripts/diagnose_stage7_vllm.py smoke2 \
  --work "$STAGE7_WORK" \
  --hf-diagnostic "$STAGE7_WORK/runs/smoke2/sync_diagnostics/20261116T131026500759Z"
)
```

结束时会打印 `VLLM_DIAGNOSTIC_OUTPUT=...`；读取其中的 `summary.json`，先确认两组重复结果和匹配覆盖，再比较历史 step 20 与零增量/最终 adapter 的误差和概率变化。结果是额外诊断证据，不自动改写原同步验收结论。继续暂缓 smoke4 和 B3/B4。

## vLLM 内对照已完成，已准备真实同步链路的验证专用核验

用户手动完成 vLLM 对照，输出目录为 `/root/autodl-tmp/stage7/runs/smoke2/vllm_sync_diagnostics/20261116T133650291555Z`。助手 SSH 读取并核对：

- 四轮各 24 题；zero/zero_repeat 各 1664 token，trained/trained_repeat 各 1670 token。两组重复的 token 与 logprob 均完全相同，误差为 0。
- 零增量与最终 adapter 的生成有 1 题不同：`s3_ef3dc6be4114de71_original`，第 6 个 token 起分叉，长度分别为 91、97。最终 adapter 的独立 vLLM 加载确实会影响生成；这不能单独证明历史 verl 训练中的同步正确。
- 历史 step 20 与独立 trained 重放的 24 题 token 全部相同；与 zero 的完整序列仅 23 题相同。**不能直接比较报告中分别使用 24 题和 23 题的平均误差。** 在相同的 23 题上重新汇总，zero 平均误差为 `0.0009621632721639451`，trained 为 `0.00098070066595186066`，12/23 题更接近 trained；相对判据仍未得到支持。
- 23 题、1573 token 的变化向量余弦相似度约 `0.14902`，更新解释误差约 `0.00138989`，零更新对照误差约 `0.00101182`。仍是诊断量，不替代原验收。
- `source_files_unchanged=true`，助手再次按 provenance 核验当前源文件仍一致。
- 用户末尾看到 NCCL `destroy_process_group()` 未调用警告。四轮输出和汇总均已完整写出；SSH 检查 GPU 显存 1 MiB、利用率 0%，无 GPU 计算进程或 EngineCore/Ray 训练残留。本次无需仅因该退出警告重跑；不能扩展为忽略其他运行中的同类警告。[PyTorch 2.9 退出清理说明](https://docs.pytorch.org/docs/2.9/distributed.html#shutdown)

额外 CPU 核验完整 actor checkpoint：288 个 LoRA 张量与导出 adapter 逐项完全相等，最大误差 0；B1 safetensors 索引中的全部 713 个基础模型张量也与完整 actor 的对应项完全相等。该比较没有加载模型做前向推理。checkpoint 另有 1 个不在 B1 safetensors 索引中的基础状态项，未纳入这 713 项的结论。

下一步改为观察真实 verl 同步链路，新增两个独立文件，不修改原运行绑定中的代码：

- `scripts/probe_stage7_live_sync.py`，SHA256 `c5db60904a24efc9358751b280855a00c79d09d7969a496ec36057450a45ba2e`。
- `scripts/stage7_sync_probe_hook.py`，SHA256 `03a2bd16234039fb71641f3b117a33071d97142ed10975ad3a4a05cf4850eb62`。

两文件均已部署到 `/root/autodl-tmp/stage7-code/scripts/`。启动器复制成功 attempt 的解析配置到新目录，恢复 step 20，并使用 `trainer.val_only=true`、`val_before_train=true`。原始数据、checkpoint、binding、validation、sync 报告均留在原处；新的验证、指标和事件日志写入独立目录。运行期间持有原实验的现有锁。

Ray hook 保留原日志兼容 hook，并观察实际 TensorLoRARequest：检查 288 个传输张量与最终 adapter 精确一致；将实际 vLLM 加载对象与经同一加载器从磁盘构建、但不安装到引擎的 CPU 参考对象逐项比较；检查更新后的 adapter ID 和每次实际生成请求。hook 还禁止优化器更新和 checkpoint 保存。该检查针对真实传输、加载对象和请求，不声称直接逐项读回了所有最终 GPU kernel 槽位。

已通过本地语法与配置隔离检查、云端 Hydra 配置解析、288 张量 CPU 正确/错误输入检查、144 模块比较检查和 hook 导入/安装检查。`--prepare-only` 生成的配置位于 `/root/autodl-tmp/stage7/runs/smoke2/live_sync_probes/20261116T135631864963Z`；该目录的 hook_ready 事件来自 CPU 安装测试，**不代表 GPU 核验已执行**。实际运行命令会新建另一个目录。

由用户手动执行（恢复检查点后只验证 24 题，不追加训练步数）：

```bash
(
set -euo pipefail
source /root/autodl-tmp/stage7-code/stage7-env.sh
cd /root/autodl-tmp/stage7-code
python -u scripts/probe_stage7_live_sync.py --work "$STAGE7_WORK"
)
```

结束时打印 `LIVE_SYNC_PROBE_OUTPUT=...`。下次读取该目录的 `summary.json`、`events_*.jsonl`、独立验证记录和控制台日志。`completed` 表示该诊断是否完整、传输/加载检查及生成请求检查是否均完成，不能解释为原始 `sync_check.json` 已通过；原同步验收仍未修改，也不因此自动开始 smoke4 或 B3/B4。

## Step 20 恢复后同步核验结果

用户已执行验证专用回放。目录为 `/root/autodl-tmp/stage7/runs/smoke2/live_sync_probes/20261116T140144403081Z`。报告记录 `completed=true`、返回码 0、源文件校验一致。按单调时钟排序，每批均先加载张量、完成更新，再发出 4 次带 adapter ID 123 的生成请求，共 6 批。每次传输的 288 个 FP32 张量均与 step 20 adapter 相等，vLLM 加载的 144 个模块、288 个 BF16 张量及缩放系数均与磁盘参考对象相符。

回放与历史 step 20 的逐题正误完全一致，均为 17/24。23 题完整 token 序列相同，覆盖 1573 个 token，logprob 平均绝对差 0.00094442。另 1 题 `s3_ef3dc6be4114de71_original` 从第 6 个 token 分叉，回放长 197、历史长 97，两次均答错。控制台在验证指标写出后记录 EngineCore 退出错误；本次报告完整，检查时 GPU 计算进程列表为空。

这次实测确认了恢复 step 20 后进入验证时的同步。历史训练各步的同步没有逐步事件证据，原 HF 相对判据仍为 `passed=false`。建议由用户决定是否接受本次证据作为启动探索性 smoke4 的依据。已预览 smoke4 命令，配置为从 B1 独立启动、G=4、100 步，检查时云端尚无 smoke4 目录。正式 B3/B4 待 smoke4 审计和同步结果再决定。
