# 第五轮 LoRA 数据与 AutoDL 执行包

归档说明（2026-11-09）：第五轮训练与 validation 已完成，结果见 [第五轮评分](stage5_round5_results.md)，结论见 [阶段五总报告](stage5_sft_final_report.md)。下文为执行前准备记录，执行包摘要对应当时冻结的源码快照。

2026-11-08

第五轮已完成本地准备。正式训练从固定基础模型 revision `ebb281ec70b05090aa6165b016eac8ec08e71b17` 新建 LoRA。云端依次执行配置检查、3 步短跑与 checkpoint-1 恢复、正式训练、600 条 validation。

数据父版本为 `datasets/generated/stage5_sft_round4_ordered_v001/`。唯一目标改动是双类别计数证据的类别边界由逗号加空格变成实际 LF 换行。区域框仍位于第一行开头，框后的逗号保留。每条记录的其他字段均按原字节保留。

| 本地核验 | 结果 |
|---|---|
| 训练记录 | 7,200 |
| 计数目标及程序真值 | 1,800 条通过 |
| 改写数量 | 996，难度 3 为 672，难度 4 为 324 |
| 其余训练记录逐字节一致 | 6,204 |
| validation 逐字节一致 | 600 |
| 图片 SHA256 | 7,800 条全部通过 |
| 训练与 validation 的 ID、组和图片摘要交叉检查 | 通过 |
| CPU dry-run | 本地源码及解压后的源码快照均通过 |
| 真实 processor 图文编码、换行 round-trip、监督 mask | 8 条通过 |
| 解析器与 SFT 原有测试、第五轮针对性回归 | 27 项不同测试通过 |
| 评分脚本模拟检查 | 600 条配对、150 条计数、旧错题 9 条及 5 组、修复与新增错误均通过 |
| 包内文件校验 | 73 个 payload 摘要通过，74 个归档成员 |

processor 抽查使用第一轮云端归档中的 processor，已核对基础模型 revision、提示和图片处理设置。全量长度检查由云端训练入口在加载权重前执行，超长策略为报错。第二、第四轮的完整云端预测、实际训练配置和 adapter 身份在云端 `check` 阶段核对。

数据卡 SHA256 为 `09d6effc0cf703d87d1d1342b1990cb0504121899d9a669888ea17e5cef0acb7`。

执行包为 `artifacts/round5/stage5_round5_linebreak_v001.tar.gz`，大小 699,375 字节。SHA256 为 `44e5d47d622194daf9dc6700fb1e08b05e85ca929ff5104641f9afda7fcb0b1f`，旁边的同名 `.sha256` 文件保存校验值。

包内包含第五轮数据、固定训练和推理配置、评分脚本、独立源码快照及本地核验结果。运行依赖现有 AutoDL 仓库中的源场景和图片、第二及第四轮训练产物和 validation 预测，以及已用于前几轮的训练环境。源码快照由 `round5_linebreak_v001/runtime/` 加载。

将压缩包上传到 `/root/qwen3-vl-posttrain/` 后，粘贴执行以下 Bash 命令。

```bash
set -euo pipefail
cd /root/qwen3-vl-posttrain
echo '44e5d47d622194daf9dc6700fb1e08b05e85ca929ff5104641f9afda7fcb0b1f  stage5_round5_linebreak_v001.tar.gz' | sha256sum -c -
tar -xzf stage5_round5_linebreak_v001.tar.gz
mkdir -p logs/round5_linebreak_v001
for phase in check smoke train validation; do
  bash round5_linebreak_v001/run.sh "$phase" 2>&1 | tee "logs/round5_linebreak_v001/${phase}.log"
done
```

正式训练使用第四轮打包配置，1 epoch、有效 batch 64、学习率 5e-5、seed 42、约 113 次更新，每 10 步评估、每 100 步保存。smoke 的训练和恢复使用独立输出目录。正式训练的模型初始化参数指向固定基础模型。

训练输出位于 `outputs/qwen3vl4b_sft_round5_linebreak_v001/`。validation 使用该目录的 `final_adapter/`，正常图、原提示、贪心生成、256 token 上限。

`results/validation_round5_linebreak_v001/` 将生成以下结果。

- `中文评分汇总.md` 同表比较第二、四、五轮四类任务的答案、证据、两项都对、格式、证据 F1 和截断，并列出初筛与第四轮收益参考。
- `summary.json` 保存完整指标、基线绑定、计数题配对变化和第四轮 9 条旧错题的追踪。
- `paired.jsonl` 保存 600 条配对评分。
- `count_cases.jsonl` 保存全部 150 条计数变体的三轮原文、真实类别成员、小计、分行及所选图形支持性诊断。
- `计数错题对照.md` 保存任一轮答案或证据未全对的计数题原文对照。
- `predictions_256.jsonl` 和 `predictions_256.run.json` 保存第五轮原始推理结果与运行记录。

正确自行分行采用严格口径，要求完整且无重复的证据按问题顺序恰好分成两行，区域框位于第一行。小计可判读数量单独报告，无法唯一提取类别小计的回答保留原文。

初筛要求计数原题两项都对大于 29/50、计数答对至少 39/50、全部原题答对至少 168/200。另列第四轮参考值，计数两项都对至少 31/50、证据全对至少 34/50。后续困难诊断、新种子泛化和阶段五正式验收按交接文档继续推进。

可复现准备命令如下，数据生成要求目标目录尚不存在，校验已有数据时添加 `--check-only`。

```bash
python scripts/prepare_round5_linebreak_sft.py
python scripts/package_round5_linebreak.py
```

打包前需要本地验证目录中的数据核验、CPU dry-run 和真实 processor 抽查结果。完整核验文件位于 `artifacts/round5/verification/`，包校验位于 `artifacts/round5/package_verification.json`。
