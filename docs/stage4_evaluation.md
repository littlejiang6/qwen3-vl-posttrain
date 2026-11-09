# 阶段四：固定评测、B0 基线与人工核验

阶段四的代码已实现。真实 Qwen3-VL B0 推理和至少 100 条人工核验由云端运行后完成。本地测试及 dry-run 不代表模型已经取得任何准确率。

统一入口为 `scripts/stage4.py`，提供 `prepare`、`run`、`score`。评分只依赖标准库和 PyYAML，不加载模型；运行模型沿用仓库已固定的推理依赖。下面命令从仓库根目录执行，使用 Linux Bash。

## 1. 冻结协议

准备好阶段三正式数据，确认图片、组级切分和真值已通过阶段三检查。数据尚未生成时运行：

```bash
python scripts/generate_stage3.py --output-dir datasets/generated/stage3_2000
```

已有目录使用 `--validate-only`，不要覆盖已有发布。准备前先按需要调整 `configs/inference/base.yaml` 与 `configs/evaluation/stage4.json`；默认 4B Instruct、贪心解码、最多 256 个输出 token、256–1024 个视觉 token 的面积预算，数值容差默认为 0。提示词明确要求用逗号分隔的图上对象 ID 作为证据，与自动证据评分口径一致。不要根据测试成绩选择配置；后续调参使用 validation。

将 Windows 已生成的数据上传到 Linux 后，可用 `python scripts/generate_stage3.py --output-dir datasets/generated/stage3_2000 --validate-only --image-comparison pixels` 做全量复核，允许 PNG 压缩编码不同，但仍严格检查上传文件原始 SHA256、全部解码像素及其他记录字段。无需重新生成或修改测试图片；阶段四仍冻结上传原图的原始字节摘要。详见阶段三说明中的跨平台像素验证。

先确定模型 commit，在该 commit 上做阶段一的 10 图、预处理可读性及前向等验收，通过后再冻结正式评测：

```bash
python -c "from huggingface_hub import HfApi; print(HfApi().model_info('Qwen/Qwen3-VL-4B-Instruct').sha)"

# 填入已经验收的完整 40 位 commit；不要把 main 或占位字符串当作正式 revision。
REVISION=填入已验收的模型commit
python scripts/stage4.py prepare \
  --dataset datasets/generated/stage3_2000 \
  --revision "$REVISION" \
  --output-dir results/stage4_protocol_v001
```

`prepare` 不下载或验证模型权重，但拒绝 `main`。它会：

- 冻结五个测试集：IID、模板、样式、参数和难度源外，共 600 道原题/组、1,800 条图像记录。
- 检查完整反事实三元组、问题/分层一致性、相关真值改变及无关真值不变。
- 检查训练、验证、五个测试集之间的样本 ID、组和图片摘要交叉泄漏。
- 校验测试图片字节，保存源清单、图片、评测源码和配置的 SHA256。
- 为正常图、无图和随机图生成专用推理清单；这些清单只含 ID、问题及所需图片路径，不含答案、证据、场景图或程序。
- 按固定种子，在同一 split 中将不同原题组循环配对，替换为供体组同一 variant 的图片；完整保存供体映射。

协议目录中的 `heldout.jsonl` 保留真值供离线评分。`*.config.json` 是固定的推理配置，现有 YAML loader 同样支持 JSON。随机图只改变图像输入，提示词和生成设置保持一致。

协议通过相对路径引用原图片和源清单，不重复复制 PNG。同步到云端时保留仓库内目录结构；更方便的方式是在云端生成协议。Windows 上数据与协议应放在同一盘符。不要移动单独的协议目录。冻结后改动受保护清单、图片、配置或评测源码会被拒绝，应另建协议版本并明确重跑范围。SFT/RL 实验继承相同测试数据、评分口径、提示词和图像预算；各模型的权重与运行配置在对应阶段另行接入。

## 2. 先 dry-run，再跑 B0

```bash
python scripts/stage4.py run \
  --protocol results/stage4_protocol_v001/protocol.json \
  --output-dir results/b0_base_model \
  --dry-run

python scripts/stage4.py run \
  --protocol results/stage4_protocol_v001/protocol.json \
  --output-dir results/b0_base_model
```

默认依次运行三个条件，每个条件加载一次模型并评测全部五个测试集，合计 5,400 次单样本生成。也可以用 `--condition image`、`--condition text_only`、`--condition random_image` 分开运行。先用 `--model Qwen/Qwen3-VL-2B-Instruct` 准备独立的调试协议时，revision 也须来自 2B；调试结果单独存放，不作为 4B B0。

本项目将 image-drop 定义为完全移除图像，保留相同文字提示。这和 text-only 是同一个输入条件，因此共用一次推理结果，报告明确标注别名。随机图为另一个独立条件，不与无图混用。

断点恢复：

```bash
python scripts/stage4.py run \
  --protocol results/stage4_protocol_v001/protocol.json \
  --output-dir results/b0_base_model \
  --resume
```

成功样本跳过，失败样本重试；尚未开始的条件正常创建。配置、模态或输入清单改变会拒绝续跑。成功后出现重复记录会拒绝评分。各次尝试的 sidecar 历史保留，用于累计加载、推理和重试时间；不要手工删除 `.run.json`。

输出：

```text
results/b0_base_model/
  evaluation_binding.json
  image/predictions.jsonl
  image/predictions.run.json
  image/predictions.log
  text_only/...
  random_image/...
```

正常图、无图及随机图会分别核对模型 commit、processor、模板哈希和停止 token 默认值。推理记录保留实际图像网格、视觉 token、生成速度、峰值显存和截断标志。达到 token 上限但最后一个 token 为 EOS 时不计为截断。

## 3. 一条命令评分

```bash
python scripts/stage4.py score \
  --protocol results/stage4_protocol_v001/protocol.json \
  --predictions-dir results/b0_base_model \
  --output-dir results/b0_base_model/report_v001
```

输出 `metrics.json`、`summary.md`、三个条件的 `*.records.jsonl`、`errors.csv`、`review.csv` 和 `examples/index.html`。打开 HTML 可以逐条查看图片、问题、真值、证据和原始输出；HTML 对模型文本做转义，图片引用原数据目录。报告目录必须不存在。

评分检查每条结果的 ID、问题、实际图片、配置摘要和模型身份，并重新解析原始输出。已有 `parsed` 若与原文不一致则拒绝。推理缺失、失败、无法解析都保留在固定分母中。单个缺失结果不会使指标计算崩溃；不完整报告的命令退出码为 1，完整报告为 0，输入/一致性错误为 2。人工核验未完成时，评分仍可成功返回，但 `stage4_complete=false`。

默认要求三个条件的结果文件及 sidecar 都存在。只有正常图已经跑完时，可以加 `--allow-incomplete`，缺失的整个对照条件显示为 null/pending，不会伪造为 0 或通过完整性验收。

## 4. 指标口径

主结果按 **original 原题** 统计；全部三种变体另行报告，不能把 1,800 张图解释为 1,800 个独立问题。三个条件均按 split、任务族、难度及其交叉分层汇总。

| 指标 | 固定定义 |
|---|---|
| Exact Match / Pass@1 | 一个可唯一提取的 answer 与真值匹配；单次贪心生成，二者数值相同。去外层空白、常见答案前缀、末尾标点并做 NFKC/大小写归一化；数值按精确有理数比较，因此 `03`、`3.0` 与 `3` 等价，`1/2` 与 `0.5` 等价。 |
| Strict Exact Match | 答案匹配且 evidence/analysis/answer 三段整体格式合法。 |
| 数值容差准确率 | 仅数值真值为分母，满足 `abs(pred-gold) <= atol + rtol*abs(gold)`。非数值题不混入分母；真值有单位时须单位匹配，支持既有单位别名，不做物理量换算。 |
| 格式合法率 | 按现有严格解析器检查，重复标签、空段、多答案及标签外多余文字均记录。答案分数独立于证据格式，避免无图条件因空证据而被当成答案错误。 |
| 证据 P/R/F1 | 逐样本按 ID 集合计算，再宏平均。未知 ID 作为多余证据；重复 ID 按集合计分，同时格式检查记录重复。缺失/重复 evidence 标签视为空预测。 |
| 证据精确命中 | 预测集合与真值集合完全相等，表示命中当前数据约定的最小充分证据。 |
| 空证据 | 当前非空真值中空预测得 0；为未来数据固定“预测/真值都空为 1，仅一方为空为 0”的规则。 |
| 全对象比例 | 预测集合包含所有可见 object_regions ID；即使另含未知 ID 也计入。另报证据集合大小、未知 ID 比例。 |
| Relevant Sensitivity | 原图/相关干预的唯一有效答案不同。缺失或无效答案计失败；纯行为指标，错误变化也可能得分。 |
| Irrelevant Invariance | 原图/无关干预的唯一有效答案相同。缺失或无效计失败；一致答错也可能得分。 |
| Pair Accuracy | 相关对、无关对分别要求原图及对应干预图均答对。另报三张全对的 Triplet Accuracy。每个完整真值组都进入分母。 |
| 视觉依赖 | 正常图、text-only/image-drop、随机图的准确率；正常图减去各对照的原题准确率差及成对置信区间。 |
| 置信区间 | 固定种子、2,000 次 percentile bootstrap，95%；按原题/反事实组重采样，全部变体保留组内相关性。主准确率、各分层原题准确率、全部变体准确率和配对准确率均提供区间。 |
| 效率 | 输出 token 总数、成功生成耗时/速度、包含加载与记录内重试的总时间、按可见分配 GPU 数累计的 GPU 小时、各卡峰值显存、视觉 token 分布、截断率。 |

生成时记录实际 EOS/pad 等默认值，评测源码 hash 包含解析器。进程被强制杀死、sidecar 未写完时，未记录时段成本无法自动恢复；报告注明这一点。阶段四只有推理，训练 rollout token 和每提升一个准确率百分点的训练成本保留 null，后续接训练日志与同预算实验差值后计算，不能拿评测输出 token 冒充 rollout 消耗。

随机图供体来自同一 split、不同问题组，可能碰巧给出相同答案。这是对照实验的一部分，程序不会按真值挑选“必错图”。正差值本身不能单独证明视觉忠实性，应结合区间、Pair Accuracy 和人工案例分析。

## 5. 人工核验至少 100 条

`review.csv` 从成功推理记录中，按 split/任务/难度/variant 分层轮询抽取最多 100 条，同时包含答对和答错。抽样固定种子。打开 `examples/index.html` 对照，填写 CSV：

- `reviewed`：填 `true`。
- `reviewer`：填写核验人。
- `error_types`：没有发现错误则留空；多个类别用分号分隔。
- `notes`：人工说明。

类别为 `visual_reading`（视觉读取）、`relation`（关系）、`arithmetic`（算术）、`multistep_reasoning`（多步推理）、`evidence_missing`、`evidence_excess`、`format`、`refusal`、`truncation`、`template_guessing`、`other`。

自动 `errors.csv` 只标记可直接验证的格式、错答案、证据遗漏/过多、截断或推理失败。视觉读取、推理原因、拒答和模板猜测由人工判断，不能由答案错误直接推断原因。可对原题/反事实一起检查；“模板猜测”需结合对照表现，不能仅凭一句话确定。

导入核验结果并生成新报告：

```bash
python scripts/stage4.py score \
  --protocol results/stage4_protocol_v001/protocol.json \
  --predictions-dir results/b0_base_model \
  --reviews results/b0_base_model/report_v001/b1_review_filled.csv \
  --output-dir results/b0_base_model/report_reviewed_v001
```

只计算明确标记且填写核验人的成功样本数；重复 ID、陌生 ID、未知错误类别会拒绝。小规模 smoke 测试不足 100 条时仍可以生成报告，但不会降低正式验收门槛。

三个条件完整、至少 100 条人工核验完成后，`metrics.json` 的 `acceptance.stage4_complete` 才为 true。图像可读性、原题/反事实合理性和实验结论仍须结合人工核验内容确认。

## 本地验证

```bash
python -m unittest discover -s tests -v
```

测试使用明确标注的合成预测夹具，包括手算指标、错误一致性反例、缺失输出、断点重试、配置/模板漂移、数据泄漏、CPU dry-run 和人工核验流程；不会下载模型。实际数据的 CPU 验证记录见 `reports/stage4_cpu_validation.json`。
