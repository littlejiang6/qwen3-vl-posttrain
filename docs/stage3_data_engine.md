# 阶段三：四类任务的数据发布与源外切分

本阶段沿用“先定义场景和答案程序，再渲染图像”的流程。新代码位于 `data_engine/stage3/`，协议为 `stage3-v1`；阶段二的模块和中文学习注释保留，旧数据仍用旧入口处理。

阅读顺序可从 `scripts/generate_stage3.py` 开始：`config.py` 分配组和域，`tasks.py` 生成场景/问题/反事实，`program.py` 算答案并提取依赖，`render.py` 绘图，`dataset.py` 串起写盘与复核，`audit.py` 做泄漏和分布报告。

## 数量口径与默认切分

执行计划的 2,000 条在这里明确为 **2,000 道原题**。每道原题附带相关和无关反事实，构成一个不可拆分的组。因此实际得到 6,000 条记录、6,000 张 PNG；四类任务各 500 组、1,500 张图。它们并非 6,000 个独立场景。

| 切分 | 原题/组 | PNG/记录 | 每类原题 | 用途 |
|---|---:|---:|---:|---|
| train | 1,200 | 3,600 | 300 | 后续 SFT/RL 的训练池 |
| validation | 200 | 600 | 50 | 调参、选 checkpoint |
| test_iid | 200 | 600 | 50 | 同分布测试 |
| test_template | 100 | 300 | 25 | 未见过的提问措辞 |
| test_style | 100 | 300 | 25 | 未见过的渲染样式 |
| test_parameter | 100 | 300 | 25 | 未见过的参数区间 |
| test_difficulty | 100 | 300 | 25 | 未见过的五级组合任务 |
| 合计 | 2,000 | 6,000 | 500 | |

五个测试集都不参与训练或调参。每个源外集合以单个保留维度为主，其余设置取已见域；各源外集每类只有 25 道原题，适合作为第一版探查，不足以支撑小幅提升的强统计结论。

整体难度精确为 1 级 300、2 级 500、3 级 700、4 级 400、5 级 100（15% / 25% / 35% / 20% / 5%）。每类分别是 75 / 125 / 175 / 100 / 25。为实现真正的难度源外，5 级全部留给 `test_difficulty`，训练与验证只含 1–4 级；比例是整体题库口径，不要求训练集也有 5% 的五级题。

`configs/data/stage3.yaml` 提供种子和原题数，原题数必须为 80 的倍数，以保证配额为整数。最小完整 smoke test 为 80 组、240 张图。生成器先建立分组计划，再按指定域生成，不会对图像记录随机切分。

## 仅扩充训练集：7,200 条训练记录

当前 SFT 使用 `configs/data/stage3_train7200.yaml`：保留种子 42 的原始 2,000 组计划，设置 `extra_train_groups: 1200`，只追加训练组。每组仍含原图、相关反事实和无关反事实三条记录。

| 切分 | 原题组 | 图片/记录 |
|---|---:|---:|
| train | 2,400 | 7,200 |
| validation | 200 | 600 |
| 五个测试集合计 | 600 | 1,800 |
| 合计 | 3,200 | 9,600 |

四类任务各新增 300 个训练组，新增部分复用原训练集的任务/难度配额，并使用独立种子生成新场景；不改变问法、样式、参数及难度的保留域。`extra_train_groups` 必须为非负的 4 的倍数，总原题组数不超过 50,000。不设置该字段时沿用原行为。

```bash
python scripts/generate_stage3.py --config configs/data/stage3_train7200.yaml --output-dir datasets/generated/stage3_train7200_v002
python scripts/generate_stage3.py --output-dir datasets/generated/stage3_train7200_v002 --validate-only
python scripts/stage5.py prepare --dataset datasets/generated/stage3_train7200_v002 --output-dir datasets/generated/stage5_sft_v002
```

新发布使用独立目录。旧训练题、验证题和测试题的 ID、场景、图片及清单内容均保留；测试集不需要为这次训练扩容同步增加。验证记录见 `reports/training_expansion_v002.json` 和 `reports/training_expansion_v002.md`。阶段五及云端评测使用新发布路径，旧结果保留。单纯增加 `num_base_samples` 会重新分配所有切分，不能用于冻结测试集的扩容。

## 四类任务的难度定义

等级描述的是预设的操作复杂度，实际难度仍需用模型分层准确率校准；不同任务的同一级不保证同样难。

| 任务 | 1 级 | 2 级 | 3 级 | 4 级 | 5 级 |
|---|---|---|---|---|---|
| 数量统计 | 单类计数，无干扰 | 单类计数，有相似干扰 | 两类分别计数再求和 | 左框内两类计数求差 | 左右两框各两类计数求和，再求差 |
| 空间关系 | 直接判断两个对象的方位 | 增加干扰对象 | 先通过一次最近邻关系定位目标，再判断 | 目标和参照物各定位一次，再判断 | 目标和参照物各经过两次定位，再判断 |
| 相邻角度 | 180 减去一个已知角，整十度数 | 整数度数，加独立干扰角 | 180 减去两个相邻已知角之和 | 180 减去三个已知角之和 | 180 减去四个已知角之和 |
| 视觉算术 | 读取两数相加 | 同一计算，加数字卡干扰 | a + b − c | (a + b) × (c − d) | (a + b) × (c − d) + e |

数量差和算术差允许负数或零，题目使用明确的减法表达式，不用可能产生歧义的“多几个”。每个计数分支都有至少一个匹配对象，因此零答案是两组数量相等，不涉及“空证据”问题。

空间题中的“左/右最近”限定同一行，“上/下最近”限定同一列。问题使用图上随机 ID 唯一指向对象，关系链的每个中间对象都进入证据。生成时排除固定问法下找不到合法答案变化的退化题，例如“找 A 左侧的对象，再问它在 A 哪侧”。

角度题主图的各扇区和下方数值通过相同 ID 对应，`MAIN` 为主图，`SEPARATE` 为独立干扰角。已知角数值只出现在图像中；问题中的 180 是几何规则，不是图中特定测量值。

视觉算术的数字只出现在卡片内，题目引用卡片 ID。4–5 级保证 c > d，避免乘零令其他操作数失去作用。ID 的数字部分是标识符，不是算术操作数。

## 四种源外域

`task_family` 表示四大任务；`template_family` 表示任务加具体问法模板。保留一套问法不会把整个数量统计任务从训练中移除。

| 维度 | 训练、验证及普通测试 | 对应源外测试 |
|---|---|---|
| 问法 | direct / instruction / question | heldout_a / heldout_b |
| 样式 | plain / soft：Sans 字体、点噪声、960×720 或 1056×792 | heldout_serif：Serif 字体、新色值/背景/线宽、短线噪声、1120×840 |
| 每个筛选分支的计数 | 1–4 | 5–6 |
| 空间网格间距（逻辑像素） | 105–125 | 145–155 |
| 主图所有已知角的总和 | 80–140 度 | 150–160 度 |
| 算术卡片数值 | 1–9 | 11–19 |
| 难度 | 1–4 | 5 |

模板源外在本版测试措辞变化，不代表未见过运算结构的组合泛化；组合复杂度由难度源外单独探查。空间参数指逻辑坐标间距，渲染尺寸缩放不改变参数域。角度的保留区间针对已知角**总和**，不是要求每个分角都落在该区间。

所有变体都要保持在本组的参数域内，相关反事实不会把训练样本推入源外区间。样式的两个背景颜色均在同一域中，无关反事实不会跨域。

## 答案、证据与反事实

阶段三使用嵌套表达式 AST，支持 `count`、`object`、`neighbor`、`read`、`line_total`、`add`、`sub`、`mul`、`direction`。没有 `eval`。与阶段二的平面操作列表不同，后续处理程序应按 `data_version` 区分。

证据采用明确的程序对象依赖约定：计数包含匹配对象及涉及的框；关系链包含锚点、中间对象和最终比较对象；角度包含主图直线及已知角；算术包含被读取的卡片。区域边框也有可见 ID。这个约定方便自动评分，但并不宣称是“证明没有其他匹配对象”的形式逻辑证书。

相关干预分别为增删一个匹配图形、交换两个对象位置、改变一个已知角或一个参与算术的数。增减均受当前域限制；交换位置后需保证表达式仍能唯一求解且答案变化。无关干预仅改变背景，程序、问题、答案及证据保持不变。

## 运行方式

CPU 依赖仍为 `requirements-data.txt`；随仓库发布的 DejaVuSans/DejaVuSerif 字体及许可证位于 `assets/fonts/`，无需系统中文字体，图内使用 ASCII 标注。问题清单为 UTF-8 中文。

```bash
python -m pip install -r requirements-data.txt
python scripts/generate_stage3.py --output-dir datasets/generated/stage3_smoke_80 --num-base-samples 80
python scripts/generate_stage3.py --output-dir datasets/generated/stage3_2000
python scripts/generate_stage3.py --output-dir datasets/generated/stage3_2000 --validate-only
python scripts/preview_stage3.py --dataset datasets/generated/stage3_2000 --output reports/my_stage3_preview.jpg
python -m unittest discover -s tests -v
```

现有目录不会被覆盖。失败目录保留，`run.json` 记录失败原因；重试使用新目录。Windows PowerShell 的 Python 控制台可能默认 GBK，建议执行 `python -X utf8 ...`。

从 Windows 上传原数据到 Linux 后，若重绘检查仅因 PNG 编码不同失败，可使用跨平台像素验证：

```bash
python scripts/generate_stage3.py --output-dir datasets/generated/stage3_2000 --validate-only --image-comparison pixels
```

渲染器显式固定 BASIC 字体排版，与原 Windows 发布一致，避免 Linux 自动启用 RAQM 导致文字位置变化。像素模式仍重算并严格比较题目、答案、证据、场景、对象区域及切分；每个上传文件仍须匹配清单内原始 SHA256，再核对 PNG 格式、单帧、模式、尺寸和全部解码像素。只允许重新编码的字节摘要不同，不修改或覆盖图片、清单、原始摘要或已有报告。默认 `bytes` 模式保留字节级重建验证，命令输出明确记录本次验证模式。该选项只用于 `--validate-only`。

本机可直接使用 `D:\anaconda\envs\pytorch\python.exe`。云端命令使用自己的 Python 环境即可，代码不依赖这个本机路径。

输出结构：

```text
stage3_2000/
  images/                    6,000 张图
  samples.jsonl              全部场景、问题、答案、证据及图片摘要
  generation_plan.jsonl      每组的种子、任务、难度、切分和域
  splits/                    七个可直接供现有推理入口使用的清单
  text_only/                 七个仅含 sample_id、question 的清单
  run.json                   配置、版本、Git、源码/字体摘要和环境
  validation_report.json     机器可读质量报告
  data_report_v001.md         人类可读质量报告
```

全量清单的图像路径相对于数据集目录，`splits/` 清单路径相对于其自身目录。不要把 `samples.jsonl` 全部当作训练输入；后续训练只能读取 `splits/train.jsonl`。

重建命令不需要原始 PNG 存在，使用保存的计划、配置和清单，要求代码和字体摘要与生成时一致。字节级复现还要求保持排版、FreeType 和 PNG 压缩库等环境一致，仅固定 Pillow 版本不足以保证跨平台 PNG 字节一致；运行时间等运行记录不要求相同。旧发布的字节重建需使用其记录的源码版本，像素验证不修改旧发布的源码摘要。

```bash
python scripts/generate_stage3.py --rebuild-from datasets/generated/stage3_2000 --output-dir datasets/generated/stage3_rebuilt
```

## 文本泄漏检查与模型对照

生成时的 CPU 诊断只用训练原题拟合两种先验：每类最常见答案、把随机对象 ID 归一化后的问题查表。验证/测试答案只用于打分。反事实变体不用于拟合或作为独立测试点，避免重复题目带来虚高判断。

这不是 Qwen 的 text-only 准确率。没有实际模型输出时，报告中的模型准确率必须为 null，验收状态为 `pending_model_inference`。

先在 CPU 上检查两个入口，整个测试集都能 dry-run：

```bash
python scripts/run_inference.py --input-jsonl datasets/generated/stage3_2000/splits/test_iid.jsonl --dry-run
python scripts/run_inference.py --input-jsonl datasets/generated/stage3_2000/text_only/test_iid.jsonl --text-only --dry-run
```

在有 `Qwen/Qwen3-VL-4B-Instruct` 权重的环境，用相同配置运行两种条件。建议先固定 `configs/inference/base.yaml` 中的模型 revision，再运行正式结果。模型迁移后新建结果文件，不复用旧模型输出；图片预处理与云端复验见 `docs/qwen3_vl_migration.md`。

```bash
python scripts/run_inference.py --input-jsonl datasets/generated/stage3_2000/splits/test_iid.jsonl --output-jsonl results/qwen3vl4b_stage3_iid_image.jsonl
python scripts/run_inference.py --input-jsonl datasets/generated/stage3_2000/text_only/test_iid.jsonl --text-only --output-jsonl results/qwen3vl4b_stage3_iid_text.jsonl
python scripts/check_text_leakage.py --manifest datasets/generated/stage3_2000/splits/test_iid.jsonl --image-predictions results/qwen3vl4b_stage3_iid_image.jsonl --text-predictions results/qwen3vl4b_stage3_iid_text.jsonl --output reports/qwen3vl4b_stage3_iid_model_comparison.json
```

其余测试集替换 `test_iid` 和输出文件名即可。比较工具同时读取推理输出旁的 `.run.json` 配置，要求除输入模态外配置相同；不要丢失这些 sidecar 文件。`--resume` 只允许相同配置、相同输入模态的结果继续写入。

无图模式完全不发送图像，也不会把答案、场景图或证据元数据放入模型消息。提示词与有图条件保持相同。汇总同时报告唯一答案标签的正确率、全格式严格正确率和格式合法率，避免无图条件缺少证据导致格式失败而被误认为答案能力下降。缺失/推理错误计错，并标明运行不完整。

## 本阶段验收边界

生成时和独立复核时重算场景、答案、证据及反事实，检查完整组、参数域、图片字节、框映射、切分清单、文本清单与种子一致性。跨切分检查忽略随机对象 ID 和噪声样式，阻止等价场景或相同图像进入不同集合。

数据报告保存原题和全部变体的答案分布、难度、尺寸、证据数量、重复比例及两类反事实通过率。重复短问题可以对应不同答案的图像，是视觉依赖任务的正常现象；因此明确报告问题重复率，并检查文本基线，而不是人为添加无意义文字来制造唯一问题。

通过这些检查意味着数据工程验证通过。完整的阶段三视觉依赖验收仍需真实模型有图/无图对照，并结合样例人工核验；不能用生成器和执行器的一致性代替模型评测。SFT/GRPO 的实际训练仍使用后续阶段的训练模块，本阶段没有生成或伪造训练轨迹与训练结果。
