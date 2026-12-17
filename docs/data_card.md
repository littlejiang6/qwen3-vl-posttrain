# EviGRPO-VL 数据卡（Data Card）

**最后更新**：2026-11-25  
**主数据集标识**：`stage3_train7200_v002`（含 `stage5_sft_v002` 监督轨迹与 `verl` 多模态 Parquet 导出）  
**外部评测数据集**：We-Math 1.0 `testmini`（固定 HuggingFace commit `527c44d4d94c4e3c7c98157460146a8b18c8420a`）

---

## 1. 数据集概述与用途

`EviGRPO-VL` 合成数据集是一个面向**多模态视觉推理强化学习（RLVR / GRPO）**的程序可验证图文推理基准与训练语料。与常规依赖人工标注或强模型蒸馏的 VQA 数据不同，本数据集的每条样本均由确定性场景图引擎生成，同时提供：
- 渲染后的高可读性 PNG 图像（图形旁标注随机化可见对象 ID，如 `o14, o62`）；
- 场景图真值（`scene_graph`）与对象像素框（`object_regions`）；
- 受限符号答案程序（`reasoning_program`）与程序执行的精确答案（`answer`）；
- 最小充分视觉证据对象集合（`evidence_object_ids`）；
- 完整反事实三元组关系（`original` / `relevant` / `irrelevant`）。

**适用用途**：
- 多模态大语言模型（如 `Qwen3-VL-4B-Instruct`）的 SFT 冷启动与在线强化学习（GRPO / DAPO）；
- 显式视觉证据忠实性（Evidence Precision / Recall / F1 / Exact Match）与反投机奖励研究；
- 视觉依赖防伪测试（`image` vs `text_only` vs `random_image`）与四维源外泛化（模板/样式/参数/难度）评测。

---

## 2. 数据规模与严格组级切分

所有切分均以**反事实三元组（`counterfactual_group`，每组 3 张图）**为原子单元划分，确保同一组内的原图与变体永不跨切分泄漏。

### 2.1 正式主发布 `stage3_train7200_v002`（[`configs/data/stage3_train7200.yaml`](../configs/data/stage3_train7200.yaml)）

| 切分名称 | 反事实组数 | 图像/记录数 | 任务族均衡度 | 难度分布 | 隔离属性 |
|---|---:|---:|---|---|---|
| `train` | 2,400 | 7,200 | 四任务各 600 组（1,800 条） | D1–D4 | 训练专用（SFT + GRPO 共享） |
| `validation` | 200 | 600 | 四任务各 50 组（150 条） | D1–D4 | 同分布验证与超参定标 |
| `test_iid` | 200 | 600 | 四任务各 50 组（150 条） | D1–D4 | 封存同分布测试 |
| `test_template` | 100 | 300 | 四任务各 25 组（75 条） | D1–D4 | **未见问法模板**（措辞源外） |
| `test_style` | 100 | 300 | 四任务各 25 组（75 条） | D1–D4 | **未见视觉渲染风格**（字体/配色/线宽/背景） |
| `test_parameter` | 100 | 300 | 四任务各 25 组（75 条） | D1–D4 | **未见数值/数量参数区间** |
| `test_difficulty` | 100 | 300 | 四任务各 25 组（75 条） | **100% 难度 D5** | **零训练难度外推**（D5 严禁进入训练/验证） |
| **合计** | **3,200** | **9,600** | — | — | Stage 10 正式测试合计 **600 组 / 1,800 题** |

- **SFT 轨迹版本演进**：
  - Round 1（`stage5_sft_v002` 标准轨迹）：7,200 条完整三段轨迹（证据 + 分析 + 答案）；
  - **Round 2（正式 `B1` 底座所用）**：仅将 1,800 条计数训练目标的 `<analysis>` 精简为“区域 + 类别小计 + 算式”（中位数长度由 `84 → 56 tok`），其余 5,400 条保持不变，显著压低正式截断率（`2.00% → 0.94%`）；
  - Round 3–5（诊断对照）：依次测试单对象换色、双类证据按类排序与类别换行（详见 [`reports/stage5_sft_final_report.md`](../reports/stage5_sft_final_report.md)）。

### 2.2 外部独立评测数据集：We-Math 1.0 `testmini`

- **来源与固定版本**：HuggingFace `We-Math/We-Math` @ commit `527c44d4d94c4e3c7c98157460146a8b18c8420a`（本地归档于 `datasets/external/wemath_testmini_527c44d4/`）；
- **许可协议**：`CC BY-NC 4.0`（仅限非商业学术与研究评测）；
- **规模与结构**：共 **1,740 道**视觉数学选择题，构成 **525 道**多步复合题（含 1,215 道单步子题 `S1`、360 道两步复合题 `S2`、165 道三步复合题 `S3`），未参与本项目的任何训练或调参。

---

## 3. 四大任务族与反事实构造规则

| 任务族 | 视觉推理内容 | 最小证据真值 | 相关干预（`relevant`） | 无关干预（`irrelevant`） |
|---|---|---|---|---|
| `count_by_color_shape` | 按颜色、形状及左右区域框筛选目标并计数或求双类加减 | 全部匹配目标对象 + 限定框 ID | 增/删目标对象（保证答案改变） | 改变背景/字体/移动无关干扰物（答案与证据不变） |
| `spatial_relation` | 单跳/多跳同行同列最近邻追踪与方位判定（`left/right/above/below`） | 锚点对象 + 推理链关键对象 | 交换关键对象位置使相对方位改变 | 改变背景/风格/无关对象（答案与证据不变） |
| `supplementary_angle` | 读取图中标注角度，计算平角邻补角 $180^\circ - \sum \theta_i$（D5 含独立干扰小图） | 基准直线 + 主图参与求和的邻角 | 修改已知角数值并重新绘图 | 改变背景/字体/无关布局（答案与证据不变） |
| `visual_arithmetic` | 读取图形内嵌数值并执行单步/多步四则运算 | 参与运算的数值图形对象 | 修改参与运算对象的数值 | 改变背景/风格/无关对象（答案与证据不变） |

- **分辨率与 Qwen3-VL 视觉对齐**：全部 PNG 尺寸为 `960×720`、`1056×792` 或 `1120×840`（严格对齐 Qwen3-VL `16×2 = 32` 像素合并网格），在 `min_pixels = 262,144`、`max_pixels = 1,048,576` 下每图展开约 256–1,024 个视觉 token，经原图与缩放后双检保证数字、细线和对象 ID 清晰可读。

---

## 4. 数据记录 Schema

每行 JSONL 记录（`splits/*.jsonl`）包含以下核心字段（真值字段严禁拼入模型输入 prompt）：

```json
{
  "sample_id": "s3_af1dbc5211859b6b_original",
  "parent_sample_id": "s3_af1dbc5211859b6b",
  "counterfactual_group": "s3_af1dbc5211859b6b",
  "variant": "original",
  "split": "test_difficulty",
  "task_family": "supplementary_angle",
  "template_family": "supplementary_angle.direct",
  "difficulty": 5,
  "question": "主图中直线上的相邻角合计为180度，求标有问号的角的度数（独立小图不属于主图）。",
  "answer": "51",
  "answer_type": "integer",
  "evidence_object_ids": ["o14", "o32", "o56", "o62", "o67"],
  "reasoning_program": ["..."],
  "scene_graph": {"objects": ["..."]},
  "object_regions": {"o14": [0, 0, 100, 100]},
  "render_style": "style_...",
  "image_path": "../images/s3_af1dbc5211859b6b_original.png",
  "image_sha256": "...",
  "seed": 42
}
```

---

## 5. 质量检验、防泄漏审计与文本先验基线

全部质量与防泄漏验证记录见 [`reports/data_report_stage3_v001.md`](../reports/data_report_stage3_v001.md) 与 [`reports/training_expansion_v002.md`](../reports/training_expansion_v002.md)：

| 质量检验项 | 实测结果 | 检验方式 |
|---|---|---|
| 答案执行器 & 证据提取器自洽率 | **100.00%**（9,600/9,600） | 生成时即验 + 落盘后 `--validate-only` 全量读回重算 |
| PNG 像素与场景图重渲染逐像素一致 | **100.00%**（9,600/9,600） | `image_sha256` 校验 + 场景图重建像素比对 |
| 相关干预改变答案 / 无关干预保持答案与证据 | **100.00%**（3,200/3,200 组） | 组级强制断言 |
| 跨切分反事实组 / 等价场景 / 精确图片泄漏 | **0.00%**（0 条） | 去除随机 ID 与样式后的规范场景签名哈希比对 |
| CPU 文本先验（问题查表准确率） | 角度/算术 `0%–12%`；空间 `24%–36%` | 仅用训练集拟合多数类/题干查表并在 5 个测试集评估 |
| 真实模型三条件视觉依赖防伪（Stage 10） | `M1`：`image 80.61%` vs `text_only 9.78%` vs `random_image 10.17%` | 27,000 条全量配对评测（降幅 `+70.83pp*` / `+70.44pp*`） |

---

## 6. 局限性与使用注意事项

1. **显式可见 ID 设定**：合成图像将对象 ID 直接渲染在图形旁，使得显式证据集合验证可达到 100% 精确，但这不同于无标注的自然场景图像；结论适用范围限于可程序验证的图形推理与结构化视觉证据场景，开放自然图像证据验证需结合目标检测/区域坐标协议扩展。
2. **模板源外边界**：`test_template` 考察的是未见自然语言问法措辞，而非未见数学运算结构；跨任务结构泛化需结合 We-Math 1.0 等外部基准共同解读。
3. **像素级复现条件**：固定配置与种子可逐字节复现 JSONL 与场景图；PNG 像素级完全一致需保持相同的 `Pillow` 版本与系统字体环境。

---

## 7. 一键生成与离线校验命令（纯 CPU）

```bash
# 1. 安装数据引擎依赖
python -m pip install -r requirements-data.txt

# 2. 离线校验已生成的正式 9,600 张图像数据集（不覆盖既有文件）
python -X utf8 scripts/generate_stage3.py --output-dir datasets/generated/stage3_train7200_v002 --validate-only

# 3. 从零重新生成同配置数据集到新目录
python -X utf8 scripts/generate_stage3.py --config configs/data/stage3_train7200.yaml --output-dir datasets/generated/stage3_repro_v002

# 4. 运行数据引擎与奖励全量单元测试
python -X utf8 -m unittest discover -s tests -v
```
