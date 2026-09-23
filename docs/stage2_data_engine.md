# 阶段二数据引擎

目标是产出可以程序复核的图像、问题、答案和最小证据真值。当前范围是执行计划阶段二的三个任务族；训练、奖励实现和正式源外切分留在后续阶段。

## 代码入口与数据流

```text
configs/data/stage2.yaml
  → scripts/generate_data.py / data_engine/cli.py
  → data_engine/dataset.py
      → generators/scenes.py       生成场景
      → generators/questions.py    生成问题和受限答案程序
      → generators/executor.py     执行答案程序
      → generators/evidence.py     提取程序的对象依赖
      → renderers/pillow_renderer.py  渲染图像和对象区域
      → counterfactuals/transforms.py  生成两种场景变体
      → validators/samples.py      验证单条样本和反事实组
  → JSONL + PNG + run.json + validation_report.json
```

调用 Python API 的最小示例：

```python
from pathlib import Path
from data_engine.config import GeneratorConfig
from data_engine.dataset import generate_dataset, validate_dataset

config = GeneratorConfig(seed=42, num_base_samples=10)
report = generate_dataset(config, Path("datasets/generated/my_stage2_10"))
assert report["sample_count"] == 30
validate_dataset(Path("datasets/generated/my_stage2_10"))
```

每个组使用由全局种子和组序号派生的稳定种子，不修改 Python 全局随机状态。任务族按配置顺序轮换，难度每轮任务切换一次。增加样本数不会改变已存在序号的样本内容。

## 样本结构

| 字段 | 含义 |
| --- | --- |
| `sample_id` | 数据集内唯一 ID：任务族、组序号、变体类型 |
| `data_version` / `seed` | 数据协议版本、该组的派生种子 |
| `template_family` / `difficulty` | 任务族、难度 1 或 2 |
| `question` / `answer` / `answer_type` | 中文问题、字符串答案、integer 或 categorical |
| `evidence_object_ids` | 排序后的最小证据 ID 列表 |
| `reasoning_program` | 只允许已注册操作的字典列表 |
| `counterfactual_group` | 同一个原图及两个变体共享的组 ID |
| `variant` | original、relevant、irrelevant |
| `parent_sample_id` | 变体指向原图，原图为 null |
| `intervention` | 干预类型、操作和受影响对象/数值 |
| `render_style` / `scene_graph` | 样式编号和包含样式参数的完整场景图 |
| `image_path` / `image_sha256` | 相对于清单的 PNG 路径及文件摘要 |
| `object_regions` | 每个可见对象的 geometry_bbox 和 label_bbox，像素坐标 `[x0,y0,x1,y1]` |
| `metadata` | 提供给现有推理入口的真值字段副本，校验时检查与顶层一致 |

场景图的形状对象保存 `id`、`kind`、`shape`、`color`、`position`、`radius`；角度场景保存直线三点、已知角度、目标角和邻补关系。角度对象的区域是角弧及标签区域，不是整条射线的分割掩码。场景图与程序属于监督元数据，推理消息中只包含图片和问题。

对象 ID 在图中显示；形状 ID 随机分配且与对象列表顺序无固定关联。角度用 `angle_1`、`angle_2` 随机分配已知角与未知角，直线为 `line_1`。图内使用 ASCII（例如 `123 deg`），默认内置字体不依赖操作系统中文字体。

## 三类答案程序与证据

计数程序：

```json
[{"op":"filter","color":"red","shape":"circle"},{"op":"count"}]
```

证据为所有满足两个条件的对象。计数原图保证至少一个匹配对象，暂不处理零计数的证据定义。难度 1 无干扰，难度 2 有 2–5 个颜色或形状不匹配的对象。

空间程序：

```json
[{"op":"relative_position","subject_id":"obj_8","reference_id":"obj_2"}]
```

证据必须含目标和参照物两个对象。图像坐标向下为正，所以目标 y 小于参照物时答案为 `above`。重合或斜向布局会报错，不擅自选一个方向。问题中颜色和形状的组合唯一定位对应对象；难度 2 另外添加两个干扰物。

邻补角程序：

```json
[{"op":"read_angle","object_id":"angle_1"},{"op":"supplement","line_id":"line_1","target_id":"angle_2"}]
```

答案是 180 减去图中已知角度。证据为已知角与直线；问号角是求解目标，不额外作为已知证据。渲染的射线方向与标注度数一致。难度 1 从 40–140 度按 10 度间隔采样；难度 2 使用 30–150 度整数。问题不携带已知角数值。

## 反事实约束

每组恰好三条，问题文本、答案程序、原对象 ID、难度和组种子保持一致。

- 计数相关干预：在空位置新增一个目标对象，答案增加 1，证据增加该 ID。
- 空间相关干预：交换目标和参照物的位置，left/right 或 above/below 对换。
- 角度相关干预：从对应难度范围选取不同的已知角，重新计算射线和答案。
- 无关干预：白色背景变为浅灰色，图形、已知条件、答案及证据都不变。

验证器不仅比较答案，还检查场景差异是否严格限于声明的干预。相关变体改变图片且答案变化；无关变体改变背景且答案不变。

## 生成与验证边界

每条样本检查场景几何、对象 ID、问题与程序对应关系、重算答案、精确证据集合和渲染映射。每组检查三个角色、父样本、共享问题、干预范围及答案变化。保存后重新读取每张图片，核对摘要、尺寸、映射和重新渲染的像素；最后核对文件与记录一一对应，以及 `run.json` 记录的完整样本数。

生成不覆盖目录。中断时可能保留 `samples.jsonl.partial` 或未完成的文件，`run.json` 会标记 failed（进程被强制终止时可能仍为 running）。请保留失败现场并使用新输出目录重跑；尚未提供生成断点续跑。运行记录保存配置、数据版本、Git commit/dirty、Python/Pillow 版本、可选字体 SHA256 和起止时间。

可复现性以相同代码、配置、种子、Pillow 版本及字体为前提。自定义 TTF 路径相对于配置文件解析，必须支持图内 ASCII 字符；过宽字体导致标签重叠或裁切时会明确报错。跨机器使用自定义字体时需同步字体及路径，或重新生成。

当前仍是原型：三种问题模板、两个难度、四种颜色、正计数和简单背景干预。答案分布尚未做严格平衡，空间相关变体只包含相反方向，样本组也不应被随机拆散到训练与测试集。文本先验、零计数、更多模板、字体扰动及源外切分应在阶段三单独验证。报告的检查通过率不表示模型准确率，也不证明图像在所有显示环境下都同样易读。
