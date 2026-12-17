# EviGRPO-VL 项目分阶段执行手册（Qwen3-VL 修订版）

> 当前路线（2026-11-21）　阶段 7/8 使用 GRPO。50680 实例按 7.6 的 B3/B4 各 500 步协议执行，再做阶段 8 的 M1/M2，随后进入阶段 10 的消融与正式评测。阶段 9 的 DAPO、动态课程采样为可选扩展。[阶段七启动与曲线](stage7_grpo.md#50680-正式训练与曲线)

> 修订日期：2026-10-29。主模型暂定 `Qwen/Qwen3-VL-4B-Instruct`，2B 为低成本调试备选。文中超参数是待实测起点，本文件不表示模型训练和代码迁移已经完成。

> RL 框架修订于 2026-11-13：阶段 7–9 优先使用 **verl**，由框架承担在线训练、rollout、优势计算、权重同步与 checkpoint 管理；项目侧实现数据适配、可验证奖励、反事实配对与课程策略。首选 `verl + FSDP2 + vLLM + LLM LoRA`，具体版本与组合需通过阶段 7 验收。阶段六离线奖励已完成，verl 接入尚未实施；阶段五正式验收未通过，正式 RL 仍未启动。

## 本次修改概览

保留可验证数据、SFT、GRPO、证据奖励、反事实与源外评测的研究主线，修改以下内容：

|位置|修改内容|
|---|---|
|模型选型|主模型为 Qwen3-VL-4B-Instruct；2B 调试、8B 扩展单独建基线|
|阶段 0–1|补充架构、processor、聊天模板、图片预算和环境兼容验收|
|阶段 2–3|复用数据引擎，增加缩放可读性、可见对象 ID 和组级切分检查|
|阶段 4|重新运行 Qwen3-VL B0，不复用旧模型结果|
|阶段 5|LLM LoRA 起步；明确主 merger、DeepStack merger 的训练范围；联合统计图文长度|
|阶段 6–8|复用奖励与 verl GRPO；先完成计算提速短测，再做 B3/B4/M1/M2 奖励对照；验收反事实配对与同步|
|阶段 9–10|阶段 9 的 DAPO/课程为可选扩展；主线从阶段 8 直接到阶段 10，完成奖励消融、源外评测和统计分析|
|日历与算力|增加迁移复验，改用实测吞吐预算|
|附录|补充当前仓库迁移清单及官方来源|

官方发布了 2B、4B、8B 等规格。本计划选择 4B Instruct 延续原方案的小模型路线；Thinking 作为独立扩展，不能与 Instruct 混报实验结果。[官方系列说明](https://github.com/QwenLM/Qwen3-VL#news)

当前仓库已实现阶段三 CPU 数据链路、阶段四评测与阶段五 SFT，并完成五轮云端 SFT 实验。已有数据先复核再复用，最新进度以 README 和阶段五总报告为准。

## 一、项目最终要完成什么

项目名称：

**EviGRPO-VL：基于证据可验证奖励与反事实一致性的多模态推理强化学习后训练**

项目主线是：

1. 以 **Qwen/Qwen3-VL-4B-Instruct** 为基础模型；

2. 构建视觉数学、几何、空间关系等可程序验证的数据；

3. 先通过 SFT 教会模型稳定输出答案、证据和推理格式；

4. 再以 **verl** 实现 GRPO 在线强化学习，更新模型；DAPO 留作阶段 9 可选扩展；

5. 在统一 GRPO 下比较仅答案奖励、公共奖励、证据奖励与反事实奖励；课程采样另作可选扩展；

6. 验证模型是否真正使用了图像，而不是记住题目模板或依赖文本先验。

这是一个真正更新模型参数的多模态后训练项目，而不是调用模型 API 或只构建推理流程。

---

# 二、必须理解的项目核心问题

项目不是简单追求“准确率更高”，而是回答下面这个研究问题：

> 在可比 rollout 预算与统一 GRPO 协议下，视觉证据奖励与反事实一致性奖励，是否能够比 SFT、仅答案奖励和公共奖励基线获得更好的源外准确率、视觉依赖性和训练效率？

主线不声称 DAPO 优于 GRPO 或课程采样有效；这些结论仅在完成阶段 9 的对应扩展对照后讨论。

需要重点验证三个问题：

1. **模型答对了，是否真的看了图？**

2. **模型引用的视觉对象是否与答案有关？**

3. **图中的关键条件改变后，模型答案是否会正确改变？**

原方案将这一问题明确拆成了最终答案、视觉证据、反事实一致性和源外泛化几个维度。

---

# 三、初学者执行原则

整个项目必须遵守以下规则。

## 1. 先验证，再扩大

执行顺序始终是：

```text
10 条样本
→ 100 条样本
→ 2,000 条样本
→ LoRA Smoke Test
→ 小规模 GRPO
→ 正式训练
```

在 10 条样本上没有跑通的程序，不允许直接生成 20,000 条数据。

在单 GPU 上没有跑通的训练，不允许直接申请四张 GPU。

## 2. 每个阶段必须有“退出条件”

只有达到验收标准，才能进入下一阶段。

例如：

- 数据验证器准确率没有达到 100%，不能开始训练；
- SFT 格式不稳定、准确率退化超过预设容限，或视觉输入链路异常时，不能开始强化学习；
- Answer-only GRPO 不稳定，不能直接增加证据奖励；
- 证据奖励存在明显漏洞，不能扩大 GPU 规模。

## 3. 每次只改变一个主要变量

错误示范：

```text
同时修改模型、数据规模、学习率、奖励权重和采样策略
```

正确做法：

```text
保持其他配置不变，只增加 Evidence Reward
```

否则实验结果无法解释。

## 4. 所有实验必须可追踪

每次运行至少保存：

- Git commit；
- 配置文件；
- 随机种子；
- 数据版本；
- 完整模型 ID、权重 commit、processor/tokenizer 版本、模板哈希与 adapter 来源；
- GPU 型号和数量；
- 开始时间和结束时间；
- checkpoint；
- 训练日志；
- 实际 GPU 小时；
- 失败原因。

---

# 四、完整阶段划分

项目建议划分为十二个阶段。下表为独立耗时参考；十周日历需交叉安排、压缩可选实验，迁移复验未通过时顺延。

|阶段|内容|推荐周期|
|---|---|--:|
|阶段 0|环境、仓库和基础知识准备|2–3 天|
|阶段 1|跑通原始模型推理|1–2 天|
|阶段 2|构建 100–2,000 条数据原型|5–7 天|
|阶段 3|扩展正式数据和数据切分|5–7 天|
|阶段 4|建立评测系统和原始基线|2–4 天|
|阶段 5|SFT 冷启动训练|5–7 天|
|阶段 6|奖励函数离线验证|3–5 天|
|阶段 7|verl 接入与 Answer-only GRPO 基线|5–7 天|
|阶段 8|基于 verl 的 Evidence 与 Counterfactual GRPO|7–10 天|
|阶段 9（可选）|verl DAPO 与动态课程采样扩展；不阻塞阶段 10|另行预算|
|阶段 10|消融、外部评测和统计分析|7–10 天|
|阶段 11|报告、仓库和面试材料|5–7 天|

---

# 阶段 0：环境、仓库和知识准备

## 阶段目标

在不训练模型的情况下，建立一个可复现的项目环境，并理解项目中最基本的概念。

## 0.1 建立代码仓库

推荐目录：

```text
evigrpo-vl/
├── configs/
│   ├── sft/
│   ├── verl/             # GRPO、DAPO、奖励开关和课程配置
│   └── deepspeed/
├── data_engine/
│   ├── scene_graph/
│   ├── generators/
│   ├── renderers/
│   ├── counterfactuals/
│   └── validators/
├── datasets/
│   ├── manifests/
│   ├── images/
│   └── metadata/
├── rewards/
│   ├── answer_reward.py
│   ├── evidence_reward.py
│   ├── counterfactual_reward.py
│   ├── format_reward.py
│   └── length_reward.py
├── training/
│   ├── train_sft.py
│   └── verl/             # 框架扩展；训练主循环复用 verl
│       ├── reward_adapter.py
│       ├── pair_reward.py
│       └── curriculum_sampler.py
├── evaluation/
│   ├── run_inference.py
│   ├── evaluate_accuracy.py
│   ├── evaluate_evidence.py
│   ├── evaluate_counterfactual.py
│   └── bootstrap_ci.py
├── tests/
├── scripts/
│   ├── prepare_verl_data.py
│   └── run_verl.sh
├── reports/
├── requirements.txt
├── README.md
└── CHANGELOG.md
```

该结构是后续目标结构，与原方案要求的“数据生成器—奖励函数—训练—评测—报告”模块划分一致。RL 优先使用 verl 官方入口，启动脚本只组织配置与环境；反事实或课程扩展需要时才增加薄的 trainer 扩展入口，不另写 GRPO/DAPO 优化循环。现有 `rewards/scoring.py` 继续作为奖励口径来源，上述 verl 文件尚待实现。

## 0.2 建立 Python 环境

GPU 训练和 rollout 在 Linux CUDA 环境执行；当前 Windows 工作区继续承担 CPU 数据、文档和本地检查。建议使用独立环境：

```bash
conda create -n evigrpo python=3.11
conda activate evigrpo
```

按阶段安装以下组件；RL 使用独立 Linux CUDA 环境，依照锁定的 verl 版本安装训练和 rollout 依赖：

```text
PyTorch
Transformers
PEFT
Accelerate
Datasets
verl（RL）
Ray（verl 调度）
vLLM
FSDP/FSDP2（PyTorch 训练后端）
Pillow
Matplotlib
OpenCV
NumPy
Pandas
SciPy
pytest
W&B 或 TensorBoard
```

不要盲目安装最新版，也不要把旧环境能 import 当作模型已经兼容。

- 验证 `Qwen3VLForConditionalGeneration` 和 `AutoProcessor` 能从同一 revision 加载 4B 权重，不能误用 MoE 架构。[官方 config](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/blob/main/config.json)
- 仓库现有 PyTorch 2.10.0、Transformers 5.3.0、Accelerate 1.13.0 仅作为候选环境；重新做 Qwen3-VL 前向、生成、反向、保存/重载检查，未测的 verl/PEFT/vLLM 组合不写成已兼容。阶段五 SFT 环境独立保留，不能直接叠装 RL 依赖。
- 先用 Transformers 验证原始推理与 SFT 链路；RL 从 verl 官方 Qwen3-VL 示例适配，以 vLLM 为首选 rollout 后端。actor、reference 和 rollout 的权重、模板与图片预处理须保持一致。
- SFT 先用 SDPA；RL 按 verl 已验证示例选择注意力实现和 FSDP2/FSDP，其他加速选项逐项验证。DeepSpeed、TRL 不作为本项目 RL 主线依赖。
- 锁定 verl release/commit、PyTorch/CUDA、Transformers、PEFT、vLLM、Ray、注意力依赖及镜像 digest；driver 与 Ray workers 使用一致且可导入项目奖励模块的环境。官方示例只是适配起点，不能照搬其 GPU 数、batch 和长度预算。

第一次环境跑通后立即锁定：

```bash
pip freeze > requirements-lock.txt
```

同时记录：

```bash
python --version
pip --version
nvidia-smi
nvcc --version
```

RL 单独保存环境锁文件；正式训练前归档完整解析后的 verl 配置、CLI overrides 与上游示例 commit，避免上游默认值变化影响对照实验。

## 0.3 建立配置管理

禁止把大量超参数直接写死在 Python 文件里。

例如建立：

```yaml
# configs/sft/sft_lora_debug.yaml
# 项目设计示例，需由后续脚本适配，不是可直接传给 TRL 的完整参数。
seed: 42
model:
  name_or_path: Qwen/Qwen3-VL-4B-Instruct
  revision: main  # 正式实验替换为通过验收的权重 commit
  dtype: bfloat16
  attn_implementation: sdpa
  freeze_vision_encoder: true
  train_main_merger: false
  train_deepstack_mergers: false
  use_lora: true
  lora_scope: language_model_only
  lora_target_modules: [q_proj, k_proj, v_proj, o_proj]
  lora_r: 16
  lora_alpha: 32
  lora_dropout: 0.05
processor:
  min_pixels: 262144   # 256 * 32 * 32
  max_pixels: 1048576  # 1024 * 32 * 32
training:
  learning_rate: 0.00005
  epochs: 1
  micro_batch_size: 1
  effective_batch_size: 64
  max_total_tokens: 4096  # 图像展开后的 token + prompt + target
  target_max_tokens: 512
  bf16: true
  gradient_checkpointing: true
  assistant_only_loss: true  # 核验当前模板和 collator 的实际 mask
```

LoRA 目标模块须限定在 LLM 路径，防止误匹配视觉模块。图文超长样本先报告/过滤，不能随意截断视觉占位 token。

Qwen3-VL 的 patch size 为 16、空间 merge 为 2；图片处理按 32 像素单元对齐。上述预算对应每图约 256–1024 个合并后视觉 token，实际以 processor 输出及展开后的计数为准。[官方预处理配置](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/blob/main/preprocessor_config.json)

## 0.4 建立实验编号规则

推荐：

```text
qwen3vl4b_instruct_sft_lora_v001
qwen3vl4b_instruct_sft_full_v001
qwen3vl4b_instruct_grpo_answer_v001
qwen3vl4b_instruct_grpo_evidence_v001
qwen3vl4b_instruct_grpo_counterfactual_v001
qwen3vl4b_instruct_dapo_curriculum_v001
```

每个实验建立独立目录：

```text
outputs/qwen3vl4b_instruct_grpo_answer_v001/
├── config.yaml
├── run.log
├── metrics.jsonl
├── checkpoints/
├── environment.txt
└── summary.md
```

## 0.5 学会最小概念

进入下一阶段前，应能用自己的话解释：

- SFT 是什么；
- rollout 是什么；
- GRPO 为什么每道题生成多条回答；
- group advantage 是什么；
- KL 约束是什么；
- checkpoint 是什么；
- LoRA 和全参数训练有什么区别；
- reward hacking 是什么；
- OOM 是什么；
- 为什么训练集不能随机切分模板。

## 阶段验收标准

必须全部满足：

- 仓库可以正常提交 Git；
- Python 环境可以重新创建；
- GPU 可以被 PyTorch 识别；
- 配置文件可以被训练脚本读取；
- 能在 README 中说明项目目标；
- 环境版本已经锁定。

---

# 阶段 1：跑通原始模型推理

## 阶段目标

确认 Qwen3-VL 权重、processor、聊天模板和输出解析全部正常。迁移闸门：10 图推理 → 小 batch 前向/反向 → checkpoint 保存/重载 → G=2 rollout。更换模型规格后重复验收。

## 1.1 加载模型

第一版只做推理，不训练。4B 使用 `Qwen3VLForConditionalGeneration` 或已验证可识别该架构的 AutoModel 类，processor 从相同模型 revision 加载。

单图优先使用 `processor.apply_chat_template(..., tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True)` 构造图文输入，不手工拼接图像特殊 token；解码时去掉 prompt token。[Transformers 模型文档](https://huggingface.co/docs/transformers/model_doc/qwen3_vl)

图片预算必须实际生效。按官方示例设置并检查输出：

```python
processor.image_processor.size = {
    "shortest_edge": 256 * 32 * 32,
    "longest_edge": 1024 * 32 * 32,
}
```

这里的值是像素总面积预算，不是边长。检查锁定版本的字段；若另用 `qwen-vl-utils`，指定 `image_patch_size=16` 并避免重复 resize。[官方图片预算说明](https://github.com/QwenLM/Qwen3-VL)

`device_map="auto"` 用于单进程推理；分布式训练由训练框架管理设备放置。

输入应包括：

- 一张简单几何图；
- 一条问题文本；
- 一个固定输出模板。

例如：

```text
请观察图像并回答问题。

请严格使用以下格式：

<evidence>
相关对象编号
</evidence>

<analysis>
简短推理
</analysis>

<answer>
最终答案
</answer>
```

保留三段输出协议：`<evidence>`、`<analysis>`、`<answer>`。`<analysis>` 是自定义的简短可核验解题说明，不是模型原生 `<think>` 协议；不套用纯文本 Qwen3 的思考开关。SFT、RL 和评测采用同一协议。

## 1.2 准备 10 张人工测试图

不要一开始下载大型数据集。

手工准备：

- 两条线段长度比较；
- 三角形角度；
- 圆形数量统计；
- 左右位置关系；
- 简单网格路径；
- 数字读取和加法。

对每张图人工记录正确答案。

## 1.3 编写输出解析器

解析器至少提取：

```python
{
    "evidence": ["object_1", "object_3"],
    "analysis": "...",
    "answer": "65",
    "parse_success": True
}
```

必须处理：

- 缺少标签；
- 标签重复；
- answer 中包含单位；
- 多余空格；
- 中文和英文标点；
- 模型输出多个答案；
- 完全无法解析。

## 1.4 记录原始模型行为

建立表格：

|sample_id|正确答案|模型答案|是否正确|正常图/text-only 对照|格式是否合法|
|---|---|---|---:|---|---:|

不能凭单条回答判定“是否看图”；通过去图、替换图与反事实组统计评估视觉依赖。

这一阶段不追求高准确率，只验证工程链路。

## 阶段验收标准

- 至少完成 10 张图的推理；
- 所有图片均能正确加载，保存实际 resize 尺寸、视觉 token 数及 `pixel_values`/`image_grid_thw` 对应关系；
- 输出解析器不会崩溃；
- 合法输出可以正确提取；
- 非法输出会被标记，而不是静默忽略；
- 推理结果可以保存为 JSONL。

---

# 阶段 2：构建数据生成器原型

## 阶段目标

构建一个可以生成图像、问题、答案和最小证据真值的数据引擎。

自建可验证数据是本项目区别于普通 GRPO 复现的核心。原方案建议数据覆盖几何、数量、空间关系、路径、视觉算术和科学示意图，并为每个样本保存场景图、难度、证据对象和反事实组。

## 2.1 第一版只做三个任务族

推荐从最简单的三类开始：

### 任务族 A：对象数量统计

例题：

```text
图中有多少个红色圆形？
```

场景图：

```json
{
  "objects": [
    {
      "id": "obj_1",
      "shape": "circle",
      "color": "red",
      "position": [100, 120]
    }
  ]
}
```

### 任务族 B：空间关系

例题：

```text
蓝色正方形位于红色圆形的哪一侧？
```

答案：

```text
left / right / above / below
```

### 任务族 C：简单角度

例题：

```text
图中直线上的两个邻补角，已知角的度数见图，目标角是多少度？
```

已知角 115° 只绘于图片，不写入问题文本。答案执行器使用场景图真值：

```python
answer = 180 - known_angle
```

## 2.2 设计统一样本结构

建议每条样本至少包含：

```json
{
  "sample_id": "count_circle_000001",
  "template_family": "count_by_color_shape",
  "difficulty": 1,
  "question": "图中有多少个红色圆形？",
  "answer": "3",
  "answer_type": "integer",
  "evidence_object_ids": [
    "obj_2",
    "obj_4",
    "obj_7"
  ],
  "reasoning_program": [
    "filter(color=red)",
    "filter(shape=circle)",
    "count()"
  ],
  "counterfactual_group": "cf_000001",
  "render_style": "style_01",
  "image_path": "images/count_circle_000001.png"
}
```

## 2.3 编写五个基础模块

### 模块一：场景生成器

负责生成：

- 对象；
- 数值；
- 空间位置；
- 几何关系；
- 难度参数。

### 模块二：问题生成器

根据场景图生成问题。

问题文本只能引用可见信息，不得直接暴露答案。

### 模块三：答案执行器

根据场景图计算正确答案。

不能依赖人工填写答案。

### 模块四：证据提取器

根据 reasoning program 得到最小证据集合。

例如：

```text
问题：有多少个红色圆形？

最小证据：
所有满足 red + circle 的对象
```

### 模块五：图像渲染器

建议第一版使用 Pillow 或 SVG。

渲染器需要支持：

- 字体；
- 颜色；
- 尺寸；
- 线宽；
- 背景；
- 坐标；
- 随机噪声；
- 对象 ID 与图形对象的内部映射。

对象 ID 必须对模型可见，不能要求模型猜 metadata 中的内部编号。先沿用当前仓库的图上 ID 标签方案。原图与 processor 缩放后的图都要抽查：小数字、ID、细线、箭头不能消失。场景图、答案程序和证据真值只供验证器使用，不能拼入问题。

## 2.4 每生成一条数据立即验证

伪代码：

```python
scene = generate_scene(seed)
question = generate_question(scene)
answer = execute_answer(scene, question)
evidence = extract_evidence(scene, question)
image = render(scene)

assert answer is not None
assert len(evidence) > 0
assert all(obj_id in scene.object_ids for obj_id in evidence)
assert image.size[0] > 0
assert image.size[1] > 0
```

## 2.5 生成反事实样本

每个原始样本至少生成两个变体。

### 相关干预

改变决定答案的内容。

例如：

```text
原图：3 个红色圆形，答案 3
修改图：4 个红色圆形，答案 4
```

### 无关干预

改变不影响答案的内容。

例如：

```text
背景从白色改成浅灰色
字体变化
无关三角形移动位置
```

正确答案应保持不变。

## 2.6 编写单元测试

至少包括：

```text
test_scene_generation.py
test_answer_executor.py
test_evidence_extractor.py
test_renderer.py
test_counterfactual.py
test_serialization.py
```

关键测试：

```python
def test_counterfactual_relevant_changes_answer():
    assert original.answer != modified.answer

def test_counterfactual_irrelevant_keeps_answer():
    assert original.answer == modified.answer
```

## 阶段验收标准

- 可以稳定生成 100 条数据；
- 生成过程不报错；
- 答案执行器验证准确率为 100%；
- 所有证据对象都存在；
- 相关反事实的答案正确变化；
- 无关反事实的答案保持不变；
- 固定随机种子时可以复现相同样本；
- 图片和 metadata 一一对应。

---

# 阶段 3：扩展正式数据集

## 阶段目标

从 100 条原型数据扩展到第一版 2,000 条，再扩展到正式的 20,000–50,000 条。

原方案要求训练集和测试集按模板族、渲染风格和参数区间切分，而不是简单随机切分，否则模型可能记忆模板。

## 3.1 先扩展到 2,000 条

建议分布：

|任务族|样本数|
|---|--:|
|数量统计|500|
|空间关系|500|
|简单角度|500|
|网格路径或视觉算术|500|

暂时不要生成 50,000 条。

先使用 2,000 条做：

- SFT 小测试；
- 奖励函数测试；
- GRPO Smoke Test；
- 数据泄漏检查。

## 3.2 定义难度等级

建议 1–5 级。

### 难度 1

- 单步；
- 对象少；
- 无干扰；
- 数值简单。

### 难度 2

- 单步；
- 有少量干扰对象；
- 布局随机。

### 难度 3

- 两步推理；
- 多个相关对象；
- 有视觉干扰。

### 难度 4

- 三步推理；
- 组合关系；
- 参数范围更广。

### 难度 5

- 多步；
- 复杂布局；
- 需要筛选多个证据对象；
- 存在相似干扰项。

第一版强化学习不要全部使用难度 5。根据 Qwen3-VL 在训练候选池的正确率和组内奖励分布校准难度；已划为源外测试的难度 5 样本继续封存，需要训练难题时独立生成，不能回流测试数据。

推荐初始分布：

|难度|占比|
|---|--:|
|1|15%|
|2|25%|
|3|35%|
|4|20%|
|5|5%|

## 3.3 设计源外切分

必须至少建立四种测试集。

### 模板源外

测试集使用训练中从未出现的问题模板。

### 样式源外

测试集使用新的：

- 字体；
- 颜色；
- 背景；
- 线宽；
- 图像尺寸；
- 噪声模式。

### 参数源外

例如：

```text
训练角度范围：20°–140°
测试角度范围：5°–19° 和 141°–175°
```

### 难度源外

训练主要使用难度 1–4，测试加入更复杂的难度 5。

## 3.4 防止模板泄漏

错误切分：

```python
train_test_split(all_samples, test_size=0.1)
```

正确切分：

```text
先按 template_family 分组
→ 指定哪些模板只能出现在测试集
→ 再按 render_style 分组
→ 再按参数区间分组
```

同一 `counterfactual_group` 的原图、相关和无关变体必须属于同一个 split。先划组，再展开图片记录。本计划默认“2,000 题”为 2,000 道原题/组，每组 3 图时为 6,000 条图片记录，两种计数均需报告。

## 3.5 文本泄漏测试

为每道题构造 text-only 输入：

```text
只保留问题，不提供图片
```

如果 text-only 模型准确率异常高，可能存在：

- 答案分布不均衡；
- 模板对应固定答案；
- 问题文本泄露数值；
- 对象编号有规律；
- 样本生成器存在偏置。

## 3.6 数据质量报告

每次数据发布都生成：

```text
data_report_v001.md
```

至少报告：

- 总样本数；
- 每个任务族数量；
- 每个难度数量；
- 答案分布；
- 图片尺寸分布；
- 证据对象数量分布；
- 重复问题比例；
- 重复场景比例；
- text-only 准确率；
- 相关反事实成功率；
- 无关反事实成功率。

## 阶段验收标准

正式训练前必须达到：

- 至少 2,000 条完全验证的数据；
- 答案执行器准确率 100%；
- 反事实规则检查通过率 100%；
- 没有明显的答案类别失衡；
- 没有大量重复图片或问题；
- text-only 准确率接近随机或显著低于有图输入；
- 训练集与测试集没有模板族泄漏；
- 可以通过 manifest 完整重新生成数据。

---

# 阶段 4：先建立评测系统

## 阶段目标

训练前就固定评测集、指标和推理配置，避免训练结束后临时选择对模型有利的指标。

## 4.1 固定推理设置

评测时应固定：

```text
temperature
top_p
max_new_tokens
图片 resize 规则、像素预算及实际视觉 token 分布
模型/processor revision
聊天模板及哈希
系统提示词
答案解析规则
Instruct 变体与生成停止条件
```

主要准确率使用 `do_sample=false` 的贪心解码，固定 max_new_tokens 并记录截断率；RL 采样配置另外保存。

## 4.2 建立五组指标

原方案要求同时评估任务能力、证据、反事实、泛化、效率与稳定性。

### 任务指标

- Exact Match；
- 数值容差准确率；
- Pass@1；
- 分任务族准确率；
- 分难度准确率。

### 证据指标

令模型预测证据集合为 (P)，真值为 (G)。

```text
Precision = |P ∩ G| / |P|
Recall = |P ∩ G| / |G|
F1 = 2 * Precision * Recall / (Precision + Recall)
```

空预测/空真值的计分规则预先固定，避免除零；当前非空证据数据中，空预测得 0。

还需要：

- 最小充分证据完全命中率；
- 预测证据数量；
- 列出全部对象的比例。

### 反事实指标

- Relevant Sensitivity；
- Irrelevant Invariance；
- Pair Accuracy。

Pair Accuracy 要求模型同时答对原图和修改图。

### 视觉依赖指标

- 正常图准确率；
- image-drop 准确率；
- text-only 准确率；
- 随机图像准确率。

### 效率指标

- GPU 小时；
- rollout token 数；
- 每秒生成 token；
- 峰值显存；
- 单次评测耗时；
- 每提升一个准确率百分点的成本。

## 4.3 运行原始模型 B0

迁移后重新建立 B0；旧模型结果仅作历史参考。B1 和所有 RL 方法由同一 Qwen3-VL 基础 revision 派生。

建立固定基线：

```text
B0 = 原始 Qwen/Qwen3-VL-4B-Instruct
```

保存：

```text
results/b0_base_model/
├── predictions.jsonl
├── metrics.json
├── errors.csv
└── examples/
```

## 4.4 建立错误类型

每个错误至少归类为：

```text
视觉读取错误
关系判断错误
算术错误
多步推理错误
证据遗漏
证据过多
格式错误
拒答
输出截断
模板猜测
```

## 阶段验收标准

- 固定评测集不再参与训练；
- B0 全部结果保存；
- 所有主要指标可一条命令计算；
- 评测脚本对非法输出不会崩溃；
- 可以按任务族和难度输出结果；
- 至少人工核验 100 条评测结果。

---

# 阶段 5：SFT 冷启动

## 阶段目标

让模型学会：

- 理解任务形式；
- 输出合法标签；
- 提取相关证据；
- 给出简短推理；
- 输出可验证答案。

原方案建议使用约 5,000–10,000 条高质量轨迹进行 SFT，并固定 `<evidence>`、`<analysis>`、`<answer>` 输出格式。

## 5.1 构建 SFT 训练样本

输出格式：

```text
<evidence>
object_3, angle_2, parallel_mark_1
</evidence>

<analysis>
根据平行线的内错角相等关系，目标角等于已知角。
</analysis>

<answer>
65
</answer>
```

## 5.2 不要完全依赖教师模型生成推理

推荐流程：

```text
场景图
→ 规则程序生成 reasoning program
→ 转成最小推理骨架
→ 教师模型做自然语言润色
→ 程序重新验证答案和证据
```

例如程序骨架：

```text
read(angle_2)
apply(alternate_interior_angle)
return(65)
```

转换后的文本：

```text
已知两条直线平行，目标角与 65° 角构成内错角，因此两角相等。
```

## 5.3 第一轮使用 LoRA 调试

首轮冻结全部视觉侧，包括主 merger、DeepStack merger，仅在 LLM 注入 LoRA。不能仅以“冻结 ViT”概括训练范围，也不能无路径限制地用 `all-linear`。

保存可训练参数全名、分组与数量，做单 batch 反向确认预期 LoRA 梯度非零、冻结参数无梯度。实际模块名以锁定版本的 `named_modules()` / `named_parameters()` 为准。[官方微调代码参考](https://github.com/QwenLM/Qwen3-VL/blob/main/qwen-vl-finetune/qwenvl/train/train_qwen.py)

训练设置可从以下范围开始：

|参数|LoRA 调试建议|
|---|--:|
|学习率|先 `5e-5`，短跑比较 `2e-5`–`1e-4`；解冻连接层时单独设更低学习率|
|Epoch|1|
|图文总长度|先按 4,096 token 校验，包含图像展开后的 token；超限报告/过滤|
|目标输出长度|先按 512 token 校验，根据截断率调整|
|LoRA|`r=16`、`alpha=32`、`dropout=0.05` 起步|
|micro batch|1，再用梯度累积达到有效 batch|
|精度|BF16|
|有效 batch size|64|
|梯度裁剪|1.0|
|验证频率|每 100–250 step|

不要第一次就训练三轮。

## 5.4 检查数据拼接是否正确

重点检查：

- 图像 token 是否真正进入模型；
- system/user prompt 是否正确 mask 为 `-100`，避免参与监督 loss；
- assistant 目标是否正确计算 loss；不能假定当前模板自动提供 assistant mask；
- padding 和视觉占位 token 是否排除监督，`pixel_values`/`image_grid_thw` 是否完整保留；
- 图片是否与问题对应；
- 长样本是否被错误截断；
- `<answer>` 是否经常被截掉。

随机抽取一个 batch，打印：

```text
sample_id
image_path
input text
target text
文本/视觉/图文总 token 长度
实际图片尺寸与 image_grid_thw
loss mask
可训练参数分组与梯度统计
```

## 5.5 观察训练指标

至少监控：

- train loss；
- validation loss；
- learning rate；
- gradient norm；
- token length；
- GPU 显存；
- step time；
- NaN；
- OOM。

## 5.6 SFT 评测

需要对比：

```text
B0：原始模型
B1：SFT 模型
```

同时评测：

- 内部分布内准确率；
- 模板源外准确率；
- 证据 F1；
- 输出解析成功率；
- image-drop test。

## 5.7 决定是否进行更重训练

只有 LoRA SFT 有明显正向信号后，才考虑：

- 显式解冻主 merger / DeepStack merger，分别记录学习率和参数范围；
- LLM 部分层全参数训练；
- LLM 全参数训练。

LoRA 为默认主线。预算允许再做视觉连接模块 + LLM 分层/全参数训练，先验证 DeepStack 梯度与训练/rollout 一致性；全参数训练不作为 MVP 强制条件。

## 阶段验收标准

至少满足：

- 输出解析成功率大于 95%；
- 训练前设定准确率退化容限（例如 1 个百分点作为候选，结合样本数与配对区间判断）；格式/证据达标，准确率未明显退化；
- 训练无持续 NaN；
- loss 能稳定下降；
- 没有明显训练集记忆而验证集下降；
- 图像移除后准确率明显下降；
- 保存了完整 checkpoint 和训练配置。

SFT 可优先提高格式和证据输出稳定性，并保持任务准确率。若 B0 已接近上限，不强制要求 SFT 再提高答案准确率；checkpoint 按事先规定的验证标准选择。

## 停止条件

出现以下情况时暂不进入 RL：

- SFT 准确率退化超过预设容限，或格式/证据未达标；
- 模型只学会输出标签，答案没有提升；
- text-only 与 image 输入表现接近；
- 大量答案被截断；
- 训练数据或答案验证器存在错误。

---

# 阶段 6：离线实现和验证奖励函数

## 阶段目标

在不训练模型的情况下，用人工构造的正确和错误回答验证奖励函数。

总奖励初始形式：

```text
R = 1.00 * R_answer
  + 0.30 * R_evidence
  + 0.20 * R_counterfactual
  + 0.05 * R_format
  - 0.10 * P_overlong
```

该式是完整方法的初始奖励，不是 B3 的奖励。各实验启用项以 10.1 的矩阵为准。

这些权重只能作为初始值，后续应在验证集上调整。

## 6.1 答案奖励

建议：

```text
完全正确：1.0
数值在容差内：1.0
错误：0.0
无法解析：0.0
```

数值题必须预先定义容差。

例如：

```python
abs(predicted - target) <= 1e-3
```

不能根据模型输出动态改变容差。

## 6.2 证据奖励

不要只判断证据列表格式是否合法。

需要计算：

```text
Evidence Precision
Evidence Recall
Evidence F1
```

推荐：

```python
evidence_reward = evidence_f1
```

并对列出过多对象增加约束：

```text
预测 3 个对象，3 个正确：高分
预测 20 个对象，3 个正确：低 Precision，得分下降
```

## 6.3 反事实奖励

建议按样本对计算。

### 相关干预

```text
原图答对 + 修改图答对：1.0
只答对一张：0.25
两张都错：0.0
```

### 无关干预

```text
两张答案相同且正确：1.0
答案变化：0.0
两张答案相同但都错误：不能给高奖励
```

## 6.4 格式奖励

格式奖励只负责可解析性：

```text
三个标签完整且顺序正确：1.0
部分合法：0.25–0.5
无法解析：0.0
```

权重必须低。

否则模型可能只学会输出：

```text
<evidence></evidence>
<analysis></analysis>
<answer></answer>
```

## 6.5 长度惩罚

只对超过阈值的部分惩罚。

例如：

```python
if token_length <= 512:
    penalty = 0
else:
    penalty = min((token_length - 512) / 256, 1.0)
```

不要对所有较长回答一律处罚。以当前 tokenizer 计算完整 completion；若输出上限 256、惩罚阈值 512，则此项不会触发，须如实记录。截断率单独统计，标签不完整的截断回答不能视作完整正确。

## 6.6 构造奖励单元测试

至少手工构造以下回答：

|回答类型|期望结果|
|---|---|
|答案正确、证据正确|最高分|
|答案正确、证据错误|中等分|
|答案错误、证据正确|低分|
|答案错误、证据错误|最低分|
|答案正确、列出全部对象|低于最小证据回答|
|格式正确但内容全错|低分|
|极长但正确|被轻微惩罚|
|无法解析|接近零分|

## 6.7 防止 Reward Hacking

重点测试：

- 是否可以列出所有对象骗取证据奖励；
- 是否可以利用对象编号规律；
- 是否可以重复输出同一个对象；
- 是否可以输出多个答案；
- 是否可以把正确答案藏在 analysis 中；
- 是否可以通过无限延长内容增加奖励；
- 是否可以不看图，仅根据模板猜答案。

原方案将奖励投机列为最大研究风险，要求随机化对象编号、限制证据数量并加入负对照测试。

## 6.8 将离线奖励接入 verl

已完成的 CPU 奖励以 [阶段六报告](../reports/stage6_reward_report.md) 和 `rewards/scoring.py` 为准。后续 `training/verl/reward_adapter.py` 只转换接口、提取 completion 与元数据，再调用现有评分逻辑；不复制一套答案、证据或长度规则。

- B3/B4/M1 可通过 verl 的自定义奖励入口接入。官方单样本回调形如 `compute_score(data_source, solution_str, ground_truth, extra_info)`；适配层需额外从 rollout 取得有效回答长度、结束原因和身份信息。字段未透传时补充框架扩展，不能猜测截断状态。[官方奖励接口](https://verl.readthedocs.io/en/latest/preparation/reward_function.html)
- `sample_id`、`counterfactual_group`、`variant`、`parent_sample_id`、`split`、`task_family` 和真值来自版本固定的 manifest。只解码有效 response，不包含 prompt、padding 或额外 EOS；token 长度与阶段六的正文口径核对。奖励只进入有效 response 的奖励位置，padding 和 prompt 不得受奖。
- B3 只返回答案优化分；格式、证据等可作为诊断输出。B4/M1/M2 按既有 `WEIGHTS` 启用项加权，逐项保存分数。KL 交给 verl 的训练配置处理，不能混入项目任务奖励后又重复扣减。
- M2 需要完整原图/变体回答，必须使用 8.4 的批级配对扩展。普通逐条回调或默认流式 reward loop 不具备跨样本配对保证，不能直接用其计算反事实奖励。[官方 reward loop](https://verl.readthedocs.io/en/latest/advance/reward_loop.html)
- 用阶段六受控回答和阶段五归档回答比较离线与适配后评分：解析结果、子奖励、总分、长度与截断标记逐条一致；重排、分片、重复或缺失变体的检查符合预期。此项是新增接入验收，不改写已完成的离线验收状态。

## 阶段验收标准

- 每个奖励函数均有独立单元测试；
- 人工正确回答明显高于错误回答；
- 列出所有对象不能获得高证据分；
- 无法解析输出不会导致程序崩溃；
- 奖励计算速度足够快；
- 同一输入重复计算得到相同结果；
- 每个子奖励可以单独记录。
- 进入在线 RL 前，verl 奖励适配回放与阶段六评分一致。

---

# 阶段 7：verl 接入与 Answer-only GRPO 基线

## 阶段目标

先证明最简单的在线强化学习能够稳定运行。

B3 严格只用 Answer Reward，格式只记录不奖励；B4 增加公共的格式/软长度项。所有方法使用相同生成长度上限和解析规则。

此阶段暂不加 Evidence / Counterfactual。

## 7.0 框架分工与接入顺序

首选 **verl + FSDP2 + vLLM + LLM LoRA**；FSDP 仅在锁定版本的兼容性验证需要时作为备选。GRPO 使用 verl 的 `algorithm.adv_estimator=grpo`，不配置独立 critic。官方 `main_ppo` 入口也可执行 GRPO，入口和 `ppo_*` 配置名不代表本实验改成 PPO。[官方 GRPO 说明](https://verl.readthedocs.io/en/latest/algo/grpo.html)

|能力|由 verl 复用|项目侧需要实现/验收|
|---|---|---|
|在线更新|actor/reference、GRPO 优势、policy loss、KL、分布式反向|冻结范围、LoRA 目标模块与梯度检查|
|rollout|vLLM 调度、多回答采样、actor 权重同步|图文对齐、回答身份、模板/processor 一致性|
|任务奖励|自定义奖励扩展入口|复用 `rewards/scoring.py`，保存子分与回放对照|
|反事实|复用生成和更新链路|完整组采样、跨分片汇总、配对分回写|
|课程/DAPO|DAPO recipe、可扩展数据加载链路|课程状态、组级采样、M2 配对和过滤顺序|
|运行管理|框架日志、checkpoint 保存/恢复|完整运行清单、预算统计、评测导出与项目状态恢复|

以 [官方 Qwen3-VL GRPO 示例](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_qwen3_vl_8b_fsdp.sh) 为起点，模型保持本项目 `Qwen/Qwen3-VL-4B-Instruct`。官方 8B 示例不代表 **4B + LLM-only LoRA + 当前环境** 已通过验收；LoRA 再对照 [官方 LoRA 文档](https://verl.readthedocs.io/en/latest/advance/ppo_lora.html)，逐项验证组合。若组合阻塞，先在 verl 内定位版本、模型或后端问题并记录；更换后端后重复验收，不默认另建训练框架。

实施顺序：

```text
锁定 verl 版本与 RL 环境
→ 导出并核验多模态数据
→ 奖励适配离线回放
→ 验收通过的 B1 权重加载与 reference 核对
→ 单卡 G=2 最小在线更新、权重同步、保存/恢复
→ G=4 Smoke Test
→ 本轮同步核验与保持 GRPO 不变的计算提速短测（7.2a）
→ 冻结共同训练配置与预算
→ B3 / B4 正式对照
```

目前可以准备数据和奖励适配；正式在线 RL 仍以阶段五 B1 验收通过为前提。

### 多模态数据适配

保留阶段三 JSONL 为真值来源，由计划新增的 `scripts/prepare_verl_data.py` 导出 train/validation Parquet；测试集继续封存。按锁定版本的数据接口构造以下字段：[官方数据准备](https://verl.readthedocs.io/en/latest/preparation/prepare_data.html)、[官方多模态数据示例](https://github.com/verl-project/verl/blob/main/examples/data_preprocess/geo3k.py)。

|字段|本项目约定|
|---|---|
|`data_source` / `ability`|数据版本、任务类别，用于奖励路由与统计|
|`prompt`|沿用 SFT/评测的图文消息和三段输出要求，使用同一聊天模板|
|`images`|按目标版本支持的图片结构保存；验收所有 worker 可读取且数量、顺序正确|
|`reward_model.ground_truth`|规则评分真值；仅奖励侧读取|
|`extra_info`|样本/反事实组/变体/父样本/切分/难度等元数据，以及评分所需真值或 manifest 索引|

答案、场景图、最小证据和 reasoning program 不进入模型 prompt。导出时核对样本数、组数、split、图片指纹与源 manifest；单样本超长或坏图时拒绝整个反事实组并保存原因。禁止随机重切分、单边删图或截断视觉 token。M2 所需的完整组在采样时保持完整，不能仅依赖 Parquet 行顺序。

### 配置与启动约定

计划新增 `configs/verl/`，分别保存 B3 smoke、B3、B4、M1、M2、课程和 DAPO 配置。以下是需显式锁定的字段映射，不是可直接运行的完整配置；具体键名以选定 commit 为准。[官方配置说明](https://verl.readthedocs.io/en/latest/examples/config.html)

|项目设置|verl 配置/约定|
|---|---|
|GRPO / 每题 G 条|`algorithm.adv_estimator=grpo` / `actor_rollout_ref.rollout.n`|
|训练/验证数据|`data.train_files` / `data.val_files`，仅使用对应切分|
|图文长度|`data.max_prompt_length` / `data.max_response_length`；核验展开后的视觉 token，总长度预算 4,096|
|训练/生成后端|`actor_rollout_ref.actor.strategy=fsdp2` / `actor_rollout_ref.rollout.name=vllm`|
|RL 起点|`actor_rollout_ref.model.path` 指向验收通过的 B1 导出权重|
|LoRA|按锁定版本配置 rank、alpha、目标模块及同步方式，限定 LLM 范围|
|KL|首轮使用 actor KL loss，关闭 reward 中 KL；系数、估计方式与 reference 身份显式归档|
|奖励|配置自定义奖励路径/名称及 B3/B4/M1/M2 方法；M2 另启用批级配对扩展|
|保存/恢复|配置保存频率、恢复策略和输出目录；保存完整解析配置与 overrides|

`scripts/run_verl.sh` 负责 Linux 环境检查和启动，B3/B4/M1 优先调用所选版本的官方训练入口。组内标准差归一化、loss 聚合、clipping、KL、温度和 batch 口径均显式保存；不因使用示例默认值而悄悄改变对照。

## 7.1 第一次 Smoke Test

建议配置：

|参数|Smoke Test|
|---|--:|
|数据量|100–500 题|
|每题生成数 G|先 2，再 4；有效生成 batch 满足框架的分组整除约束|
|最大 completion|256|
|temperature|0.8–1.0|
|optimizer step|20–100|
|模型更新方式|LoRA|
|ViT|冻结|
|训练框架/后端|verl，首选 FSDP2；单卡先跑通再扩卡|
|checkpoint|高频保存，并验证重载和续训|
|rollout 后端|verl 管理的 vLLM；Transformers 作为同输入推理核对工具|
|RL 学习率|单独于 SFT，先比较 `1e-6`–`5e-6` 的短跑|
|KL|显式记录 beta 和 reference 来源；启用 KL 时试跑调系数，不沿用未知默认值|

verl 官方 Qwen3-VL 示例与 vLLM 推理支持只是兼容起点，不能替代本项目多模态 GRPO 的小规模验收。[verl 多模态说明](https://verl.readthedocs.io/en/latest/examples/multi_modal_example.html)、[vLLM 支持表](https://docs.vllm.ai/en/latest/models/supported_models/)

额外验收：

- G 次展开后图像与文本对齐，processor 字段、padding、位置编码正确。
- reward 与 completion、原题 ID、反事实组 ID 一一对应；G 次展开、batch balancing、分片与恢复后身份仍正确。GRPO 分组 UID 按单题生成，反事实组 ID 另存，二者不能混用。
- 预期参数实际更新，保存/重载可复现，续训通过。
- 以同图、同模板、贪心设置核对 Transformers 与 verl/vLLM 生成和 token/logprob 差异，记录数值容差；验证 actor 更新后的 LoRA/全量权重实际同步到 rollout，不能只检查同步日志。
- 首选将验收通过的 SFT adapter 合并导出为 B1，核验与原 SFT 输出一致，再由 verl 在此基座上新建 RL LoRA；固定 reference 对应同一 B1。直接续接 SFT adapter 作为备选时，单独核验 reference。禁用 adapter 若回到原始 B0，并不等于固定 SFT reference。
- 解冻 merger/DeepStack 后，另验收 rollout 后端同步这些新增权重。
- 按实际 GPU 数分别核对 prompt batch、G 展开后的 trajectory batch、mini/micro batch 与张量并行整除关系；显存不足先减 micro batch、并发与图片预算，不能直接照搬官方多卡配置。
- 保存/恢复覆盖 optimizer、scheduler、随机状态、数据位置和步数；阶段 7/8 保存累计预算；仅在阶段 9 启用动态采样或课程扩展时增加对应的补采样、采样器与课程状态。评测用 HF/adapter 导出另行核验，不把导出权重当作完整续训 checkpoint。

第一目标不是提升准确率，而是确认：

```text
问题输入
→ 模型生成 G 条回答
→ 奖励计算
→ 组内优势
→ loss
→ 反向传播
→ 参数更新
```

## 7.2 检查组内优势

GRPO 中，如果一组四条回答全部得分相同：

```text
[0, 0, 0, 0]
```

或者：

```text
[1, 1, 1, 1]
```

这组样本几乎没有相对优势信号。

必须记录：

- 全部答对组比例；
- 全部答错组比例；
- 奖励存在差异的组比例；
- 零标准差组比例。

## 7.2a GRPO 计算提速与学习信号检查（2026-11-20 最终修订）

本节替代此前 GRPO/GRPO＋动态采样双分支短测。阶段 7/8 不启用同分组过滤、补采样、非对称 clipping 或课程加权；保留既有 GRPO、KL、奖励和候选采样规则。

**实测依据。** smoke4 100 步中，400 个问题组有 287 组全对、21 组全错、92 组有对有错。77% 的组没有答案奖励优势，但 KL 等仍可能影响更新。11 轮验证及最终权重恢复回放均为 17/24。普通一步生成约 44 秒，old/ref logprob 与 actor 更新合计约 1503 秒。23% 仅描述本轮答案奖励，不外推到完整池或阶段 8 的组合奖励。

**下一步顺序。** 已完成的恢复回放不重复执行。先准备隔离提速短测，固定同一 B1、G=4、训练样本、种子、学习率、温度、KL、clipping、padding 和奖励；分别将 old/ref logprob micro batch 从 1 改为 2，其他参数保持一致。先以 2～3 步验证显存、整步耗时和数值稳定性；需要时再独立测试 actor micro batch，不一次改变多个因素。100 步 smoke4 是历史计时参照，不能替代相同样本条件下的短测比较。先预览真实命令及预算，由用户手动启动。

提速验收需报告整步及各段耗时、峰值显存、有效生成量、梯度和策略统计，保留样本身份、模型/代码绑定与独立输出。改变 micro batch 可能引入数值差异，不能只看运行速度。采用的配置必须在 B3/B4/M1/M2 间一致。

新训练还需收集更新后 actor 权重 → rollout 加载 → 实际请求的同期证据。已有验证专用 hook 禁止训练更新，不能直接挂到训练；未验收的实验草稿也不能当成可用入口。原相对数值判据保留，恢复回放与历史训练的证据范围分别记录。

**控制成本。** 不要求重跑完整 smoke4，不必跑 GRPO/DS 或 DAPO 算法对照。正式首轮规模见 7.6；若完整池仍长期同分且验证无收益，先分析数据难度、奖励方差、更新幅度与同步，不默认增加训练步数。需要改变算法时另启阶段 9 扩展，不能悄悄混入主表。

## 7.3 逐步增加规模

```text
已完成 smoke2/smoke4 与恢复回放
→ GRPO 计算提速短测、新更新同步检查
→ 冻结统一配置
→ B3/B4 有限预算首轮
→ 阶段 8：M1/M2，独立从 B1 初始化
→ 阶段 10：奖励消融、源外评测和统计
→ 阶段 9：仅在另行安排扩展时运行
```

不要直接增加 G、生成长度或可训练参数规模。保持每题 G=4，计算提速与奖励对照分开进行。

## 7.4 必须监控的指标

每 10–25 个 optimizer step 记录：

- 总奖励；
- Answer Reward；
- Format Reward（B3 只记录，不参与优化）；
- KL；
- policy entropy；
- completion 长度；
- 全对组比例；
- 全错组比例；
- 有区分度组比例；
- 无效格式比例；
- gradient norm；
- rollout 吞吐；
- rollout / actor / reward / 权重同步分项耗时；
- 累计生成 token（含重试、额外配对与过滤丢弃）、输入文本/视觉 token；
- GPU 显存；
- NaN 和 OOM。

## 7.5 常见故障

### 故障一：奖励不变化

可能原因：

- 奖励解析错误；
- 模型输出全部无法解析；
- 数据过难；
- 数据过简单；
- G 太小；
- 模型 checkpoint 未更新。

### 故障二：KL 快速爆炸

处理顺序：

1. 降低学习率；

2. 增加 KL 系数；

3. 检查 reference model；

4. 检查权重同步；

5. 减少单次更新强度。

### 故障三：输出越来越长

处理：

- 降低最大 completion；
- 加入软长度惩罚；
- 检查答案奖励是否意外偏爱长输出；
- 检查截断回答是否仍能得高分。

### 故障四：全部答错

处理：

- 增加简单题；
- 提高 SFT 质量；
- 减少难度 4–5 的比例；
- 不要立即更换更大模型。

## 7.6 B3/B4 正式对照与续训决策

实验名称：

```text
B3 = Answer-only GRPO
```

B3 从验收通过的 B1 初始化。B0/B1 使用相同评测集；各 RL 方法使用相同初始 B1、训练候选池和 rollout 预算。SFT 成本与 RL 新增成本分别报告，不要求无 rollout 的 SFT 消耗相同生成 token。

随后在相同 verl 配置与初始化下运行 B4，仅切换到公共格式/长度奖励。B3/B4/M1/M2 均从同一个 B1 独立启动，不依次续训；分别归档 `verl` commit、环境锁、解析配置、数据指纹、reference、训练 checkpoint 和评测导出物。

**首轮预算（2026-11-21）**　B3、B4 各 500 步。两组独立加载同一 B1 与同一份冻结的初始 RL LoRA，使用相同的 7200 条训练候选池、种子、训练端线性 patch 投影和优化配置，只切换奖励函数。每步 4 个 prompt、每题 4 个回答，每支 500 步累计 2000 个题组、8000 个回答。逐步记录组内奖励有差异的题数，结果中核对两支实际抽到的题目。

**评估与决策**　在第 0、100、250、500 步用同一 600 题验证，比较逐题得失、格式、最终任务奖励同分率、梯度、熵及实际 GPU 小时。逐步记录生成 token、输入文本/视觉 token，结合日志单列重试开销。固定步数首轮单列实际生成预算。阶段 8/10 的正式效果主对比按 8.7 的共同生成预算执行，该入口需另行验收。

两支各在第 500 步结束。结合四个验证点、累计有差异的题组数与实际成本解释结果。若结果持平且组内长期同分，在阶段 8 继续诊断增加证据及反事实奖励后，组内分数能否拉开。

## 阶段验收标准

- 奖励能够总体上升；
- 无持续 KL 爆炸；
- 无明显长度塌缩；
- 无持续 NaN；
- checkpoint 可恢复；
- 训练中存在足够比例的非零优势组；
- 至少一个验证指标优于 SFT，或得到可解释的负结果。
- verl 数据/奖励适配验收通过，LLM LoRA 范围、reference 与 vLLM 权重同步均有实测记录。

---

# 阶段 8：基于 verl 的 Evidence 与 Counterfactual GRPO

该阶段是项目的核心研究阶段。

**当前衔接：** B4 → M1 → M2 统一使用 GRPO，只逐项增加奖励；每组从同一 B1 独立初始化，不开启 DAPO 过滤、补采样或课程加权。M1 的证据奖励、M2 的反事实奖励可能增加组内差异，但需要实测，不能假定有效组比例仍为 23% 或必然升高。

M2 仍需完整反事实组采样与配对。采样单位改变时，为 B4/M1 提供同样完整组采样的匹配对照，保持题内 GRPO UID 与反事实组 ID 分离。不能将采样结构变化的收益全部归因于反事实奖励。

## 8.1 先运行 M1：答案加证据奖励

配置：

```text
M1 = B4 的公共奖励 + Evidence Reward
公共奖励 = Answer + 低权重 Format - Overlong Penalty
```

不要同时加入 Counterfactual 和 Curriculum。

M1 复用阶段 7 的 verl 启动入口、后端、训练配置与 B1，只将奖励方法由 B4 切换为 M1；证据评分继续调用阶段六实现。先通过适配回放与短跑，再扩大规模。

### 需要回答的问题

- Evidence F1 是否提高？

- 准确率是否下降？

- 模型是否开始列出所有对象？

- image-drop 后性能是否下降更多？

- 证据奖励是否真正影响视觉依赖？

### 必须观察

```text
答案正确率
证据 Precision
证据 Recall
证据 F1
平均预测证据数
列出全部对象比例
```

## 8.2 证据奖励的阶段门

只有在以下任一情况出现时才继续：

- Evidence F1 明显提高，准确率没有严重下降；
- 视觉依赖指标提高；
- 找到明确、可复现的 reward hacking 机制。

如果证据奖励完全没有信号，先检查：

1. 证据对象真值是否正确；

2. 对象 ID 是否能被模型从图像中识别；

3. 奖励权重是否太低；

4. 模型输出是否经常被截断；

5. 最小证据集合是否定义过于严格；

6. 任务是否根本不需要显式证据。

## 8.3 再运行 M2：增加反事实奖励

配置：

```text
M2 = M1 + Counterfactual Reward
```

## 8.4 反事实样本如何进入 rollout

推荐做法：

```text
同一个 counterfactual_group 的样本成对进入采样系统
```

例如：

```text
原图 sample_a
相关修改图 sample_b
无关修改图 sample_c
```

在 verl 中通过 `training/verl/pair_reward.py` 和组级 batch sampler 扩展实现，顺序如下：

1. 按 `counterfactual_group` 采入完整原图/变体组，同次评分批内按组无放回采样，每张图仍作为独立 prompt 生成 G 条回答。G 次展开时显式分配 `rollout_index`，保留 `sample_id`、`variant`、GRPO 单题 UID 与本次 rollout 批次身份，不能在重排后靠行号猜配对。
2. 生成完成后、计算 advantage 前，在控制端汇总本批有效 completions。跨 rank/worker/数据分片按身份聚合，检查完整性与唯一性，再调用 `score_rollouts(..., method="M2")`。默认 reward loop 可按样本流式评分并切分 batch，M2 需关闭逐条提前结算，使用具备批级屏障的扩展；不能假设注册一个普通 reward callback 就能看到伙伴回答。
3. 以 `(counterfactual_group, variant, rollout_index)` 配对同次策略生成的原图与变体，将总分和子分按稳定身份回写到 verl 原 completion 顺序，再交回框架计算每题优势与更新。标量任务奖励只写入有效 response 的奖励位置；不将配对分均摊到 padding 或重复附加。
4. 缺失、重复、跨 split 或题干/父样本错配时中止当前批并记录；如需重试，整组使用同一策略版本重生成并计入预算，不能以默认零分或历史伙伴回答补齐。先用 G=2、少量完整组验证单卡，再测试重排和多 rank。

需要显式配对，不能只保证同 batch；完整配对与最终奖励回写必须发生在动态过滤、组内优势计算和优化 minibatch 切分之前。若框架调度提前切分，扩展需先聚合完整组再评分。

各图仍以本题 G 条完成结果计算 GRPO 优势，不能将答案不同的原图/变体混作一题。检查配对奖励组内方差；若所有 completion 得到相同配对分，该项会被组内中心化抵消。额外反事实生成计入预算。

## 8.5 奖励计算注意事项

反事实奖励不能只根据模型输出是否一致。

错误情况：

```text
原图答案错
修改图答案也错
两者相同
```

这不应该获得高一致性奖励。

必须先检查单样本答案正确，再计算成对奖励。

## 8.6 奖励权重调试顺序

不要进行大规模网格搜索。

建议：

```text
固定 Answer = 1.0
先调 Evidence：0.1、0.3、0.5
再调 Counterfactual：0.1、0.2、0.3
```

每轮只用小规模数据和短训练。

重点不是找到验证集最高点，而是确认：

- 权重变化符合预期；
- 某个子奖励没有完全支配总奖励；
- 模型没有通过格式投机。

## 8.7 固定算力比较

比较 B3、B4、M1、M2 时，固定初始 B1、训练候选池、可训练范围、G、图像预算、解码与评测配置。

主对比以总生成 token 预算停止，包含反事实、重试与动态过滤丢弃的生成。输出长度变化时，无法同时强求相同 token 与相同 optimizer step，实际 step 如实记录。固定 step 的辅助实验单独报告 token 差异。

输入文本、视觉 token 与 GPU 小时另外报告；相同生成 token 预算不等于严格相同计算成本。

在 verl 控制端累计每轮实际生成 token，并随 checkpoint 保存；达到预算后停止继续 rollout。若只能在整批边界停止，记录实际超出量并统一各方法的停止规则，不能只按被优化的 token 计费。

## 阶段验收标准

M1 或 M2 至少满足一项：

- Evidence F1 稳定提升；
- Pair Accuracy 稳定提升；
- Relevant Sensitivity 提升；
- Irrelevant Invariance 提升；
- image-drop 性能下降幅度增大；
- 在相同准确率下减少 rollout token；
- 揭示并复现一种奖励投机机制。

工程验收还需满足：M1 与离线评分一致，M2 在重排/分片后配对与回写正确，错误配对显式失败，新增配对奖励在题内 G 条回答间存在可用差异；不能用研究指标提升替代这些检查。

---

# 阶段 9（可选扩展）：verl DAPO 与动态课程采样

## 阶段目标

本阶段不属于必跑主线，不阻塞阶段 10。阶段 7/8 保持 GRPO；只有另行安排算法或课程扩展时才执行本节，并重新分配算力预算。DAPO 的生成后同分组过滤/补采样与课程采样的生成前历史难度加权是两个独立变量，分别消融。

先测新模型 pass rate，可优先采样组内通过率约 0.2–0.8 的训练题，降低全对/全错题概率；验证和测试集不进入动态难度状态更新。

## 9.1 建立题目难度状态表

为每个样本保存：

```json
{
  "sample_id": "geo_000123",
  "recent_pass_rate": 0.375,
  "recent_reward_mean": 0.42,
  "recent_reward_std": 0.18,
  "times_sampled": 8,
  "difficulty": 3,
  "sampling_weight": 1.5
}
```

## 9.2 更新通过率

例如使用最近若干次 rollout：

```python
pass_rate = correct_rollouts / total_rollouts
```

也可以使用指数移动平均，避免剧烈波动。

在 `training/verl/curriculum_sampler.py` 中维护状态，通过锁定版本支持的 sampler/dataloader 扩展接入 verl；按完整反事实组采样，组内各图的统计可分别保存、组采样权重统一定义。仅用训练 rollout 的答案正确性更新 pass rate，不用总奖励代替答对率；保留全部生成结果统计，避免 DAPO 过滤后产生选择偏差。课程状态、采样 RNG、数据游标和预算随 checkpoint 保存/恢复，验证与测试不更新状态。

## 9.3 定义采样权重

简单第一版：

```text
通过率 0.2–0.8：权重 1.0
通过率低于 0.1：权重 0.3
通过率高于 0.9：权重 0.2
其他：权重 0.6
```

必须设置最低采样概率，避免某些任务永久消失。

## 9.4 区分“过难”和“数据错误”

长期全错的问题可能是：

- 真正过难；
- 图片无法识别；
- 答案验证器错误；
- 问题与图像不一致；
- 任务模板有歧义。

将长期全错样本写入：

```text
reports/hard_or_broken_samples.jsonl
```

人工抽查。

## 9.5 DAPO 对照

建立：

```text
M2-C = M2 + Difficulty Curriculum
M2-D = M2 + DAPO
M3   = M2 + Difficulty Curriculum + DAPO
```

上式仅为可选扩展矩阵。主线 M2 保持 GRPO；课程与 DAPO 各自独立加开关，从同一 B1 初始化并匹配预算。未执行扩展时不声称算法或课程收益。

对比时至少报告：

- 准确率；
- Evidence F1；
- Pair Accuracy；
- 零优势组比例；
- 平均 completion 长度；
- rollout token；
- GPU 小时；
- 相同 token 预算下的收益。

课程策略通过项目 sampler 接入，DAPO 复用 verl recipe，分别记录配置与效果。只设某个 loss_type 或只过滤全对组，不足以称为完整 DAPO；说明 clipping、loss 归一化、动态过滤和长度处理实际采用哪些部分，按复现范围命名。预算有限先做 M2-C，将 M2-D/M3 延后。

### verl 中的实施边界

优先复用锁定版本的 [官方 DAPO recipe](https://verl.readthedocs.io/en/latest/algo/dapo.html)，在已通过的 Qwen3-VL 多模态链路上适配；不另写 DAPO loss 和分布式训练循环。官方 recipe 的文本模型结果不能直接视为本项目多模态 LoRA 组合已兼容。

- **M2-C：** 保持 M2 的 GRPO 更新配置，只启用项目课程 sampler，明确采样权重与最低概率。
- **M2-D：** 保持均匀组采样，按 recipe 接入非对称 clipping、token-level loss、组过滤/补采样和长度处理；逐项归档启用状态、阈值与 KL 设置，不隐式继承会改变实验含义的默认值。
- **M3：** 在已验收的 M2-D 上启用同一课程 sampler；正式对照仍从共同 B1 初始化。

官方动态采样按指定 metric 过滤零方差 prompt 组并补采样。必须明确按答案 `acc` 还是最终任务奖励过滤；二者在 M2 下不等价。M2 先完成配对评分，再判断过滤；为了保留完整反事实组，项目采用整组保留/丢弃与整组补采样，公开具体规则。这是本项目的组约束 DAPO 适配，需与官方逐 prompt 过滤口径区分。

过滤丢弃、补采样和失败重试均计入总生成 token，设置补采样轮数及预算上限，达到上限时保存状态并停止，避免无有效组时无限生成。框架内置 overlong shaping 与阶段六 `P_overlong` 只能选择一种生效路径；若采用 recipe 的长度规则，需单独标明与原 M2 的差异并保持对应对照一致，不能重复惩罚或沿用不匹配的长度阈值。

## 9.6 判断课程采样是否有效

不能只看最终准确率。

还要看：

```text
有区分度组比例是否提高
每个 optimizer step 的有效奖励信号是否增加
达到相同验证准确率所需 token 是否减少
训练是否更稳定
```

## 阶段验收标准

动态采样至少满足一项：

- 零优势组比例下降；
- 单位 rollout token 的收益提高；
- 训练波动减小；
- 更快达到相同准确率；
- 对难度分布变化具有可解释影响。

---

# 阶段 10：消融实验和正式评测

## 10.1 最低实验矩阵

同一表内使用同一个 Qwen3-VL-4B-Instruct 基础 revision。

|编号|方法/奖励|
|---|---|
|B0|原始模型，无更新|
|B1|SFT，统一三段输出|
|B2|DPO，可选，另行构建偏好对|
|B3|严格 Answer-only GRPO，仅答案奖励|
|B4|公共奖励 GRPO：Answer + 低权重 Format - Overlong Penalty|
|M1|B4 + Evidence|
|M2|M1 + Counterfactual|
|M2-C|M2 + Curriculum|
|M2-D|M2 + DAPO|
|M3|M2 + Curriculum + DAPO|

B4/M1/M2 使用完全相同的格式与软长度项；若长度权重设零，三者统一为零。因此 B4 → M1 只增加 Evidence，M1 → M2 只增加 Counterfactual。

核心研究至少完成 B0、B1、B3、B4、M1、M2，其中 B3/B4/M1/M2 统一使用 GRPO；MVP 可先到 M1。阶段 8 后直接执行本阶段。B2、M2-C、M2-D、M3 均为可选扩展，不因省略阶段 9 而判定主线未完成。保留历史 smoke 结果，不将其替代正式效果对照。

2B 调试、8B 扩展分别重建 B0/B1 和结果表，不能把模型规模差异归因于奖励。

## 10.2 核心消融

优先级从高到低：

1. 去掉 Evidence Reward；

2. 去掉 Counterfactual Reward；

3. 正确证据对比随机证据奖励；

4. 正常图像对比 image-drop；

5. LoRA 对比更充分参数更新；

6. ViT 冻结对比解冻最后两层；

7. 课程与 GRPO/DAPO 算法对照仅在启用阶段 9 扩展后增加；

8. 所有主线奖励对照固定 GRPO。

## 10.3 外部评测

原方案建议覆盖：

- MathVista；
- We-Math；
- MathReal；
- MathSight。

这些是原计划候选；接入前确认官方来源、split、许可、评分脚本和任务范围。先完成内部评测与一个可复现的外部评测，再扩展其他项目；未核实的适配不得写成已完成。

外部评测注意：

- 不要使用外部测试集调奖励权重；
- 不要反复查看测试结果后修改模型；
- 保持统一 prompt；
- 记录无法解析样本；
- 明确报告适配失败和数据格式问题。

## 10.4 多随机种子

最低要求：

```text
B3、B4、M2 至少两个随机种子；报告 M3 主要结论时，M3 同样至少两个种子
```

理想要求：

```text
最关键对比运行三个随机种子
```

## 10.5 Bootstrap 置信区间

对于同一测试样本上的两个模型，使用配对 bootstrap。同一原题的反事实变体有相关性，应以原始问题/反事实组为重采样单位，不能把同组图片当作独立样本。

基本流程：

```text
从测试样本中有放回抽样
→ 分别计算模型 A 和模型 B 的指标
→ 计算差值
→ 重复 1,000–10,000 次
→ 报告 95% 置信区间
```

不要只报告：

```text
准确率提升 1.2%
```

应报告：

```text
提升 1.2 个百分点，95% CI 为 [-0.3, 2.7]
```

若区间跨过 0，不能声称结果显著。

## 10.6 防伪评测

### Image-drop test

将图像替换为：

- 纯色图；
- 随机噪声图；
- 其他样本的图片。

观察性能下降。

### Counterfactual pair test

必须同时答对原图和修改图。

### 证据负对照

将正确证据换为：

- 随机对象 ID；
- 无关对象；
- 错误区域。

若后续答案生成实际消费显式证据，可替换证据再测；若证据和答案一次生成，事后改写列表不会改变既有答案，不能用于因果检验。此时结合图片干预和谨慎构造的区域扰动，说明遮挡可能破坏数字/ID。

Evidence F1 反映显式证据匹配，不能单独证明内部推理忠实性。image-drop 降幅结合正常图准确率、类别先验与成对测试解释。

## 10.7 正式成功标准

原方案给出的成功层级可以执行化为：

### 最低成功

- SFT 和 GRPO 全流程跑通；
- 训练稳定；
- checkpoint 可以复现；
- 评测和日志完整。

### 合格项目

- M2 或 M3 在至少两个源外测试上优于 SFT、B3 和公共奖励对照 B4；
- 有置信区间；
- 有关键消融。

### 强项目

满足以下之一：

- 源外准确率提升约 2–4 个百分点；
- 相同准确率下降低至少 20% rollout token；
- Evidence F1 和 Pair Accuracy 同时提高。

### 研究亮点

- 准确率、证据忠实性和反事实一致性同时改善；
- 或系统发现一种 reward hacking；
- 或发现准确率与忠实性之间的稳定冲突。

---

# 阶段 11：项目交付和面试包装

## 11.1 代码交付

必须包含：

- 数据生成器；
- 图像渲染器；
- 答案执行器；
- 证据验证器；
- 反事实生成器；
- SFT 训练脚本；
- verl GRPO 配置、启动脚本与环境锁；DAPO 仅在执行阶段 9 时交付；
- verl 数据导出、奖励适配和批级反事实扩展；
- 奖励函数；
- 课程采样器（仅在执行阶段 9 扩展时交付）；
- 评测脚本；
- 单元测试。

## 11.2 数据交付

不要只上传 PNG。

需要交付：

```text
场景图
生成配置
随机种子
训练/验证/测试 manifest
反事实组信息
答案程序
证据真值
数据卡
```

## 11.3 模型交付

至少保存：

```text
SFT checkpoint
Answer-only GRPO checkpoint
完整方法 checkpoint
```

同时保存基础 revision、adapter 配置、训练参数清单、processor/tokenizer 和聊天模板。额外训练的 merger/DeepStack 权重必须保存；干净进程重载复评，不能只交付 LLM adapter。

## 11.4 实验交付

最终主表建议包含：

|方法|内部准确率|模板源外|样式源外|Evidence F1|Pair Accuracy|GPU 小时|
|---|--:|--:|--:|--:|--:|--:|

主图建议包括：

1. 准确率随训练 step 变化；

2. Evidence F1 随训练 step 变化；

3. 零优势组比例；

4. completion 长度；

5. 准确率—忠实性关系；

6. rollout token—性能关系；

7. 各难度准确率；

8. Reward hacking 案例。

## 11.5 技术报告

建议 8–12 页，结构如下：

```text
1. 摘要
2. 研究问题
3. 相关方法
4. 数据生成与反事实设计
5. 模型和训练方法
6. 奖励函数
7. 实验设置
8. 主结果
9. 消融实验
10. 失败案例
11. 算力与成本
12. 局限性
13. 结论
```

## 11.6 面试材料

准备三个版本。

### 90 秒版本

回答：

- 做了什么；
- 为什么做；
- 核心方法；
- 主要结果；
- 最大困难。

### 5 分钟版本

加入：

- 数据生成；
- SFT 与 GRPO；
- 奖励设计；
- 对照实验；
- reward hacking。

### 深度追问版本

必须能够解释：

- 为什么选择 GRPO 而不是 PPO；
- 为什么 DPO 不能替代在线 RL；
- 什么情况下组内优势失效；
- 为什么全对组和全错组没有训练信号；
- Evidence Precision 为什么重要；
- 为什么不能只奖励格式；
- 如何证明模型使用图像；
- 为什么测试集不能随机切分；
- ViT、主 merger、DeepStack merger 和 LLM 如何冻结、核验梯度及保存/重载；
- 如何控制不同方法使用相同算力。

原方案要求最终交付代码、数据、配置、权重、实验记录、评测、成本、技术报告和面试材料。

---

# 五、十周执行日历

继续当前仓库时，先预留约 2–4 个工作日做迁移复验：模型/processor → 10 图 B0 → 小批 SFT 保存/重载 → G=2 rollout。已有阶段 2–3 CPU 成果先复核，无需从零重写。实际耗时以兼容闸门为准。

## 第 1 周：环境和最小链路

### 第 1 天

- 创建仓库；
- 创建 Python 环境；
- 安装依赖；
- 锁定环境；
- 创建目录。

### 第 2 天

- 下载并加载模型；
- 跑通文本推理；
- 跑通单张图片推理。

### 第 3 天

- 准备 10 张人工图；
- 建立统一 prompt；
- 保存输出。

### 第 4 天

- 编写输出解析器；
- 测试非法格式；
- 建立 JSONL 结果。

### 第 5 天

- 跑通一次最小 SFT；
- 跑通一次最小 rollout；
- 记录显存和速度。

本周闸门：

```text
单 GPU 可以前向、反向、生成和保存 checkpoint
```

## 第 2 周：数据引擎原型

### 第 1–2 天

- 完成场景图；
- 完成数量统计任务；
- 完成答案执行器。

### 第 3 天

- 完成空间关系任务；
- 完成渲染器。

### 第 4 天

- 完成简单角度任务；
- 完成证据提取。

### 第 5 天

- 完成反事实生成；
- 编写单元测试；
- 生成 100 条数据。

本周闸门：

```text
100 条样本全部可验证
```

## 第 3 周：数据扩展

- 扩展到 2,000 条；
- 增加难度等级；
- 加入渲染随机化；
- 建立模板源外切分；
- 建立 text-only 检查；
- 输出数据质量报告。

本周闸门：

```text
2,000 条数据验证准确率 100%，无明显泄漏
```

## 第 4 周：评测和 SFT

- 固定测试集；
- 运行 B0；
- 构建 5,000–10,000 条 SFT 数据；
- 运行 LoRA SFT；
- 对比 B0 和 B1；
- 分析错误。

本周闸门：

```text
SFT 格式/证据达标，准确率未超过预设退化容限，checkpoint 可重载
```

## 第 5 周：奖励函数和 Answer-only GRPO

- 完成五类奖励；
- 完成奖励单元测试；
- 锁定 verl 环境，将 JSONL 导出多模态 Parquet，完成奖励适配回放；
- 在阶段五验收通过后，运行 verl G=2 → G=4 Smoke Test，验证 LoRA/reference、vLLM 同步与断点恢复；
- 修复 KL、OOM 和格式问题；
- 按 7.6 执行 B3/B4 各 500 步 GRPO 对照，归档四个验证点的评测与实际训练预算。

本周闸门：

```text
奖励上升，无持续 KL 爆炸和长度塌缩
```

## 第 6 周：Evidence 和 Counterfactual

- 按阶段 7 的 GRPO 配置运行 M1；
- 检查证据投机；
- 调整 Evidence Reward；
- 完成 verl 批级反事实配对、跨分片汇总与奖励回写验收；
- 验收完整反事实组采样、配对与回写，以匹配对照运行 GRPO M2；
- 执行 pair test。

本周闸门：

```text
证据或反事实指标出现可复现提升
```

## 第 7 周：阶段 8 复核与阶段 10 准备

- 完成 M1/M2 奖励回放与配对验收；
- 检查全对、全错、总奖励同分比例及训练成本；
- 准备证据/反事实奖励消融、负对照和多种子复核；
- 核对评测集封存与统一预算。

本周不安排必跑的 DAPO 或课程训练；阶段 9 仅在主线完成后或有独立预算时扩展。

## 第 8 周：消融实验

至少完成：

- 去掉 Evidence；
- 去掉 Counterfactual；
- 正确证据与随机证据奖励对照；
- LoRA 与更充分参数更新；
- image-drop。

本周闸门：

```text
至少四项关键消融完成
```

## 第 9 周：正式评测

- 内部源外评测；
- 外部 benchmark；
- 多随机种子；
- bootstrap；
- 计算 GPU 成本；
- 整理失败案例。

本周闸门：

```text
主表、置信区间和成本数据齐全
```

## 第 10 周：交付

- 清理代码；
- 编写 README；
- 编写数据卡和模型卡；
- 编写技术报告；
- 制作主图；
- 准备 PPT；
- 在干净环境中复现主结果。

十周为目标周期，按闸门推进；预算或兼容性不足时，优先核心对照与失败分析，将 DPO、DAPO、8B 和全参数扩展顺延。

---

# 六、算力使用顺序

## 第一档：本地 CPU 数据调试与云端单 GPU 验证

本地 CPU 做数据、解析和奖励；模型任务使用显存足够的 Linux GPU。4B 无法验证时可另用 2B 调试，正式 4B 仍需重新验收。

只完成：

- 数据生成；
- 模型推理；
- 输出解析；
- SFT 小批次；
- 奖励函数；
- 20–100 step GRPO。

## 第二档：以 2×A100-80G 为候选的 MVP

完成：

- LoRA SFT；
- Answer-only GRPO；
- Evidence GRPO；
- 内部反事实测试。

## 第三档：以 4×A100-80G 为候选的主实验

完成：

- 核心 B3、B4、M1、M2，预算允许再做 M2-C、M2-D、M3；
- 更充分的参数更新；
- 主要消融；
- 外部评测；
- 多随机种子。

上述卡数为候选方案，不能保证显存/吞吐。实测 SFT/RL 峰值显存、step/s、端到端生成 token/s、同步开销与 reference 放置后决定卡数。

原 310–510 A100-80G GPU 小时仅为旧模型历史估计，迁移后不再用作预算依据，不按参数量机械换算。改按短跑测量：

```text
单实验墙钟小时 ≈ 目标生成 token / 实测端到端有效生成 token 每秒 / 3600
总 GPU 小时 = 各训练/rollout 进程占用 GPU 数 × 各自运行小时之和
项目预算 = SFT + 全部 RL 对照 + 评测 + 多种子 + 失败重跑
```

有效吞吐包含奖励、优化、同步和等待；SFT、独立评测另计。失败、存储和资源闲置分别预留并记账。

## 每次租用 GPU 前的检查表

```text
[ ] 数据已经上传
[ ] 环境镜像已经测试
[ ] 配置文件已经检查
[ ] checkpoint 路径正确
[ ] 日志系统正常
[ ] 自动保存正常
[ ] 断点恢复已经测试
[ ] 最大 step 已设置
[ ] 最大预算已设置
[ ] 自动关机脚本已设置
```

---

# 七、最常见的失败及处理顺序

## 1. SFT 不提升

按顺序检查：

1. 标签 mask；

2. 图片和文本是否对应；

3. 答案是否被截断；

4. 数据答案是否正确；

5. 学习率；

6. 数据质量；

7. 训练参数范围。

不要首先增加模型规模。

## 2. GRPO 没有学习信号

按顺序处理：

1. 查看组内奖励是否完全相同；

2. 增加适中难度样本；

3. 提高 SFT 冷启动质量；

4. 检查奖励解析；

5. 增加 G；

6. 若仍无学习信号，记录诊断结果；动态采样仅作为阶段 9 的可选扩展另行对照，不混入阶段 7/8 主线。

## 3. 模型只学格式

检查：

- Format Reward 是否过高；
- 正确答案奖励是否太稀疏；
- 不合法格式是否直接导致其他奖励全部为零；
- 模型是否能在短输出中偶然获得高分。

## 4. 模型列出所有证据

处理：

- 使用 Precision；
- 限制最大证据数量；
- 对重复对象去重；
- 随机化对象 ID；
- 加入证据负对照；
- 对超出合理证据数量进行惩罚。

## 5. 训练 OOM

先定位训练、rollout、reference 或保存阶段，再依次处理：

1. 降低对应 micro batch、并发或 KV cache 预算；
2. 检查 processor 是否启用过大默认图片预算，在数字/ID 可读前提下降低视觉 token 上限；
3. 降低 completion 上限并复核截断率；
4. G 从 8 降至 4，各对照同步修改；
5. 开启 gradient checkpointing，训练时关闭与之冲突的 cache；
6. 冻结全部视觉侧，仅训练 LLM LoRA；
7. 验证后启用 ZeRO-3/FSDP；
8. 将 rollout 与训练分开。

禁止任意截断图文序列以规避 OOM，避免视觉占位 token 与张量不匹配。

## 6. 合成数据上升，外部测试不升

处理：

- 增加样式随机化；
- 增加真实噪声；
- 扩展模板源外；
- 检查是否记忆对象布局；
- 增加真实场景验证；
- 降低对固定格式的依赖；
- 将结论限定为合成场景，不夸大泛化。

---

# 八、第一周结束时应当拥有的成果

第一周结束时，仓库中至少应存在：

```text
README.md
requirements-lock.txt
configs/inference/base.yaml
scripts/run_inference.py
evaluation/parse_output.py
datasets/manual_10/
results/base_model_10.jsonl
tests/test_parser.py
reports/week1_summary.md
```

`week1_summary.md` 至少回答：

```text
模型是否正常加载？
单张图推理需要多少显存？
平均生成速度是多少？
输出格式有哪些问题？
是否能运行反向传播？
最小 rollout 是否跑通？
当前最大的工程风险是什么？
```

---

# 九、项目全过程检查清单

## 数据

```text
[ ] 答案由程序生成
[ ] 证据由场景图生成
[ ] 相关反事实会改变答案
[ ] 无关反事实不改变答案
[ ] 固定随机种子可复现
[ ] 没有模板族泄漏
[ ] 没有明显文本泄漏
[ ] 答案类别不过度失衡
```

## SFT

```text
[ ] 输出解析成功率超过 95%
[ ] SFT 格式/证据达标，准确率未超过预设退化容限
[ ] 图像移除后性能下降
[ ] 训练无持续 NaN
[ ] checkpoint 可以恢复
```

## 奖励

```text
[ ] 正确答案获得高分
[ ] 错误答案不能靠格式获得高分
[ ] 列出全部对象不能获得高证据分
[ ] 反事实奖励要求答案先正确
[ ] 长度惩罚是软惩罚
```

## GRPO/DAPO

```text
[ ] verl commit、RL 环境和完整解析配置已锁定
[ ] 多模态 Parquet 与源 manifest 身份、切分和图片一致
[ ] 奖励适配回放与阶段六离线评分逐条一致
[ ] 奖励总体上升
[ ] KL 没有持续爆炸
[ ] completion 没有长度塌缩
[ ] 有足够非零优势组
[ ] 图像字段完整进入 rollout 与训练
[ ] 参数实际更新，保存/重载与续训通过
[ ] 训练与 reference model 权重关系正确
[ ] rollout 与优化 checkpoint 同步
[ ] M2 配对在重排/分片后正确，配对奖励先于过滤和优势计算
[ ] DAPO 与课程的实际启用组件分别记录，长度惩罚不重复
[ ] 预算包含丢弃/补采样/重试，课程和预算状态可恢复
```

## 评测

```text
[ ] 测试集未参与训练
[ ] prompt 完全固定
[ ] 对比方法使用相同算力预算
[ ] 报告分任务和分难度结果
[ ] 运行 image-drop
[ ] 运行 counterfactual pair test
[ ] 报告置信区间
[ ] 报告 GPU 小时和失败成本
```

## 交付

```text
[ ] 干净环境可复现
[ ] README 有完整命令
[ ] 数据卡完整
[ ] 模型卡完整
[ ] 主表和主图齐全
[ ] 失败案例已整理
[ ] 结论没有超出实验支持范围
```

---

# 十、初学者最适合的最小可行版本

预算和经验有限时，不要一开始追求完整 M3。

先完成以下 MVP：

```text
第一步：生成 2,000 条可验证数据
第二步：完成 LoRA SFT
第三步：完成 GRPO 计算提速与同步检查，再完成 B3 答案奖励与 B4 公共奖励对照
第四步：在 B4 上增加 Evidence Reward 得到 M1
第五步：执行内部反事实测试
第六步：进行 image-drop 和 text-only 对照
```

MVP 成功标准：

- 数据验证完全正确；
- SFT 格式/证据稳定，准确率未超过预设退化容限；
- Answer-only GRPO 可以稳定训练；
- M1 相对 B4 至少提高 Evidence F1，并报告准确率变化；
- 能发现并处理一种 reward hacking；
- 所有实验可以复现。

达到这些标准后，再投入更大算力完成：

```text
Counterfactual Reward
DAPO
Difficulty Curriculum
全参数或分层全参数训练
外部 benchmark
多随机种子
```

---

# 十一、最终项目结论应如何表述

不要预先写：

```text
本方法显著提高了多模态推理能力。
```

应根据实验结果选择更准确的结论。

### 结果全面提升时

```text
在固定 rollout token 预算与 GRPO 协议下，证据奖励与反事实一致性奖励改善了源外准确率、证据 F1 和反事实 Pair Accuracy（仅在实测支持时采用此表述）。
```

### 忠实性提升但准确率下降时

```text
证据约束提高了模型的视觉忠实性，但对任务准确率产生了一定损失，表明准确率与显式证据约束之间存在权衡。
```

### 出现奖励投机时

```text
模型通过扩大证据集合获得较高召回率，说明仅基于 Evidence Recall 的奖励存在明显投机空间；加入 Precision 和证据数量约束后，该行为得到抑制。
```

### 主方法没有超过 Answer-only GRPO 时

```text
在当前模型规模和算力预算下，复杂奖励没有稳定超过 Answer-only GRPO，但显著改变了模型的证据输出和反事实行为，说明奖励设计影响的不只是最终准确率。
```

项目真正的价值不要求所有指标都上升，而在于训练闭环完整、对照公平、失败可解释、结论边界清楚。

---

# 附录 A：当前仓库迁移清单与实施跟进

初次计划修订时以下项目列为待实施。后续已完成现有推理配置、processor 预算、图文对齐校验、日志和相关说明的迁移，73 项测试通过；完整 4B 权重和训练验收仍待目标环境执行。详细实施范围与验证见 [Qwen3-VL 迁移记录](qwen3_vl_migration.md)。保留现有未提交的数据引擎改动。

|文件/模块|迁移内容|验收|
|---|---|---|
|`configs/inference/base.yaml`|旧模型 ID 改为主模型；28 像素预算改为 32 单元预算，锁定 revision|processor 输出尺寸/视觉 token 符合设置|
|`evaluation/inference_engine.py`|当前已有 AutoModelForMultimodalLM 路径，确认可加载 Qwen3-VL；更新默认像素值和模型说明|10 图正常，图像网格/token 对齐|
|`evaluation/run_inference.py`|更新旧模型 CLI 说明，保持三段协议|正常图/text-only 完整记录|
|`README.md`、环境锁文件|更新模型与实测版本、模板|干净环境可重建|
|`data_engine/`、阶段 3 数据|复用 CPU 逻辑；复核缩放可读性、真值不入 prompt、组级切分|人工抽图、验证器、模型对照通过|
|后续 SFT/RL 配置与脚本|落实 mask、参数冻结、配对映射和同步|小规模更新、重载和续训通过|
|`configs/verl/`、`scripts/run_verl.sh`（待实现）|锁定上游版本、GRPO/DAPO 配置及官方入口；保存完整配置|单卡 G=2 → G=4 更新、同步与续训通过|
|`scripts/prepare_verl_data.py`（待实现）|JSONL → 多模态 Parquet，保留 split、身份和图片映射|样本/组数与指纹一致，真值不入 prompt|
|`training/verl/`（待实现）|复用阶段六奖励；增加配对汇总和预算/状态扩展；课程 sampler 仅属阶段 9|离线回放一致、跨分片配对正确、完整恢复|
|`results/` 与报告|独立 Qwen3-VL 输出目录，重新跑 B0|旧新模型可区分|

优先顺序：配置/processor → 10 图 B0 → 数据复核 → LoRA SFT 验收 → verl GRPO 接入与 smoke → 计算提速与同步检查 → B3/B4 → M1 → M2 → 阶段 10 评测与消融 → 阶段 11 交付。阶段 9 的课程/DAPO 为可选扩展。迁移时避免同时改生成器分布和奖励权重。

# 附录 B：核对来源与适用范围

模型来源核对日期：2026-10-29；verl 框架与接入来源补充核对日期：2026-11-13。链接用于确认模型与接口事实，完整训练组合仍需 GPU 实测；实施时固定实际使用的源码 commit，不以持续变化的 `main/latest` 作为实验版本。

1. [Qwen3-VL 官方仓库](https://github.com/QwenLM/Qwen3-VL)：规格、图片预算、模板和工具接口。
2. [4B Instruct 模型页](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)：官方模型身份与权重。
3. [config.json](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/blob/main/config.json)、[preprocessor_config.json](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/blob/main/preprocessor_config.json)：架构、patch/merge 与处理配置。
4. [Transformers Qwen3-VL](https://huggingface.co/docs/transformers/model_doc/qwen3_vl)：模型类、输入与生成接口。
5. [官方微调代码](https://github.com/QwenLM/Qwen3-VL/blob/main/qwen-vl-finetune/qwenvl/train/train_qwen.py)：训练范围参考；使用时固定 commit、检查实际参数名。
6. [verl GRPO](https://verl.readthedocs.io/en/latest/algo/grpo.html)：优势估计、G、KL 和配置口径。
7. [vLLM 支持表](https://docs.vllm.ai/en/latest/models/supported_models/)：推理支持，不等同项目 RL 功能验收。
8. [verl Qwen3-VL 示例](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_qwen3_vl_8b_fsdp.sh)、[多模态说明](https://verl.readthedocs.io/en/latest/examples/multi_modal_example.html)：框架接入起点，4B LoRA 组合需另验收。
9. [verl LoRA](https://verl.readthedocs.io/en/latest/advance/ppo_lora.html)：adapter 初始化、后端和权重同步选项。
10. [verl 数据准备](https://verl.readthedocs.io/en/latest/preparation/prepare_data.html)、[Geo3K 转换示例](https://github.com/verl-project/verl/blob/main/examples/data_preprocess/geo3k.py)：Parquet 字段与多模态输入结构。
11. [verl 奖励接口](https://verl.readthedocs.io/en/latest/preparation/reward_function.html)、[reward loop](https://verl.readthedocs.io/en/latest/advance/reward_loop.html)：单样本扩展与分布式奖励调度；跨样本配对由项目实现。
12. [verl DAPO recipe](https://verl.readthedocs.io/en/latest/algo/dapo.html)、[配置说明](https://verl.readthedocs.io/en/latest/examples/config.html)：算法组件、动态过滤和配置字段，不能把课程采样直接等同 DAPO。

4B 主线、256–1024 视觉 token、4,096 图文总长度、LoRA 范围和学习率均为执行建议，最终按可读性、长度、显存和验证结果锁定。
