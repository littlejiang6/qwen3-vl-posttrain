# 训练集扩容记录 v002

日期：2026-10-30。状态：CPU 数据与 SFT 轨迹准备完成。

训练集从 3,600 条扩到 7,200 条，保留原训练题，只增加 1,200 个完整反事实组（3,600 条记录）。

| 切分 | 扩容前记录 | 扩容后记录 |
|---|---:|---:|
| train | 3600 | 7200 |
| validation | 600 | 600 |
| test_iid | 600 | 600 |
| test_template | 300 | 300 |
| test_style | 300 | 300 |
| test_parameter | 300 | 300 |
| test_difficulty | 300 | 300 |

新增部分与原训练集的任务族/难度配额相同；当前四类任务各有 1,800 条训练轨迹，训练集共 2,400 个原题组。

## 产物

- 场景、图片和切分：`datasets/generated/stage3_train7200_v002/`。
- SFT：`datasets/generated/stage5_sft_v002/train.jsonl`、`validation.jsonl`、`sft_data.json`。
- 生成配置：`configs/data/stage3_train7200.yaml`，使用 `extra_train_groups: 1200`。
- 机器可读证据：[training_expansion_v002.json](training_expansion_v002.json)。

## 已执行验证

- 完整生成并复核 3,200 组、9,600 张图片；轨迹准备时再次执行完整复核。
- 原有 6,000 条记录及 PNG 逐字节保持一致；原训练题全部保留。
- 验证集及五个测试集的图文清单、text-only 清单与旧发布逐字节一致，SHA256 保存于 JSON 报告。
- 7,200 条训练目标和 600 条验证目标均解析成功，答案及证据与程序真值一致。
- 旧 SFT 的目标与元数据保留；图片相对路径改为引用新发布目录。验收阈值保持不变。
- 原题等价场景重复率、图片精确重复率均为 0；跨切分组/场景/图片泄漏为 0；四种保留域检查通过。
- 阶段三数据测试 10 项、阶段五测试 9 项全部通过。
- smoke CPU dry-run：24/12 条；正式配置 CPU dry-run：7,200/600 条，均通过且不加载模型或 processor。

## 训练与复现

生成目录被 Git 忽略；上传云端时需要同时上传两个新数据目录，或按 [阶段五说明](../docs/stage5_sft.md) 使用配置重新生成。旧目录保留。

验证集和测试集无需为本次训练扩容同步增加。新评测协议须绑定新训练清单；当前代码要求 B0/B1 与 SFT 来自同一数据发布，按阶段五说明建立新协议。

实际 processor 的 token 长度/mask 检查、4B GPU 短跑、正式训练和 B0/B1 模型评测尚未执行。
