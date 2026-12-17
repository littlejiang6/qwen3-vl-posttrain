# 阶段 7/8 正式产物验收与阶段 10 评测交接

2026-11-22 · 保留实例 32121（原始采样 B3）。B4 33289、M1 43217、M2 31721、三元组 B3 32015 的正式权重与记录已通过本地校验，可释放。

## 正式训练验收

| 实验 | 正式状态 | 步数 | 题组 / 回答 | 实耗回答 token | 有效题组 | 全零步 | 正式墙钟 / 步计时（单卡小时） |
|---|---|---:|---:|---:|---:|---:|---:|
| B3 | 500 步上限 | 500 | 2,000 / 8,000 | 627,799 | 481/2000 · 24.05% | 167/500 · 33.40% | 17.47 / 13.16 |
| B3-triple | 达到 450,000 token | 482 | 1,446 / 5,784 | 451,159 | 372/1446 · 25.73% | 285/482 · 59.13% | 14.63 / 9.46 |
| B4 | 达到 450,000 token | 482 | 1,446 / 5,784 | 450,913 | 388/1446 · 26.83% | 279/482 · 57.88% | 12.51 / 8.49 |
| M1 | 达到 450,000 token | 482 | 1,446 / 5,784 | 451,440 | 585/1446 · 40.46% | 226/482 · 46.89% | 12.57 / 8.41 |
| M2 | 达到 450,000 token | 482 | 1,446 / 5,784 | 450,391 | 646/1446 · 44.67% | 227/482 · 47.10% | 14.58 / 9.51 |

题组指一张图上的 4 个回答。有效题组的 4 个优化奖励至少有两个不同值。全零步指整步所有题组的组内奖励均无差异。墙钟取正式尝试的 start.json 到 finished.json 的远端写入时间，包含初始化、验证、保存和检查。步计时取有效尝试链逐步 timing_s/step 之和。两列均为单卡占用时间口径。

| 实验 | 正式验证步 | 正式验证回答 token | 短测训练 / 验证 token | 正式中断重放 token |
|---|---|---:|---:|---:|
| B3 | 0, 100, 250, 500 | 186,093 | 2,342 / 1,070 | 0 |
| B3-triple | 0, 100, 250, 482 | 186,064 | 1,563 / 1,070 | 0 |
| B4 | 0, 100, 250, 482 | 185,983 | 1,587 / 1,070 | 0 |
| M1 | 0, 100, 250, 482 | 185,987 | 1,546 / 1,070 | 0 |
| M2 | 0, 100, 250, 482 | 186,066 | 1,558 / 1,070 | 0 |

每轮正式验证均按 600 个唯一 ID 与冻结清单比对，含 200 个完整三元组。四个配组实验的 482 步训练 sample_ids 逐步一致。各自 482 个生成账本与逐条回答 token、有效尝试链和末次 checkpoint 一致。原 B3 使用随机采样，训练回答数按每步 16 条核对。短测开销仅计本次正式入口成功的两步短测；M2 较早失败的启动另存于历史目录。

## 同题验证效果

原题准确率的分母为 200。全题准确率、Evidence F1、格式和截断率覆盖 600 条。Pair Accuracy 取 400 对“原图与相关改图”或“原图与无关改图”两题都答对的比例。三题全对的分母为 200。四个配组臂在实际终止预算下比较。

| 实验 | 步 | 累计训练 token | 原题答对 / 200 | 全题答对 / 600 | Evidence F1 | Pair Acc. | 三题全对 | 格式有效 | 截断 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B3 | 0 | 0 | 168 | 505 | 0.9453 | 79.00% | 75.50% | 99.83% | 0.17% |
| B3-triple | 0 | 0 | 168 | 504 | 0.9477 | 78.25% | 74.00% | 100.00% | 0.00% |
| B4 | 0 | 0 | 169 | 503 | 0.9440 | 78.50% | 74.00% | 99.83% | 0.17% |
| M1 | 0 | 0 | 168 | 503 | 0.9447 | 79.00% | 75.00% | 99.83% | 0.17% |
| M2 | 0 | 0 | 169 | 504 | 0.9445 | 78.75% | 74.50% | 99.83% | 0.17% |
| B3 | 100 | 123,226 | 170 | 506 | 0.9448 | 79.00% | 74.50% | 99.67% | 0.17% |
| B3-triple | 100 | 90,980 | 168 | 501 | 0.9436 | 78.50% | 74.00% | 99.67% | 0.17% |
| B4 | 100 | 90,842 | 164 | 498 | 0.9442 | 77.00% | 73.00% | 99.67% | 0.17% |
| M1 | 100 | 91,629 | 168 | 503 | 0.9428 | 78.75% | 74.50% | 99.83% | 0.17% |
| M2 | 100 | 91,222 | 168 | 503 | 0.9431 | 78.25% | 74.00% | 99.83% | 0.17% |
| B3 | 250 | 312,392 | 168 | 503 | 0.9447 | 78.25% | 74.00% | 99.67% | 0.17% |
| B3-triple | 250 | 233,363 | 172 | 508 | 0.9459 | 79.50% | 75.00% | 99.83% | 0.00% |
| B4 | 250 | 233,112 | 167 | 504 | 0.9468 | 78.50% | 75.00% | 99.83% | 0.00% |
| M1 | 250 | 233,575 | 168 | 504 | 0.9446 | 78.75% | 74.50% | 99.67% | 0.17% |
| M2 | 250 | 233,173 | 167 | 503 | 0.9435 | 78.25% | 74.50% | 99.83% | 0.17% |
| B3-triple | 482 | 451,159 | 170 | 507 | 0.9445 | 80.00% | 76.00% | 99.67% | 0.17% |
| B4 | 482 | 450,913 | 170 | 507 | 0.9440 | 79.50% | 75.00% | 99.83% | 0.17% |
| M1 | 482 | 451,440 | 167 | 502 | 0.9441 | 79.00% | 75.50% | 99.83% | 0.17% |
| M2 | 482 | 450,391 | 169 | 504 | 0.9457 | 78.75% | 74.50% | 99.83% | 0.17% |
| B3 | 500 | 627,799 | 167 | 505 | 0.9470 | 78.75% | 75.00% | 100.00% | 0.00% |

### 末步配对差值

| 后者减前者 | 原题准确率差及 95% CI（百分点） | Evidence F1 差及 95% CI（×100） | Pair Acc. 差及 95% CI（百分点） |
|---|---:|---:|---:|
| B3 → B3-triple | +1.50 [+0.00, +3.50] | -0.25 [-0.74, +0.12] | +1.25 [-0.25, +3.25] |
| B3-triple → B4 | +0.00 [-2.00, +2.00] | -0.05 [-0.37, +0.26] | -0.50 [-2.25, +1.00] |
| B4 → M1 | -1.50 [-4.00, +1.00] | +0.01 [-0.32, +0.36] | -0.50 [-2.75, +1.75] |
| M1 → M2 | +1.00 [+0.00, +2.50] | +0.16 [-0.02, +0.36] | -0.25 [-1.25, +0.50] |

按 200 个反事实组配对 bootstrap，2,000 次，seed 42。四个配组臂同一训练前缀、同为 482 步，末次预算相差最多 1,049 token。原 B3 与三元组 B3 同时改变了采样、每步回答数和总预算。B4 与三元组 B3 均答对 170 道原题；M1 和 M2 分别为 167 和 169 道。以上是单种子训练验证，独立测试结果待阶段 10 推理。

初始 B1 的证明文件与初始 actor 的 LoRA 张量指纹在五台一致。step 0 同题也有输出差异。以 B3 为参照，600 条中输出文本逐字一致的条数为 B3 600、B3-triple 569、B4 571、M1 565、M2 575。表内逐组保留各自基线。

## 本地备份

| 实验 | 远端套件 | 本地最新 checkpoint | 已保留 LoRA 保存点 | 哈希与源文件索引 |
|---|---|---|---:|---|
| B3 | `parallel-four-v1` | [step 500](../artifacts/stage78_20261122/B3/snapshot/parallel-four-v1/B3/attempt_20261121T090628167412Z/checkpoints/global_step_500/) · [LoRA](../artifacts/stage78_20261122/B3/snapshot/parallel-four-v1/B3/attempt_20261121T090628167412Z/checkpoints/global_step_500/actor/lora_adapter/) | 20 | [核验清单](../artifacts/stage78_20261122/B3/checkpoint_verified.json) · [原始路径/逐文件 SHA-256](../artifacts/stage78_20261122/B3/archive_manifest.json) |
| B3-triple | `b3-triple-8ONnSu` | [step 482](../artifacts/stage78_20261122/B3-triple/snapshot/b3-triple-8ONnSu/B3-triple/attempt_20261121T101519501940Z/checkpoints/global_step_482/) · [LoRA](../artifacts/stage78_20261122/B3-triple/snapshot/b3-triple-8ONnSu/B3-triple/attempt_20261121T101519501940Z/checkpoints/global_step_482/actor/lora_adapter/) | 20 | [核验清单](../artifacts/stage78_20261122/B3-triple/checkpoint_verified.json) · [原始路径/逐文件 SHA-256](../artifacts/stage78_20261122/B3-triple/archive_manifest.json) |
| B4 | `parallel-four-v1` | [step 482](../artifacts/stage78_20261122/B4/snapshot/parallel-four-v1/B4/attempt_20261121T090431135360Z/checkpoints/global_step_482/) · [LoRA](../artifacts/stage78_20261122/B4/snapshot/parallel-four-v1/B4/attempt_20261121T090431135360Z/checkpoints/global_step_482/actor/lora_adapter/) | 20 | [核验清单](../artifacts/stage78_20261122/B4/checkpoint_verified.json) · [原始路径/逐文件 SHA-256](../artifacts/stage78_20261122/B4/archive_manifest.json) |
| M1 | `parallel-four-v1` | [step 482](../artifacts/stage78_20261122/M1/snapshot/parallel-four-v1/M1/attempt_20261121T090542032542Z/checkpoints/global_step_482/) · [LoRA](../artifacts/stage78_20261122/M1/snapshot/parallel-four-v1/M1/attempt_20261121T090542032542Z/checkpoints/global_step_482/actor/lora_adapter/) | 20 | [核验清单](../artifacts/stage78_20261122/M1/checkpoint_verified.json) · [原始路径/逐文件 SHA-256](../artifacts/stage78_20261122/M1/archive_manifest.json) |
| M2 | `parallel-m2-pageable-v1` | [step 482](../artifacts/stage78_20261122/M2/snapshot/parallel-m2-pageable-v1/M2/attempt_20261121T101806433369Z/checkpoints/global_step_482/) · [LoRA](../artifacts/stage78_20261122/M2/snapshot/parallel-m2-pageable-v1/M2/attempt_20261121T101806433369Z/checkpoints/global_step_482/actor/lora_adapter/) | 20 | [核验清单](../artifacts/stage78_20261122/M2/checkpoint_verified.json) · [原始路径/逐文件 SHA-256](../artifacts/stage78_20261122/M2/archive_manifest.json) |

每个完跑实验的 snapshot 可直接浏览。末次 checkpoint 含 actor 模型、优化器、额外训练状态、数据加载器状态、LoRA、模型配置和指纹。各旧保存点保留独立 LoRA、formal.json 和 fingerprints.json。正式尝试的训练与验证逐题回答、stats、generation_budget、metrics、SwanLab 记录、启动配置与控制台日志也在各自目录中。根目录下的 input_verification.json 记录发布清单和冻结输入的远端重算哈希。

共享权重与输入已按 stage7 的相对目录归档。在同一恢复目录解开下列两包即可取出 B1、7200/600 两个 parquet、冻结初始 LoRA 及绑定代码。[完整 B1 与数据](../artifacts/stage78_20261122/B3/shared_b1_data.tar.gz) · [初始 LoRA 与代码](../artifacts/stage78_20261122/B3/pack_deps.tar.gz) · [逐文件校验](../artifacts/stage78_20261122/B3/shared_verified.json)

## 阶段 10

部署目录为 32121 的 `/root/autodl-tmp/stage10-five-runs-20261122`。B0 使用固定 revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`，B1 使用第二轮 SFT 经 FP32 合并、BF16 回载验证的底座，五个 RL LoRA 各自加载在这份 B1 上。旧 B0 预测采用 Transformers 5.3.0，本轮云端为 4.57.3；旧 B1 正常图使用 SFT adapter。本轮统一重新生成。

七个模型均通过 32121 的 CPU 预检。本地和云端的最终模型清单 SHA-256 为 `86083f977b9e976bd7b64872572ecacbf57e43cfeba9e5dfb3dc412460a2f3dc`。[最终模型清单](../artifacts/stage78_20261122/stage10_kit/selection.json) · [云端核验回执](../artifacts/stage78_20261122/B3/verify_eval.json)

冻结 IID 600 条，以及模板、样式、参数、难度外推各 300 条，每种输入条件共 1,800 条。正常图、纯文字和固定随机图使用相同问题与解析器。每模型 5,400 条，七个模型共 37,800 条。贪心解码，最多 256 个新 token。每题结果可断点续跑，整组完成后导出 predictions.jsonl。评分按原题、全变体、成对、完整三元组及各 split 汇总。

云端加载本地 B1 processor 时，Transformers 提示检查 tokenizer 正则。用 B0/B1 两份 processor 对全部 436 种题面分别构造有图和无图提示，872 组 token 序列逐一相同。三种输入条件还分别对一条真实样本比对了像素及输入张量。CPU 预检已验证评分回放；断点恢复与错误绑定拒绝另经本地测试。[云端预检记录](../artifacts/stage78_20261122/B3/inspect_eval.json)

在 32121 手动运行以下命令。推理顺序为 B0、B1、原 B3、三元组 B3、B4、M1、M2。任何模型和输入条件都可以通过 `--arm` 与 `--condition` 单独启动。

```bash
cd /root/autodl-tmp/stage10-five-runs-20261122 && HF_HUB_OFFLINE=1 /root/autodl-tmp/stage7/venv/bin/python -u scripts/stage10.py run && /root/autodl-tmp/stage7/venv/bin/python scripts/stage10.py score
```


当前评测包覆盖内部及四类源外切分。外部评测候选选用 We-Math 1.0 的 testmini（1,740 条，CC BY-NC 4.0），数据版本固定为 527c44d4d94c4e3c7c98157460146a8b18c8420a。后续适配按官方四维指标的 Strict 口径评分，外部结果与第二训练种子的复验另行登记。[官方数据版本](https://huggingface.co/datasets/We-Math/We-Math/tree/527c44d4d94c4e3c7c98157460146a8b18c8420a) · [官方评分说明](https://github.com/We-Math/We-Math) · [官方指标](https://we-math.github.io/)

[逐步与配对核验 JSON](../artifacts/stage78_20261122/five_audit.json) · [CPU 验收脚本](../scripts/stage7_formal/accept_five.py) · [本地阶段 10 评测包](../artifacts/stage78_20261122/stage10.tar.gz) · [评测入口](../scripts/stage10.py)

## 2026-11-23 · B1 与 M2 的 360 条配对小测

在正常图像输入条件下，B1 与 M2 各完成 180 条预测，覆盖相同的 60 个完整三元组。两个模型均使用原版 Conv3d 视觉投影。本地已核对预测顺序、360 条逐题文件与汇总文件，并用冻结评分器复算。总体与五个切分的结果均与云端评分一致。[抽样清单](../artifacts/stage78_20261122/pilot360/selection.json) · [配对评分](../artifacts/stage78_20261122/pilot360/scores/paired-image.json) · [备份校验清单](../artifacts/stage78_20261122/stage10_pilot_collection.json)

| 切分 | 每模型题数（含改图） | B1 答对 | M2 答对 | M2 改对 / 改错 | 回答全文一致 |
|---|---:|---:|---:|---:|---:|
| 全部 | 180 | 129 | 130 | 3 / 2 | 159 |
| IID | 60 | 50 | 50 | 2 / 2 | 51 |
| 模板外推 | 30 | 23 | 23 | 0 / 0 | 28 |
| 样式外推 | 30 | 26 | 27 | 1 / 0 | 28 |
| 参数外推 | 30 | 18 | 18 | 0 / 0 | 28 |
| 难度外推 | 30 | 12 | 12 | 0 / 0 | 24 |

M2 总准确率高 0.56 个百分点。以三元组为单位做 2,000 次配对 bootstrap，差值的 95% 区间为 −1.11 至 +2.78 个百分点。原图分别答对 44/60 与 45/60，三张图全部答对的均为 38/60。证据 F1 从 0.9053 到 0.9066。两模型在 170/180 张图上的规范化最终答案（含单位）一致。格式有效率均为 100%，截断数均为 0。

五次正误翻转中有三次来自同一个 IID 空间关系三元组。B1 三次均答 above，M2 三次均答 left，改对原图和无关改图，同时改错相关改图。样式外推多答对一张相关改图，是全样本唯一的净增。

原版每条平均生成耗时为 B1 30.54 秒、M2 32.13 秒，两组生成时间合计 3.13 小时。12:21 从 32121 取回结果时，独立线性测速目录中两模型各有 0 条预测，GPU 加速倍数待测。[B1 逐题预测](../artifacts/stage78_20261122/pilot360/predictions/B1/predictions.jsonl) · [M2 逐题预测](../artifacts/stage78_20261122/pilot360/predictions/M2/predictions.jsonl)
