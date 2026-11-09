# 第五轮 validation 评分

| 指标 | 第二轮 | 第四轮 | 第五轮 |
|---|---:|---:|---:|
| 全部原题答对 | 168/200 | 166/200 | 167/200 |
| 全部原题证据全对 | 153/200 | 159/200 | 157/200 |
| 全部原题两项都对 | 148/200 | 152/200 | 148/200 |
| 全部原题格式通过 | 200/200 | 200/200 | 199/200 |
| 全部原题平均证据 F1 | 0.9445 | 0.9544 | 0.9536 |
| 计数原题答对 | 39/50 | 35/50 | 41/50 |
| 计数原题证据全对 | 30/50 | 34/50 | 34/50 |
| 计数原题两项都对 | 29/50 | 31/50 | 31/50 |
| 计数原题格式通过 | 50/50 | 50/50 | 49/50 |
| 计数原题平均证据 F1 | 0.9259 | 0.9579 | 0.9560 |
| 空间原题答对 | 37/50 | 38/50 | 36/50 |
| 空间原题证据全对 | 34/50 | 35/50 | 35/50 |
| 空间原题两项都对 | 30/50 | 31/50 | 29/50 |
| 空间原题格式通过 | 50/50 | 50/50 | 50/50 |
| 空间原题平均证据 F1 | 0.8968 | 0.9020 | 0.9070 |
| 补角原题答对 | 42/50 | 43/50 | 40/50 |
| 补角原题证据全对 | 39/50 | 40/50 | 38/50 |
| 补角原题两项都对 | 39/50 | 40/50 | 38/50 |
| 补角原题格式通过 | 50/50 | 50/50 | 50/50 |
| 补角原题平均证据 F1 | 0.9553 | 0.9577 | 0.9513 |
| 视觉算术原题答对 | 50/50 | 50/50 | 50/50 |
| 视觉算术原题证据全对 | 50/50 | 50/50 | 50/50 |
| 视觉算术原题两项都对 | 50/50 | 50/50 | 50/50 |
| 视觉算术原题格式通过 | 50/50 | 50/50 | 50/50 |
| 视觉算术原题平均证据 F1 | 1.0000 | 1.0000 | 1.0000 |
| 全变体格式通过 / 600 | 599 | 598 | 596 |
| 全变体截断 / 600 | 0 | 0 | 1 |
| 证据段截断 / 600 | 0 | 0 | 1 |
| 全变体平均证据 F1 | 0.9458 | 0.9575 | 0.9482 |

| 150 条计数全变体诊断 | 第二轮 | 第四轮 | 第五轮 |
|---|---:|---:|---:|
| 计数全变体答对 | 118 | 111 | 119 |
| 计数全变体证据全对 | 87 | 105 | 95 |
| 计数全变体两项都对 | 83 | 96 | 89 |
| 证据全对却答错 | 4 | 9 | 6 |
| 上述错误独立组数 | 3 | 5 | 4 |
| 答对但所选图形不支持正确答案 | 18 | 6 | 12 |
| 所选图形不支持正确答案（全部） | 29 | 19 | 27 |
| 小计可判读 | 150 | 150 | 150 |
| 小计全对（分母为可判读条数） | 111 | 111 | 117 |
| 双类别题数 | 84 | 84 | 84 |
| 证据全对且按问题顺序分组 | 9 | 36 | 28 |
| 正确自行分行（分母为双类别题数） | 0 | 0 | 23 |

正确自行分行要求证据集合完整、无重复，按问题顺序恰好两行。区域框保留在第一行。小计按类别名称提取唯一的‘N 个’表述，其余计入需读原文。

初筛与第四轮收益参考分别记录。正式阶段五验收仍需后续诊断和既定协议评测。

```json
{
  "screening": {
    "count_both_gt_29": true,
    "count_answer_ge_39": true,
    "all_original_answer_ge_168": false,
    "passed": false
  },
  "round4_reference": {
    "count_both_ge_31": true,
    "count_evidence_exact_ge_34": true
  },
  "count_transitions": {
    "round2": {
      "answer_correct": {
        "fixed": 17,
        "fixed_groups": 11,
        "new_errors": 16,
        "new_error_groups": 12,
        "fixed_ids": [
          "s3_1751ee57ce9676d1_original",
          "s3_1751ee57ce9676d1_irrelevant",
          "s3_41c4f1105ce8940f_relevant",
          "s3_8146cc55f084f0c7_relevant",
          "s3_86dda72910557540_relevant",
          "s3_5de66a2d927050e0_relevant",
          "s3_56c748c2961e600a_original",
          "s3_c7c1a83d6672dc00_original",
          "s3_c7c1a83d6672dc00_relevant",
          "s3_c7c1a83d6672dc00_irrelevant",
          "s3_048c79d02673a96e_relevant",
          "s3_078d05609dee361a_original",
          "s3_94c0afd261c8c1fa_original",
          "s3_94c0afd261c8c1fa_irrelevant",
          "s3_b6cc831b1769a9af_original",
          "s3_b6cc831b1769a9af_relevant",
          "s3_b6cc831b1769a9af_irrelevant"
        ],
        "new_error_ids": [
          "s3_53d3fd6b09e64d47_original",
          "s3_50b80bcd0fdb023b_original",
          "s3_50b80bcd0fdb023b_relevant",
          "s3_50b80bcd0fdb023b_irrelevant",
          "s3_77ea9bbf4ebfbd69_relevant",
          "s3_86dda72910557540_irrelevant",
          "s3_ff8c67556ca1c1ab_relevant",
          "s3_7df6129f5a0be913_original",
          "s3_7df6129f5a0be913_irrelevant",
          "s3_7d0b6243d99d7dae_relevant",
          "s3_5de66a2d927050e0_irrelevant",
          "s3_078d05609dee361a_relevant",
          "s3_dd96f88c0fb81c77_relevant",
          "s3_2e9c31fa0572be6c_original",
          "s3_2e9c31fa0572be6c_irrelevant",
          "s3_e6d3cba637dcc5df_relevant"
        ]
      },
      "evidence_exact": {
        "fixed": 19,
        "fixed_groups": 13,
        "new_errors": 11,
        "new_error_groups": 6,
        "fixed_ids": [
          "s3_41c4f1105ce8940f_relevant",
          "s3_8146cc55f084f0c7_relevant",
          "s3_4c5e22dd9fd7c866_relevant",
          "s3_ce742316fb677dc3_original",
          "s3_ce742316fb677dc3_irrelevant",
          "s3_7d0b6243d99d7dae_original",
          "s3_7d0b6243d99d7dae_irrelevant",
          "s3_d53158007961e763_original",
          "s3_d53158007961e763_irrelevant",
          "s3_c7c1a83d6672dc00_original",
          "s3_c7c1a83d6672dc00_relevant",
          "s3_c7c1a83d6672dc00_irrelevant",
          "s3_078d05609dee361a_original",
          "s3_94c0afd261c8c1fa_original",
          "s3_dd96f88c0fb81c77_original",
          "s3_dd96f88c0fb81c77_irrelevant",
          "s3_93ee92ccb3694f03_relevant",
          "s3_2e9c31fa0572be6c_original",
          "s3_b6cc831b1769a9af_relevant"
        ],
        "new_error_ids": [
          "s3_86dda72910557540_original",
          "s3_86dda72910557540_relevant",
          "s3_86dda72910557540_irrelevant",
          "s3_ff8c67556ca1c1ab_relevant",
          "s3_7df6129f5a0be913_original",
          "s3_350e9ba5d17512a2_relevant",
          "s3_93ee92ccb3694f03_original",
          "s3_93ee92ccb3694f03_irrelevant",
          "s3_e6d3cba637dcc5df_original",
          "s3_e6d3cba637dcc5df_relevant",
          "s3_e6d3cba637dcc5df_irrelevant"
        ]
      },
      "both": {
        "fixed": 16,
        "fixed_groups": 11,
        "new_errors": 10,
        "new_error_groups": 6,
        "fixed_ids": [
          "s3_41c4f1105ce8940f_relevant",
          "s3_8146cc55f084f0c7_relevant",
          "s3_4c5e22dd9fd7c866_relevant",
          "s3_ce742316fb677dc3_original",
          "s3_ce742316fb677dc3_irrelevant",
          "s3_d53158007961e763_original",
          "s3_d53158007961e763_irrelevant",
          "s3_c7c1a83d6672dc00_original",
          "s3_c7c1a83d6672dc00_relevant",
          "s3_c7c1a83d6672dc00_irrelevant",
          "s3_078d05609dee361a_original",
          "s3_94c0afd261c8c1fa_original",
          "s3_dd96f88c0fb81c77_original",
          "s3_dd96f88c0fb81c77_irrelevant",
          "s3_93ee92ccb3694f03_relevant",
          "s3_b6cc831b1769a9af_relevant"
        ],
        "new_error_ids": [
          "s3_86dda72910557540_original",
          "s3_86dda72910557540_irrelevant",
          "s3_ff8c67556ca1c1ab_relevant",
          "s3_7df6129f5a0be913_original",
          "s3_350e9ba5d17512a2_relevant",
          "s3_93ee92ccb3694f03_original",
          "s3_93ee92ccb3694f03_irrelevant",
          "s3_e6d3cba637dcc5df_original",
          "s3_e6d3cba637dcc5df_relevant",
          "s3_e6d3cba637dcc5df_irrelevant"
        ]
      }
    },
    "round4": {
      "answer_correct": {
        "fixed": 19,
        "fixed_groups": 12,
        "new_errors": 11,
        "new_error_groups": 8,
        "fixed_ids": [
          "s3_1751ee57ce9676d1_original",
          "s3_1751ee57ce9676d1_irrelevant",
          "s3_41c4f1105ce8940f_original",
          "s3_41c4f1105ce8940f_irrelevant",
          "s3_8146cc55f084f0c7_relevant",
          "s3_86dda72910557540_relevant",
          "s3_ce742316fb677dc3_original",
          "s3_5de66a2d927050e0_relevant",
          "s3_56c748c2961e600a_original",
          "s3_c7c1a83d6672dc00_original",
          "s3_c7c1a83d6672dc00_relevant",
          "s3_048c79d02673a96e_relevant",
          "s3_078d05609dee361a_original",
          "s3_078d05609dee361a_irrelevant",
          "s3_94c0afd261c8c1fa_original",
          "s3_94c0afd261c8c1fa_irrelevant",
          "s3_b6cc831b1769a9af_original",
          "s3_b6cc831b1769a9af_relevant",
          "s3_b6cc831b1769a9af_irrelevant"
        ],
        "new_error_ids": [
          "s3_86dda72910557540_irrelevant",
          "s3_ff8c67556ca1c1ab_relevant",
          "s3_7df6129f5a0be913_original",
          "s3_7df6129f5a0be913_relevant",
          "s3_7df6129f5a0be913_irrelevant",
          "s3_7d0b6243d99d7dae_relevant",
          "s3_5de66a2d927050e0_irrelevant",
          "s3_dd96f88c0fb81c77_relevant",
          "s3_2e9c31fa0572be6c_original",
          "s3_2e9c31fa0572be6c_irrelevant",
          "s3_e6d3cba637dcc5df_relevant"
        ]
      },
      "evidence_exact": {
        "fixed": 7,
        "fixed_groups": 6,
        "new_errors": 17,
        "new_error_groups": 10,
        "fixed_ids": [
          "s3_8146cc55f084f0c7_relevant",
          "s3_ce742316fb677dc3_original",
          "s3_d53158007961e763_original",
          "s3_c7c1a83d6672dc00_original",
          "s3_c7c1a83d6672dc00_relevant",
          "s3_94c0afd261c8c1fa_original",
          "s3_b6cc831b1769a9af_relevant"
        ],
        "new_error_ids": [
          "s3_7d7cf064c4564ac0_relevant",
          "s3_86dda72910557540_original",
          "s3_86dda72910557540_relevant",
          "s3_86dda72910557540_irrelevant",
          "s3_ff8c67556ca1c1ab_relevant",
          "s3_7df6129f5a0be913_original",
          "s3_7df6129f5a0be913_relevant",
          "s3_7df6129f5a0be913_irrelevant",
          "s3_5de66a2d927050e0_irrelevant",
          "s3_078d05609dee361a_relevant",
          "s3_dd96f88c0fb81c77_relevant",
          "s3_93ee92ccb3694f03_original",
          "s3_93ee92ccb3694f03_irrelevant",
          "s3_2e9c31fa0572be6c_irrelevant",
          "s3_e6d3cba637dcc5df_original",
          "s3_e6d3cba637dcc5df_relevant",
          "s3_e6d3cba637dcc5df_irrelevant"
        ]
      },
      "both": {
        "fixed": 9,
        "fixed_groups": 7,
        "new_errors": 16,
        "new_error_groups": 9,
        "fixed_ids": [
          "s3_8146cc55f084f0c7_relevant",
          "s3_ce742316fb677dc3_original",
          "s3_d53158007961e763_original",
          "s3_c7c1a83d6672dc00_original",
          "s3_c7c1a83d6672dc00_relevant",
          "s3_078d05609dee361a_original",
          "s3_078d05609dee361a_irrelevant",
          "s3_94c0afd261c8c1fa_original",
          "s3_b6cc831b1769a9af_relevant"
        ],
        "new_error_ids": [
          "s3_7d7cf064c4564ac0_relevant",
          "s3_86dda72910557540_original",
          "s3_86dda72910557540_irrelevant",
          "s3_ff8c67556ca1c1ab_relevant",
          "s3_7df6129f5a0be913_original",
          "s3_7df6129f5a0be913_relevant",
          "s3_7df6129f5a0be913_irrelevant",
          "s3_5de66a2d927050e0_irrelevant",
          "s3_dd96f88c0fb81c77_relevant",
          "s3_93ee92ccb3694f03_original",
          "s3_93ee92ccb3694f03_irrelevant",
          "s3_2e9c31fa0572be6c_original",
          "s3_2e9c31fa0572be6c_irrelevant",
          "s3_e6d3cba637dcc5df_original",
          "s3_e6d3cba637dcc5df_relevant",
          "s3_e6d3cba637dcc5df_irrelevant"
        ]
      }
    }
  },
  "round4_old_errors": {
    "records": 9,
    "groups": 5,
    "answer_fixed": 3,
    "answer_fixed_groups": 2,
    "both_fixed": 2,
    "still_exact_evidence_wrong_answer": 5,
    "newly_exact_evidence_wrong_answer": 1,
    "newly_exact_evidence_wrong_answer_groups": 1,
    "newly_exact_evidence_wrong_answer_ids": [
      "s3_2e9c31fa0572be6c_original"
    ],
    "case_ids": [
      "s3_86dda72910557540_relevant",
      "s3_7d0b6243d99d7dae_original",
      "s3_7d0b6243d99d7dae_irrelevant",
      "s3_1e0dc7eb6c77cc41_irrelevant",
      "s3_078d05609dee361a_original",
      "s3_078d05609dee361a_relevant",
      "s3_078d05609dee361a_irrelevant",
      "s3_317fb63e7613cfcb_original",
      "s3_317fb63e7613cfcb_irrelevant"
    ]
  }
}
```
