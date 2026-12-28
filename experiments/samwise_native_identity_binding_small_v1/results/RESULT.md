# SAMWISE Internal Identity-Binding Small-Sample MVP

## 本轮结论

- 状态：`FAIL_H_IB1_SMALL_SAMPLE`，产出类型 B（小样本机制判别，不是收益或泛化结果）。
- 固定 20 对 / 40 条真实查询，video-disjoint，无训练、无阈值搜索。
- Hook/plain parity：`80/80` 个 role-run
  `全部通过`；最大 raw 差
  `0`。
- `S_internal` hard-negative AUROC=`0.4660`，
  real−shuffled=`-0.0340`，
  swap reversal=`2/20`，
  bidirectional top-1=`0/20`。
- 当前最优经过验证的可比成绩未改变：源 P1 exact96=`61.2677108`，
  目标 `>=63.0677`，官方目标 `>=51.5`；尚差实际 +1.8 与外域确认。

## 控制与对照

| Mode | Hard-neg AUROC | Swap reversal | Bidirectional top1 |
|---|---:|---:|---:|
| real | 0.4660 | 0.10 | 0/20 (0.00) |
| swapped | 0.5340 | 0.30 | 0/20 (0.00) |
| neutral | 0.5000 | 0.00 | 0/20 (0.00) |
| shuffled | 0.5000 | 0.00 | 0/20 (0.00) |

## 分量与匹配基线（real）

| Method | Hard-neg AUROC | Swap reversal | Bidirectional top1 |
|---|---:|---:|---:|
| internal | 0.4660 | 0.10 | 0/20 |
| s_mem | 0.4332 | 0.10 | 0/20 |
| s_nomem | 0.5289 | 0.10 | 0/20 |
| s_cmt | 0.4390 | 0.05 | 0/20 |
| s_diff | 0.4249 | 0.05 | 0/20 |
| s_cmt_resp | 0.4510 | 0.00 | 0/20 |
| support_native | 0.8521 | 0.65 | 7/20 |
| s_mean | 0.5165 | 0.00 | 0/20 |

## 判定

预注册门禁：`FAIL`。
{
  "real_auroc_ge_0.80": false,
  "real_minus_shuffled_auroc_ge_0.10": false,
  "swap_reversal_ge_0.80": false,
  "bidirectional_top1_ge_0.65": false,
  "real_gt_swapped": false,
  "real_gt_neutral": false,
  "baseline_comparison": {
    "support_native": {
      "delta_auroc": -0.3860959494398162,
      "delta_bidirectional_top1": -0.35,
      "pass": false
    },
    "s_mean": {
      "delta_auroc": -0.05056018385521399,
      "delta_bidirectional_top1": 0.0,
      "pass": false
    }
  },
  "parity_pass": true,
  "pass": false
}

本轮只检验当前内部表示是否具备候选级文本身份信号；即使通过也不等于
已经得到 +1.8 J&F。未通过则关闭该 score 实现，不搜权重或阈值。
原始 feature NPZ 保存在服务器 `raw/`，逐候选结果在 `perframe.jsonl`，
parity 明细在 `parity.json`。
