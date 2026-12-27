# 独立 Pure AMG+grid 失败分桶与因果补种 MVP

日期：2026-12-28。范围：MeViS `train529` folds 1–4。未接触封存验证集或官方集。

## 失败分桶

总计 21,754 个 GT instance-frame；静态 pure AMG+grid K8 池严格一一匹配
14,429 个，覆盖率 66.33%；未匹配 7,325 个（33.67%）。六个互斥桶：

| 桶 | 未匹配实例帧 | 占未匹配 | 占全部 GT 实例帧 |
|---|---:|---:|---:|
| `late_birth_small` | 1,754 | 23.95% | 8.06% |
| `late_birth_normal` | 1,749 | 23.87% | 8.04% |
| `frame0_seed_miss_small` | 1,555 | 21.23% | 7.15% |
| `frame0_seed_miss_normal` | 1,196 | 16.33% | 5.50% |
| `post_match_drift_small` | 582 | 7.95% | 2.68% |
| `post_match_drift_normal` | 489 | 6.68% | 2.25% |

点估计上，late-birth 合计 3,503（47.82% 未匹配），frame0 合计 2,751
（37.56%），drift 合计 1,071（14.62%）；small 合计 3,891（53.12%）。
独立 bootstrap 显示 late-birth 相对 frame0 的差值 CI 跨 0，fold2 甚至反向，
因此 late-birth 是重要待验证原因，不是唯一已证实主因。

`task219` 的 39 次 missing-mask-frame 精确对应 39 个零记录帧，全部为
GT-empty，对 GT 覆盖缺口影响为 0。旧池 `present=-1` 是未知/NA 哨兵，
修正后旧池条件 GT-present 重构最大误差约 `3.8e-6`，误配 0。

独立审计额外指出：84.89% 的正向帧级 J&F headroom 位于
`matched_complete` 帧，因此候选缺失桶解释的是覆盖率缺口，不是全部
J&F 缺口；选择/边界质量仍是另一条主要瓶颈。

## 因果 clip-start AMG 补种关键帧 MVP

为验证“后出现目标缺少中点补种”假设，在 48 个分层任务上，对每隔 8 帧的
clip 首帧运行冻结 SAM2 AMG；其中 24 个为未匹配缺口最大的任务，24 个为
随机对照。共 373 个 keyframe、550 个 GT instance-frame。

| Arm | 匹配/550 | instance recall micro |
|---|---:|---:|
| 静态 pure 池 | 177 | 32.18% |
| clip-start AMG 补种 ≤48 | 274 | 49.82% |
| 静态优先、总预算 48 联合 | 263 | 47.82% |
| 同预算 48 GT-Oracle 联合 | 316 | 57.45% |

其中补种召回了 48/115 个 late-birth instance-frame。任务级配对结果：

- 静态优先同预算联合相对静态：`+16.06pp`，video bootstrap 95% CI
  `[+9.40,+23.50]pp`，21 胜 / 0 负 / 27 平；
- GT-Oracle 同预算联合：`+24.44pp`，CI `[+16.24,+33.04]pp`，
  27 胜 / 0 负 / 21 平。

Enriched 子集静态召回从 15.44% 提升到同预算联合 32.41%；随机对照从
74.84% 提升到 87.10%。该结果是 enriched+random keyframe pilot，不是
全量 population estimate，但足以支持继续测试完整的 clip-local 因果补种
跟踪器，而不是直接训练 G1 选择器。

## 当前执行

已实现 `extract_sam3_clip_reseed_gate0_v1.py`：每 task 按 `[0:8],[8:16],...`
切分；每个 clip 首帧重新运行冻结 AMG+grid，创建只含该 clip 帧的独立
SAM3 session，只向前传播，`max_obj_ptrs=8`，输出跨 clip 唯一 tracklet
ID 和完整 config/audit 字段。单任务 task3 smoke test 成功：11 clips、
446 seed tracklets、3,290 records、`future_clip_violations=0`。

48 任务完整 clip-local 补种跟踪器 MVP 正在 GPU1–3 运行。完成后将在同一
48 任务全集逐帧比较静态池、补种 tracklet、同预算联合，并按失败桶统计
恢复率；显著且非 GT-Oracle 的提升才进入全 409 扩展。

