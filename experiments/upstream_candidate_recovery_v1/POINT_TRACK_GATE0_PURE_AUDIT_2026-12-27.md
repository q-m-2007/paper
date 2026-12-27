# 独立 Pure AMG+grid 严格 K=8 Gate 0 审计

日期：2026-12-27/28。范围：MeViS `train529` folds 1–4，409 个视频/表达，
22,165 帧（GT-present 17,950；GT-empty 4,215）。未接触封存验证集与官方集。

## 结论

**Gate 0 = FAIL，禁止进入 G1 文本—轨迹重识别训练。**

独立 pure AMG+grid 包已完整生成并通过技术完整性检查，但候选池覆盖率、
稳定单轨和轨迹质量未达到 Gate 0 要求。逐帧 Oracle 有正空间，不代表存在
可部署选择器，也不能直接换算为最终 J&F 收益。

## 数据集与因果完整性

- 409/409 个 NPZ，缺失 0；409 个唯一视频；折分布 113/92/100/104。
- 配置字段 409/409 完整且一致：`pure_amg_grid`、`max_obj_ptrs=8`、
  无 P1 seed；来源仅 `sam2_amg=12,524`、`grid=3,414`。
- 记录 722,489；重复键 0；shape、帧范围、帧序、逐对象帧序和 `obj_id`
  范围均通过；`obj_ptr`、`maskmem_mean` 有效率 100%。
- native `score` 全部为 `1.0`，不能作为质量或重识别置信度。
- 预期 seed×帧槽位 862,022，实际保存 722,489，缺失 16.19%；已保存 mask
  中 228,479 条全零，占 31.62%；正面积槽位仅 57.31%。
- `emitted=saved=722,489`，missing token 0，missing-mask-frame event 39；
  audit 三角在 409/409 任务一致。
- 8/16/24 帧严格前缀对齐覆盖 ordinary task3、shard1 task7、异常 task187：
  762 / 1,505 / 2,228 条记录逐数组一致；mask、ID、`obj_ptr`、
  `maskmem_mean`、score、logit、seed、来源和记录顺序全部完全相同。
- 异常任务：task137 max32/amg32/trim；task187 max16/amg12/grid3
  +CPUCC+trim；task217 max48+CPUCC；task412 max28/amg28/grid3+trim，
  且全流程使用 expandable allocator，task412 最终 4,555 条记录成功。

## Gate 0 核心数字

以下主 J&F 采用 exact96 条件口径：只统计 GT-present 帧，固定 409 个任务
分母，缺失候选计 0；GT-empty 单列。此口径下 P1 为 `58.45724`；历史全帧
口径 P1 仍是 `60.09645`，不可混用。

| 指标 | Pure AMG+grid | Hybrid 诊断 |
|---|---:|---:|
| P1 GT-present task-macro | 58.45724 | 58.45724 |
| 新池逐帧 Oracle | 75.78112 | 76.34722 |
| 旧池 Oracle | 79.33700 | 79.33700 |
| 联合池逐帧 Oracle | 85.54496 | 85.68673 |
| GT-Oracle 固定单轨 | 46.85083 | 47.12767 |
| GT-Oracle 固定集合 | 64.62320 | 66.82928 |
| 严格一一匹配帧覆盖率 | 65.94% | 69.06% |
| 实例 recall micro | 66.33% | 69.89% |
| 集合 recall（帧 macro/micro） | 67.91% / 66.33% | 71.49% / 69.89% |
| 集合 precision（帧 macro/micro） | 3.97% / 3.51% | 4.12% / 3.66% |

Pure GT-Oracle 固定集合相对条件 P1 的增量为 `+6.16596`，video bootstrap
95% CI `[+2.43853,+9.87482]`；但固定集合由完整视频 GT 选轨，平均选
2.80 条，`deployable=false`，且是 top-8 短名单上的贪心结果，不是可部署
收益或全局最优集合上界。

## 失败机制证据

- 帧覆盖率和实例 recall 比 `>=90%` 参考门槛低约 24–32 个百分点；
  合并所有候选后仍只有 65.94%，任何合法选择器都无法选出不存在的候选。
- GT-Oracle 固定单轨比条件 P1 低 11.61 分，说明正确候选通常不是单条稳定轨迹。
- 1,094 条归属轨迹中，fragmentation 均值 2.53、p90 6；548 个 GT 实例中
  175 个从未被一一匹配。GT 实例首次匹配 birth delay 的已匹配均值为 1.94，
  但未匹配的 175 个实例是主要缺口。
- GT-empty 上新候选池至少一条非空轨迹的比例为 99.07%，固定集合误报率
  62.44%；EMPTY 必须由独立因果机制处理。
- 配对竞争组简单代理为 307/409，虽超过 300，但 v2 报告尚未把该定义作为
  正式预注册 Gate 指标，不能据此单独判过。

## 独立审计意见

多智能体 Independent Auditor 独立复算后判定：

- v2 审计代码和 pure 数据技术完整性：PASS；
- Hybrid v2 报告：INCONCLUSIVE，缺 `config_*` / `audit_*` 字段，只能作诊断；
- 覆盖率、稳定单轨和正式 Gate 指标：FAIL；
- G1 训练门禁：关闭。

审计同时确认：

1. 缺失计 0、GT-present/empty 分离、一一匹配、video bootstrap 的实现正确。
2. 单轨 J&F 仍按单 mask 对 GT union 评分，会低估复数表达中的正确单实例，
   使固定单轨/固定集合结果偏保守；该问题不改变覆盖率失败结论。
3. raw candidate set precision 只有候选池口径，不是未来部署集合的精度。

## 下一步

停止训练选择器，先做 pure 轨迹错误分解：

1. 首帧已有目标却被 seed/低面积 mask 漏掉的比例；
2. 首帧正确但后续漂移、丢失或全零 mask 的比例；
3. 首帧不可见、后续出现的实例及 birth delay 分布；
4. 多目标任务中候选预算和 AMG/grid 点分布导致的覆盖缺口；
5. 针对最高贡献桶设计最小、因果、与 GT 无关的补种/重采样或轨迹修复 MVP。

只有候选覆盖率与稳定轨迹证据显著修复后，才重新评估 Gate 0。

