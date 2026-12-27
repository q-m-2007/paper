# 严格 K=8 点轨迹 Gate 0 第一轮审计

日期：2026-12-27。范围：`train529` folds 1–4（409 视频/表达，22,165 帧）。
本报告是开发域诊断；不接触 `valid793`、`v4`、`extra223`、外部验证或官方集。

## 本轮结论

- **状态：未达标但获得可复核的 B/C 证据。**
- 409 个 `SAM3_MAX_OBJ_PTRS=8` 轨迹包已全部生成，结构完整性通过。
- 8/16/24 帧前缀因果对齐在 3 个跨分片任务上严格通过。
- **Gate 0 仍未通过，禁止训练文本—轨迹重识别器。**
- 主要阻断不再是提取完整性，而是：
  1. 当前包是 hybrid P1+AMG+grid，包含 448 个表达式相关 P1 seed；
  2. 事后删除 P1 记录不是独立 pure AMG+grid 对照，存在种子竞争和预算污染；
  3. 当前审计脚本可作逐帧 Oracle 诊断，但尚未满足实例一一匹配、非空洞
     ID 连续性、完整任务分母和按 video 聚类 bootstrap 的正式 Gate 0 口径。

## 提取完整性与因果证据

- 文件 409/409；折分布 113/92/100/104；409 个唯一视频；无 `.tmp`。
- 记录 739,448；无重复 `(frame_pos,obj_id)`；shape、帧范围、帧序、
  `obj_ptr`/`maskmem_mean` 有效性与非零率全部通过。
- 16,311 个 seed：AMG 12,455、grid 3,408、P1 branch 448。
- 应有 seed×帧槽位 881,185；实际落盘 739,448（缺失 16.08%），其中
  240,583 条 mask 全零（32.53%），最终正面积槽位率 56.61%。
- native `score` 739,448/739,448 全为 `1.0`，确认完全退化，不能作质量分。
- 8/16/24 帧严格前缀对齐分别比较 930 / 1,806 / 2,685 条记录；mask、
  `obj_id`、`obj_ptr`、`maskmem_mean`、score、logit、seed、来源与记录顺序
  均逐数组一致。样本覆盖 shard0/2，未覆盖 shard1 和四个异常任务。
- task412 首次以 max28/trim 在 223/225 帧 OOM；设置
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 后同预算成功，4,644 条记录。

## K=8 Hybrid 诊断数字

以下 exact96 expression-macro J&F 仅作诊断，混有空帧口径；不是正式 Gate 0
通过指标。

| 池 | 绝对 J&F | 相对 P1 |
|---|---:|---:|
| P1 baseline | 60.09645 | 0 |
| 旧 P1+SAM3+AMG + KEEP | 74.23587 | +14.13942 |
| K8 hybrid 新轨迹 + KEEP | 74.64690 | +14.55045 |
| K8 hybrid 联合池 + KEEP | 79.56130 | +19.46484 |
| K8 hybrid 联合池 + EMPTY | 89.16876 | +29.07230 |

Hybrid 逐帧覆盖 68.97%，任务宏覆盖 64.10%，225/409 个任务有正轨迹。
由 GT 选出的固定 4 轨迹集合为 67.36806；仍属于 GT-Oracle 诊断。

## 事后过滤 P1 的参考对照

该对照只用于判断潜在互补性，不能作为 pure AMG+grid 正式实验：

| 指标 | 数值 |
|---|---:|
| 新池逐帧 Oracle | 73.07885（+12.98239） |
| 联合池逐帧 Oracle | 79.10674（+19.01029） |
| 相对旧池独立 Oracle 空间 | +4.87087 |
| 逐帧覆盖 | 52.06% |
| 有正轨迹任务 | 173/409 |
| 固定单轨迹 present J&F | 40.01911 |
| GT-Oracle 固定 4 轨迹集合 | 56.00751（相对 P1 -4.089） |

它支持“独立 AMG+grid 候选可能提供互补 Oracle 空间”，但不支持
“已经获得稳定、可选的语言无关轨迹集合”。

## 独立审查意见

多智能体只读审计给出的结论：

- 结构完整性：PASS；
- 运行 manifest/逐任务配置：FAIL；
- 全量 409 因果一致性：INCONCLUSIVE（仅 3 个前缀样本 PASS）；
- 正式 Gate 0 指标口径：FAIL；
- 事后过滤 non-P1 对照：FAIL（非同预算、非独立生成）；
- 可升格/可训练证据链：FAIL。

## 已启动的下一步

已将提取器扩展为真正的 `pure_amg_grid` 模式：完全跳过 `task["full_path"]`
读取，不生成任何 P1 seed；新增配置、脚本 hash、物理 GPU、CPUCC、trim、
expandable allocator、emitted/saved/missing mask-token 审计字段。小样确认
仅含 AMG/grid 且无 P1 seed。

独立 409 集严格 K8 pure AMG+grid 提取已启动到：
`point_track_gate0_k8_pure_amg_grid_folds1to4_v1`。

在该提取完成前，不训练选择器，不读取封存数据，不跑官方评测。

