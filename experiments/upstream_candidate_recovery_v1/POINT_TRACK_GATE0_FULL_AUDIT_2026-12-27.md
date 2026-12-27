# SAM3 Point-Track Gate 0 全量审计与 K=8 因果修正

日期：2026-12-27。本报告只使用 `train529` folds 1–4（409 个视频/表达，
22,165 帧），未读取 `v4`、`extra223`、valid793、YTVOS 或官方标签。

## 结论

1. **旧 409 个轨迹包不能作为严格 K=8 Gate 0 证据。** 默认 SAM3 tracker
   暴露 `max_obj_ptrs_in_encoder=min(total_frames, 16)`，完整视频最多使用
   16 个对象指针；且总视频长度会改变第 1 帧起的输出。它只能作为非 K8
   诊断上界，不能用于训练选择器。
2. **修正为 `SAM3_MAX_OBJ_PTRS=8` 后，前缀因果对齐通过。** task3 的完整
   视频与 8 帧截断前缀在 318 条共有记录上 mask 逐字节一致率 100%，
   `obj_id`、`obj_ptr`、`object_score_logit` 最大差异均为 0。
3. **即使把旧诊断包当作上界，纯 AMG+grid 也无法通过稳定轨迹门槛。**
   逐帧 Oracle 有独立信号，但固定单轨迹和固定 4 轨迹集合均低于 P1，
   覆盖仅 51.52%，只有 168/409 个任务存在正轨迹。

## 全量完整性

- 文件：409/409；帧数：22,165；GT-present：17,950；GT-empty：4,215。
- 记录：741,251；shape/frame-range/frame-order 全部通过；重复键 0。
- `obj_ptr`、`maskmem_mean` 有限且非零率：100%。
- `score` 唯一值为 `1.0`，确认不能作为质量分。
- manifest SHA256：
  `10c9cde5a6efc22cca6b3b62e458a116ba7bc6a2f5f5e6cd9d81f508a423262e`。

## 非 K8 诊断上界

以下均为 exact96 expression-macro J&F，完整帧分母；EMPTY 单列。

| 池 | 绝对 J&F | 相对 P1 |
|---|---:|---:|
| P1 baseline | 60.09645 | 0 |
| 旧 P1+SAM3+AMG + KEEP | 74.23587 | +14.13942 |
| 新混合点轨迹 + KEEP | 74.44456 | +14.34811 |
| 联合池 + KEEP | 79.50513 | +19.40868 |
| 联合池 + EMPTY | 89.11259 | +29.01614 |

联合池相对旧池的独立逐帧 Oracle 空间为 `+5.26926`，
任务级 bootstrap 95% CI `[+4.15197, +6.51980]`。这是逐帧 Oracle，不是
可部署收益。

混合池覆盖：逐帧 68.54%，任务宏平均 63.35%，225/409 个任务有正轨迹。
固定单轨迹的 present 分母 J&F 为 47.87；由 GT 选出的固定 4 轨迹集合
完整分母为 67.54，但它依赖表达相关的 P1 分支种子，且集合选择是
Oracle 诊断。

## 语言无关 pure AMG+grid 对照

从同一批非 K8 包中后验剔除 `p1_branch_*` 种子，保留 AMG 与 grid：

| 指标 | 数值 |
|---|---:|
| 逐帧覆盖率 | 51.52% |
| 任务宏覆盖 | 48.56% |
| 正轨迹任务 | 168/409 |
| 固定单轨迹 present J&F | 39.89940 |
| 固定 4 轨迹集合完整 J&F | 55.96780 |
| 固定集合相对 P1 | -4.12865 |
| 联合池独立逐帧 Oracle（相对旧池） | +4.78846 |
| 该增量任务级 bootstrap 95% CI | [+3.70235, +6.00610] |

结论：AMG+grid 提供了可观的逐帧候选空间，但没有形成高于 P1 的稳定轨迹或
稳定固定集合；不能把逐帧 Oracle 空间当作可训练身份信号。

## 前缀因果取证

- 非 K8 默认配置下，完整视频与 8 帧前缀仅 65.0% 记录完全一致；
  frame 0 为 100%，frame 1 起出现分歧。
- 同一 8 帧前缀重复运行：930/930 记录逐字节一致，证明具有确定性。
- task3 完整视频重复运行：3,187/3,187 记录与原完整包逐字节一致。
- 原因：`max_obj_ptrs_in_encoder=min(num_frames, 16)` 同时改变对象指针
  容量和时间位置编码归一化，导致输出依赖完整视频长度。
- 设置 `SAM3_MAX_OBJ_PTRS=8` 后，task3 完整视频与 8 帧前缀：
  318/318 记录完全一致，`obj_ptr` 最大绝对差 0。

因此已停止把旧包当 Gate 0；新的严格 K8 全量提取写入：
`point_track_gate0_k8_folds1to4_v1`。

## 例外披露

全量提取继续保留并披露以下资源例外：

- task137：`max_objects=32` + `SAM3_TRIM_MEMORY=1`
- task187：`max_objects=16`、`amg_seeds=12`、`grid=3`
  + `SAM3_CPU_CONNECTED_COMPONENTS=1` + `SAM3_TRIM_MEMORY=1`
- task217：`max_objects=48` + `SAM3_CPU_CONNECTED_COMPONENTS=1`
- task412：`max_objects=28`、`amg_seeds=28`、`grid=3`
  + `SAM3_TRIM_MEMORY=1`

所有新提取均固定 `SAM3_MAX_OBJ_PTRS=8`，只使用 GPU1–3。

## 判决

**诊断池 Gate 0 不通过，禁止训练文本—轨迹重识别器。** 需要等严格 K8
409 个包完成后重跑相同审计；只有 K8 包在完整分母、固定轨迹/集合、
逐折与视频 bootstrap 上显示显著独立稳定收益，才允许进入轻量重识别训练。

远端原始明细：

- `point_track_gate0_full_audit_v1/{report.json,per_frame.csv,per_task.jsonl}`
- `point_track_gate0_non_p1_audit_v1/{report.json,per_frame.csv,per_task.jsonl}`
- `point_track_gate0_prefix8_v1/parity.json`
- `point_track_gate0_prefix8_repeat_v1/prefix_repeat_parity.json`
- `point_track_gate0_full_repeat_v1/parity_task3.json`
- `point_track_gate0_k8_prefix8_v1/parity.json`

