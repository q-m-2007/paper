# Pure Track Selectability, Presence, and Linear Gate Diagnostics

日期：2026-12-28。数据：MeViS train529 folds 1–4，409 视频/表达；
严格因果 K=8 特征，不接触封存集。

## Candidate ranking

在独立 pure AMG+grid 池的 GT-present 候选行上，23 个因果特征拟合
折内标准化 LogisticRegression；4-fold OOF candidate beneficial AUROC：

- pooled `0.77407`；逐折 `0.7678 / 0.7624 / 0.7625 / 0.8106`；
- 在已知存在优于 P1 候选的帧上，top1 recall `68.35%`，
  top3 recall `88.52%`。

这证明“有更好的候选时，候选排序”存在可用信号；但帧级“是否应该替换
P1”仍是独立难题。

## Frame gate / regression diagnostic

将候选 top 预测分数/margin、P1 内部质量、定位有效性与冻结 ReferDINO
query 特征合并后：

- 二分类 keep/replace OOF AUROC 提升到约 `0.714`（LR）/
  `0.728`（HGB），但按阈值直接替换仍只得到很小或 fold 不稳定的 J&F；
- 改为对 top candidate 的实际 J&F gain 做 4-fold OOF Ridge regression：
  corr `0.7358`、MAE `13.33`。在阈值 `1.0` 时，全帧 task-macro
  `ΔJ&F = +0.1472`，四折
  `+0.0637 / +0.1650 / +0.0219 / +0.3428`，
  147 胜 / 103 负 / 159 平，替换 4,372 帧。
- 该 `+0.147` 是真实可复现的正方向，但远低于 `+1.8` 目标；且当前只在
  静态 pure 池上，尚未使用 clip-reseed 池。

## Presence / GT-empty safety

- 静态 pure 候选模型最高分作为存在性分数，全帧 GT-present vs GT-empty
  OOF AUROC `0.6440`；但在 P1 empty 帧仅 `0.4951`。
- FPR<=5% 时，全帧存在性 recall 仅 `5.78%`；P1-empty 帧召回 `4.31%`。
- 复用冻结 CLIP presence 76 维特征后，P1-empty 帧 presence AUROC 提升到
  `0.7291`（LR）/ `0.7284`（HGB），FPR<=5% 时 recall 约
  `22.6% / 29.5%`。但 Full-frame task-macro 扫描仍为负：误激活 GT-empty
  帧的代价超过捞回收益，最佳 HGB 点仅约 `+0.03` 且 fold 不稳定。
- 因此 P1 empty 不能直接换成候选；EMPTY/presence 门仍是未通过项。

## Decision

候选排序 + 预期增益回归可以继续作为 G1 诊断主线，但必须先验证
clip-reseed/linked 池是否显著提高候选质量与 gate 收益。不得宣称当前
静态池已达标；不得在 P1-empty 或 GT-empty 安全性未解决时部署。

