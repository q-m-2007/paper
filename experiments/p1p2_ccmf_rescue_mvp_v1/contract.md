# P1/P2 frozen CCMF rescue MVP contract

Date: 2026-12-28
Status: P0/R0 contract; no model change and no official submission.

## 1. Goal and constraint

The immediate question is whether the frozen 2026-12-18
`P2-frozen-empty-a-ccmf-v1` policy is a real, reusable improvement over the
frozen original P1 and old P2. This is an exact cached replay, not a new
method search.

- Keep the original P1-D17 action semantics `0/1/2/3/4/6`, K=8 causal clips,
  original Qwen-anchor protocol already embedded in the frozen P1 cache, and
  no online Qwen in the P2 rule.
- Do not alter thresholds, features, candidate generation, model order, or
  denominator. Do not run a new GPU job.
- Never read sealed `valid793`, `v4`, `extra223`, external valid, or official
  hidden labels for fitting, slicing, or selection.
- Preserve a one-command rollback to P1-only: every policy is reconstructed
  from the same frozen frame/candidate scores, with `P1` as the zero-action
  state.

## 2. Hypothesis and competing explanations

**H-R0:** The frozen `P2-frozen-empty-a-ccmf-v1` policy preserves a real
source gain and its gain is decomposable into three causal components:

1. CLEAR removes P1 non-empty predictions on truly absent targets;
2. A uses the frozen existence gate before recovering `P1-empty ->
   Always-nonempty`;
3. CCMF combines `min(v3, v5)` component quality and selects only
   high-supported whole/component candidates.

Competing explanations:

- the previous `+1.8273` is an in-sample leakage artifact from averaging
  fold models instead of using saved OOF predictions;
- fold assignment changed after the frozen run;
- B union/component actions explain most of the gain, while CLEAR/A alone do
  not;
- the source gain does not transfer to external train data because the
  required frozen input schema cannot be reproduced.

## 3. Frozen assets and protocol

- Frozen manifest:
  `/mnt/data0/qiaomai/Documents/reports/p2_identity_metric_v1/frozen_p2_manifest_2026-12-18.json`
  and the seven model SHA256 values listed in `frozen_assets.json`.
- Source data: the 529 MeViS train tasks and exact96 labels already used by
  the frozen policy. The saved OOF score files are used directly; the
  full-fold `models.joblib` ensembles are never applied to their own training
  rows.
- Fold mapping: `h = sha256("samwise-p2-counterfactual-v1|" + video)`,
  `fold = int(h[:8], 16) % 5`. This is the mapping used by the frozen model
  builders. The later full529 candidate-recovery fold manifest is a separate
  route and is not mixed into this evaluation.
- Thresholds (exact JSON floats):
  - CLEAR enter `0.4519179178628365`, exit `0.3163425425039853`;
  - A `0.5 * u2_hgb + (1/6) * sum(3 ET seeds)` and gate
    `0.7496240210807781`;
  - CCMF `min(v3, v5) >= 1.0`;
  - action priority `CLEAR > CCMF`; A and B are separate when comparing
    `full`, `full_no_b`, and component-only policies.
- Source scoring: exact96 `J&F`, expression macro with all 529 task
  denominators and all frames, including empty predictions.
- Source sample: 32 videos selected deterministically by SHA256; error set:
  24 disjoint expressions ranked only by frozen P1 error mass plus candidate
  oracle headroom, never by the new model's score.

## 4. R0 comparison arms

All arms use the same frame table, labels, model scores, and denominator:

1. `P1`: frozen original P1, zero action.
2. `CLEAR-only`: CLEAR only.
3. `A-only`: frozen A gate + CCMF on `P1-empty & Always-nonempty` only.
4. `B-only`: frozen CCMF on `P1-nonempty & Always-nonempty` only.
5. `CCMF-only`: A + B, no CLEAR.
6. `full_no_b`: CLEAR + A, no B.
7. `full`: CLEAR + A + B.
8. Old supported-always reference: only if its frozen exact96 action cache
   can be aligned with the same denominator; otherwise report the missing
   alignment explicitly rather than inventing it.

## 5. Gates and rollback

- P0 pass: all seven manifest SHA256 values match; source OOF score tables
  cover 529/529 tasks and 28,247/28,247 unique `(task, frame_pos)` rows;
  labels and score row keys match exactly; `full` reproduces
  `1.8272896250261015` and `full_no_b` reproduces `1.553683433274245`
  within `1e-6`.
- R0 source report: full/component metrics, per-expression rows, action
  counts, GT-empty false-action counts, Win/Lose (positive/negative tasks),
  video-cluster bootstrap intervals, worst task/fold, natural and error
  subsets.
- R0 external status: DAVIS/YTVOS train samples may be reported only if the
  exact frozen P1, K8-always, labels, and all model feature schemas are
  available and match. Otherwise record a concrete blocker; do not treat
  the different-schema `p2_cross_domain_train_v3` pack as the frozen model.
- If any threshold or model hash differs, stop and report the exact asset,
  not a model result.
- No promotion or official submission follows from R0. A later R1 may alter
  only the demonstrably losing component, under a separate contract.

## 6. Expected artifacts

`frozen_assets.json`, `manifest.json`, `source_policy_report.json`,
`source_per_expression.csv`, `source_action_rows.npz`,
`external_small_sample_manifest.json`, `report.md`, `audit.md`.
