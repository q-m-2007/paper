# P1/P2 R1: Pixel-Correction Value Decomposition

Date: 2026-12-28
Scope: one targeted learning-objective validation. No threshold search.

## 1. Question

Replace the existing CCMF `delta J&F` regression objective with an explicit
pixel-correction value decomposition on the exact old candidate pool, using
the same 496 clean features and the original frozen P1.

The tested mechanism is:

```text
D+ = C \ P                 (added candidate pixels)
D- = P \ C                 (removed original pixels)
TP+ = |D+ intersect G|     FP+ = |D+ \ G|
TP- = |D- intersect G|     FP- = |D- \ G|
```

For each row, train four ratio heads on `TP+/|D+|`, `FP+/|D+|`,
`TP-/|D-|`, and `FP-/|D-|`. A zero denominator is invalid and excluded from
that head's fitting, never replaced with a synthetic positive target.

The fixed value score is:

```text
rate_pair(a, b) = normalize(clip(a, 0, 1), clip(b, 0, 1))
good_add = rate(TP+) * |D+|
bad_add  = rate(FP+) * |D+|
good_del = rate(TP-) * |D-|
bad_del  = rate(FP-) * |D-|
value = (good_add + bad_del - bad_add - good_del)
        / max(|P union C|, 1)
```

`|P union C| = |P| + |D+|` is known from the two masks. The denominator is
clipped only at `1`; no absolute candidate size is used as a score bonus.
For non-A candidate replacement, `value > 0` is the fixed no-action decision
boundary. This score is an area-normalized pixel-correction surrogate, not
an exact Jaccard delta: without GT area or GT intersection it cannot identify
whether a P1-empty candidate has IoU >= 0.5. It is therefore never used as
the A branch's IoU decision.

P1-empty A recovery uses two additional, explicitly supervised binary heads:

```text
present_y = 1[G is nonempty]
iou_ge_0p5_y = 1[G is nonempty and exact96 J(C, G) >= 0.5]
```

Both heads are trained on the same 496 clean features, folds and row weights
as the matched controls. The A branch invokes a candidate only when the
frame-aggregated `present_prob >= 0.5` and the selected non-P1 candidate has
`iou_ge_0p5_prob >= 0.5`. Among eligible A candidates, ranking uses
`iou_ge_0p5_prob`; there is no post-result probability-threshold search.
The presence target is frame-level and uses absent frames as independent
negatives; the IoU target separately marks GT-present, IoU>=0.5 candidates,
and excludes P1 rows from fitting. The two explicit A heads are shared by
`old_matched` and `value_matched` so their difference remains isolated to the
non-A prediction objective.

All ratios are clipped to `[0, 1]` and normalized pairwise before applying the
formula. Rows with `|D+|=0` or `|D-|=0` are excluded from the corresponding
ratio-head fit and contribute exactly zero through the zero area multiplier;
they are never converted to synthetic positive labels. The implementation
asserts that every valid pair sums to one and that all scores are finite.

## 2. Frozen assets and controls

- Same candidate rows and exact masks as
  `ccmf_candidate_dataset_v1/train529.npz` (`217,036` rows, `529` tasks,
  `28,247` frames).
- CPU reconstruction audit passed: all rows rebuilt from P1, K8 and
  `comp_pack` 16x16; max candidate J/F error `2.98e-8`, J&F error
  `3.82e-6`, area mismatch `0`.
- Pixel ratio targets are loaded from training-side GT only for the 260
  selected `r1_train` tasks. In each outer fold the four remaining folds
  (208 tasks) fit the model; GT from the held-out fold and the other fixed
  slices is not a fitting input. Candidate reconstruction and D+/D- areas are
  mask-only.
- For offline A diagnostics, candidate IoU is the exact96 `J`, which the
  frozen scorer defines as binary mask intersection-over-union. It is never
  an inference feature.
- CLEAR keeps the frozen independent presence path (`empty_absent` with the
  fixed hysteresis); it does not read the R1 value or the two A heads.
  `frozen_v3_v5` keeps the original frozen A score gate. A recovery for the
  two matched controls uses the explicit present and candidate-IoU>=0.5
  heads above.
- Matched controls:
  - `old_matched`: same 496 features, same sample/folds/weights, three
    HGBRegressor heads (`delta J&F`, `delta J`, `delta F`), original
    fixed objective, zero action boundary, and the shared explicit A heads.
  - `value_matched`: same features/sample/folds/weights, four HGBRegressor
    ratio heads, fixed value score, zero action boundary, and the same shared
    explicit A heads.
  - `frozen_v3_v5`: existing frozen OOF calibration scores at their
    original fixed threshold and frozen A path, reference only.
- No new features, no text-swap synthetic labels, no additional threshold
  gate beyond the required explicit A heads, no epoch scan, no threshold
  scan, no official run.

## 3. Fixed small sample and isolation

The following selections use only video/expression hashes and exclude all
R0 diagnostic tasks (`natural32` and `error24` from
`p1p2_ccmf_rescue_mvp_v1/r0_source/source_sample_manifest.json`):

- `fresh32`: first 32 remaining tasks by
  `sha256("p1p2-r1-fresh-natural-v1|video|exp_id")`; held out from all
  fitting and used as the primary unseen natural sample. Assert video
  isolation against `r1_train`.
- `r1_train`: 52 tasks from each of the five original video folds selected
  by `sha256("p1p2-r1-train-v1|video|exp_id")`, excluding R0 diagnostics
  and `fresh32`: `260` tasks / `52` per fold. Assert that no video spans two
  folds and that R0 diagnostics do not enter fitting.
- `r0_natural32` and `r0_error24`: historical diagnostics only, never used
  for fitting or model selection.
- `high_p1_ge80_all529`: all tasks whose frozen P1 task-macro J&F >=80;
  safety diagnostic only.

All latent model/hyperparameter choices are fixed from the original v3
clean feature budget before any R1 metric is inspected. There is no
post-result threshold or model selection.

## 4. Evaluation and stopping rule

Report for every control and every slice: exact96 task-macro J, F, J&F,
J&F delta relative to frozen P1, Win/Lose/Tie, worst task, candidate
rank-top1 and GT-oracle top1 task-macro gains plus their gap, candidate
positive-vs-nonpositive AUROC, actual Q action J&F, CLEAR counts, GT-empty
false recovery, A GT-present / candidate-IoU>=0.5 recovery, and high-P1
protection. The two matched policies use their fixed `value > 0` boundary and
the fixed explicit-A boundaries `present_prob >= 0.5` and
`iou_ge_0p5_prob >= 0.5`. The frozen policy uses its original `score >= 1.0`
boundary and frozen A path. There is no threshold or epoch scan.

The single R1 validation is rejected immediately if any of these fail:

1. `fresh32` J&F delta is below `+1.8` or `r1_train` OOF has a
   non-positive fold;
2. `r0_error24` diagnostic J&F delta is below `+3.0`;
3. `value_matched` does not beat `old_matched` on `r1_train` OOF and
   `fresh32`;
4. `high_p1_ge80_all529` J&F delta is negative or GT-empty false
   recoveries increase beyond the frozen baseline;
5. A GT-present recovery is lost or candidate-IoU>=0.5 precision in the
   A slice falls below the frozen baseline on either `r1_train` or `fresh32`;
6. the pixel-correction score's candidate positive-vs-nonpositive AUROC does
   not exceed `old_matched` on both `r1_train` and `fresh32`.

If any source gate fails, stop this pixel-correction objective and do not
run full529 or external. If source gates pass, external train small-sample
replay and the original two-domain non-degradation gate are still required
before any full run.

## 5. Execution lock

- The first remote attempt exited before target construction or model fitting
  because the draft read `task_exp_id` from the wrong object (`data` instead
  of the frozen task pool). Its log and `.r1_run.lock` are preserved in
  `p1p2_r1_component_correction_v1/`; those files are an engineering failure,
  not an experiment result. The valid run writes only to the separate
  `p1p2_r1_component_correction_v1_run2/` directory.
- CPU only on an authorized remote worker; GPU0 is untouched. Maximum four
  threads per BLAS/OpenMP library, set unconditionally before NumPy/sklearn
  import.
- The script atomically creates `.r1_run.lock` before loading or fitting and
  aborts if any output or lock already exists. A failed run cannot be
  silently overwritten or rerun into the same result directory.
- Frozen model hashes and fixed threshold values are checked before fitting.
- Raw four-ratio predictions, normalized ratios, `value`, present/IoU A
  predictions, d+/d- areas, training-only targets/valid masks, and
  eligible-task masks are saved for independent recomputation.
- No sealed split (`valid793`, `v4`, `extra223`, external valid, official
  label) is read. No online GT, future frame, or Qwen input is introduced.
