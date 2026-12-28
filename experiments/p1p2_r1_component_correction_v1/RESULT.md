# P1/P2 R1 Pixel-Correction Objective: Valid Negative Result

## Verdict

- Status: **not passed; stop this specific mechanism**.
- Evidence class: **B**, a bounded negative result against the
  pixel-correction objective. It does not reopen the old threshold-scan
  or P1-v2 routes.
- Decision: `STOP_PIXEL_CORRECTION_OBJECTIVE`.
- Official, external-domain, `valid793`, `v4`, and `extra223` were not read.

## Frozen Setup

- Source pool: the exact frozen CCMF candidate rows, `217,036` rows over
  `529` tasks / `28,247` frames; 496 clean features; `K=8`; no new
  candidate generation or model architecture.
- Fixed fitting sample: `r1_train260`, 52 tasks per video fold, plus a
  video-isolated held-out natural sample `fresh32`. R0 natural/error
  diagnostics were excluded from fitting.
- Controls: `old_matched` (same features/folds/weights, delta J&F/J/F
  regression), `value_matched` (four pixel-ratio heads, fixed
  `value > 0`), and `frozen_v3_v5` (original fixed `score >= 1.0` path).
  The two matched arms share the explicitly supervised A-presence and
  candidate-IoU>=0.5 heads; CLEAR stays on the frozen independent
  presence path.
- No threshold scan, epoch scan, new features, online GT, future frame,
  or online Qwen was used.

## Corrected Source Results

The valid evaluation replay is `eval_audit_v1/r1_report_corrected.json`;
the preserved run2 predictions and models were not retrained or altered.
All J/F/J&F values below are percentage points.

| Slice | P1 baseline J&F | value ΔJ&F | old_matched ΔJ&F | frozen v3/v5 ΔJ&F |
|---|---:|---:|---:|---:|
| r1_train260 OOF | 63.7713 | **-0.3018** | +0.1784 | +0.4890 |
| fresh natural32 | 58.9604 | **-0.7770** | -0.2918 | -0.9488 |
| r0 error24 | 12.2063 | **+2.4341** | +6.0927 | +28.4623 |
| high-P1 >=80 (210 tasks) | 91.8472 | **-0.7070** | -0.4543 | -0.5964 |

`value_matched` five-fold r1-train deltas:
`-1.6288 / +0.2859 / +0.1450 / +0.5914 / -0.9024` (two folds negative).
The independent auditor recomputed all rows and confirmed the source
baseline `P1 all529 = 61.26771077677067`.

## Mechanism Diagnostics

- `r1_train260` candidate positive-vs-nonpositive AUROC:
  `value_matched 0.5088` vs `old_matched 0.6045`.
- `fresh32` AUROC: `value_matched 0.4815` vs `old_matched 0.5716`.
- Rank-top1 / GT-oracle top1 task-macro J&F:
  - r1-train: `-1.3133 / +2.7505`, oracle gap `4.0638`;
  - fresh32: `-1.2006 / +1.8457`, oracle gap `3.0463`;
  - error24: `+2.9845 / +41.5268`, oracle gap `38.5423`.
- A branch on r1-train: `value_matched` selected 1 frame, GT-present 1,
  candidate-IoU>=0.5 0, precision `0.0`; frozen selected 166,
  GT-present 134, IoU>=0.5 40, precision `0.2410`. The explicit A
  heads therefore did not recover the A branch.
- CLEAR remains independently risky: the corrected replay preserves
  the fixed clear path and still has `161` false clears in r1-train
  (111 true clears / 161 false clears), so gains cannot be attributed
  to a repaired presence decision.

## Gate Outcome

The predeclared gate failed on all major requirements:

- fresh32 did not reach `+1.8`;
- error24 did not reach `+3.0`;
- r1-train five folds were not all positive;
- value did not beat old_matched on either r1-train or fresh32;
- high-P1 degraded by `-0.7070`;
- A recovery/precision degraded on r1-train;
- candidate AUROC did not beat old_matched on either natural slice.

The only passed checks were the frozen-boundary unit check, all-metric
range check, high-P1 GT-empty false-recovery non-increase, and the
fresh A slice remaining at zero (no new A recovery to lose). These do
not support promotion.

## Artifacts

- `run2/r1_report.json`: preserved execution output; it is invalid for
  metrics because it mixed J/F fractions with CLEAR percentage units.
- `eval_audit_v1/r1_report_corrected.json`: valid evaluation replay.
- `eval_audit_v1/evaluation_audit.json`: unit/formula and source-hash audit.
- `eval_audit_v1/replay_policy_rows.npz`: frame-level replay rows.
- `run2/r1_predictions.npz`, `run2/r1_models.joblib`: frozen run2
  predictions/models (no retraining).
- `run1_harness_failure/r1_run.log`: preserved pre-fit KeyError failure
  (`task_exp_id` read from the wrong object); no model was fitted in
  that attempt.

## Next Action

Do not tune this objective, thresholds, epochs, or feature list. Move
back to the rescue taskbook's next evidence-bearing mechanism only after
freezing a new falsifiable hypothesis and its own source gate. Preserve
the R0 full source replay (`+1.827290`) as a non-promoted historical
reference because its natural/risk slices already failed.
