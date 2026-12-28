# Independent Audit of R1 Pixel-Correction MVP

Auditor: independent subagent (separate context), read-only review.

## Pre-Run Audit

1. First review returned **FAIL**: the draft omitted explicit
   GT-present/candidate-IoU>=0.5 supervision for A, used a precision
   surrogate as an IoU statement, used `>1.0` instead of frozen
   `>=1.0`, lacked a one-shot run lock, and allowed inherited thread
   counts above four.
2. Corrections added to the training script and contract:
   - shared explicit present/IoU>=0.5 HGB classifiers on the 260
     supervised tasks;
   - `value_matched` and `old_matched` use `>0`, frozen v3/v5 uses
     `>=1.0`;
   - atomic `.r1_run.lock` before data/model work;
   - unconditional four-thread environment settings before NumPy/sklearn;
   - CLEAR remains the frozen independent presence path.
3. Second review returned **PASS** for the pre-run contract/code.

## Harness Replay Audit

- Run1 (`p1p2_r1_component_correction_v1/`) exited before label
  construction or fitting with `KeyError: task_exp_id` because metadata
  was read from `data` instead of the frozen `pool.npz`. It is retained
  as an engineering failure and never counted as a hypothesis result.
- Run2 (`p1p2_r1_component_correction_v1_run2/`) completed after reading
  task metadata from `pool.npz`. Its model fitting and stored
  predictions are preserved.
- The evaluation audit found that run2's report mixed J/F `[0,1]` with
  CLEAR `0/100`, producing impossible J&F values above 100 and
  `10000` on cleared GT-absent frames. This is an evaluation-unit bug,
  not a model-fit bug.
- Independent review of the corrected replay script initially returned
  **FAIL** because it reused the original `50*(J+F)` assembly; the
  replay was changed to preserve the original selected rows and clear
  mask, but recompute policy J/F in percentage points with
  `J&F = 0.5*(J+F)`. The next review returned **PASS**.

## Post-Run Independent Recompute

The independent auditor read the raw saved predictions and
`replay_policy_rows.npz` and recomputed:

- all 28,247 frame rows and 529 task denominators;
- all 546 CLEAR frames: GT-present J&F `0`, GT-absent J&F `100`,
  maximum formula error `0`;
- all529 P1 J&F `61.26771077677067`;
- `value_matched` vs `old_matched` and `frozen_v3_v5` slice deltas;
- five-fold deltas, AUROC, A counts/precision, high-P1 and action
  decisions;
- source/artifact hashes and the frozen run2 predictions/models.

Audit result: **PASS for the corrected evaluation replay; experiment
gate FAIL (`STOP_PIXEL_CORRECTION_OBJECTIVE`)**. No external or sealed
split was read.
