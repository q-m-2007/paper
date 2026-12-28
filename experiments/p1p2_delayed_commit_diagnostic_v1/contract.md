# P1/P2 Delayed Target Commitment Diagnostic

Hypothesis ID: `p1p2-delayed-commit-v1`

## 1. Question

Can delaying a target switch until causal evidence accumulates over the
arrived K=8 history improve P1/P2 target selection without degrading
high-confidence P1 or natural source tasks?

The main hypothesis is that current per-frame P2 scores can be
overconfident before enough temporal evidence has arrived. A competing
explanation is that the missing information is candidate identity
discriminability, not decision timing: waiting may only lose early gains
or leave the same ranking errors unresolved.

## 2. Matched Frozen Baseline

- Source: the exact frozen CCMF candidate dataset
  `ccmf_candidate_dataset_v1/train529.npz` (`217,036` rows, `529` tasks,
  `28,247` frames), exact96 labels, and the frozen `min(v3, v5)` OOF
  candidate score.
- Baseline `m0`: the original no-CLEAR CCMF policy: best non-P1 candidate
  by frozen score, fixed `score >= 1.0`, A branch only when the frozen
  `a_score >= 0.7496240210807781`, and P1 KEEP otherwise. This must
  reproduce R0 `ccmf_only +1.364845` on all529.
- No candidate generation, feature extraction, model fitting, threshold
  search, epoch selection, CLEAR modification, or sealed split read.

## 3. Causal Delay Controls

All policies use only arrived frames and never revise an earlier mask.
The fixed score boundary remains `1.0`; no new threshold is learned.

- `wait8`: suppress target switches for the first eight frames of each
  task, then run `m0`. This is a trivial delay control and measures the
  cost of waiting without evidence accumulation.
- `roll8`: run a task-local rolling mean of the per-frame best candidate
  score over the last up-to-eight arrived frames carrying the same A/B
  branch hypothesis; allow a switch only if the current frame passes `m0`
  and the same-branch rolling mean is at least `1.0`.
- `persist2`: allow a switch only when the current frame passes `m0` and
  the immediately previous frame passed the same A/B branch evidence
  condition. This tests evidence persistence rather than smoothing.
- `oracle_first_positive` (GT diagnostic only): suppress all `m0`
  switches before the first `m0` switch with positive actual ΔJ&F, then
  preserve all later `m0` decisions. This is the maximum gain obtainable
  from perfectly knowing when premature switches should stop.
- `oracle_first_good_candidate` (GT diagnostic only): suppress `m0`
  switches before the first frame where any non-P1 candidate has positive
  actual ΔJ&F, then preserve later `m0` decisions.
- `oracle_all_negative_removed` (GT diagnostic only): preserve only
  positive-ΔJ&F `m0` actions. This is an upper bound on removing every
  negative action, not a deployable policy.

The oracle policies use training-side GT only to characterize timing
headroom; they are never deployment candidates.

## 4. Data Visibility and Aggregation

- Only `train529`, exact96 labels, frozen CCMF scores, frozen P1/A
  presence scores, candidate masks/labels, and R0 fixed slices are read.
- `natural32` and `error24` use the fixed R0 task IDs. `high_p1_ge80`
  uses all 210 tasks whose frozen P1 task-macro J&F is at least 80.
- Main metric is exact96 task-macro ΔJ&F in percentage points, with
  Win/Lose/Tie task counts and task-level 95% bootstrap intervals.
  Branch-specific A/B timing is diagnostic and is not substituted for the
  full task-macro metric.
- A fixed causal policy supports the accumulation hypothesis only if it
  improves all529 over `m0`, does not degrade `natural32`, does not
  degrade `high_p1_ge80`, and its all529 improvement over `m0` has a
  positive 95% task-bootstrap lower bound. It must also add evidence over
  `wait8`; otherwise the effect is generic delay rather than accumulation.
- If `oracle_first_positive` has no positive all529/high-P1 headroom, or
  no fixed causal policy meets the rule, this update classifies the
  timing mechanism as negative evidence and no learned accumulator is
  trained.

## 5. Runtime and Stop

- CPU only; no GPU0. Expected wall time is under two minutes.
- Outputs are isolated under a new report directory and include raw
  frame rows and per-task diagnostics for independent recomputation.
