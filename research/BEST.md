# Best Verified Comparable Results

## Current best (historical 409-only, NOT final five-fold)

- Experiment: audited `clip_set_selector_v2` IoU 2-epoch, fixed margin
  `1.25` arm.
- Split: MeViS `train529` video-grouped folds 1–4 only (409 tasks, 22,165
  frames), exact96, full-frame expression macro.
- Result: `ΔJ&F = +0.41130`; folds
  `+0.42565 / +0.00230 / +0.04818 / +1.10666`; worst fold
  `+0.00230`; 95% video bootstrap CI `[-0.08151, +0.96906]`.
- Status: insufficient and not a five-fold OOF result. Target gap remains
  `1.38870` J&F on this protocol; official and external-domain results were
  not run.

## Full529 candidate evidence (diagnostic)

- Sorted-union v2 audit: 529/529 tasks, folds `120/113/92/100/104`,
  all integrity/config/order checks PASS.
- P1 exact96 GT-present task macro: `59.83933`.
- Per-frame new-pool oracle: `83.12230` (`+23.28297`); fixed four-track-set
  GT oracle: `74.72474` (`+14.88541`); single-track GT oracle: `52.63671`
  (`-7.20261`). All are non-deployable diagnostics.
- Full529 candidate OOF AUROC: `0.75961` (folds all `>0.749`).
- Causal current-clip set oracle (v4, P1-first, P1-empty frozen):
  `replace_k4` all-frame `+14.42542`, GT-present `+16.31758`, folds
  `13.580 / 13.637 / 17.572 / 14.219 / 13.672`; `union_p1_k4`
  all-frame `+6.14108`, GT-present `+7.41572`.  These are diagnostic
  headroom numbers, not deployable model scores.
- Formal audited causal clip-set selector v2 is negative and is NOT a
  best result: A1 `-1.45845`, A2 `-1.57914`, A2-safe `-1.51695`,
  A3 `-0.71148` J&F.
- Text-counterfactual diagnostic (offline Qwen3-VL 4B, not deployable):
  100 balanced pairs; current-clip counterbalanced identity accuracy
  `64%` correct / `69%` swapped, text-order sensitivity `77%`, margin
  shift `+0.539` CI `[0.378,0.699]`.  Correct-text Oracle-gated mean
  clip gain `+14.916` diagnostic only.  This is evidence of signal, not
  a new best system.
- Natural full529 Top16 semantic reranking (offline Qwen3-VL 4B):
  actual real-text `-6.35510` J&F; Oracle-gated `+0.71261`, below the
  `+1.8` stop line.  No method is promoted.

## Best verified five-fold selector attempt

- Experiment: listwise clip-level MLP with explicit KEEP over geometry,
  motion, RefDINO and candidate features.
- Result: `ΔJ&F = +0.05891`; folds
  `-0.05655 / -0.19294 / +0.31036 / +0.06098 / +0.24137`; worst fold
  `-0.19294`; 205 Win / 127 Lose / 197 Tie.
- Status: rejected by the all-folds-positive and `+1.8` gates.
- Candidate-selection diagnosis added no new best: raw SAM3 token
  identity head and single-candidate Qwen both fail; the best verified
  deployable result is unchanged.

## P1/P2 R1 objective audit (not promoted)

- The only new R1 result is a negative result: the pixel-correction
  objective `value_matched` failed its predeclared gate on the fixed
  `r1_train260` + `fresh32` sample. After correcting the evaluation
  unit formula, r1-train OOF was `-0.301762` J&F, fresh32 `-0.777048`,
  error24 `+2.434112`, and high-P1 `-0.707034`; five folds were not all
  positive. It does not replace any prior best result.
- Independent audit verified the corrected replay and preserved run2
  predictions/models. `eval_audit_v1/` is authoritative; raw
  `run2/r1_report.json` is invalid for metric claims.
- Historical R0 full source replay (`+1.827290`) remains source-only
  and non-promoted because `natural32 +0.492611` and high-P1
  `-0.596397` fail. No official or external score is available.

## Delayed target-commitment diagnostic (negative timing route)

- The latest train529-only diagnostic did not promote any delayed
  policy. `wait8`, same-branch `roll8`, and same-branch `persist2`
  changed all529 ΔJ&F relative to m0 by `-0.0189`, `-0.0443`, and
  `-0.0957`; no causal policy met the positive all529 gate.
- The `oracle_first_positive` timing upper bound was `+0.3902` all529 /
  `+0.3201` high-P1, while removing all negative actions was `+0.7240` /
  `+0.5407`. The gap is a target ranking/filtering problem, not a
  waiting-time problem.
- The route is stopped for the current features. The next change needs a
  new causal identity/ranking signal, not another temporal threshold.

## SAMWISE internal dual-path audit (mechanism evidence, not deployed J&F)

- On the fixed 100 train-side counterfactual pairs, raw no-memory branch
  target-other AUROC `0.8741` and paired-both `0.72`, versus final P1
  `0.8428 / 0.61`; memory branch `0.8451 / 0.61`. No-memory was
  exclusively correct in `15/200` real queries vs memory `2/200`.
- The signal is text-conditioned (real abs margin `0.578` vs neutral
  `0.225` and shuffled `0.234`), with exact M0 baseline parity on 40
  overlapping rows.
- This does not replace the best deployed result: it is an internal
  mechanism result on a GT-enriched fixed pair set. No natural full529
  J&F or external-domain claim is made.
