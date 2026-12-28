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

## Best verified five-fold selector attempt

- Experiment: listwise clip-level MLP with explicit KEEP over geometry,
  motion, RefDINO and candidate features.
- Result: `ΔJ&F = +0.05891`; folds
  `-0.05655 / -0.19294 / +0.31036 / +0.06098 / +0.24137`; worst fold
  `-0.19294`; 205 Win / 127 Lose / 197 Tie.
- Status: rejected by the all-folds-positive and `+1.8` gates.
