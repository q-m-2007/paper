# ICME / RVOS Research State

Updated: 2026-12-28 12:10 CST

- Current route status: stopped at the five-fold selector gate. The
  full529 causal candidate pool and its audits are complete, but no causal
  selector met the required actual `ΔJ&F >= +1.8` with all folds positive.
- Frozen P1 reference: MeViS train529 folds 1–4, all-frame exact96
  expression-macro J&F `60.09645`; strict GT-present task-macro `58.45724`.
- Static pure AMG+grid K=8 Gate 0: FAIL. Frame/one-to-one instance recall
  `66.33%`; GT-Oracle fixed single track `46.85083`; GT-Oracle fixed set
  `64.62320` is non-deployable.
- Failure buckets: late-birth `47.82%` of unmatched instance-frames,
  frame0 miss `37.56%`, post-match drift `14.62%`; small targets `53.12%`.
- Causal clip-start reseed keyframe MVP: static-first 48-candidate union
  +`16.06pp` over static, 21/0/27 W/L/T, CI `[+9.40,+23.50]pp`.
- 48-task clip-local tracker MVP: static recall `32.10%` vs same-budget
  static-priority union `58.74%`, task mean `+23.27pp`, CI
  `[+16.06,+31.07]pp`, 32/0/16 W/L/T, all folds positive.
- Task5 8/16/24 prefix parity: PASS on all record/track arrays;
  `future_clip_violations=0`.
- Full529 strict-K8 pool is complete: static pure fold0 `120/120`,
  clip-reseed fold0 `120/120`, linked full529 `529/529`, sorted union
  `529/529`, and v2 audit PASS on every integrity/config/frame-order check.
- Full529 sorted-union exact96 audit (GT-present task macro): P1
  `59.83933`, new-pool per-frame oracle `83.12230` (`+23.28297`), fixed
  four-track-set GT oracle `74.72474` (`+14.88541`), single-track GT oracle
  `52.63671` (`-7.20261`). Oracle results are diagnostic only.
- Full529 candidate feature table: `1,386,333` rows over `529` tasks and
  `28,247` frames; candidate OOF AUROC `0.75961` (folds `0.75883 / 0.75291
  / 0.75227 / 0.74953 / 0.79584`).
- Five-fold actual selector results: strongest listwise MLP `+0.05891`
  J&F but folds `-0.05655 / -0.19294 / +0.31036 / +0.06098 / +0.24137`
  (worst fold `-0.19294`); geometric/motion HGB best `+0.0055`, not all
  folds positive; raw `obj_ptr/maskmem` text-attention transformer
  `-1.90291`, all folds negative.
- Rejected causal signals: crop-CLIP top-1 (`-34.46` full / `-36.20`
  motion J&F on 409), MaskCLIP patch-pool (`-29.52` mask full / `-28.73`
  mask motion), top-k OOF-score union (`-5.61` at k=1 to `-31.20` at k=8).
- Historical best verified comparable result remains the audited 409-only
  `clip_set_selector_v2` IoU 2-epoch margin-1.25 arm: `+0.41130` J&F
  (folds `+0.42565 / +0.00230 / +0.04818 / +1.10666`); it is not a
  full529 five-fold result and is still `1.38870` below the target.
- No official evaluation was run; `v4`, `extra223`, `valid793`, external
  valid splits and official hidden test remain sealed. GPU0 untouched.
- Selectability audit: the candidate score ranks candidates substantially
  better than random, but the clip-level KEEP/replace decision remains the
  failure point. G1 remains closed.
- Sealed: valid793, v4, extra223, YTVOS/DAVIS valid, official hidden test.

