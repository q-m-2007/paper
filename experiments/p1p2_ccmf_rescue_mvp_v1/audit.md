# Independent Audit

Date: 2026-12-28
Verdict: **PASS for the frozen source R0 replay only**

The independent auditor recomputed the metrics from the saved
per-expression CSV and checked the generated NPZ, JSON, manifest hashes, and
execution-script hash.

## Verified

- Manifest `script.sha256` is
  `deb51192460bae7083e496de7a8621e65e7382baf7e5d9130d0ef6c735834605`
  and matches `r0_source_replay.py`.
- The seven model SHA256 values in `frozen_assets.json` match the frozen
  2026-12-18 manifest. The remote replay checked the actual files before
  scoring.
- Coverage is exactly 529 tasks and 28,247 unique frames. Score and candidate
  tables align row-for-row with the frozen labels.
- `full` is `1.8272896250261015` J&F and `full_no_b` is
  `1.553683433274245`; both are exact matches to the frozen OOF record.
- The five folds of `full` are
  `1.530505 / 2.061811 / 1.160844 / 1.329517 / 3.033468`; Win/Lose is
  `155 / 123`, worst fold is fold 2 at `1.160844`.
- Action counts are `546` CLEAR plus `2,482` CCMF = `3,028` actions. The
  all-529 GT-empty action count is `571`.
- The external blocker is real. DAVIS `boxing-fisheye` has three frame
  differences between the two P1 mask caches (`1` at raw code 2 and `2` at
  raw code 3); both YTVOS two-video checks pass. No external score is
  reported, and the different-schema `p2_cross_domain_train_v3` table was
  not substituted.

## Evidence Boundary

This audit covers only the frozen source replay. It does not establish
generalization or promotion.

- Source `high_p1_ge80` is `-0.5964` J&F, bootstrap 95% CI
  `[-1.0155, -0.2456]`, worst task `-27.9177`.
- The fixed natural32 subset is `+0.4926` J&F, below the `+1.8` small-sample
  gate. The error24 subset is `+28.4623`.
- External R0 cannot run until the exact frozen feature tensors are
  reconstructed and the DAVIS P1 mask-cache mismatch is reconciled.
- No official submission or main-code change was made.
