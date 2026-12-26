# Independent Review: P2 Generalization Protocol

Date: 2026-12-26

## Verdict

**Do not merge a new P2 patch from this round.**

The audit found no candidate that preserves source gain and improves both
external datasets over P1-only. The existing A+B risk gates are a useful
regularizer, but not a solution to P2 generalization.

## Checks

| Check | Result | Evidence |
|---|---|---|
| Strict causal K=8 | PASS | All replay features come from frozen causal caches; prefix features are causal; no future frames. |
| Current-clip-only interaction | PASS | No future clip, offline global step, or online LLM is introduced. |
| Action creation restriction | PASS | All candidate gates only reject existing A/B actions; they never create an action. |
| Dataset-specific heuristics | PASS | The same source-fitted thresholds are applied to every domain. |
| Target-label leakage into selection | PASS | Thresholds are selected only from train529; target labels are used only for final offline evaluation. |
| `v4` / `extra223` isolation | PASS | Neither dataset's labels or blind split were read. |
| Video-isolated nested CV | PASS | Source folds split by video via GroupKFold; nested gate OOF A `+1.029`, B `+0.284`, worst folds `+0.014 / +0.024`. |
| No source-loss constraint | FAIL for every target-positive patch | Removing Rescue falls to `60.990`; strict gates lose `19.1%` of fresh70 gain. |
| Beats P1 on both external sets | FAIL for every source-safe patch | A+B gated with Rescue is `70.76 / 68.88` versus P1 `70.92 / 69.14`. |
| Numeric integrity | PASS after review fixes | Rebuilt source 181-d B features equal the training cache exactly (`max diff = 0`); B-head OOF predictions equal the saved cache exactly; weighting uses all 529 tasks; B-head perturbations evaluate only B rows. |

## Review Notes

- The earlier production gate OOF report (`A +1.014`) is reproduced within
  `0.015` by the independent nested implementation (`+1.029`).
- The proxy score is useful for ranking, not final acceptance: ungated
  A-only is proxy-positive on DAVIS (`+0.126`) while its official score is
  negative (`-0.06`). Official scoring remains mandatory before promotion.
- P1-only remains the strongest cross-domain fallback. No unseen-domain
  dataset identifier or hard-coded domain switch was introduced.

## Reusable Safe Subtraction

Only `motion` feature removal is low-risk enough to carry forward:

- source OOF `+0.106`, fresh70 `-0.003`, DAVIS `+0.021`, YTVOS `-0.019`.

This is a complexity cleanup candidate, not a claimed generalization gain,
and still needs official confirmation on source before any main-code edit.
