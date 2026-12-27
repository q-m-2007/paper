# EXP_POINT_TRACK_CAUSAL_RESEED_20261228

## Hypothesis

Static frame-0-only pure AMG+grid seeding misses targets that appear later and
misses small frame-0 targets. Running frozen AMG+grid at each causal K=8 clip
start and propagating only inside that clip should increase stable candidate
coverage without future-clip access.

Competing explanations:

- missing targets are genuinely absent from AMG proposals;
- added clip-local tracklets increase candidate count but cannot be associated
  across clips;
- coverage gain comes at unacceptable EMPTY/background cost or compute cost;
- apparent gain is an enriched-subset or GT-Oracle artifact.

## Matched comparison

- Data: MeViS train529 folds 1–4; frozen 409 task manifest.
- Pilot: fixed 48 tasks, 12 per fold, 6 highest static unmatched-gap plus
  6 deterministic random controls per fold.
- Baseline: static pure AMG+grid strict-K8 pool, frame-0 seeds only.
- Interventions:
  - clip-local reseed tracklets only;
  - static-priority union capped at 48 per frame;
  - GT-greedy union capped at 48, diagnostic only;
  - uncapped union, feasibility only.
- Candidate budget: at most 48 per frame. Compute is not matched: clip-reseed
  runs AMG/session once per clip and must be reported as a higher-cost arm.

## Metrics and gates

Primary:

- exact96 GT instance one-to-one match at IoU >= 0.5, complete GT-present
  denominator;
- candidate pool recall micro/macro, precision, and GT-empty nonempty rate;
- recovery for the six pre-registered static failure buckets;
- paired task-level recall delta, 95% video bootstrap CI, fold-by-fold sign.

Causal checks:

- `future_clip_violations == 0`;
- prefix truncation at 8/16/24 frames equals full output for every retained
  record and all mask/token arrays;
- no GT-derived value is used as an inference input.

Upgrade to 409:

- 48/48 pilot complete and structural/config checks pass;
- prefix causality passes;
- static-priority union task-mean recall gain >= +12 pp with CI lower bound
  > +5 pp;
- all four folds positive and zero or negligible losses;
- late-birth normal recovery >= 70%, with positive late-birth-small and
  post-match-drift recovery.

Immediate abort:

- any future-clip, config, duplicate-key, or prefix mismatch;
- CI lower bound <= +5 pp, two folds non-positive, or late-birth-normal
  recovery < 50%.

Passing the upgrade gate only allows full 409 candidate extraction. It does
not pass Gate 0 and does not authorize G1 selector training.

