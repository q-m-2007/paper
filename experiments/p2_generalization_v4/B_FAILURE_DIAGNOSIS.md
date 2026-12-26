# P2-B Cross-Domain Failure Diagnosis

Date: 2026-12-26

Scope: read-only diagnosis of the frozen P2-B head and B risk gate. Strict
causal K=8 caches only; no `v4`/`extra223`; no runtime changes.

## Executive Finding

B does not fail because it selects too many frames. It selects nearly the
same fraction of B candidates in every domain (`9.5%-11.5%`). It fails
because:

1. the source-learned decision boundary no longer ranks union actions by
   their real outcome;
2. YTVOS has no monotonic gain/confidence relationship;
3. low mask overlap and large union growth reverse from good repair signals
   on MeViS to harm signals on YTVOS;
4. the B risk gate is too weak and too permissive to recover the bad head
   decisions.

Feature reconstruction and source OOF prediction parity were verified
exactly (`max abs diff = 0`) against the training cache, so this is not a
feature-alignment or label-alignment bug.

## Selection Funnel And Action Outcome

| Domain | B candidates | Head selected | Selected share | Positive gain | Mean gain | Harm <= -5 | Net task contribution |
|---|---:|---:|---:|---:|---:|---:|---:|
| train529 | 23,638 | 2,679 | 11.3% | 52.0% | +2.919 | 21.1% | +162.19 |
| fresh70 | 8,464 | 914 | 10.8% | 52.3% | +4.816 | 18.4% | +19.16 |
| Ref-DAVIS17 | 15,772 | 1,500 | 9.5% | 39.7% | +0.671 | 20.9% | -2.40 |
| Ref-YouTube-VOS | 21,098 | 2,429 | 11.5% | 41.0% | -0.314 | 17.4% | -74.08 |

The selected fraction is stable, so a candidate-count explosion is not the
failure mode. The quality composition of the selected set collapses.

Negative tails are material:

- worst 5% negative frames account for `33.8%` of all source negative
  contribution;
- DAVIS `25.7%`;
- YTVOS `29.8%`.

## B-Head Calibration Collapse

Frozen B-head outcome AUROC:

| Pool | train529 OOF | fresh70 | DAVIS | YTVOS |
|---|---:|---:|---:|---:|
| Measured candidate pool | 0.735 | 0.815 | 0.782 | **0.591** |
| Inside head-selected actions | 0.580 | 0.500 | 0.543 | **0.492** |

Within the selected boundary region the head is almost random in every
domain. On YTVOS, even candidate-pool separation collapses from `0.735` to
`0.591`.

Calibration by B-head score:

| Head score | Source positive / mean | DAVIS positive / mean | YTVOS positive / mean |
|---|---:|---:|---:|
| 0.446-0.55 | 43.4% / +0.61 | 35.7% / +0.02 | 41.8% / -0.11 |
| 0.55-0.65 | 50.4% / +1.83 | 48.5% / +3.41 | 41.7% / -0.94 |
| 0.65-0.75 | 61.6% / +7.33 | 34.9% / -3.24 | 37.9% / +1.16 |
| >=0.75 | 53.6% / +6.96 | 36.4% / -6.93 | 50.0% / -4.78 |

Source score is mostly monotonic. DAVIS and YTVOS lose monotonicity, and
YTVOS high scores no longer imply positive expected gain.

## Why The Risk Gate Cannot Repair B

The frozen B risk-gate threshold is `-2.0875`:

| Domain | Keep rate | Gate AUROC on selected | Kept mean gain | Rejected mean gain |
|---|---:|---:|---:|---:|
| train529 | 94.0% | 0.603 | +3.22 | -1.87 |
| fresh70 | 94.5% | 0.586 | +5.76 | -11.45 |
| DAVIS | 96.3% | 0.638 | +1.26 | -14.92 |
| YTVOS | 91.3% | 0.561 | +0.79 | -11.89 |

The gate does identify a harmful tail when it rejects actions. However, it
keeps `91%-96%` of head-selected B actions, and on YTVOS its selected-action
AUROC is only `0.561`. It cannot repair a head whose top-score region is
already wrong.

## Feature Regime Where B Fails

### Low overlap / large union growth is reversed on YTVOS

| Bucket | Source positive / mean / harm5 | YTVOS positive / mean / harm5 |
|---|---:|---:|
| IoU < 0.2 | 56.5% / +5.65 / 30.9% | 37.8% / **-2.14** / 36.5% |
| IoU 0.2-0.5 | 55.9% / +4.38 / 30.4% | 43.4% / -0.30 / 18.9% |
| union/P1 < 1.2 | 44.2% / +0.11 / 5.7% | 43.2% / +0.19 / 6.2% |
| union/P1 1.5-2.0 | 65.6% / +11.06 / 26.4% | 44.5% / +4.15 / 36.3% |
| union/P1 > 2.0 | 54.7% / +1.97 / 38.8% | 23.2% / **-12.38** / **50.3%** |

YTVOS selected actions with `union/P1 > 2.0` are `12.3%` of B actions but
have `-12.38` mean gain and `50.3%` harm probability. This is the clearest
catastrophic bucket.

### `correct_prob` does not transfer

- Source: `57.1%` of B-selected actions have `correct_prob < 0.5`, with
  positive rate `52.2%` and mean gain `+2.04`.
- YTVOS: `71.4%` are in that bucket, with positive rate `38.2%` and mean
  gain `-0.94`.

Low P1 confidence does not imply that Always-union is a safe correction on
YTVOS.

### Quality difference loses its ordering

- Source: `quality_diff > 0` mean gain `+4.34`, `<= 0` mean `+1.42`.
- YTVOS: positive bucket mean `-0.54`, non-positive bucket mean `-0.07`;
  the source ordering is gone.

## Feature Drift And Direction Reversal

Largest source-to-YTVOS standardized shifts among B-selected actions:

- `p1chosen:log_area`: `|SMD|=0.863`;
- `nomem:b0_iou_margin`: `0.788`;
- `nomem:extra_box_cov`: `0.675`;
- `p1chosen:iou_to_0`: `0.636`;
- `nomem:b0_p1_iou`: `0.636`;
- `p1chosen:contain_to_0`: `0.630`.

Outcome direction reversals on YTVOS:

| Feature | Source AUROC | YTVOS AUROC |
|---|---:|---:|
| `union_over_p1` | 0.566 | 0.433 |
| `stable_prefix:union_over_p1:roll` | 0.554 | 0.426 |
| `stable_prefix:union_over_p1:ewma` | 0.554 | 0.433 |
| `region:extra_frac_union` | 0.569 | 0.441 |
| `p1_quality_x_iou` | 0.449 | 0.561 |

## Feature-Family Transfer Probe

A source-trained logistic probe was fit per feature family on B-selected
actions and evaluated on target-selected actions:

| Family | Source OOF AUROC | DAVIS | YTVOS |
|---|---:|---:|---:|
| temporal_history | 0.512 | 0.604 | **0.413** |
| identity_geometry | 0.501 | 0.581 | **0.435** |
| patch_memory | 0.538 | 0.504 | **0.462** |
| dino_evidence | 0.445 | 0.567 | **0.468** |
| motion | 0.514 | 0.515 | 0.497 |
| region_quality | 0.527 | 0.491 | 0.518 |
| clip_history | 0.555 | 0.560 | 0.532 |
| nomem_support | 0.574 | 0.544 | 0.535 |

All source family probes are weak even in-domain. On YTVOS,
`temporal_history`, `identity_geometry`, `patch_memory`, and
`dino_evidence` reverse below 0.5. Higher-dimensional tree combinations
therefore amplify non-stationary signals instead of learning a
domain-invariant repair rule.

## Diagnosis

The B failure is **decision-boundary/representation transfer failure**, not
threshold tightness:

- no missing features or alignment bug;
- no selection-volume explosion;
- head ranking is near random inside its selected region;
- source repair cues (`low IoU`, large union growth, low P1 confidence)
  reverse or lose separation on YTVOS;
- the risk gate finds some harmful tail but keeps 91%+ and cannot recover
  the head.

The next useful change must alter what signal B uses to decide union
correctness, not retune the existing threshold.
