# P2 Generalization Protocol Audit

Date: 2026-12-26

Scope: frozen SAMWISE P2 A/B + Zero-Empty-Rescue path. This audit does not
modify the P2 runtime, P1, main weights, `v4`, or `extra223`.

Priority: **official-evaluation generalization first**. Ref-DAVIS17 and
Ref-YouTube-VOS are the primary transfer proxies; fresh70 and valid793 are
source-retention safety checks, not the optimization objective.

## Decision

**No structural patch meets both source-retention and target-gain
requirements. Keep the main P2 runtime frozen.**

The only cross-domain-safe policy remains P1-only (`70.92 / 69.14 J&F`).
The existing A+B risk gates retain almost all source gain and improve both
external datasets relative to un-gated P2, but still finish below P1-only:
`70.76 / 68.88`.

This matters for official submission: the observed official margin over the
baseline was only about `+0.53`. Removing Rescue causes a `-0.525` valid793
change, so it cannot be assumed safe for the official leaderboard.

## 1. Subtraction And Component Leave-One-Out

Official cross-dataset leave-one-out from full P2 + Rescue:

| Dataset | Full P2+Rescue | Remove Rescue | Remove A | Remove B | Remove A+B |
|---|---:|---:|---:|---:|---:|
| Ref-DAVIS17 | 70.53 | 70.57 (+0.04) | 70.65 (+0.12) | 70.82 (+0.29) | 70.94 (+0.41) |
| Ref-YouTube-VOS | 68.45 | 68.78 (+0.33) | 68.78 (+0.33) | 68.55 (+0.10) | 68.88 (+0.43) |

Source fresh70 confirms the opposite direction:

| Variant | J&F | Delta vs P1 | Delta vs current A+B |
|---|---:|---:|---:|
| P1 only | 61.422 | 0.000 | -- |
| Current A+B | 63.660 | +2.238 | -- |
| A+B risk gates | 63.620 | +2.197 | -0.041 |
| A gate only | 63.282 | +1.859 | -0.379 |
| B gate only | 61.760 | +0.338 | -1.900 |

Source valid793 native confirmations:

- current P2 + Rescue: `61.515`;
- current gates without Rescue: `60.990` (`-0.525`, and below the 61.0
  floor);
- source-only strict gates with Rescue: `61.028` (`-0.487`).

Therefore Rescue, A, and B all contain source-domain value. Removing any of
them directly fails the no-source-loss rule. Rescue is the strongest
source anchor; B is the clearest source-positive/target-negative branch.

## Feature-Family Leave-One-Out

Each risk gate was retrained with one of eight feature families removed.
Thresholds and folds were selected only on train529 video-group OOF. Values
below are proxy 96x96 J&F deltas; target numbers are validation only.

| Removed family | Source OOF | Fresh70 | DAVIS | YTVOS | Decision |
|---|---:|---:|---:|---:|---|
| none | 1.298 | 2.395 | 0.155 | 0.218 | reference |
| motion | **1.403** | 2.392 | 0.176 | 0.199 | safe simplification candidate |
| temporal_history | 1.331 | 1.892 | 0.290 | 0.207 | DAVIS overfit anchor; do not delete |
| clip_semantic | 1.336 | 2.228 | 0.238 | 0.126 | mixed; keep |
| clip_history | 1.326 | 2.226 | 0.155 | 0.226 | mixed; keep |
| region_quality | 1.308 | 2.099 | 0.195 | 0.231 | weak transfer tradeoff; shadow only |
| patch_memory | 1.345 | 2.109 | 0.242 | 0.128 | protects source and YTVOS; keep |
| dino_evidence | 1.253 | 2.272 | 0.174 | 0.219 | minor loss; keep |
| nomem_support | 1.328 | 2.303 | 0.102 | 0.014 | protects targets; keep |
| identity_geometry | 1.279 | 2.217 | 0.320 | -0.069 | protects YTVOS; keep |

Only `motion` is a safe subtraction candidate: source OOF increases by
`+0.106`, fresh70 changes by `-0.003`, and neither target collapses. Its
effect is small, so it is a complexity reduction, not the generalization
solution.

`temporal_history` is the clearest overfit anchor: removing it raises DAVIS
by `+0.135` but loses `+0.504` on fresh70. It must not be deleted globally;
if changed later, it needs a source-calibrated confidence fallback.

## 2. Frozen Representation / Domain-Invariance Tests

### Frozen score reliability

| Frozen scorer (OOF on source) | train529 | fresh70 | DAVIS | YTVOS |
|---|---:|---:|---:|---:|
| A risk gate AUROC | 0.690 | 0.695 | 0.800 | 0.639 |
| B risk gate AUROC | 0.590 | 0.668 | 0.667 | 0.570 |

The B gate is near random on YTVOS (`0.570`). The B selection head's
candidate-pool OOF AUROC is `0.751` on full source candidates and falls to
`0.607` on the audited YTVOS candidate sample (`0.815 / 0.782` on fresh70
and DAVIS). This is decision-boundary/calibration failure on shifted input,
not a causal-window violation.

### Distribution shift

- YTVOS `clip_history`: `22.5%` of features have `|SMD| > 1`, p90
  domain-separability `0.713`.
- DAVIS `temporal_history`: median `|SMD| = 0.376`, p90 domain-separability
  `0.523`.
- YTVOS `nomem_support`: `10.3%` of features have `|SMD| > 1`.
- `region_quality` and `motion` are comparatively stable.

### Frozen-model perturbations

Replacing one feature family with source-domain values flips:

- B-head selections: `14.2%` fresh70, `17.2%` DAVIS, `18.8%` YTVOS for
  `nomem_support`; `11.4% / 14.9% / 19.7%` for `identity_geometry`.
- Risk-gate selections: `14.8%` fresh70 on `temporal_history`; `9.8%`
  YTVOS on `temporal_history`.

Shuffling temporal history within each causal task flips B-head selection
`4.9% / 6.3% / 8.2%`; shuffling context (`patchmem`, `region`, `nomem`)
flips `15.5% / 13.9% / 15.7%`.

The failure is therefore driven by a combination of shifted temporal/CLIP
history and classifier dependence on unstable context/identity features.
There is no evidence of future-frame leakage.

## 3. Weak-Constraint / Fallback Candidate

Existing fallback: A+B risk gates, with actions outside the source-calibrated
threshold falling back to P1.

- fresh70: retains `98.2%` of P2 gain (`+2.197` vs `+2.238`);
- valid793: `61.379` vs `61.515` (above the 61.0 floor);
- targets: DAVIS `70.76`, YTVOS `68.88`, both improved over un-gated full
  P2 but still below P1-only (`70.92 / 69.14`).

Stricter source-only fallback thresholds:

- A: `24.394`; B: `4.947`;
- train529 nested OOF: A `+1.029`, B `+0.284`;
- strict source OOF retention: A `90.6%`, B `90.2%`;
- fresh70 strict A+B: `+1.811` vs `+2.238` (loses `19.1%`);
- target proxy: DAVIS `+0.210`, YTVOS `+0.172` over P1.

This candidate is rejected: it clears the target proxy direction only by
giving up too much source gain.

## 4. Stop-Loss Contract

Proposed stop-loss for any future P2 patch:

- official submission candidate first uses the current safe checkpoint; any
  patch must beat it on both DAVIS and YTVOS before replacing it;
- source fresh70 retains at least `95%` of current P2 gain (`>= 2.126`);
- source valid793 native J&F stays at or above `61.38` and never below
  `61.0`;
- both DAVIS and YTVOS must at least match P1-only (`70.92 / 69.14`);
- as a secondary check, each should improve over current full P2 by
  `>= 0.20`;
- no single source video/expression loses more than `0.50` J&F;
- flip rate on source actions stays below `35%`;
- target thresholds are never used for selection.

No current candidate passes this contract.

## Artifacts

- `code/audit_p2_protocol_v1.py`: multi-domain action cache, invariance
  perturbations, and source video-group nested CV.
- `code/ablate_gate_feature_families_v1.py`: frozen feature-family
  leave-one-out.
- `code/estimate_valid793_ab_no_rescue_v1.py`: exact source no-Rescue
  estimate.
- Remote report:
  `/mnt/data0/qiaomai/Documents/reports/P2_GENERALIZATION_V4/out/audit_report.json`
- Remote feature LOO:
  `/mnt/data0/qiaomai/Documents/reports/P2_GENERALIZATION_V4/out/feature_family_loo.json`
