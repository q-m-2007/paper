# MeViS generalization-first P1/P2 v1

Date: 2026-12-24

Status: **freeze P2-A+B risk gates; keep Zero-Empty-Rescue**

## 1. Isolation split

All P1/P2-related training and development pools already covered 1,590 of
1,662 MeViS train videos. The remaining 70 videos with expressions were kept
as a strict unseen split:

- 70 videos, one natural expression per video
- 9,583 expression frames
- no overlap with P1/P2 training, holdout, R9, or valid_u videos
- no GT in inference; original train GT is used only for offline evaluation

The full frozen P1/P2 pipeline was run on this split, including Qwen anchors,
candidate verification, motion guard, K8 shadow memory, DINO, CLIP and P2
feature extraction.

## 2. Frozen method on unseen videos

Metric: 96x96 proxy J&F, expression/video macro.

| Variant | J&F | P2 delta vs P1 | 95% CI |
|---|---:|---:|---|
| P1 | 61.422 | -- | -- |
| P1 + current P2 A+B | **63.660** | **+2.238** | [+0.208, +4.771] |
| P1 + gated A + current B | **63.555** | **+2.133** | [+0.471, +4.280] |
| P1 + gated A + gated B | **63.620** | **+2.197** | [+0.589, +4.331] |
| P1 + gated A + residual B | 63.309 | +1.887 | [+0.369, +4.007] |
| P1 + gated A only | 63.282 | +1.859 | [+0.348, +3.983] |

Current P2 gain is positive but outlier-heavy:

- current A+B: drop top1/top3/top5 videos -> `+1.512 / +0.312 / +0.047`
- gated A + current B: drop top1/top3/top5 -> `+1.405 / +0.624 / +0.376`
- gated A + gated B: drop top1/top3/top5 -> `+1.471 / +0.691 / +0.445`

The combined A+B gates retain 98.2% of current P2 gain while reducing
regressed expressions from 8 to 3, increasing improved expressions from 19 to
23, and improving the lower paired CI bound from +0.208 to +0.589.

Short-gap-only A and residual-only B were rejected: they retained almost none
of the P2 gain on this split.

## 3. Train529 P2-A risk gate

The gate is a regularized HistGradientBoostingRegressor trained only on
train529 P2-A actions using the 199 features common to train529 and the current
P2 feature schema.

- train P2-A actions: 1,641
- five video-grouped OOF folds
- OOF selected actions: 755
- frozen score threshold: `19.099237`
- model SHA/local copy: `out/p2a_gate.joblib`

The threshold is selected only from train529 OOF action value. Fresh70 is an
untouched transfer evaluation.

The P2-B risk gate uses the same train529-only protocol:

- train P2-B actions: 2,679
- OOF selected B actions: 2,519
- frozen score threshold: `-2.087497`
- OOF weighted delta: `+0.283363`
- local model copy: `out/p2b_gate.joblib`

## 4. valid793 native floor check

The same frozen gate was applied to valid793:

- original P2-A: 2,302 frames
- kept P2-A: 1,155 frames
- rejected P2-A: 1,147 frames
- P2-B remains unchanged: 8,328 frames

Exact native replay without rescue:

| Policy | Native P1+P2 J&F |
|---|---:|
| Current P2 | 60.705869 |
| A gated, B unchanged | 60.374181 |
| Change | -0.331688 |

Rejected A frames become empty and are then processed by the frozen
Zero-Empty-Rescue rule. Of 1,147 rejected A frames:

- 648 are rescued again
- 499 remain empty

Exact native final result:

| Policy | Native J&F |
|---|---:|
| Current P1+P2+Rescue | **61.515402** |
| P2-A gated + Rescue | **61.431427** |

The gated candidate loses only `-0.083975` and remains above the required
61.0 floor. Relative to Base, it retains about 98.1% of the total gain.

With both P2 gates:

- rejected A: 1,147 frames
- rejected B: 634 frames
- final native J&F: **61.379197**
- loss vs current: `-0.136205`
- still above 61.0

## 5. Official valid candidate

The A+B gates reduce official-valid P2 actions:

- P2-A: 7,972 -> 4,795 (reject 3,177)
- P2-B: 23,068 -> 21,149 (reject 1,919)
- total P2 actions: 31,040 -> 25,944

The gated PNG tree reuses all unchanged masks and rewrites only rejected A
frames:

- rejected A rescued again: 1,497
- rejected A remain empty: 1,680
- rejected B reverted to P1: 1,919

Submission package:

```text
reports/mevis_generalization_v1/official_valid_ab_gated/
  main_mevis_valid_p2_ab_gated.zip
```

SHA-256:

```text
2a81b2a28285807f8c4d365431148af922aa9ad0ea3b38b902326248e213290a
```

Validation:

- 140 videos
- 2,236 expressions
- 138,719 PNG masks
- 141,095 zip entries
- sampled validation passed

## 6. Decision

Freeze the P2-A+B gate candidate for the next official-valid submission.
Keep Zero-Empty-Rescue unchanged. Do not use the short-gap A or residual-B
variants because they discard most of the measured gain.

The local valid793 native floor is satisfied at 61.3792. Official hidden
valid performance remains unknown until the new zip is submitted to
Codabench; its score must not be used for further threshold tuning.

## 7. Frozen transfer to Ref-DAVIS17 and Ref-YouTube-VOS

The same train529-fitted A+B gates were applied without threshold changes to
the existing cross-dataset feature caches. Only rejected A/B frames were
rewritten; official dataset evaluators were run unchanged.

| Dataset | Adapter Base | Current full policy | A+B gated policy | Change vs current |
|---|---:|---:|---:|---:|
| Ref-DAVIS17 valid | 70.60 | 70.53 | **70.76** | **+0.23** |
| Ref-YouTube-VOS valid 1fps | 69.00 | 68.45 | **68.88** | **+0.43** |

Action changes:

| Dataset | A original / kept | B original / kept | P2 total |
|---|---:|---:|---:|
| DAVIS | 118 / 19 | 1,500 / 1,445 | 1,618 -> 1,464 |
| YTVOS | 352 / 95 | 2,429 / 2,217 | 2,781 -> 2,312 |

Interpretation:

- Both external datasets move in the positive direction under the frozen
  MeViS-trained gates.
- DAVIS moves from 70.53 to 70.76 and exceeds the historical baseline 70.60.
- YTVOS improves by 0.43 but remains 0.12 below its historical baseline.
- Dataset-specific P1 Box1-only remains stronger on YTVOS at 69.55, so the
  current A+B gate improves the original full policy but does not surpass the
  best conservative cross-dataset policy.

## 8. Official-valid P2-B-off ablation package

For the next official test, P2-B was removed while preserving P1, the frozen
P2-A gate, and Zero-Empty-Rescue. Only the 21,149 frames retained by the B gate
were reverted to the guarded P1 mask; the previous A+B-gated package was not
modified.

```text
reports/mevis_generalization_v1/official_valid_a_rescue_b_off/
  main_mevis_valid_p2_a_rescue_b_off.zip
```

Action counts:

- P2-A kept: 4,795 frames
- P2-B removed: 21,149 retained frames (23,068 original; 1,919 had already
  been rejected by the B gate)
- final P2 actions: 4,795 frames
- A/B overlap: 0

Exact rewrite audit:

- 21,149 expected B frames changed
- 117,570 other frames remained hardlinked and unchanged
- 0 missing frames

ZIP validation:

- 140 videos
- 2,236 expressions
- 138,719 PNG masks
- 141,095 zip entries
- 2,775 sampled images checked, all valid

SHA-256:

```text
490af6d58046b7a2b99c317758d6a0772532cabe4513269aa0ba14c572157fd6
```
