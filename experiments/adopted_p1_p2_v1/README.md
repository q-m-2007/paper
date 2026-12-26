# Adopted P1 + P2 valid793 replay

Date: 2026-12-26

## Scope

Adopted P1 is the frozen P1-D17 output plus the setwise candidate Shadow
(`t_empty=0.375`, `t_nonempty=0.825`, only `raw_code=0 -> 1/2/3`).
This experiment replays the existing K8-always P2 mask actions on the
adopted P1 decisions and adds a training-free union rule where P1 changed.

All K8 always masks are frozen causal models. No GT is used at inference.
Native scoring uses the same expression macro protocol as
`p3_r12_native_j5_valid793/per_frame_native_exact96_v1.npz`.

## Native valid793

| Policy | Native J&F | Δ vs old P1+P2 |
|---|---:|---:|
| Old P1 | 59.1964 | — |
| Old P1 + P2 A_always+B_union | 60.7059 | 0 |
| Adopted P1 | 59.9778 | — |
| Adopted P1 + conservative P2 | 60.6594 | -0.0465 |
| Adopted P1 + P2 union on old-A changed | 60.8164 | +0.1105 |
| Adopted P1 + P2 union on all changed | **60.8654** | **+0.1596** |

The new policy keeps:

- `A_always`: new P1 empty and K8 always nonempty;
- old B-selected union actions where adopted P1 is unchanged;
- `new P1 ∪ K8 always` on all 2,229 Shadow-changed frames.

`union on all changed` vs old P1+P2:

- mean Δ: `+0.1596`
- video bootstrap 95% CI: `[-0.0433, +0.3793]`
- expression Win/Lose (`±0.5`): `91 Win / 83 Lose`
- worst expression: `-16.67`

Against adopted P1 alone, the same P2 union adds `+0.8877`
(95% CI `[+0.4639, +1.3072]`).

At exact96, the same union-on-all-changed policy is `63.0617`, above
old P1+P2 `62.8249` and adopted P1 `62.2948`.

## External validation

Exact96 proxy on frozen Ref-DAVIS17 and Ref-YTVOS validation views:

| Dataset | Old P1 | Adopted P1 | Old P1+P2 | Adopted P1+conservative P2 | Adopted P1+union-all-changed |
|---|---:|---:|---:|---:|---:|
| Ref-DAVIS17 valid | 77.0574 | 77.2046 | 77.1741 | **77.2305** | 77.2009 |
| Ref-YTVOS 1fps valid | 71.9987 | **72.3922** | 71.6601 | 71.9582 | 71.7844 |

Key findings:

- Adopted P1 transfers positively on both external domains
  (`+0.1472` DAVIS, `+0.3935` YTVOS).
- Every P2 group is negative on YTVOS: `new_A_always -0.3224`,
  `old_B_kept -0.1116`, `old_A_filled union -0.0476`,
  `changed_other union -0.1262`.
- The union-all-changed rule that helped valid793 is therefore
  **rejected for release**: it hurts YTVOS by `-0.6078` relative to
  adopted P1 alone and adds no gain on DAVIS.

## Status

**P1 adopted; P2 frozen.** Do not generate a P2 official-valid submission
from this replay. The next P2 attempt must be retrained/re-derived on
cross-domain training data with LODO gates, or P2 must be disabled.

## Train529 OOF P2 gate attempts

Two compact P2 union gates were trained only on train529 OOF and then frozen:

| Gate | Train529 OOF Δ | valid793 Δ | DAVIS Δ | YTVOS Δ |
|---|---:|---:|---:|---:|
| 24-feature HGB reg | `+0.5473` | `+0.4662` | `+0.0385` | **`-0.1988`** |
| mask-only HGB clf | `+0.4871` | `+0.2160` | `-0.0830` | **`-0.4568`** |

Even stricter branch-consensus masks do not fix the external failure:
YTVOS `new_A supported3` is `-0.0977`, `changed_other supported3` is
`-0.0125`, and supported4 has no positive contribution.

Conclusion: the problem is not a missing threshold or a single gate feature;
the current K8-always P2 mask source itself has negative value on YTVOS after
P1 changes. P2 cannot be safely released from train529-only supervision.
The next P2 attempt requires generating real cross-domain P2 training data
(Ref-DAVIS17 train + YouTube-VOS train) and training with LODO, rather than
another train529-only gate.

## Final P2 disposition

Stricter mask-consensus variants were also tested without any target tuning:

- K8-always `supported3` on YTVOS: `new_A -0.0977`,
  `changed_other -0.0125`; `supported4` gives no positive gain.
- P1-only branch consensus on DAVIS/YTVOS:
  DAVIS `sup2 -1.2513 / sup3 -0.1629`,
  YTVOS `sup2 -2.5609 / sup3 -0.4806`.

No P2 mechanism using the current mask sources has cross-domain positive
value. P2 is therefore **disabled** on adopted P1. The next valid path is a
new cross-domain P2 training set with Ref-DAVIS17 train and YouTube-VOS train
supervision plus LODO evaluation; until then, the official mainline remains
adopted P1 only (`50.1415` official valid).

## Cross-domain P2 v3

Date: 2026-12-26

The missing cross-domain P2 data was completed without touching
`extra_val80_v4` or `extra223`:

- Ref-DAVIS17 train: 123 tasks, 8,606 frames;
- YouTube-VOS train: 632 tasks, 16,240 frames;
- MeViS train529: 280 tasks, 15,012 frames;
- frozen old-P1 `raw` decisions were recomputed for the 755 external
  train tasks, and adopted P1 was reconstructed as
  `old_raw + setwise only at old_raw == 0`;
- all 755 external K8-always mask files passed key and frame-count
  assertions.

The P2 gate uses 31 causal features: 16 whole-mask geometry/consensus
features plus 15 added-region features measuring branch support, overlap,
appearance-identity consistency and temporal recovery. Setwise scores were
excluded from gate fitting to avoid LODO leakage. Confidence/object-score
features were also tested, but reduced LODO and were not used.

Model selection used only three-domain LODO
(`MeViS train529`, `Ref-DAVIS17 train`, `YouTube-VOS train`) with
YouTube-VOS frame 0 skipped by its evaluation protocol. The selected model is
`hgb_clf_mono`, with threshold `0.40`, asymmetric loss-avoidance sample
weights, and `label_margin=1.0`.

Training-domain LODO:

| Domain | LODO Delta J&F | OOF Delta J&F |
|---|---:|---:|
| MeViS train529 | `+0.0148` | `-0.0084` |
| Ref-DAVIS17 train | `+0.0750` | `-0.0309` |
| YouTube-VOS train | `+0.0113` | `+0.0470` |

Held-out regression evaluation with the frozen bundle:

| Dataset | Adopted P1 exact96 | Frozen P2 Delta | Gated exact96 | Selected frames |
|---|---:|---:|---:|---:|
| MeViS valid793 | `62.29475` | `+0.07079` | `62.36554` | 1,019 |
| Ref-DAVIS17 valid | `77.20461` | `+0.04847` | `77.25308` | 168 |
| Ref-YTVOS 1fps valid | `72.39219` | `+0.02161` | `72.41380` | 224 |

All three held-out domains are positive, but the margin is small and the
worst-task deltas remain negative, so this is a conservative P2 candidate
rather than a large-gain replacement.

Official valid:

- gate selection: 3,250 / 138,719 frames (`2.34%`) across 114 videos;
- native-resolution K8 rendering completed for all 3,250 frames;
- submission zip: `official_valid_p2_v3/p2_cross_domain_gate_v3_mevis_valid.zip`;
- entries: 141,095; PNG files: 138,719; replaced frames: 3,250;
- SHA-256: `7b9224c19986befa211847e67476b507c4b0373d09eb686466de4e291fc123a4`.
- all 3,250 replacement PNGs passed grayscale/binary/native-size checks;
  the full 138,719-entry structure check and 694-image stride check passed.

Official Codabench score is pending submission. Do not replace the adopted
P1 mainline based on this P2 candidate until the official score and a fresh
regression audit both confirm non-degradation.

Previous 31-feature bundle (kept for audit):
`p2_cross_domain_train_v3/gate31_asym_m10_v2/p2_gate_v3_bundle.joblib`.

Reproduce the frozen 31-feature gate (setwise and model-quality columns are
dropped before fitting):

```bash
python train_p2_cross_domain_gate_v3.py \
  --features train529_features.npz --domain-name mevis_train529 \
  --features davis_train_features.npz --domain-name ref_davis17_train \
  --features ytvos_train_features.npz --domain-name youtube_vos_train \
  --drop-feature setwise_best_score --drop-feature setwise_margin_top2 \
  --drop-feature p1_quality --drop-feature always_quality \
  --drop-feature always_object_score \
  --skip-first-frame-domain youtube_vos_train \
  --weight-mode asym --label-margin 1.0 \
  --out-dir gate31_asym_m10_v2
```

## DINO union-only candidate

The previous 31-feature gate was superseded during the next optimization
round. The source-domain DINO probe showed strong transfer signal
(`cross_m` AUROC `0.314/0.292/0.497` on valid793/DAVIS/YTVOS), so DINOv2
identity evidence was extracted for DAVIS/YTVOS train using the exact
adopted-P1 and K8-always masks.

After retaining only DINO features whose direction is consistent across all
three training domains, the selected union-only gate is
`hgb_clf_bal` with threshold `0.80` and 65 features (31 geometry/consensus +
34 same-sign DINO identity features).

Training-domain LODO/OOF:

| Domain | LODO Delta J&F | OOF Delta J&F |
|---|---:|---:|
| MeViS train529 | `+0.0333` | `+0.0856` |
| Ref-DAVIS17 train | `+0.1573` | `+0.1380` |
| YouTube-VOS train | `+0.0376` | `+0.0965` |

Frozen held-out regression:

| Dataset | Adopted P1 exact96 | DINO gate Delta | Gated exact96 | Selected frames |
|---|---:|---:|---:|---:|
| MeViS valid793 | `62.29475` | `+0.04833` | `62.34308` | 1,226 |
| Ref-DAVIS17 valid | `77.20461` | `+0.09231` | `77.29692` | 93 |
| Ref-YTVOS 1fps valid | `72.39219` | `+0.03355` | `72.42574` | 183 |

This is more stable than the previous gate on the worst held-out domain and
the three-domain OOF, but the absolute gain is still small. Do not submit a
new official-valid package until the gain is judged large enough; the
previous `official_valid_p2_v3` zip is a frozen development artifact and is
not the recommended submission after this candidate.

Executable DINO candidate bundle:
`p2_cross_domain_train_v3/gate_dino_same_sign_v1/p2_gate_v3_bundle.joblib`.

Negative controls from the same round:

- multi-action `union + replace(always)` reached training LODO mean `+0.045`
  but failed held-out valid793 (`-0.0492`), driven by replacement actions;
- component-level union probe had high train529 component AUROC (`0.889`)
  but the three-domain component gate selected no generalizable threshold
  and was rejected;
- K=8 rolling-relative geometry features did not exceed the 31-feature
  union gate and were rejected.
