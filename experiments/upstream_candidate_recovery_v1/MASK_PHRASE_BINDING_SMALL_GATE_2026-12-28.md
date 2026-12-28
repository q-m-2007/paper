# Mask-Region Phrase-to-Track Binding Small Gate

## Protocol

- Small frozen cache: 155 supervised videos with 8 candidate slots, from
  `dervos_tais_pilot_v1/out/features_clean_v1/tais_features_v1.npz`.
- Visual input: caption-independent pre-CMT dense visual tokens pooled
  inside the SAM3 candidate masks, per clip frame (224d per candidate
  frame); 4x4 global visual context was not used by the binding model.
- Text input: full RoBERTa tokens (40 slots) plus VERB/ADV motion token
  mask, not a single sentence mean.
- Training: `train80` video-isolated 5-fold OOF, fixed identity labels
  (`candidate_positive/negative`); no P1/J&F gain target.
- Holdout: `hard80` video-disjoint tasks, evaluated once; no threshold
  sweep and no full529.
- Matched controls: same model size/projections/optimizer for
  token-to-region phrase binding versus mean-pooled visual/text cosine.

## Early Gates

| Gate | Result | Threshold | Verdict |
|---|---:|---:|---|
| Hard80 identity AUROC | `0.4983` | `>= 0.80` | FAIL |
| Shuffled-caption AUROC drop | `-0.0204` (shuffled `0.5187` higher) | `>= 0.10` | FAIL |
| Phrase vs mean AUROC gain | `+0.0061` | `>= 0.05` | FAIL |
| Phrase vs mean Top-1 gain | `+6.43 pp` | `>= 10 pp` | FAIL |

Additional hard80 metrics:

| Model | Top-1 positive | Top-3 positive | Within-task pair acc | Balanced AUROC |
|---|---:|---:|---:|---:|
| Phrase binding | 28.57% | 71.43% | 50.75% | 0.4983 |
| Mean-pooled ablation | 21.43% | 66.07% | 47.24% | 0.4921 |
| Phrase binding + shuffled captions | 30.36% | 77.68% | 52.76% | 0.5187 |

Train80 OOF phrase binding: Top-1 `21.95%`, pair accuracy `42.52%`,
balanced AUROC `0.4832`; folds are listed in `report.json`.

## Decision

**STOP_REPRESENTATION_ROUTE.** The predeclared early gates fail, so the
exchange-text and Oracle-gate tests were not run and no full529 run was
started.

This rejects the **currently available caption-independent SAMWISE
pre-CMT mask-pooled feature + lightweight phrase binding head**. It does
not prove that all pixel-level cross-modal models fail; it proves that
these features do not contain a usable text-to-instance signal under this
small identity-supervised test. Further work in this direction would need
a genuinely pretrained cross-modal dense encoder (e.g. ReferDINO/BEiT3/
SigLIP-class features) and a fresh, independent small gate, not more
epochs or thresholds on these cached features.
