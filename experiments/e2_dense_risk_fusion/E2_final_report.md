# E2 minimal executable report

Date: 2026-12-24

Status: **first batch complete; Dense/D5 incremental hypothesis rejected**

## 1. Scope

Implemented in the independent directory `e2_dense_risk_fusion/`:

- frozen R1 asset audit;
- actual P2 action-region verification using the existing R4 protocol audit;
- 100-video natural action-bearing train sample;
- raw four-branch logit extraction with immediate Dense/D5 aggregation;
- feature overlap/constant/missingness audit;
- video-grouped outer-5 / inner-3 nested OOF ablation;
- random-noise and permuted-feature negative controls.

No R0/R1 model, valid set, official valid submission, frozen cache, P1 rule,
P3 rescue rule, SAMWISE weight, or Qwen path was modified.

## 2. Natural sample

Selection:

- 100 of 323 action-bearing train529 tasks;
- SHA-256 hash order with seed 20261229;
- independent of action count, gain, severity, and target score.

Data:

| Item | Value |
|---|---:|
| Videos/tasks | 100 |
| Real P2 actions | 1,277 |
| P2-A | 363 |
| P2-B | 914 |
| Extraction shards | 2 (GPU2/GPU3) |
| Shard wall time | 342 s / 500 s |
| Peak allocated memory | 5.82 / 6.01 GB |

Every row uses the actual original P2 action residual:

```text
R_action = M_post_original - M_P1
```

Rows with an empty residual were treated as protocol errors.

## 3. Extracted features

- R1-199: existing frozen action-risk input.
- Dense: 44 features = 4 branches x 11 probability/logit statistics.
- Dense validity: 12 features.
- D5-action: 44 features = 4 branches x 11 region/background/reference
  statistics. `q_ref`-dependent fields are NaN for P2-A because P1 is empty.
- D5 validity: 44 features.

Feature audit:

- Dense: no constant or duplicate columns, no absolute correlation >= 0.999
  with any R1-199 feature.
- D5-action: no constant columns; 12 cross-branch duplicate columns; no
  correlation >= 0.999 with R1-199.
- Validity blocks are sparse/constant by construction and have low value.

The raw model logits were never persisted at full resolution.

## 4. Nested OOF ablation

Protocol:

- HGB hyperparameters fixed to the R1 regressor configuration;
- target: `gain_apply`;
- outer 5-fold GroupKFold by video;
- inner 3-fold GroupKFold for threshold selection;
- outer-test videos evaluated once after all configuration was fixed.

Metric is expression-macro local net J&F on the natural action sample.

### P2-A

| Group | Selected / coverage | AUROC | Gain retention | Net macro gain |
|---|---:|---:|---:|---:|
| G1-R old199 | 225 / 62.0% | **0.802** | 85.0% | **+5.820** |
| G2 old+Dense | 212 / 58.4% | 0.760 | 81.3% | +4.933 |
| G2 old+random noise | 212 / 58.4% | 0.765 | 81.3% | +4.927 |
| G3 old+D5-action | 233 / 64.2% | 0.796 | **86.0%** | +5.703 |
| G6 old+Dense+D5 | 206 / 56.7% | 0.784 | **86.0%** | +5.271 |
| G6 old+permuted additions | 215 / 59.2% | 0.803 | 86.9% | +5.420 |
| G9 new only | 287 / 79.1% | 0.368 | 3.7% | +0.560 |

Findings:

- Dense is indistinguishable from same-dimensional random noise.
- D5 does not improve AUROC or net gain over old199.
- Adding Dense+D5 reduces net gain from +5.820 to +5.271.
- Permuted added features perform similarly to real added features.
- New features without old199 collapse to near-random.

### P2-B

All G1/G2/G3/G6 rows have AUROC 0.421-0.439 and non-positive expression-macro
net gain. Dense/D5 do not provide a reliable P2-B signal.

## 5. Decision

The first-batch gate is not met:

1. Neither Dense nor D5-action improves natural-distribution P2-A nested net
   gain over R1-199.
2. Dense performs the same as random noise.
3. D5 and Dense+D5 lose to old199 and are not distinguishable from permuted
   controls.
4. P2-B remains near chance.
5. New features alone are not viable.

Per the agreed stop condition, do not start:

- P3-aware label training;
- gain/loss dual-head models;
- neural FMRV;
- memory-feedback or sequential system changes;
- DAVIS/YTVOS target-domain tuning.

R1 remains the deployed risk-gating candidate. The value of E2 is the
negative result: under natural-action sampling, the proposed dense evidence
does not add deployable information beyond the existing 199 features.

## 6. Artifacts

- `out/natural100_features.npz`
- `out/E2_feature_schema.json`
- `out/E2_feature_overlap.csv`
- `out/E2_feature_ablation.csv`
- `out/E2_nested_predictions.npz`
- `out/natural100_features.summary.json`
