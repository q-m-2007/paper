# P2-B v2 Marginal Verification Shadow

Date: 2026-12-26

Status: **MVP rejected; do not promote to the main P2 runtime**

## Scope

The shadow experiment replaced the old 181-dimensional B head with a small
source-calibrated marginal verifier over the added region:

```text
E = Always \ P1
```

All decisions were causal K=8. Target labels were used only for offline
evaluation. Neither `v4` nor `extra223` was read.

The candidate pool contains all `P1 non-empty AND Always non-empty` frames:

- train529: 23,638
- fresh70: 8,464
- Ref-DAVIS17: 15,772
- Ref-YouTube-VOS: 20,270

## Features Evaluated

The final shadow table had 46 candidate features grouped into:

- no-memory support on E: `nomem_support_margin`, `extra_nomem_cov`,
  `nomem_cov_margin`, `nomem_iou_margin`;
- patch-memory/target support on E: `patchmem:al_minus_p1_c`,
  `patchmem:al_minus_p1_raw`;
- region coherence/background separation on E;
- branch consensus and connectivity on E;
- causal K=8 history persistence of E;
- DINOv2 masked marginal embeddings for P1, E, and union in one crop;
- DINO history-prototype margins for E;
- word/patch CLIP evidence on E (`clip3:*`);
- relative branch geometry (`branch0_minus_branch1:*`, `quality_abs_diff`).

Feature selection used only train529 video-group OOF. The selected model was
restricted to the top source-stable 12 features, with monotonic coefficient
sign constraints.

## Main Results

All values are 96x96 causal replay deltas relative to P1. The old B head's
source OOF contribution is `+0.3066`.

| Candidate | train529 OOF | fresh70 | DAVIS | YTVOS | Decision |
|---|---:|---:|---:|---:|---|
| Old B head, full union | +0.3066 | +0.2738 | -0.0098 | -0.0953 | reference |
| B-v2 logistic, prefix audit | +0.2917 | +0.3763 | -0.1049 | -0.0365 | reject |
| B-v2 monotonic, full union (v5) | +0.3148 | +0.1515 | -0.0084 | -0.1707 | reject |
| Residual `any_branch` (v3 pre-CLIP/branch extension) | +0.3115 | +0.3339 | -0.0235 | -0.0613 | reject |
| Residual `any_branch` (v5) | +0.2936 | +0.2885 | -0.0052 | -0.0709 | reject |
| Residual `any_near` (v5) | +0.0666 | +0.0050 | +0.0183 | +0.0144 | source-loss reject |
| Always-only replacement (v5) | +0.1474 | +0.7038 | -0.2596 | -0.2655 | reject |

The best target-positive variant is `resid_any_near`, but it retains only
`21.7%` of the old source B contribution (`0.0666 / 0.3066`), below the
declared 95% source-retention boundary.

## Action-Level Findings

On the old B-selected actions, replacing the full union with branch-supported
residual E substantially reduces cross-domain harm:

| Dataset | Old full union | `resid_any_branch` | `resid_any_near` |
|---|---:|---:|---:|
| train529 | +0.2741 | +0.3044 | +0.0664 |
| fresh70 | +0.2738 | +0.2485 | +0.0289 |
| DAVIS | -0.0098 | +0.0362 | +0.0317 |
| YTVOS | -0.0953 | -0.0449 | +0.0424 |

The residual result confirms the failure mechanism: full union imports
unsupported extra pixels. However, removing those pixels globally also removes
most source-domain B gain. The source-only score cannot distinguish the
source-positive extra region from YTVOS-negative extra region reliably.

## Additional Failure Checks

- Mahalanobis OOD fallback at source q95/q99 reduced target actions but did
  not make both targets positive while retaining source gain.
- Causal K=8 persistence of B-v2 positive decisions (`previous_count >= 1..4`)
  did not fix YTVOS; remaining deltas stayed negative (`-0.047` to `-0.061`).
- DINOv2 E-to-history margins flipped direction on YTVOS:
  `dino_extra_hist_union_margin` source `0.573`, DAVIS `0.560`, YTVOS `0.448`.
- CLIP3 E alignment was mildly useful on both targets (`0.56-0.61` AUROC in
  some columns), but not enough to lift the high-score tail above zero.
- Boundary parity checks passed: source B features matched the training cache
  exactly (`max abs diff = 0`) and OOF B-head predictions matched the saved
  cache exactly.

## Stop-Loss Verdict

The predeclared gate for promotion was:

- source B contribution retention >= 95%;
- neither target may remain negative;
- no target threshold tuning.

No candidate passed.

## Decision

1. Keep the main P2 runtime unchanged.
2. Stop adding features or thresholds to the old B branch under the current
   source-only protocol; the failure is now bounded to the action/feature
   relationship, not a logging or alignment bug.
3. If official generalization is prioritized over retaining the small
   source-domain B contribution, the clean fallback is to disable B and keep
   A + Rescue. From the existing official ablations:
   - DAVIS: removing B improves full P2 from `70.53` to `70.82` (`+0.29`);
   - YTVOS: removing B improves full P2 from `68.45` to `68.55` (`+0.10`);
   - source cost on fresh70 is approximately `-0.274` J&F.
4. If retaining source B gain is mandatory, further progress requires a new
   training signal for P2-B (not another threshold/feature from this cache),
   or relaxing the no-source-loss constraint.

## Reproducibility

Scripts:

- `code/build_b_v2_feature_cache_v1.py`
- `code/extract_b_v2_dino_marginal_v1.py`
- `code/extend_b_v2_feature_tables_v2.py`
- `code/extend_b_v2_clip3_v1.py`
- `code/extend_b_v2_branch_relative_v1.py`
- `code/train_b_v2_shadow_v1.py`
- `code/train_b_v2_monotonic_v1.py`
- `code/evaluate_b_v2_residual_masks_v1.py`
- `code/train_b_v2_residual_shadow_v1.py`

Remote reports:

- `/mnt/data0/qiaomai/Documents/reports/P2_GENERALIZATION_V4/out/b_v2_shadow_report.json`
- `/mnt/data0/qiaomai/Documents/reports/P2_GENERALIZATION_V4/out/b_v2_monotonic_shadow_report.json`
- `/mnt/data0/qiaomai/Documents/reports/P2_GENERALIZATION_V4/out/b_v2_residual_shadow_report.json`
- `/mnt/data0/qiaomai/Documents/reports/P2_GENERALIZATION_V4/out/b_v2_residual_gains.npz`
