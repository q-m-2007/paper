# P2 Generalization v3 No-Train Audit

Date: 2026-12-26

Scope:

- train529, valid793, and fresh70 frozen caches;
- no model fitting, no threshold search, no GPU forward;
- v4 and extra223 were not read in this audit;
- clip protocol: K8 current-clip interaction, no future clip.

## Data And Action Integrity

- `train529`: 529 expressions, 28,247 frames, weight sum 1.0;
- `valid793`: 793 expressions, 49,836 frames, weight sum 1.0;
- `fresh70`: 70 expressions, 9,583 frames, weight sum 1.0;
- zero missing/uncomputed GT frames;
- frozen action reconstruction vs G2.1: maximum residual `1.72e-9`;
- 700 sampled frame audits: zero mismatches.

## P2-A Oracle Headroom

| Split | A opportunities | Weighted GT-empty share | Current A gain | A oracle | Headroom |
|---|---:|---:|---:|---:|---:|
| train529 | 1,641 | 26.9% | +0.6715 | +2.0450 | +1.3735 |
| valid793 | 2,302 | 16.5% | +0.9008 | +1.5297 | +0.6288 |
| fresh70 | 724 | 10.9% | +1.9642 | +2.7054 | +0.7411 |

The existing expanded exact96 oracle reports additional P2 headroom
(`oracle_p2_only`: train529 `+4.31`, valid793 `+5.44`), so the action space
is not saturated.

## Candidate-Branch Signal

On target-present frames in the frozen counterfactual branch pools
(`counterfactual_pool_v4/train`, 815 tasks; and valid793), using
`branch_jf >= 50` as the no-training correctness label:

- train pool: 149,484 branch rows, positive rate 68.63%;
- valid793: 186,472 branch rows, positive rate 57.31%.

Strongest cross-domain single features (identical sign):

| Feature | train-pool AUROC | valid AUROC |
|---|---:|---:|
| `union_other_iou` | 0.810 | 0.804 |
| `peer_union_iou_mean` | 0.820 | 0.803 |
| `quality_weighted_id_cos` | 0.795 | 0.789 |
| `quality_iou_support50` | 0.783 | 0.792 |
| `quality_iou_support25` | 0.749 | 0.775 |
| `peer_id_cos_mean` | 0.803 | 0.763 |
| `id_cos_to_0` | 0.739 | 0.725 |

There are 15 scalar features with both-domain AUROC at least 0.70 and 20 at
least 0.65. Candidate identity and mask-quality evidence is therefore real
and cross-domain in the current caches.

## Existing High-Level P2-A Signal

In contrast, existing P2-A/Always scalar and evidence blocks do not reach
the predeclared cross-domain threshold:

- outcome (`always_jf > p1_jf`) among A opportunities:
  - best cross-domain feature: `consensus_bank_size` `0.667 / 0.617`;
  - `target_bank_age`: `0.617 / 0.641`;
  - `always_quality`: `0.692 / 0.518`;
- target presence among A opportunities:
  - `always_object_score`: `0.694 / 0.673`;
  - `seed_c_diff`: `0.675 / 0.663`;
  - `always_consensus_max_c`: `0.705 / 0.640`;
  - no existing cached feature reaches 0.70 in both domains.

## Not Yet Verified

The caches do not contain the raw `maskmem_features`, `obj_ptr`,
CMT word/motion tokens, or memory reset snapshots needed to verify:

- raw memory/object-token cross-domain AUROC;
- caption-shuffle language dependence;
- memory deletion/replacement causal effect.

These require one small frozen-model forward audit, not training.

## Decision

- Candidate-level identity/geometry signal: PASS (no-training probe).
- Existing high-level target-presence signal: FAIL.
- Oracle headroom: PASS.
- Data and online-clip contract: PASS.
- Do not start model training yet; first run the small frozen-forward raw
  memory/object-token and memory reset audit.
