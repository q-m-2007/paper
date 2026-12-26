# MeViS P1/P2 generalization and E2 artifacts

This repository contains the reproducibility artifacts for the MeViS official
valid submission packages and the generalization/E2 experiments.

## Submission packages

The 600 MB zip files are split into 40 MB parts because GitHub rejects normal
Git blobs above 100 MB.

Reconstruct and verify both packages:

```bash
bash packages/reconstruct.sh
```

Expected SHA-256:

```text
2a81b2a28285807f8c4d365431148af922aa9ad0ea3b38b902326248e213290a  main_mevis_valid_p2_ab_gated.zip
3966321337a2d7dceff4a0eac0a0b157d7c18121dde759829a9247a4b8e98e8c  main_mevis_valid_p2_ab_gated_norescue.zip
```

Package meanings:

- `main_mevis_valid_p2_ab_gated.zip`: P1 + A/B risk-gated P2 + frozen
  Zero-Empty-Rescue.
- `main_mevis_valid_p2_ab_gated_norescue.zip`: P1 + A/B risk-gated P2 with
  Zero-Empty-Rescue disabled.

## Experiment artifacts

- `experiments/causal_object_query_tracker_v1/`: end-to-end causal
  object-query tracker and CAQT-TR v2 temporal track-set P2 refiner.
- `experiments/mevis_generalization_v1/`: P2-A/B risk gates, official-valid
  package builders, native valid793 checks, cross-dataset transfer results,
  and the final report.
- `experiments/e2_dense_risk_fusion/`: R1 audit, natural action sample,
  Dense/D5 extraction, feature audit, nested OOF ablation, negative controls,
  and the negative E2 report.
- `experiments/upstream_candidate_recovery_v1/`: AMG/ReferDINO upstream
  candidate audits, causal K=8 LoRA fine-tuning, and negative post-hoc gate
  evidence used to select the next joint P1-aware query-tracker line.

The repository does not include model weights, the MeViS dataset, or raw
per-frame mask PNG trees.
