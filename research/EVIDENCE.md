# Evidence Ledger

| Claim | Evidence | Experiment / raw path | Status |
|---|---|---|---|
| Static pure AMG+grid coverage is insufficient | `66.33%` instance recall; `175/548` instances never matched | `point_track_gate0_k8_pure_full_audit_v2/report.json` | accepted |
| Missing candidates are dominated by late birth and frame0 miss | 3,503 late-birth + 2,751 frame0-miss unmatched instance-frames | `point_track_gate0_k8_pure_failure_diagnosis_v1/report.json` | accepted |
| clip-start AMG reseeding recovers missing candidates | 48-task tracker naive union `58.74%` vs static `32.10%`, task mean `+23.27pp`, CI `[+16.06,+31.07]` | `clip_reseed_track_mvp_final_eval_v1/report.json` | accepted on pilot |
| clip-reseed tracker is prefix causal | task5 8/16/24 all arrays exact; future-clip violations 0 | `clip_reseed_track_mvp_prefix_parity.json` | accepted on sampled prefix |
| Existing geometric/logit features cannot decide keep/replace | best frame-level AUROC `0.581`; no causal heuristic beats P1 | `point_track_selectability_v3/report.json` | accepted |
| Text-track re-ID gives real gain | not tested under compliant Gate 0 | pending | unresolved |
| Full529 strict-K8 candidate pool is complete and auditable | 529/529 task files; sorted union; frame/order/config/duplicate checks all PASS; 28,247 frames | `clip_reseed_full529_sorted_union_v2_audit_v1/report.json` | accepted |
| Full529 candidate headroom is large but not deployable | P1 exact96 GT-present task macro `59.83933`; new-pool per-frame oracle `83.12230` (`+23.28297`); fixed four-track set GT oracle `74.72474` | `clip_reseed_full529_sorted_union_v2_audit_v1/report.json` | accepted as diagnostic, not gain |
| Candidate ranking is informative but insufficient | full529 candidate OOF AUROC `0.75961`, all five folds `>0.749`; best five-fold listwise selector only `+0.05891` J&F with two negative folds | `clip_reseed_full529_sorted_union_selectability_v1/candidate_features.npz`; `listwise_clip_tracklet_selector_full529_v1/report.json` | accepted |
| Existing geometry/motion features cannot pass five-fold gate | geometric+motion HGB best `+0.0055`, worst fold `-0.1417` | `clip_tracklet_selector_full529_v1/report.json` | accepted as B (reject) |
| Raw SAM3 token cross-attention does not improve generalization | 212,625 tracklet rows, 5-fold `-1.90291` J&F, all folds negative | `raw_token_tracklet_transformer_ce_full529_v1/report.json` | accepted as B (reject) |
| CLIP/MaskCLIP crop alignment does not select targets | crop top-1 `-34.46` (full) / `-36.20` (motion); MaskCLIP `-29.52` / `-28.73`; clip top-k union `-5.61` to `-31.20` | `clip_crop_clip_eval_full409_v2/report.json`; `clip_topk_union_policy_full409_v1/report.json` | accepted as B (reject) |
| Historical 409-only selector best does not meet target | audited `clip_set_selector_v2` IoU 2-epoch margin-1.25: `+0.41130` J&F on 409 folds, worst fold `+0.00230` | `clip_set_selector_v2/dot_cpu_audit_20261227_1921/report.json` | accepted; insufficient |

