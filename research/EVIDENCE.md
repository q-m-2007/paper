# Evidence Ledger

| Claim | Evidence | Experiment / raw path | Status |
|---|---|---|---|
| Static pure AMG+grid coverage is insufficient | `66.33%` instance recall; `175/548` instances never matched | `point_track_gate0_k8_pure_full_audit_v2/report.json` | accepted |
| Missing candidates are dominated by late birth and frame0 miss | 3,503 late-birth + 2,751 frame0-miss unmatched instance-frames | `point_track_gate0_k8_pure_failure_diagnosis_v1/report.json` | accepted |
| clip-start AMG reseeding recovers missing candidates | 48-task tracker naive union `58.74%` vs static `32.10%`, task mean `+23.27pp`, CI `[+16.06,+31.07]` | `clip_reseed_track_mvp_final_eval_v1/report.json` | accepted on pilot |
| clip-reseed tracker is prefix causal | task5 8/16/24 all arrays exact; future-clip violations 0 | `clip_reseed_track_mvp_prefix_parity.json` | accepted on sampled prefix |
| Existing geometric/logit features cannot decide keep/replace | best frame-level AUROC `0.581`; no causal heuristic beats P1 | `point_track_selectability_v3/report.json` | accepted |
| Text-track re-ID gives real gain | not tested under compliant Gate 0 | pending | unresolved |

