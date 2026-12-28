# Independent Audit

- Initial audit found current-clip candidate-mask OR leakage across clips,
  an incomplete M0 role-missing count, and a missing raw-evaluation
  contract. These were corrected before the final audit.
- Final audit recomputed the 40 held-out query rows for all three modes
  from `m1b_fold0_eval_audited_v2/report.json` with no discrepancy beyond
  floating-point rounding:

| Mode | Primary | Alternate | Paired | AUROC | Target IoU |
|---|---:|---:|---:|---:|---:|
| frozen CLS | 0.75 | 0.90 | 0.65 | 0.875625 | 0.603222 |
| repeat_cls4 | 0.75 | 0.90 | 0.65 | 0.852500 | 0.577182 |
| semantic | 0.70 | 0.85 | 0.55 | 0.842500 | 0.519318 |

- Measurement audit: PASS. Current-clip mask filtering, video-grouped
  folds, frozen backbone, adapter-only optimizer, and matched repeat
  control all pass.
- Nominal M1b gate: FAIL on paired both-correct (`-10pp` vs `repeat_cls4`)
  and target IoU (`-8.39pp` vs baseline).
- Overall evidence classification: **INCONCLUSIVE**. Semantic training
  loss spikes to `41.63` at epoch 3, while repeat remains stable at
  `1.46-1.86`; this is an optimization failure and cannot be used to
  reject the role-prompt hypothesis.
- Deployment claim: none. The pair manifest uses GT for diagnostic
  pair/clip construction, and 16/100 pairs (4/20 in fold 0) have fewer
  than eight frames in their final clip.
