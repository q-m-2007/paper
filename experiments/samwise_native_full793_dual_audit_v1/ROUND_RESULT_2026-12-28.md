# P1 Generalization Round - Dense Phrase, Full Tokens, Candidate Rescoring

## Scope

- Strict causal K=8; no future clip and no online external model.
- Frozen SAMWISE snapshot and weights (`samwise.py.bak_causalprompt_20261207`,
  SHA256 `c90f62e...`; `samwise_mevis.pth`, SHA256 `92f2c48...`).
- Development slices only: `train64` and `dev32`; `dev64` remains reserved
  for confirmation. `v4`, `extra223`, and hidden evaluation were not read.
- GPU0 was not used.

## 1. Dense Phrase-to-Instance Extraction and Probe

- Dense extractor produced mask-weighted 8x8 patch tokens from SAMWISE FPN
  features and projected full CMT tokens for `train64` (64 expressions,
  3,134 frames), `dev32` (32, 2,239), and `dev64` (64, 4,138).
- Smoke parity: the three-expression native expression CSV was byte-identical
  to the frozen baseline; all 324 per-frame overlapping values matched
  (`max abs diff <= 1e-12`). NPZ shapes and finiteness passed.
- Learned dense phrase adapter failed the train64 pregate:
  `dense_full` OOF `-1.6046 J&F`, frame AUROC `0.3365`; controls were
  `pool_cls -0.7236`, `pool_full -1.1599`, `dense_cls -1.5444`.
  A fold0 diagnostic showed in-sample AUROC `0.9991` versus held-out
  `0.4593`, i.e. severe video-fold overfit rather than an optimization win.
- Fixed 9-statistic linear control also failed: `dense_all -0.0693`,
  `cls_only +0.3054`, `pool_full +0.1410`, `dense_mean +0.0870`.
- Decision: close dense phrase-to-instance readout on the current frozen
  features. No dev32/dev64 promotion.

## 2. Direct Full-CMT-Token Mask Decoder

- Feeding all available projected CMT tokens directly to the original
  SAM2 mask decoder (`SAMWISE_TEXT_TOKENS=32`) instead of CLS was tested on
  all 64 train64 expressions:
  - baseline expression macro `49.8688`; full-token `42.7207`;
    net `-7.1481 J&F` (`J -6.2904`, `F -8.0057`), 18/42/4 W/L/T,
    folds `-11.67 / -12.97 / -1.49 / -7.78 / -1.39`.
- The first 21-expression shard was `+7.35`, proving that a single shard
  was misleading. Full coverage rejected the route.
- Decision: preserve SAMWISE's CLS compression; multi-token decoder input
  is not calibrated for this checkpoint.

## 3. Candidate Mask-Decoder Self-Consistency Rescore

Mechanism: feed each existing M/L candidate low-resolution mask back into
SAMWISE's own mask decoder with current no-memory visual features and the
current text CLS; measure reconstruction IoU, object score, predicted IoU
and mask delta. No weights or thresholds were fitted.

- train64 `rec_iou` difference:
  - labeled conflict-frame AUROC `0.6666`;
  - clip-level switch `+0.5222 J&F`, all five folds positive
    (`0.033 / 0.012 / 1.143 / 0.715 / 0.723`), 17/14/33 W/L/T.
- dev32 `rec_iou` difference:
  - frame AUROC remained high `0.7593`;
  - actual clip-level switch was `-1.0187 J&F`, 7/4/21 W/L/T;
  - one false switch cost `-22.77` expression J&F.
- `obj_score` (`AUROC 0.734` train / `0.715` dev32) and existing
  `iou_pred` (`0.729` train / `0.778` dev32) were worse in actual
  clip-level J&F: train `-0.744 / -0.564`, dev32 `-1.316 / -2.257`.
- A 7-feature clip logistic fitted only on train64 video-grouped OOF
  reduced switching but did not transfer:
  train OOF `+0.1047`, dev32 `-1.1139` (0 wins, 3 losses, 29 ties,
  worst expression `-16.99`).
- Decision: stop fixed-sign and calibrated-switch variants. High ranking
  AUROC did not translate into positive action payoff because the rare
  wrong L switch is much more expensive than abstaining.

## Research Lesson

Across three independent mechanisms, a score can rank correct no-memory
candidates above memory candidates globally yet still lose J&F when turned
into sparse clip-level switches. The next method must optimize the actual
expression/clip-level action payoff under a frozen baseline, not frame
AUROC or balanced classification accuracy. Adding another hand gate or
threshold search is explicitly rejected.

## Raw Artifacts

Remote root:
`/mnt/data0/qiaomai/Documents/reports/upstream_candidate_recovery_v1/samwise_native_full793_dual_audit_v1/`

- `dense_phrase_v1/`, `dense_phrase_identity_v1/`,
  `dense_phrase_linear_v1/`
- `text_tokens_k32_train64_shard{0,1,2}/`
- `rescore_train64_shard{0,1,2}/`,
  `rescore_train64_eval_v1/`
- `rescore_dev32_shard{0,1,2}/`, `rescore_dev32_eval_v1/`
- `rescore_selector_v1/`
