# Native SAMWISE Internal P1 Dev32 Proof Attempt

## Conclusion

- Full793 was **not** run. The objective was to prove a real gain on a
  frozen small slice before paying for full evaluation.
- The dual-branch mathematical space exists on dev32: native/M
  `J&F=62.7661`; expression/frame/clip fixed-replay oracles are
  `66.8062 / 67.8378 / 67.5850` (`+4.040 / +5.072 / +4.819`).
- However every tested internal P1 gate based on frozen same-forward
  branch outputs **lost** actual dev32 J&F:

| Gate | Dev32 J&F | Delta vs native |
|---|---:|---:|
| M/native default | 62.7661 | 0 |
| L-only | 53.4336 | -9.3324 |
| Pre-registered zero-fit branch utility | 60.5202 | -2.2458 |
| Dev32 video-holdout weighted logistic | 60.8930 | -1.8731 |
| Enhanced internal-feature LOVO logistic | 60.4121 | -2.3540 |
| Train64-fit, dev32-held-out enhanced logistic | 59.6176 | -3.1485 |

- Train64 five-fold video-grouped OOF was also negative
  (`49.5347` vs native `49.8688`, delta `-0.3340`); folds
  `-0.767 / -0.967 / -0.755 / -1.598 / +2.646`.
- Therefore the current hypothesis "freeze the baseline and use a small
  gate over its branch summary outputs" is **not proven effective** and
  is rejected. No full793 run should be started from this gate.

## Error Evidence

On dev32:

- Native/M is correct at J>=0.5 on `1,654` frames, L on `1,368`.
- M-only correct `390`, L-only correct `104`, both wrong `481`.
- GT-empty false fill: M/native `40`, L `82`.
- L is better on `527` frames and worse on `1,493`; the top10 frame-loss
  magnitudes account for only `2.16%` of total absolute delta. Harm is
  broad, not one removable outlier.
- Simple scalar discriminability is weak (L-better vs M-better frame
  AUROC): area ratio `0.676`, object-score difference `0.604`,
  prediction-IoU difference `0.541`, mask-overlap `0.410`,
  CME margin `0.579`.

## Identity / Pixel-Quality Decomposition

The dev32 result was further decomposed without adding any model:

- Correctness at mask IoU >= 0.5: M-correct `1654`, L-correct `1368`,
  M-only correct `390`, L-only correct `104`, both correct `1264`,
  both wrong `481`.
- At M/L mask IoU < 0.1 there are `508` conflict frames:
  M-only correct `251`, L-only correct `61`, both wrong `196`,
  both correct `0`. Best simple conflict AUROC is area difference
  `0.717`; other branch-confidence/cosine measures are `0.50–0.70`.
- A **perfect P1 identity-only oracle** (keep M whenever M is correct;
  switch to L only when M is wrong and L is correct) gives dev32
  expression-macro `J&F=65.7825`, only `+3.0164` over native.
- A **P2 same-identity quality oracle** that may only improve
  both-correct frames gives `+0.6191`.
- The full fixed-replay branch oracle is `+4.0401` expression-macro
  (`+5.0718` frame-fixed), showing that the remaining gain also depends
  on same-identity pixel correction and/or both-wrong cases.

Therefore, on dev32, even a perfect identity-switch P1 is below the
`+4.4` full793 target. The next method cannot be a P1-only frozen glue
gate; it must train the baseline-internal identity representation and
jointly reserve a P2 same-identity correction path (or otherwise recover
both-wrong frames). No full793 run is justified yet.

## Follow-up: pooled internal features, bilinear head, clip-level gate, and CMC

- Added same-forward pooled `pix_feat` vectors for both masks and both
  branches plus the projected SAM decoder prompt CLS. On dev32 low-overlap
  identity conflicts, the best prompt/feature cosine AUROC remained only
  `0.54-0.55`.
- A small rank-8 bilinear text/mask compatibility head trained on train64
  was unstable across validation slices: an all-frame-label variant gave
  train64 OOF `+0.090`, dev32 `+0.129`, but dev64 `-0.048`; a labeled-only
  variant gave dev64 `+0.119` but dev32/train-OOF negative. This is not a
  robust proof and must not be promoted.
- A clip-level logistic arbitration head also failed to generalize:
  train64 OOF below baseline (`49.657` vs `49.869`), dev32 at its best
  threshold `+0.062`, dev64 `-0.318`.
- First CMC memory policy (`skip_conflict`: skip write when M/L IoU<0.5)
  on dev32 changed native J&F from `62.7661` to `61.7013` (`-1.0647`),
  skipping `651/2239` writes. Naive hard consensus skipping is rejected.
- Conclusion: none of the frozen-output P1 heads or naive memory-write
  gates is a viable innovation. Do not run full793 on these policies.
  A new route must change the learned baseline representation or a
  different causal control point; more scalar/cosine gate variants are
  closed.

## Baseline Parity

- The original `eval_checkpoint.py` run with the frozen
  `samwise.py.bak_causalprompt_20261207` snapshot on 3 fixed expressions
  gave `J=74.915324`, `F=81.169625`, `J&F=78.042474`.
- Our same-forward M/L observer reproduced those values to `0.0` and
  `1.4e-14`; the observer is output-neutral.
- The historical full793 reference remains `J=53.7865`, `F=60.3165`,
  `J&F=57.0515`. Full793 was not rerun in this proof.

## Files

- `dev32_manifest.json`: fixed 32 expressions / 32 videos / 2,239 frames.
- `train64_manifest.json`: fixed 64 balanced train529 expressions.
- `results/dev32/dev32_proof_report.json`: native/M/L, oracles, zero-fit gate.
- `results/dev32/dev32_lovo_logistic_report.json`: first learned gate.
- `results/dev32/dev32_enhanced_lovo_report.json`: internal feature gate.
- `results/dev32/train64_dev32_gate_report.json`: train64 -> dev32 proof.
- `results/dev32/shard*_perframe.jsonl`: exact original-resolution per-frame
  M/L/native J/F/J&F and causal internal features.
- Raw expression NPZ masks/pointers remain on the server under
  `samwise_native_full793_dual_audit_v1/{dev32,train64}/expressions/`.

## 2026-12-28 Dense phrase, full-token, and candidate-rescore round

- Built dense causal patch packs (`m_patches/l_patches`, 64x256) and full
  projected CMT tokens for train64/dev32/dev64 with exact native smoke parity.
- Learned dense phrase adapter and fixed dense linear probe both failed
  train64 OOF (`dense_full -1.605`; `dense_all -0.069`). Fold0 train AUROC
  `0.999` versus held-out `0.459` confirms video-fold overfit.
- Directly passing full CMT tokens to the original mask decoder failed on
  full train64: `-7.148 J&F` (18/42/4 W/L/T; all five folds negative).
  The apparent `+7.35` on the first shard was shard bias.
- Candidate mask-decoder self-consistency (`rec_iou`) gave train64 OOF
  `+0.522` with all folds positive, but dev32 `-1.019` despite frame AUROC
  `0.759`. A train64-OOF calibrated logistic gave train `+0.105` and dev32
  `-1.114` (0/3/29 W/L/T). High AUROC did not translate into action payoff.
- Decision: stop frozen-output branch selection variants. No full793 run.
  Next work must optimize clip/expression action payoff or change the learned
  internal representation rather than adding more gates.
- Evidence: `ROUND_RESULT_2026-12-28.md`,
  `results/dense_phrase_round_2026-12-28/`.
