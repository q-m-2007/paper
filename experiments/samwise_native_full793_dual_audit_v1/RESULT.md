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
