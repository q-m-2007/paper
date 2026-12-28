# SOLA-style Causal Identity Selector: Matched Small Gate v2

## Round Conclusion

- Status: FAIL, valid negative evidence (B) plus a confirmed bottleneck (C).
- Decision: `STOP_REPRESENTATION_ROUTE`.
- The paired `sequence` versus `mean` control is valid after an independent
  audit. The first rerun is excluded as invalid and is retained separately
  under `sola_identity_small_gate_v1/`.
- Temporal attention over the K=8 clip improves track ranking over the
  otherwise identical mean-pool control by `+0.07450` clip-macro AUROC.
  However, replacing the real caption with a shuffled caption does not
  reduce AUROC (`-0.00599` change, required `>= +0.10`), and the Top-1 gain
  over the mean control is only `+2.78pp` (required `>= +10pp`). The score
  is therefore tracking visual trajectory quality, not binding the caption
  to the target instance.

## Protocol

- Data: language-agnostic pure AMG+grid tracks on MeViS `train529`.
  `100` training videos (`429` positive-containing clips) and `9`
  video-disjoint held-out videos (`72` clips, of which `56` contain a
  positive track; `2,145` candidate-track rows).
- Supervision: a track is positive when its clip-mean mask IoU with the
  target is at least `0.5`. No J&F, P1 gain, P1 score, or P1 geometry is
  used as an identity label or feature.
- Inputs: per-frame SAM3 `obj_ptr` (256-d), `maskmem` (64-d), active mask,
  full RoBERTa token sequence, and the text motion mask. Each clip uses
  only the eight slots belonging to its current `online_clip`.
- Causal check: the selector cannot read another clip. The pure SAM3
  extractor previously passed exact full-versus-prefix parity on tasks
  `3/7/187` at prefixes `8/16/24`.
- Matched control: both arms use the same class, parameter initialization,
  epoch order, track/text projections, object attention, track-text
  cross-attention, feature concatenation, and score head. The only change
  is temporal MHA over the eight frames (`sequence`) versus direct
  active-frame mean (`mean`). Dropout is `0.0` so both arms have identical
  random streams.
- Evaluation: primary AUROC is equal-weight clip-macro AUROC over the 56
  clips containing both positive and negative tracks. Top-1 and Top-3 use
  all 72 clips, so clips without a positive track count as misses.
- Training: 12 epochs, batch size 8, seed `20261228`, RTX 4090 GPU1,
  elapsed `74.623 s`.

## Results

| Arm | Clip-macro AUROC | Top-1, all 72 clips | Top-3, all 72 clips | Task-macro AUROC |
|---|---:|---:|---:|---:|
| sequence + real text | 0.9229779 | 0.2777778 (20/72) | 0.6111111 (44/72) | 0.9070640 |
| sequence + shuffled text | 0.9289632 | 0.2916667 (21/72) | 0.6666667 (48/72) | 0.9023235 |
| mean + real text | 0.8484742 | 0.2500000 (18/72) | 0.4861111 (35/72) | 0.8545918 |
| mean + shuffled text | 0.8428772 | 0.0833333 (6/72) | 0.3888889 (28/72) | 0.7778800 |

| Predeclared early gate | Value | Required | Result |
|---|---:|---:|---|
| Identity AUROC | 0.9229779 | `>= 0.80` | PASS |
| Shuffled-text AUROC drop | -0.0059853 | `>= 0.10` | FAIL |
| Sequence minus mean AUROC | +0.0745037 | `>= 0.05` | PASS |
| Sequence minus mean Top-1 | +0.0277778 | `>= 0.10` | FAIL |

An independent audit recomputed all four arms from `predictions.json`,
matched `report.json` within floating-point rounding, and confirmed the
matched-control construction. See `audit.md`.

## Interpretation

The model does learn useful temporal track information: temporal attention
raises clip-macro AUROC by `7.45` points over mean pooling. But the high
AUROC is not evidence of text-conditioned target recognition. Shuffled
text performs slightly better, and among the 56 positive clips Top-1 is
only `35.71%`. The current raw SAM3 pointer/memory plus RoBERTa
representation cannot identify which same-scene instance is named by the
caption.

Per the fixed gate, no exchange-text, Oracle-gate, or full529 run was
started. Do not scan epochs, thresholds, or gates on this failed result.

## Artifacts

- `report.json`:
  `aaadc5aaf9ce1db0ee33102736cb4f926a1251236f135b73c20c3b3c56450210`
- `predictions.json`:
  `8379b69b694275a785ab25b6d1b41faf264215ed9e902f24d25fec9d3490b8ec`
- `run.log`:
  `faeaae09960bc901acb2a676a3b84c1185a19747524b1f2f18c144ab5f96114a`
- Script:
  `849c163d8eb213b862f08d71808bd8e861acca5a6198bff69ae02ce56213b7a2`
- Dataset:
  `ec7529d15887dcf976e928fab101209f5bfe0b78f48cb40d3c96dd43e7a11159`
- Manifest:
  `5d1ec5fcd023cb3930a2303d408c14c2efc951c5c31beff2ed0414a2ba93dd11`
- Text cache:
  `e45c6e6403d8bd8b5abb4867063c2e9d9cc4e144c5f6a02af27a95115aa2750e`
