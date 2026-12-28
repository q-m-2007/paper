# Independent Audit

- Reviewer: separate-context research auditor (`McClintock`).
- Scope: read-only code review plus independent recomputation from
  `predictions.json`; no code edits and no GPU work.
- Verdict: experiment measurement PASS; predeclared gate FAIL.

## Verified

- All four arms contain the same 72 clips, 9 videos, 2,145 tracks, clip
  keys, and labels. The 56 clips with both positive and negative tracks are
  used for clip-macro AUROC.
- Independently recomputed values match `report.json` within floating-point
  rounding:

| Arm | AUROC | Top-1 | Top-3 |
|---|---:|---:|---:|
| sequence-real | 0.9229779 | 0.2777778 | 0.6111111 |
| sequence-shuffled | 0.9289632 | 0.2916667 | 0.6666667 |
| mean-real | 0.8484742 | 0.2500000 | 0.4861111 |
| mean-shuffled | 0.8428772 | 0.0833333 | 0.3888889 |

- Shuffled AUROC drop is `-0.0059853`; sequence-minus-mean AUROC is
  `+0.0745037`; sequence-minus-mean Top-1 is `+0.0277778`.
- The sequence and mean arms now share the same initialization, epoch
  order, track/text projections, object attention, cross-attention, and
  score head. Only temporal aggregation differs.
- Local script, remote copy, and report record the same script SHA256.

## Decision

`STOP_REPRESENTATION_ROUTE` is correct. No exchange-text, Oracle-gate, or
full529 evaluation is justified from this result.
