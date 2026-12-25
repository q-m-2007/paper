# P2 Shadow CME A-only Cross-Domain Replay

Date: 2026-12-26

Status: **negative-transfer suppression confirmed; no gain beyond P1-only**

## Protocol

- Strict causal K=8 inference; current-clip interaction only.
- Frozen checkpoint: `/mnt/data0/qiaomai/Documents/weights/samwise_ytvos.pth`.
- P1, P2-B, and Zero-Empty-Rescue are unchanged.
- A-only masks can replace P1 only on frames where P1 is empty and the
  Always branch is non-empty.
- Matched configurations:
  - `baseline`: `gate_bias=-999.0`, so CME applies unconditionally whenever
    the four-frame decision window allows it;
  - `cme`: `gate_bias=0.0`, so CME applies only when its margin is positive.
- Evaluation uses the unchanged official Ref-DAVIS17 and
  Ref-YouTube-VOS 1fps scorers.
- `v4` and `extra223` were not read.

## Official Results

| Dataset | Policy | J | F | J&F | Delta vs matched baseline |
|---|---|---:|---:|---:|---:|
| Ref-DAVIS17 valid | P1-only reference | 67.55 | 74.28 | 70.92 | -- |
| Ref-DAVIS17 valid | historical P2-A-only | 67.47 | 74.25 | 70.86 | -- |
| Ref-DAVIS17 valid | matched baseline (`-999`) | 67.48 | 74.25 | 70.86 | -- |
| Ref-DAVIS17 valid | CME (`0`) | 67.55 | 74.28 | **70.92** | **+0.06** |
| Ref-YouTube-VOS 1fps | P1-only reference | 68.02 | 70.26 | 69.14 | -- |
| Ref-YouTube-VOS 1fps | historical P2-A-only | 67.74 | 70.02 | 68.88 | -- |
| Ref-YouTube-VOS 1fps | matched baseline (`-999`) | 67.75 | 70.03 | 68.89 | -- |
| Ref-YouTube-VOS 1fps | CME (`0`) | 68.02 | 70.26 | **69.14** | **+0.25** |

The matched YTVOS baseline differs from the historical A-only number by
`0.01 J&F`; the comparison above uses the matched rerun baseline. Relative
to the historical number, CME is `+0.26`.

## Intervention Coverage

`gate_stats` records `[decision_evaluations, positive_decisions]`.

| Dataset | Configuration | P1-empty frames | P1-empty tasks | Always non-empty | A-selected | gate_stats |
|---|---|---:|---:|---:|---:|---:|
| DAVIS | baseline | 153 | 15/244 tasks | 120 | 120 | 288 / 288 |
| DAVIS | CME | 153 | 15/244 tasks | 5 | 5 | 714 / 74 |
| YTVOS | baseline | 919 | 111/834 tasks | 352 | 352 | 810 / 810 |
| YTVOS | CME | 919 | 111/834 tasks | 1 | 1 | 1809 / 271 |

CME removes `95.8%` of selected A-only frames on DAVIS and `99.7%` on
YTVOS.

## Interpretation

- Both external domains improve relative to the matched P2-A-only baseline:
  DAVIS `+0.06`, YTVOS `+0.25`.
- The CME scores are identical to the P1-only reference at two-decimal
  precision on both domains.
- The measured improvement comes from suppressing forced Shadow-memory
  switches, not from finding a positive cross-domain A-only signal.
- This fixes the A-only negative transfer but does not establish a P2
  generalization gain beyond P1-only.

## Decision

Do not promote CME A-only as a new P2 contribution or start additional P2
training from this result. Keep it as a diagnostic and rollback reference:
the mandatory-switch baseline is the actual transfer failure
(`-0.06` on DAVIS and `-0.25` on YTVOS versus P1-only), while conditional
CME merely prevents that loss.
