# Native P1 Prefix-5 Real-History Dual-Path Audit

## Verdict

- **Status:** `PASS_T0_T1_DIRECTIONAL_SIGNAL_NOT_ESTABLISHED`
- **T0/T1 parity:** `PASS`
- **Natural-32 unlock:** `NO`
- **Evidence class:** A (harness equivalence) + B (five-pair directional evidence only)
- **Runtime:** max shard 195.55 s

PASS_T0_T1 / 方向性证据未达门槛：不得自动进入 natural32。

## Identity Evidence

| Branch | Real AUROC | Neutral AUROC | Shuffled AUROC | Real−Shuffle | Real correct | Paired both | Oriented margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| memory | 0.8700 | 0.5000 | 0.5000 | +0.3700 | 8/10 | 3/5 (0.60) | +0.5987 |
| nomem | 0.8300 | 0.5000 | 0.5000 | +0.3300 | 8/10 | 3/5 (0.60) | +0.3841 |
| native | 0.8700 | 0.5000 | 0.5000 | +0.3700 | 8/10 | 3/5 (0.60) | +0.5987 |

- Dual-branch rescue over 10 real queries: `{'both_correct': 8, 'memory_only': 0, 'nomem_only': 0, 'both_wrong': 2}`.
- Natural-32 gate: `{'auroc_ge_0.80': True, 'shuffle_auroc_drop_ge_0.10': True, 'paired_both_ge_0.65': False, 'pass': False}`.

## Per-Pair Target-Clip Native J&F and Evidence

| Pair | Native J&F | Nomem primary margin | Nomem alternate margin | Rescue |
|---|---:|---:|---:|---|
| 0:9ab382c375ea:1:9 | 98.65 | +0.9584 | +0.5466 | both_correct / both_correct |
| 1:dd99a54ca935:3:10 | 93.73 | +0.3068 | -0.5531 | both_correct / both_wrong |
| 2:7fc4e406d39e:3:1 | 86.88 | +0.2737 | +0.6912 | both_correct / both_correct |
| 3:92bee97eb8cc:40:11 | 0.00 | -0.6427 | +0.6348 | both_wrong / both_correct |
| 4:8a6d1e3ca446:1:0 | 98.95 | +0.9774 | +0.6474 | both_correct / both_correct |

## Harness Parity

- Hook vs plain binary mask exact: `True`
- Hook vs plain raw max abs diff: `0.0`
- Bank digest exact: `True`
- Gate stats / CME decisions exact: `True` / `True`
- Primary frozen native Base cache exact: `True`
- Prefix complete-clip binary exact: `True`
- Prefix boundary bank exact: `True`

## Scope and Artifacts

- Five pairs are fixed by hash and used only for harness plus directional
  validation; they are not a generalization claim.
- `perframe.jsonl` contains all arrived absolute frames with dual-path
  supports, direct J/F, presence, GT-empty fill, candidate IoU, and
  bank summary.
- `full/raw/*.npz` contains the full-history raw no-hook native output,
  same-forward memory/no-memory logits/masks, shared F0/Fm, text tokens,
  bank tensors, exact GT masks, and candidate masks.
- `manifest.json`, `parity.json`, `report.json`, and `run.log` record
  hashes, commands, devices, gate decisions, and raw shard logs.
