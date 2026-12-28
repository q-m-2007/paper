# SAMWISE Memory / No-Memory Internal Identity Audit

## Verdict

- **Status:** completed, read-only.
- **Finding:** SAMWISE's internal branches contain a real text-conditioned
  identity signal that is not fully reflected in the final P1 output.
- **Evidence class:** A (internal mechanism evidence on a fixed
  counterfactual diagnostic), not a deployable J&F result.

The fixed 100-pair audit has 400 current-clip queries (primary,
alternate, neutral, next-video shuffled), 2,504 valid candidate frames,
and 40/40 exact parity with the existing M0 baseline reference.

## Results

The target is candidate A for the primary expression and candidate B
for the alternate expression. AUROC is pooled over both target-other
comparisons in the same 200 real queries.

| Evidence path | primary A | alternate B | paired both | target-other AUROC | oriented margin |
|---|---:|---:|---:|---:|---:|
| memory branch support | 0.74 | 0.83 | 0.61 | 0.8451 | 0.4857 |
| **no-memory branch support** | **0.79** | **0.91** | **0.72** | **0.8741** | 0.4788 |
| dual mean support | 0.78 | 0.86 | 0.67 | 0.8706 | 0.4823 |
| dual max support | 0.78 | 0.87 | 0.68 | 0.8685 | 0.4996 |
| CME-weighted support | 0.78 | 0.85 | 0.66 | 0.8614 | 0.4788 |
| memory binary IoU | 0.69 | 0.84 | 0.59 | 0.8374 | 0.4475 |
| no-memory binary IoU | 0.78 | 0.92 | 0.73 | 0.8730 | 0.4373 |
| final P1 support | 0.73 | 0.84 | 0.61 | 0.8428 | 0.4854 |

The **no-memory branch is stronger than the final P1 output** on this
fixed counterfactual set: paired both-correct rises from `0.61` to
`0.72`, and target-other AUROC rises from `0.8428` to `0.8741`.
Memory-branch support is close to final P1, while simple dual averaging
does not beat the no-memory branch alone.

## Dual-Path Complementarity

Across 200 real queries:

- both branches correct: `155/200` (`77.5%`);
- memory-only correct: `2/200` (`1.0%`);
- no-memory-only correct: `15/200` (`7.5%`);
- both wrong: `28/200` (`14.0%`).

The branches therefore have genuine complementary cases, but the
no-memory branch covers most of the recoverable cases. The model's CME
probability is low on average (`p_no_mem = 0.2127`) and does not
separate memory-only from no-memory-only correct cases
(`0.2643` vs `0.2630`), so the existing CME arbitration is not using
the branch that is more identity-correct.

Branch diagnostics:

- mean memory/no-memory binary mask IoU: `0.7830` (median `0.8895`);
- mean memory/no-memory pointer cosine: `-0.0839`;
- mean memory/no-memory pixel-feature cosine: `0.5677`;
- candidate support is stable by fold for no-memory paired accuracy:
  `0.75 / 0.85 / 0.60 / 0.65 / 0.75` (folds 0–4); final P1 is
  `0.75 / 0.75 / 0.45 / 0.45 / 0.65`.

## Text Controls

For no-memory support, real-caption absolute target-other margin is
`0.578`, versus `0.225` for neutral `object` and `0.234` for a
cross-video shuffled expression. The neutral/shuffled A-preference
rates are near chance (`0.48 / 0.47`), whereas primary/alternate
accuracy is `0.79 / 0.91`. The branch signal is therefore
text-conditioned rather than only visual position bias.

## Interpretation

SAMWISE's no-memory path is not merely a fallback: on the exact fixed
same-video two-target counterfactual set, it contains stronger
instance identity evidence than the final P1/CME output. The current
P1/P2 pipeline has mostly used final masks and post-hoc geometry; it
has not used this internal no-memory evidence.

This audit does **not** establish natural full529 J&F gain or
cross-domain generalization. It establishes that the internal signal
exists and that the next hypothesis should be a lightweight identity
head using no-memory query/mask-region features, with memory-path
evidence as a secondary disagreement cue and CME used only after
re-evaluation.

## Reproduction

- Run command: `run_dual_path_identity_audit_v1.py` with
  `CUDA_VISIBLE_DEVICES=1/2/3`, three shards of the 100 fixed pairs.
- Aggregation: `aggregate_dual_path_identity_audit_v1.py`.
- Raw rows: `full/rows_shard{0,1,2}.jsonl` (400 rows).
- Full metrics: `full/report.json`.
- Logs: `full/full_shard{0,1,2}.log`.
- Runtime: approximately 165–171 seconds per shard after model load.
- No model training, threshold selection, candidate generation, or
  sealed split access.
