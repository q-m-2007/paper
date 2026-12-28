# Full529 strict-K8 selector closure (2026-12-28)

## Conclusion

Status: **target not met**. The full529 causal candidate pool is complete
and independently auditable, but no tested causal selector achieved actual
five-fold `ΔJ&F >= +1.8` with all folds positive. No official or sealed-split
evaluation was run.

## Full529 evidence base

- Source: `clip_reseed_full529_sorted_union_v2_audit_v1/report.json`.
- Coverage: 529/529 tasks; folds `0..4 = 120 / 113 / 92 / 100 / 104`.
- Integrity: frame order, per-object order, duplicate keys, config fields,
  K8 pointer limit, and audit triangle all PASS.
- P1 exact96 GT-present task macro: `59.83933`.
- New-pool per-frame oracle: `83.12230` (`+23.28297`).
- Fixed four-track-set GT oracle: `74.72474` (`+14.88541`); single-track GT
  oracle: `52.63671` (`-7.20261`). Oracle values are not deployment results.
- Candidate table: 1,386,333 rows, 529 tasks, 28,247 frames; candidate OOF
  AUROC `0.75961` (folds `0.75883 / 0.75291 / 0.75227 / 0.74953 / 0.79584`).

## Selector results

| Attempt | Split | ΔJ&F | Worst fold | Gate |
|---|---|---:|---:|---|
| Audited old `clip_set_selector_v2` IoU margin 1.25 | 409 folds1–4 | `+0.41130` | `+0.00230` | insufficient |
| Geometry+motion tracklet HGB (best threshold) | 529 5-fold | `+0.0055` | `-0.1417` | fail |
| Listwise clip-level MLP + KEEP | 529 5-fold | `+0.05891` | `-0.19294` | fail |
| Raw `obj_ptr/maskmem` text cross-attention | 529 5-fold | `-1.90291` | `-3.43966` | fail |
| Crop-CLIP top-1, full caption | 409 | `-34.4621` | `-35.6317` | fail |
| Crop-CLIP top-1, motion phrase | 409 | `-36.1984` | `-37.8113` | fail |
| MaskCLIP patch-pool, mask/full | 409 | `-29.5202` | `-31.2216` | fail |
| MaskCLIP patch-pool, mask/motion | 409 | `-28.7333` | `-30.2331` | fail |
| OOF-score Top-k union, best k=1 | 409 | `-5.6134` | `-6.4062` | fail |

## Implementation and traceability notes

- `tasks_train529_fold0_completed_v1.json` assigns the seven previously
  fold-less train529 videos to the held-out fold0 while preserving every
  prior fold1–4 assignment. The assignment is recorded in
  `tasks_train529_fold0_completed_v1.json.meta.json`.
- CPUCC/GPUCC parity on task1 was exact across all 821 records for masks,
  object IDs, ptr, maskmem, score logits, and scores. Mixed implementation
  mode is therefore not a demonstrated confound for the tested task.
- Raw results downloaded under `full529_20261228_results/`:
  - `clip_reseed_full529_sorted_union_v2_audit_report.json`
  - `clip_tracklet_selector_full529_report.json`
  - `listwise_clip_tracklet_selector_full529_report.json`
  - `raw_token_tracklet_transformer_ce_full529_report.json`
  - `clip_crop_maskclip_eval_full409_report.json`
  - `clip_topk_union_policy_full409_report.json`
- Two consecutive completed rounds produced no qualifying A result; the
  route is stopped per the research gates. Reopening requires a new
  independently validated representation or supervision signal, not another
  threshold scan on the existing features.
