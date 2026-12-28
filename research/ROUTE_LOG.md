# Route Log

- Closed: frozen P1 shallow selector and local threshold patches. They did
  not establish reliable cross-domain gain.
- Closed as valid online evidence: full-video default SAM3 point tracking
  (`max_obj_ptrs=min(total_frames,16)`).
- Archived route: strict-K8 causal clip-start AMG+grid reseeding. It passed
  the 48-task mechanism MVP and prefix test, and the full529 candidate pool
  is complete, but the selector gate closed without a qualifying A result.
- G1 text-track re-identification remains closed until candidate coverage,
  identity linking, and replacement-gate evidence pass.
- Two-consecutive-no-evidence rule: triggered; the current route is closed
  pending a new independent decision signal or supervision signal.

## 2026-12-28 five-fold closure

- Completed the full529 strict-K8 candidate recovery and audit: static pure
  fold0 120/120, clip-reseed fold0 120/120, linked full529 529/529,
  sorted union 529/529; all v2 integrity/config/order checks PASS.
- Registered the seven train529 videos that previously had no fold into
  fold0 while preserving all existing folds1-4; manifest metadata is in
  `tasks_train529_fold0_completed_v1.json.meta.json`.
- CPUCC/GPUCC parity on task1 was exact across all 821 records (masks,
  object IDs, ptr, maskmem, logits, scores); mixed implementation config is
  therefore not a confound for the tested task.
- Executed and rejected: geometry+motion tracklet HGB (`+0.0055`, worst
  `-0.1417`), listwise MLP (`+0.0589`, two folds negative), raw
  `obj_ptr/maskmem` text-attention transformer (`-1.9029`, all folds
  negative), crop-CLIP/MaskCLIP alignment (large negative), and top-k union
  with OOF candidate scores (negative).
- Two consecutive completed rounds produced no qualifying A result. Per the
  stopping rule, model changes are frozen here; reopening requires a new
  independently validated representation or supervision signal, not another
  threshold scan on the same features.
- Target remains unmet: actual train529 five-fold `ΔJ&F >= +1.8`, all folds
  positive, risk slices not degraded. No official submission was run.

