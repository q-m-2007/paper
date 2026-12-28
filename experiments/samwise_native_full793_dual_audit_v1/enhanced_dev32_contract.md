# Enhanced Internal P1 Dev32 Holdout Protocol

Date: 2026-12-28. Frozen before inspecting enhanced-feature results.

- Reuse the same fixed 32-video dev32 sample and actual final J&F labels.
- Add baseline-internal observations only: branch mask confidence,
  cross-branch mask-region feature consistency from `pix_feat_with_mem`,
  same-space object/early-pointer cosines, and causal trailing K=8
  pointer consistency. No external model, candidate generator, or new
  feature basis.
- Fit one standardized, L2-regularized logistic classifier (`C=0.5`) with
  sample weight `abs(JF_L - JF_M)` on 31 videos and test the held-out video;
  repeat leave-one-video-out over all 32 videos. Decision threshold is
  fixed at 0.5.
- The proof is positive only if the OOF selected-branch actual
  expression-macro J&F exceeds the native baseline. Memory feedback is
  still native (fixed output-only replay), so a positive result proves an
  internal identity-decision signal, not the full sequential gain.
- No full793 run and no threshold sweep are permitted at this stage.
