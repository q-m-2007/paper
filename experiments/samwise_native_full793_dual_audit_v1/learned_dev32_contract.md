# Learned Internal P1 Dev32 Proof Protocol

Date: 2026-12-28. Frozen after the zero-fit policy failed and before
inspection of any learned-policy result.

- Scope: 32-video `dev32` slice only. No full793 run.
- Model: a single small logistic regression, no neural architecture,
  no threshold sweep, no feature search.
- Causally available features per frame (SAMWISE same-forward outputs only):
  `delta_obj_score`, `delta_iou_pred`, `M/L mask IoU`, log area ratio,
  `cme_margin` (0 if not invoked), and trailing K=8 causal means of the
  first four quantities. All features are relative; no MeViS absolute
  confidence cutoff is used.
- Training target: choose L over M when the frame contributes a higher
  actual J&F; sample weight is `abs(JF_L - JF_M)`. This directly optimizes
  expected final J&F instead of AUROC or classification accuracy.
- Validation: leave-one-video-out over the 32 distinct dev32 videos.
  Standardization is fit only on training videos; the decision cutoff is
  the logistic 0.5, not tuned. Memory history remains native because this
  is a fixed output-only replay proof.
- Decision: a positive held-out-video actual J&F gain authorizes building
  the same small gate inside the frozen baseline's CME path and testing
  on the reserved remainder of full793. A non-positive result rejects
  this feature gate but does not erase the observed dual-branch headroom.
