# Dev32 Proof-of-Effect Protocol

Date: 2026-12-28. Frozen before observing dev32 metrics.

- Sample: the 32-expression `dev32_manifest.json` fixed by SHA256
  `35209d3f23486ab7bb8a37d26d9c37856c552aeee206d06f4e9f7f416f71017f`
  (one deterministic expression from each of 32 distinct `valid_u` videos,
  2,239 expression-frames). The remaining full793 expressions are reserved
  for confirmation and are not used for this proof.
- Baseline: frozen native SAMWISE snapshot, exact original-resolution J/F/J&F.
- Candidate P1 for this proof only: same-forward, zero-fit internal branch
  confidence. At each frame compute

  `branch_utility = object_score_logit + log(iou_pred / (1 - iou_pred))`

  for M and L, where both fields are already produced by the baseline mask
  decoder. Choose L if `utility(L) > utility(M)`, otherwise keep M.
  This is a relative, threshold-free decision and introduces no new model.
- Output-only fixed replay: selected branch masks are scored frame by frame
  against GT while memory history remains the native baseline history. This
  proves whether the internal branch evidence itself can improve final J&F;
  it does not claim sequential feedback gain or full memory-write alignment.
- Gradients/parameters: none. No threshold scan, no feature fitting, no
  full793 run.
- Diagnostics: native, M-only, L-only, expression/frame/clip fixed oracles,
  and the zero-fit P1 policy's actual expression-macro
  `J / F / J&F`. AUROC etc. are optional explanations, not gates.
- Proof-of-effect criterion: the zero-fit P1 must improve actual dev32
  expression-macro J&F over native, and the dev32 dual oracle must provide
  enough headroom to be consistent with the eventual full793 target.
  Any positive result is followed by a minimal learned internal P1 test;
  no full793 run is started until that passes.
