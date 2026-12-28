# Train64 -> Dev32 Internal P1 Gate Proof

Date: 2026-12-28. Frozen before train64 extraction completes.

- Training data: fixed 64-expression sample from MeViS train529
  (`train64_manifest.json`, SHA256
  `6d016a6675121976ed0be54140e39c2132584bceec40d8e49b6c99f7fd5b22f4`),
  balanced across the five existing video folds.
- Validation: the already-frozen 32-video full793 dev subset. It is not used
  for fitting, feature selection, or threshold selection.
- Model: exactly the enhanced internal feature vector and weighted
  L2-logistic classifier from `enhanced_dev32_contract.md`
  (`C=0.5`, sample weight `abs(JF_L-JF_M)`, cutoff 0.5).
  No feature or cutoff change is permitted in this round.
- Outputs: five-fold train OOF actual J&F, then the single train64-fitted
  model's dev32 actual expression-macro J/F/J&F. Memory history remains
  native for this output-only proof.
- If dev32 J&F improves over native, this proves the internal feature gate
  can transfer across the train529 -> full793 split and justifies building
  it inside SAMWISE's CME path. If it does not, the current compact gate is
  rejected; no full793 run is started.
