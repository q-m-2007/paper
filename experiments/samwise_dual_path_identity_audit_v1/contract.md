# SAMWISE Internal Dual-Path Identity Audit

## Question

Do SAMWISE's internal memory path and no-memory path contain usable
text-conditioned identity evidence that the post-hoc P1/P2 selector has
not been using? This is a mechanism audit only; no training and no
threshold selection.

## Fixed Sample and Controls

- Source: the fixed 100 train-side same-video, different-target
  counterfactual pairs in
  `text_counterfactual_pair_mvp_v1/pair_manifest.json`.
- Each pair fixes the same clip and two real candidate masks A/B.
  Primary and alternate captions refer to different physical targets;
  GT is used only to build the fixed pairs and evaluate support, never
  as an inference input.
- Controls:
  - `primary`: real target-A expression;
  - `alternate`: real target-B expression on the same candidates;
  - `neutral`: `object`, a content-light text control;
  - `shuffled`: the primary expression of the next pair in a
    deterministic cyclic shift, applied to the current clip.
- Protocol: current K=8 clip only, no future frames; all branches are
  reset at the start of each caption/clip pass. No stored OOF gain
  label is used.

## Branch Extraction

For each pair and caption:

1. `memory`: run the original memory-conditioned decoder path with
   `use_cme_head=False` and capture its postprocessed logits and
   `obj_ptr`.
2. `no_memory`: run the original no-memory decoder path
   (`compute_decoder_out_no_mem`) with its own sequential state and
   capture its postprocessed logits and `early_obj_ptr`.
3. `p1_final`: run the original SAMWISE inference path with the
   checkpoint's CME setting as a matched external reference.

From postprocessed masks, compute per-candidate support inside mask A/B
(mean sigmoid probability and binary IoU), branch mask agreement,
pointer cosine, and the model's own CME probability/margin. The audit
compares fixed aggregations without training: memory support, no-memory
support, mean/min/max dual support, CME-weighted support, dual binary
IoU, and the final P1 support.

## Metrics and Decision Boundary

- Real-caption identity metrics over primary + alternate queries:
  primary-A accuracy, alternate-B accuracy, paired-both accuracy,
  target-vs-distractor AUROC, oriented margin, and caption-swap
  preference change.
- Neutral/shuffled controls report absolute margin and A-preference
  rate; they must reduce the apparent semantic preference if the
  ranking is text-driven.
- Branch complementarity reports both-correct / memory-only /
  no-memory-only / both-wrong counts for real queries, plus branch
  agreement and CME statistics.
- The audit supports using dual-path signals only if at least one
  dual/path aggregation beats both single-branch baselines and the
  final P1 reference on real target-vs-distractor AUROC/Top-1 without
  increasing neutral/shuffled preference. This is a diagnostic gate,
  not a deployment score.
