# M1 Contract: SAMWISE Multi-Semantic Prompt Interface

## Hypothesis and failure

The CMT stack already consumes full adapted text tokens, but the default
SAMWISE decoder receives only `[CLS]` (plus optional motion prompt).
The hypothesis is that a lightweight learned interface mapping the CMT
token sequence to `[CLS, entity, action, relation]` prompts improves
same-video instance binding at the frozen SAM2 mask decoder.

Rival explanations: extra tokens alone may help; the adapter may learn
only a global visual prior; 80 training pairs may overfit; the frozen
decoder may ignore the role content.

## Matched experiment

- Data: the fixed 100-pair MeViS `train529` counterfactual manifest,
  current K8 clips only, video-grouped folds. Hold out fold 0 (20 pairs);
  train on folds 1-4 (80 pairs). No sealed split is read.
- Baseline: frozen original SAMWISE `[CLS]` decoder prompt, unchanged
  current-K8 model and memory/CME path.
- Control: same adapter class and parameter count with `mode=repeat_cls4`
  (four copies of the projected CLS).
- Candidate: same adapter class with three learned role queries and a
  three-slot role mixer producing `[CLS, entity, action, relation]`.
- Only adapter parameters are trainable. Original backbone, CMT, text
  encoder, prompt projection, memory/CME, and mask decoder parameters
  are frozen.
- Supervision: mask BCE + 0.5 Dice + 0.5 same-frame different-target
  margin ranking against the other target mask. No J&F gain labels.
  One deterministic random primary/alternate caption per pair per epoch.
- Fixed configuration: 4 epochs, learning rate `1e-3`, seed `20261228`,
  hidden slot width 128, 4 attention heads, physical GPU 1 or 2 only.

## Measures and gate

Held-out fold 0:

- primary-caption candidate-A accuracy and alternate-caption candidate-B
  accuracy;
- paired both-correct rate;
- oriented identity AUROC over the 40 held-out caption queries;
- target-mask IoU;
- direct comparison of `semantic` against `repeat_cls4` on the same
  frozen backbone, clips, and parameter budget.

Predeclared M1 gate: semantic must reach AUROC `>= 0.80`, both primary and
alternate accuracy `>= 0.65`, paired both-correct at least `+10pp` above
`repeat_cls4`, and target-mask IoU must not fall below the frozen baseline.
If any condition fails, stop this interface and do not run full529 or
official evaluation. If it passes, freeze the module and run 5-fold OOF
with the same configuration before considering full529 J&F and external
domains.

This is a development-only mechanism probe. The pair manifest uses GT for
diagnostic pair/clip construction and is not a deployable result.
