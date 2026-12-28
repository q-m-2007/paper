# SAMWISE Multi-Semantic Prompt Interface: M0/M1b Report

## Round Status

- Status: INCONCLUSIVE / engineering failure. This round does not establish
  that role-specific prompts are useless; it establishes that the current
  frozen-decoder, 80-pair training setup is numerically unstable and fails
  the predeclared gate.
- The corrected evaluation is independently reproducible. The first M1 run
  and the first M1b training run are retained as invalid optimization runs.
- No full529, external-domain, or official evaluation was run. The sealed
  `valid793`, `v4`, `extra223`, and external valid splits remain untouched.

## Implemented Interface

The new module captures the full adapted text token sequence
`E [B,L,768]` returned by SAMWISE's `_early_fusion_stage`, while preserving
the original `state`, CMT/HSA/VTA/TVA, memory/CME branches, and SAM2 mask
decoder. A 397,056-parameter adapter maps `E` to:

```text
[CLS, p_entity, p_action, p_relation]  -> [B,4,768]
```

using three 128-d learned queries, masked cross-attention over valid text
tokens, a three-slot self-attention mixer, LayerNorm/FFN, and a 128-to-768
projection. The existing `PromptEncoder.project_text` projects the four
vectors to the 256-d sparse prompt interface already supported by SAM2.
Only adapter parameters receive gradients; the backbone, CMT, text encoder,
memory, and decoder parameters are frozen.

## M0: Untrained Interface Probe

Fixed 20-pair subset (4 pairs per fold), current-clip images and current-clip
candidate masks only, rule-based entity/action/relation spans:

| Mode | Primary A | Alternate B | Paired both | Mean margin |
|---|---:|---:|---:|---:|
| frozen CLS | 70% | 85% | 60% | +0.4711 |
| repeated CLS x4 | 70% | 85% | 60% | +0.4391 |
| rule semantic slots | 70% | 80% | 55% | +0.4113 |
| role-permuted slots | 70% | 80% | 55% | +0.4113 |

Rule-based role prompts do not help an untrained decoder; true and permuted
slots are numerically indistinguishable. This is an interface sanity check,
not a gate or a refutation of learned queries.

## M1b: Learned Role-Query Probe

- Data: fixed 100-pair train529 manifest; fold 0 held out (20 pairs/20
  videos), folds 1-4 train (80 pairs/80 videos), video-disjoint.
- Fixed training: 4 epochs, AdamW `lr=1e-3`, seed `20261228`, one random
  primary/alternate caption per pair per epoch, mask BCE + 0.5 Dice +
  0.5 same-frame different-target margin; no J&F gain labels.
- Zero-initialized slot output projection and final LayerNorm were applied
  as a stability fix after the invalid first M1 run; no data, split, epoch,
  learning-rate, parameter-budget, loss, or gate change.

Training loss:

| Epoch | repeat_cls4 | semantic |
|---:|---:|---:|
| 1 | 10.1795 | 1.7559 |
| 2 | 1.6189 | 8.2705 |
| 3 | 1.8577 | 41.6335 |
| 4 | 1.4552 | 4.9585 |

The semantic arm still has an order-of-magnitude loss spike, so the run is
an optimization failure rather than a valid mechanism rejection.

### Corrected Held-Out Evaluation

The first evaluation implementation had an alternate-caption sign error and
an invalid role-separation AUROC. The corrected audited evaluation uses
candidate-vs-distractor support directly; raw query rows are saved in
`m1b_fold0_eval_audited_v2/report.json`.

| Mode | Primary A | Alternate B | Paired both | Correct margin | Identity AUROC | Target IoU |
|---|---:|---:|---:|---:|---:|---:|
| frozen CLS | 75% | 90% | 65% | +0.5497 | 0.8756 | 0.6032 |
| repeat_cls4 | 75% | 90% | 65% | +0.4737 | 0.8525 | 0.5772 |
| semantic | 70% | 85% | 55% | +0.4466 | 0.8425 | 0.5193 |

Nominal gate result: AUROC `0.8425 >= 0.80` and per-role accuracies
`0.70/0.85 >= 0.65` pass, but paired both-correct is `-10pp` relative to
`repeat_cls4` (required `+10pp`) and target IoU is `8.39pp` below the frozen
baseline. The predeclared gate fails. Because the training loss is unstable,
this is recorded as INCONCLUSIVE/optimization failure, not B/C evidence
against role prompts.

## Root-Cause Notes

- Final semantic checkpoint weights are not globally exploded
  (`out_proj.weight` norm `4.99` vs `4.21` for repeat), but the full K8
  decoder/memory recurrence amplifies prompt perturbations on some clips.
- Four prompt tokens alter decoder attention even when slot projections are
  zero; the control confirms this token-count cost (`repeat_cls4` lowers
  target IoU from `0.6032` to `0.5772`).
- The 80-pair training set is too small for a robust frozen-decoder
  multi-token interface. The M1b run did not use the 464 verified
  MeViS-M moment labels beyond its fixed pair clips; a future attempt must
  build the exact training curriculum from those moments and/or unlock a
  tightly bounded decoder projection, under a new predeclared contract.
- Some final clips in the diagnostic manifest are shorter than 8 frames
  (16/100 total, 4/20 in fold 0); they use no future frames but are not
  exact-length K8 clips. A future deployment claim must restrict to exact
  K8 clips or explicitly define a shorter final clip.

## Artifacts

- Scripts: `run_m0_multisem_prompt_probe_v1.py`,
  `run_m1_multisem_prompt_train_v1.py`,
  `run_m1_multisem_prompt_train_v2.py`
- Contracts: `contract.md`, `contract_m1b.md`
- Canonical corrected evaluation:
  `m1b_fold0_eval_audited_v2/report.json`
- Training artifacts:
  `m0_probe20_clipfiltered_v2/report.json`,
  `m1b_fold0_repeat_v1/report.json`,
  `m1b_fold0_semantic_v1/report.json`
- Invalid runs:
  `m1_invalid_v1/report_repeat.json`,
  `m1_invalid_v1/report_semantic.json`
