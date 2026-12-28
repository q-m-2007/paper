# Dense Phrase-to-Instance Adapter Contract

## Research question

Can SAMWISE's own dense visual patch representation and full CMT text tokens
support a small baseline-internal phrase-to-instance identity adapter that
selects the correct causal object identity better than frozen pooled
memory/no-memory readouts?

## Observed failure and rival explanations

- Observed failure: fixed-output branch gates and pooled memory/no-memory/CMT
  cosine features fail on `train64`, `dev32`, and `dev64`; failed evidence is
  summarized in `RESULT.md`. The main remaining hypothesis is that pooled
  vectors discard the spatial correspondence between words and mask regions.
- Rival A (representation failure): dense SAMWISE patches still do not contain
  a text-conditioned identity signal.
- Rival B (optimization failure): a small adapter overfits or destroys the
  frozen baseline, rather than the representation being empty.
- Rival C (protocol failure): the extracted features are misaligned with the
  current causal clip or the original SAMWISE output.

## Minimal test and controls

1. Re-run the frozen native observer with dense capture on the existing
   `smoke3_only_list.txt`; require exact native J/F/J&F reproduction against the
   frozen `smoke/` baseline before using dense tensors.
2. Extract dense mask-weighted 8x8 patch tokens (`m_patches`, `l_patches`) and
   projected full CMT prompt tokens (`prompt_tokens`, `valid_tokens`) for
   `train64`, `dev32`, and `dev64` only. No `valid793`, `v4`, `extra223`, or
   hidden evaluation data.
3. Train only a small adapter with the SAMWISE snapshot and weights frozen.
   Compare pooled-only, dense phrase attention, real-text vs swapped/neutral
   text, and the original SAMWISE output. Report actual expression-macro J&F
   delta, Win/Lose/Tie, flip rate, worst video-grouped fold, and worst slice.
4. A mechanism is rejected if dense features do not improve the fixed
   train/dev comparison over the pooled control or if real text is not better
   than shuffled-prompt controls. A deployable P1 is rejected if actual J&F is
   not positive on both fixed development slices. `dev64` is
   expression-disjoint from `dev32` but shares 17 videos, so positive results
   are an expression-level confirmation rather than independent video-level
   confirmation.

## Causality and permissions

- Strict causal K=8. Each forward consumes only the current arrived clip and
  prior memory; within-clip bidirectional attention follows the approved
  SAMWISE protocol. No future clips, offline global post-processing, or online
  VLM.
- Model weights remain frozen. Training is limited to a small baseline-internal
  adapter initialized as a residual correction.
- Physical GPU0 is reserved for FeVOS; acquisition and experiments use GPU1-3.
- `v4`, `extra223`, and official hidden labels remain sealed.

## Expected artifacts

- `dense_smoke_v1/`: shape, finiteness, non-empty, and baseline parity checks.
- `dense_train64_v1/`, `dense_dev32_v1/`, `dense_dev64_v1/`: expression NPZ
  feature packs.
- Adapter code, frozen OOF predictions, raw per-expression metrics, independent
  audit, `RESULT.md`, `manifest.json`, `report.json`, and GitHub push.
