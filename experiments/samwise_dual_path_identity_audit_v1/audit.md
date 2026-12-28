# Self-Audit of the Internal Dual-Path Identity Audit

## Preconditions

- Fixed 100 same-video counterfactual pairs from the existing train-side
  `text_counterfactual_pair_mvp_v1` manifest.
- Current K=8 clip only; `m0.reset_state` before every branch/caption
  pass; no future frames and no online Qwen.
- 40/40 exact parity on overlapping rows with
  `samwise_multisem_prompt_v1/m0_probe20_clipfiltered_v2/scores.jsonl`
  for final P1 support (`max_abs_support_diff = 0.0`).
- Output coverage: 400 unique `(pair_id, caption_role)` rows, 100 pairs,
  200 real queries, 2,504 valid candidate frames.

## Isolation Checks

- Memory and no-memory passes are separate forward passes with distinct
  captured decoder outputs; memory pass uses `compute_decoder_out_w_mem`,
  no-memory pass uses `compute_decoder_out_no_mem`.
- `use_cme_head=False` during branch extraction prevents the CME branch
  from altering the isolated branch outputs. The final P1 pass restores
  the checkpoint's CME inference path and matches M0.
- Postprocessed masks from `DecoderOutput.masks` are resized to the fixed
  96x96 candidate grid; low-resolution square masks were not used
  directly because the image aspect/crop geometry differs.
- Candidate A/B masks and valid masks are reconstructed from the frozen
  track files; GT is used only for pair provenance and diagnostics.
- No model fitting, no threshold sweep, no candidate changes.

## Residual Risks

- This is a GT-enriched counterfactual mechanism sample, not natural
  train529 and not a deployed J&F evaluation.
- The no-memory pass is run as a separate branch with its own sequential
  state; it is an internal signal audit, not yet a verified online policy.
- The final next step must test whether the no-memory internal score
  survives natural-distribution OOF labels and risk slices before any
  integration into P1/P2.
