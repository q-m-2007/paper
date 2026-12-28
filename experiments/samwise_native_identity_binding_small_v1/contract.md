# H-IB1: SAMWISE Internal Text-to-Instance Binding MVP

Date: 2026-12-28. Status: frozen before feature extraction or model-result
inspection.

## Hypothesis

SAMWISE's same-forward memory and no-memory branch representations, together
with the CMT cross-modal response, contain a candidate-specific
text-to-instance signal that is stronger than final-mask support. A zero-fit
internal binding score should identify the correct same-video target among
hard-negative instances on a fixed small sample and should collapse under
swapped, neutral, or cross-video captions.

Rival explanations:

1. Final-mask support or visual salience alone explains candidate preference.
2. Text affects only global feature scale and not candidate-specific binding.
3. The pair was already easy, so any caption or objectness score works.
4. An implementation mismatch changes SAMWISE outputs or memory state.

## Fixed Sample

The manifest is produced by `build_manifest_v1.py` using seed 2027 and is
frozen before extraction. It contains 20 same-video two-target pairs
(4 per fold; 40 real queries) from MeViS train529. Whole videos are excluded
if they occur in the fixed 100-pair manifest, natural32 or its excluded
diagnostic tasks, or conflict17. Within each retained video the alternate
expression is chosen by deterministic SHA256 rank, not by model output.

GT is used only to construct a clean diagnostic pair: both singleton targets
are present in at least four frames of one causal clip, fixed tracks A/B have
aggregate IoU >= 0.60 with their respective targets, A/B overlap <= 0.10,
and both fixed tracks are nonempty on at least 75% of co-present frames.
No model scores or old P1 predictions select the pair or clip.

## Strict Causal Protocol

- Every expression runs independently from frame 0 through the selected clip
  end, resetting only at frame 0 and never across clips.
- K=8; only current/past clips contribute to state. Within an arrived clip,
  the native clip-level bidirectional context remains unchanged.
- `GPU0` is reserved for FeVOS; only physical GPU1/2/3 may run.
- No training, model weight updates, threshold search, sealed split access,
  external detector, or online VLM.
- The same frozen checkpoint and native configuration as prefix5 are used.
- Observation hooks must not change outputs: hook/plain binary masks must be
  pixel-identical, raw logits max-abs-diff <= 1e-5, and bank/gate/CME state
  exact.

## Frozen Internal Signals

For each target-clip frame and each candidate mask:

1. `v_mem`: mask-pooled `pix_feat_with_mem` from the memory decoder branch
   (64x64, 256-d).
2. `v_nomem`: mask-pooled no-memory pixel feature (current visual feature +
   `no_mem_embed`, 64x64, 256-d).
3. `v_cmt`: mask-pooled final CMT `ca_V2T` response at the finest fusion
   stage. **Factual correction from smoke (before any score inspection):**
   the loaded model's finest CMT stage is 128x128x256 rather than the
   64x64x256 initially expected; the pre-registered choice remains
   "finest CMT stage" and only its true spatial size is corrected here.
4. `p_text`: the complete adapted CMT token sequence projected by the frozen
   SAM prompt encoder `_embed_text` into the 256-d decoder space. CLS and
   SEP/padding tokens are excluded; remaining word/subword tokens are kept.
5. CMT stage projected text tokens and pre/post `ca_V2T` maps are stored for
   diagnostic decomposition but are not used to tune the primary scorer.

Mask pooling uses bilinear mask weights resized to each feature map's true
size (64x64 for `v_mem`/`v_nomem`, 128x128 for the finest CMT stage).
Candidate scores are averaged over all frames of the target clip; a missing
candidate mask contributes zero rather than being filtered by GT.

For a vector `v_c` and valid text tokens `p_l`, define

`top3cos(v_c, text) = mean(top 3 cosine_similarity(v_c, p_l))`.

If fewer than three word tokens exist, all available tokens are used. The
three pre-registered components are:

- `s_mem(c) = top3cos(v_mem, p_text)`
- `s_nomem(c) = top3cos(v_nomem, p_text)`
- `s_cmt(c) = top3cos(v_cmt, cmt_text_words)`

The primary zero-fit score is the equal-weight mean:

`S_internal(c) = (s_mem(c) + s_nomem(c) + s_cmt(c)) / 3`.

No label is used to learn weights, thresholds, token aggregation, or
candidate normalization. Component AUCs and history residual
`v_mem - v_nomem` are diagnostics and cannot replace the primary score.

## Controls

Each fixed pair is run with four independently recomputed captions:

- real primary expression;
- real alternate expression (the content-swapped same-video control);
- neutral `"object"`;
- a deterministic cross-video shuffled expression.

Because real text enters visual features, each caption has its own forward
pass. The swapped/neutral/shuffled controls therefore cannot inherit real
text conditioning from the visual cache.

Evaluation candidate identities:

- positives: clip candidates with aggregate IoU >= 0.50 to the query target;
- hard negatives: candidates matching the paired other target at IoU >= 0.50
  and matching the query target below 0.20;
- middle/other candidates are reported separately but excluded from the
  main hard-negative AUROC.

Baselines use the exact same clip candidates and frames:

- final mask support from native, memory, and no-memory masks;
- `S_mean`: the same top-3 token cosine score using the whole-frame mean
  memory/no-memory/CMT feature instead of mask-region pooling.

## Pre-registered Gate

The primary `S_internal` must simultaneously satisfy:

1. hard-negative pooled AUROC >= 0.80;
2. real-minus-shuffled hard-negative AUROC >= 0.10;
3. swap reversal rate >= 0.80: for each pair, primary caption ranks candidate A
   above B and alternate caption ranks candidate B above A;
4. bidirectional top-1 accuracy >= 0.65 among the full per-clip candidate
   pool (top-1 is correct when candidate IoU with its query GT is >= 0.50);
5. `S_internal` beats the best final-mask-support baseline and `S_mean` by
   >= 0.05 AUROC or >= 10 percentage points bidirectional top-1 accuracy;
6. real text beats both swapped and neutral controls on hard-negative AUROC.

Any failed item closes this representation for the current SAMWISE setting.
No threshold sweep, prompt aggregation search, feature swap, or replacement
sample is allowed after seeing results. A pass authorizes only expansion to
train529 video-grouped OOF; it does not itself establish +1.8 J&F or
cross-domain transfer.

## Artifacts

- `manifest.json` + frozen SHA256
- `run.log`
- per-pair/per-role NPZ containing candidate-pool masks, branch pixel
  features, CMT pre/post/text tensors, and target-clip native outputs
- `parity.json`
- `perframe.jsonl`
- `report.json`, `RESULT.md`, `audit.md`

