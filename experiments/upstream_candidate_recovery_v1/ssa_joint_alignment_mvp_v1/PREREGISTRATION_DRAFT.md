# SSA Joint Alignment MVP: Pre-Audit Contract Draft v3

Status: `PRE_AUDIT / BLOCKED_ASSET_AND_ADAPTER_SOURCE`. No GPU work is
authorized until the independent reviewer returns PASS and every asset
and adapter-source prerequisite below is satisfied.

Taskbook: `DOT_SSA_MVP_TASKBOOK_2026-12-28.md`,
SHA256 `3f3cbc500f6f6464b3bdb474628f1a440b7b41214a23d44f997535d7b4fc03e1`.

## Immutable Constraints

- Strictly current-clip causal K<=8, no future frames, no committed-mask
  rewrite, no online Qwen.
- Only train-side MeViS `train529` and the fixed pair/error/natural
  manifests; `valid793`, `v4`, `extra223`, external valid, and official
  hidden test remain sealed.
- GT is used only for training labels and offline evaluation. GT must
  never enter resize, candidate visibility, feature extraction, pooling,
  thresholding, route selection, or model input.
- Official SSA reference: `Tavarich/SSA` commit
  `02f404674bae3a88099cae9509b1b7826e8f86b1`.
  Reproduce the ordered four-stage path in
  `mask2former/modeling/backbone/clip.py:110-125`:
  `stem -> res2 -> res3 -> res4 -> res5`,
  applying `ClipStageAdapterV2` at every stage in order
  (`mask2former/modeling/backbone/clip_attention.py:265-355`).
  A single top-level res4 adapter is explicitly not SSA.
- Official visual/text model: `convnext_large_d_320` with visual stage
  channels `192/384/768/1536`, text dim 768, adapter hidden dim 256,
  8 heads. ViT-B/32, generic ConvNeXt, and old local
  `output/ssa_L3_3000_e3/ssa_final.pth` are inadmissible.

## Asset and Adapter-Source Prerequisites

### Exact Encoder Asset

1. Isolated environment with pinned `open_clip_torch==2.24` (record
   package version, wheel hash, import path).
2. Exact LAION soup weights
   `laion/CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup`,
   file `open_clip_model/open_clip_pytorch_model.bin`.
   `hf-mirror.com` HEAD is reachable on both hosts:
   `Content-Length=1407305235`,
   `ETag=1fb0b06f91c55a004d98b944e9c4baf0867b8021a2927316b694c4cdecda7b56`.
   The file has not been downloaded yet; once downloaded, compute SHA256,
   compare with the known digest, and run a strict `open_clip` load and
   tokenizer parity assertion.

### Adapter Source Decision (Unresolved Blocker)

The LAION CLIP checkpoint initializes only the visual/text encoders; it
does not provide trained `ClipStageAdapterV2` weights. A random
initialized frozen adapter cannot be reported as evidence for the
published SSA mechanism.

This contract does not authorize a random-init adapter or a hidden
training recipe. One of the following must be selected and audited
before S0:

- **Option 1 (preferred if available):** an audited official SSA adapter
  checkpoint with known training-data lineage and no overlap with the
  evaluation videos;
- **Option 2:** a separately predeclared fixed training recipe for the
  four-stage adapter, trained only on folds 2-4, with fixed seed,
  initialization, loss, optimizer, batch, steps, augmentation, checkpoint
  selection (fixed final step; no held-fold early stopping), and no
  use of folds 0/1;
- **Option 3:** an explicitly labeled lightweight-head alternative,
  which is a different mechanism and cannot be called official SSA.

No option is chosen in this pre-audit version. S0 remains blocked until
the reviewer approves one option and the exact files are verified.

## S0 Sample and Exact Input/Scoring Contract

- Sample: existing
  `text_counterfactual_pair_mvp_v1/pair_manifest.json`
  (SHA256
  `fc34837d5829f789b830f4b0e673a470e2743af75dd8ba58b21ac3e600a37f43`),
  held fold 0: 20 pairs/40 directed queries/20 distinct videos.
  Fold-0 current-clip lengths: 8 frames x16, 4 frames x1, 2 frames x3.
  These are current clips, not exact-8.
- Candidate masks are restricted to the pair's current `online_clip`
  records; never OR another clip. A frame with missing candidate mask is
  excluded from that candidate's frame mean and its valid-frame count is
  logged. A candidate with zero valid frames gets `-inf` and is recorded
  invalid. No forward fill.
- Preprocessing contract: use official SSA RGB mean/std in 0-255 units
  `[122.7709383,116.7460125,104.09373615]` /
  `[68.5005327,66.6321579,70.32316305]`, shortest-edge 448,
  longest-edge 1333, bilinear resize, preserve aspect, no crop. After
  normalization, use official `ImageList` right/bottom zero-padding to
  size divisibility 32. Record original H,W, resized H,W, padded H,W,
  and the same invertible affine transform for the 96x96 mask.
- Map each candidate mask from 96x96 original coordinates through the
  recorded affine transform to padded feature coordinates. Use bilinear
  area weights on the valid region only; padded pixels are masked out
  and logged. No GT is used in this mapping.
- Text: official `open_clip` tokenizer, word tokens
  `all_x[:,:40]` and sentence EOT vector from the same frozen encoder;
  valid word mask is `token_id != 0`. Normalize vectors only at the
  cosine. No MeViS text/decoder state is used as a feature.
- Official numeric parity test before S0: compare our four-stage forward
  and text extractor against official `CLIP.extract_features_convnext`
  and `encode_text_features` on fixed deterministic inputs; require
  `max_abs <= 1e-5` or stop as an engineering failure.

### Exact S0 Tensors and Branch Masks

All arms execute the same complete four-stage official topology and both
cross-attention branches with identical inputs, seed, batch and encoder.
The full adapter has roughly `7,015,052` parameters; report exact total,
active, trainable parameters and measured FLOPs per arm.

- All stage adapters use the official `ClipStageAdapterV2` formula:
  `v_path = conv2(relu(conv1(v))) + v`,
  `vs = up_v(cross(v, projected sentence))`,
  `vl = up_v(cross(v, projected word tokens))`,
  `logits = MLP([pool(vs), pool(vl), pool(v_path)])`,
  `v_out = softmax(logits)[...,0]*vs + softmax(logits)[...,1]*vl +
  softmax(logits)[...,2]*v_path`.
- A3 (dual): use official unmasked gate and `v_out`.
- A1 (sentence): compute both branches, force word gate logit to `-inf`,
  renormalize over sentence+visual path, and use the resulting `v_out`.
- A2 (word): force sentence gate logit to `-inf`, renormalize over
  word+visual path, and use the resulting `v_out`.
- A0 (mask mean): execute the same four-stage forward for matched
  compute, but score from the raw pre-adapter **res4** visual residual
  map; adapter output is ignored. Box mean is an auxiliary diagnostic,
  not a second main arm.
- Final candidate score at the adapted res4 spatial map:
  - A0/A1: cosine of mask-pooled `z` with sentence `S`;
  - A2: maximum cosine of mask-pooled `z` over valid word tokens `W_l`;
  - A3: `0.5*cos(z,S) + 0.5*max_l cos(z,W_l)`.
- No-text control uses the legal pure-visual score
  `mean(mask_pooled L2 norm of raw res4 features)` with no text keys;
  it must be finite and is compared against real-text identity metrics.
  It must not match or beat real text for GO.
- For each query, candidate score is the mean of frame-level scores over
  valid mask frames. `score_target > score_other + 1e-6` is correct;
  differences within `1e-6` are ties and count as incorrect for
  conservative directed accuracy, but are reported separately.

## S0 Metrics and Gate

- Identity AUROC is computed over the 80 raw candidate scores
  (`40` target scores labelled 1 and `40` distractor scores labelled 0),
  with target-other pairing preserved in the CSV.
- `paired_both_correct` is the fraction of the 20 pairs where both
  directed target margins exceed `1e-6`; ties count false and are
  reported.
- `swap_reversal` is the fraction of the 20 pairs with positive target
  margin in both primary and alternate directions (strict positive).
- All 20 pairs, 40 queries, invalid candidates, ties and frames are in
  the denominators; short clips are reported separately.

All gates must pass:

- real-text identity AUROC >= `0.80`;
- bidirectional target correctness >= `0.65`;
- swap reversal >= `0.80`;
- shuffled-real-text AUROC drop >= `0.10`;
- A3 exceeds same-source A0/A1 by >= `0.05` AUROC or >= `10pp` Top-1;
- real text beats no-text on the same statistic by a positive margin;
- raw per-query scores, hashes, coverage and missing cases are saved.

## S1 Fixed Decision Policy and Manifests

S0 results may not choose an arm, head, threshold, epoch, or scorer.
The S1 primary scorer is fixed a priori as A3 if S0 passes.

### Frozen split and sample rules

- Hold folds 0 and 1 out of any training/calibration. Use folds 2-4 for
  any fixed adapter/head fitting; fold 0 is S0/S1 primary development
  holdout; fold 1 is the predeclared confirmation holdout only if the
  primary point estimate passes but the upper/lower CI crosses zero.
- Unit is an expression video/task. Held fold 0 has 120 tasks in
  `tasks_train529_fold0_completed_v1.json` (SHA256
  `e609216db0968c9727bf6017b96f84603785a1e8afade3422a7c6451701b59aa`).
- S1 error set: from existing audited
  `causal_clip_set_oracle_full529_v4_p1nonempty/task_oracle_scores.npz`,
  retain fold-0 tasks with `headroom = max(replace_k1_all,
  replace_k2_all) - task_p1_all > 0` and P1 not perfect; sort descending
  by `headroom` with tie-break `(task_p1_all, video, exp_id)`, take 24.
- S1 natural set: sort all 120 fold-0 tasks by
  `SHA256("ssa_natural_36_v1:" + video + ":" + exp_id)`, take 36;
  never filter by P1/candidate success.
- Materialize and hash both manifests (task, video, expression, fold,
  clip/frame ranges, candidate IDs, P1 mask path and SHA256) before
  looking at any S0/S1 model score. Report natural/error overlap.

### Fixed S1 mask action

- Candidate pool: current-clip tracks in
  `clip_reseed_full529_sorted_union_v1`, plus the frozen P1 mask as an
  explicit KEEP candidate. No GT in the pool or score.
- Score every candidate and P1 with the same frozen A3 scorer using the
  same current-clip features. Choose the highest score at clip level.
  If the top two scores differ by <=`1e-6`, KEEP P1. No threshold is
  learned on S0/S1 fold0.
- P1-empty frames remain empty. No new EMPTY action is introduced in
  this identity-only S1 arm; GT-empty/nonempty frames remain in the
  denominator and are reported as a separate risk slice.
- Multi-target expressions are KEEP P1 in this first S1 arm; they remain
  in the full evaluation denominator and are reported separately.
- Apply the selected candidate mask to every frame of the current clip
  in strict temporal order; no future frames and no history rewrite.
  Recompute per-expression exact96 P1 and A3 outputs independently.

### S1 actual-J&F gate

- Error set: actual J&F gain >= `+3.0pp` vs frozen P1.
- Natural set: actual J&F gain >= `+1.8pp` vs P1 and > A0 sentence arm.
- Real text must beat shuffled and no-text controls; A3 must not lose
  high-P1 slice: define high-P1 as `task_p1_all >= fold0 median`; mean
  high-P1 ΔJ&F must be >=0 and at least 55% of high-P1 tasks must have
  ΔJ&F >= -0.5.
- At least four distinct videos contribute positive gain, the largest
  single video contributes <=60% of positive gain, and removing the
  largest-gain video remains positive.
- Report 5,000 video-cluster bootstrap draws (seed 2026, 95% CI),
  Win/Lose/Tie, J/F/J&F, all frames, GT-empty, multi-target, high/low-P1
  slices and GPU time/peak memory.
- If point estimates pass but CI crosses zero, use the predeclared fold-1
  confirmation set once with the identical frozen recipe; no retuning.
  Either confirmation fails, or any implementation/measurement gate
  fails: stop this version.

No full529, external-domain, or official evaluation is authorized by
this contract. Current status remains `BLOCKED_ASSET_AND_ADAPTER_SOURCE`.
