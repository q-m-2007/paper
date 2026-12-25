# Causal Trajectory Gate 0

This experiment tests whether a frozen, strictly forward SAM3 trajectory
generator is strong enough to support a lightweight trajectory-level RVOS
selector.

## Protocol

- prompt frame: `0`;
- propagation: `forward` only, no backward pass and no future frames;
- maximum tracked objects: `24`;
- development subset: MeViS train529 video folds `1-4` (409 tasks);
- fold `0`, `v4`, and `extra223` labels are not used for tuning;
- no Qwen or other LLM is used during extraction or inference;
- existing P1/P2 code and checkpoints remain untouched.

## Extracted Per-Track State

For every tracked `(frame, obj_id)`, the extractor stores:

- a packed 96x96 mask;
- SAM3 native mask score;
- 256-dimensional tracked `obj_ptr`;
- 64-dimensional spatially pooled mask-memory feature;
- object-score logit.

The `obj_ptr` and pooled memory are read from SAM3's per-object tracker
state, so this experiment uses the tracker's trained identity tokens rather
than mask-pooled image features.

## Smoke Verification

Two tasks were extracted with forward-only propagation:

- task 0: 59 track-frame records over 101 frames;
- task 1: 23 track-frame records over 40 frames;
- all stored tensors were finite;
- `obj_ptr` and `maskmem_mean` were non-degenerate.

## Go/No-Go Criteria

Do not start selector training until:

- target trajectory coverage is at least `90%`;
- at least `300` competitive same-video multi-instance groups are
  available;
- every labeled positive trajectory has a usable `obj_ptr`;
- the pool survives video-disjoint train/validation separation.

## Single-Source Gate 0 Audit

After extracting folds 1-4 (409 unique videos, 17,950 GT-present frames):

- SAM3 text-prompted trajectories cover `45.54%` of GT-present frames;
- only `61.86%` of tasks contain a positive track;
- only `163` tasks contain both a positive and a negative track;
- 89 tasks produce zero tracks.

This single-source bank fails Gate 0 and must not be used to train a
selector.

Failure attribution shows that first-frame invisibility is not the main
cause: 64/89 zero-track tasks and 58/67 tracked-but-no-positive tasks already
have the target visible on frame 0. A single noun/phrase prompt is the wrong
generation mechanism.

## Existing P1 and Dual-Source Audit

On the same 409 tasks and 17,950 GT-present frames:

- existing P1 four-branch candidates cover `71.06%` of frames;
- SAM3 plus existing P1 cover `82.27%` of frames;
- task-level coverage rises from `89.49%` to `95.60%`;
- adding SAM3 recovers `38.74%` of P1-missed frames.

This establishes a dual-source candidate bank and justifies adding a
third, language-free proposal source rather than replacing the existing P1
candidates.

On the 615 folds 1-4 target anchors where P1 has no correct candidate:

- SAM3 recovers `39.35%`;
- full-image AMG16 recovers `41.46%`;
- the union recovers `61.95%`.

The residual-support trigger is fixed on folds 1-4 as
`P1 max quality < 0.8 OR SAM3 absent`. It fires on `54.09%` of all frames
(11,990/22,165) and recalls `78.50%` of P1+SAM3 misses on GT-present frames.
Triggered frames receive four-view Zoom-AMG8 proposals and mask-pooled
image tokens; no GT or future frame is used by the extractor.
