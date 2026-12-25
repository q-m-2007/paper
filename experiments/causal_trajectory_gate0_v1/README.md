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
