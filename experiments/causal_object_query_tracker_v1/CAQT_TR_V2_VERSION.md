# CAQT-TR v2 Version Record

Date: 2026-12-25

## Release

- Version: `CAQT-TR-v2`
- Scope: end-to-end causal K8 P2 track-set refiner integrated into CAQT
- Constraint: strict causal K8, no future frames, no online LLM, no
  post-hoc P2-A/P2-B action gate, no frozen P1 mask rule

## Architecture

P2 is implemented inside the same trainable model as P1:

- shared trainable DINOv2 visual encoder and CLIP text encoder;
- 32 P1 object queries produce per-frame class/objectness and masks;
- 32 persistent P2 target-track slots are matched by clip-level Hungarian
  tracking;
- each P2 track slot stores query state, a 32x32 mask-shape token, and an
  existence logit in a causal K8 ring buffer;
- temporal attention is per-track-slot, preventing identity mixing between
  different tracks;
- current-frame cross-attention consumes visual tokens, text tokens, and P1
  object queries;
- P1 object queries are randomly dropped during training so P2 cannot
  collapse to copying P1;
- P2 outputs multi-instance track masks and existence logits; no union rule
  or UNDO/APPLY action is used.

## Training Contract

Entry point: `train_caqt_p2.py`

- clips: causal length 8, random clip end frame;
- training rows: 18,375 expressions with at least 8 frames;
- P1 loss: per-frame Hungarian class/objectness + mask loss;
- P2 auxiliary loss: per-frame track-set matching;
- P2 temporal loss: clip-level track matching over the complete clip;
- optimization: detached historical visual/text activations for memory
  efficiency, with the track-query decoder graph retained across the K8 clip;
- full run configuration:
  `resolution=392, clip_len=8, steps=300, epochs=5, batch_size=1`.

## Verification At Version Creation

Local:

- `python3 -m py_compile p2_temporal.py train_caqt_p2.py` passed.

Remote smoke:

- `resolution=224, clip_len=4, batch_size=1, steps=2, epochs=1`;
- P1 loss: `7.43 -> 2.35`;
- P2 clip-track loss: `2.70 -> 0.62`;
- eval wiring completed on 2 held-out fold-0 expressions.

Full training status at commit time:

- launched on remote GPU3 with PID `1649329`;
- epoch 1 completed; average loss `23.53`;
- fold-0 small eval (16 anchors):
  - P1 `r50 = 0.0625`, mean IoU `0.1659`;
  - P2 `r50 = 0.1250`, mean IoU `0.2314`;
- training continues after this commit; checkpoints and logs remain on the
  remote server and are intentionally excluded from Git.

## Files

- `train_caqt.py`: CAQT P1 scaffold (existing)
- `p2_temporal.py`: CAQT-TR v2 temporal track-set P2 refiner
- `train_caqt_p2.py`: end-to-end P1+P2 training and clip-level evaluation
- `README.md`: architecture and smoke command
- `PHASE1_RESULTS.md`, `phase1_history.json`: prior phase-1 records

## Explicitly Not Included

- `*.pt` model checkpoints
- remote training logs
- frozen legacy P2-A/P2-B gate artifacts
- Zero-Empty-Rescue / P3 rule-based post-processing
