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

## Formal Held-out Fold-0 Evaluation (after epoch 5)

Checkpoint: remote `causal_object_query_tracker_p2_v1/caqt_p2.pt`

Protocol: 160 target + 160 non-target fold-0 anchors, causal up-to-K8
context, resolution 392. The first 40 anchors of each bucket is also reported
to align with the phase-1 evaluation convention.

- Target bucket (all 160): P1 top-1 R50 `0.0000`, P2 top-1 R50 `0.0000`;
  P1 top-1 mIoU `0.0221`, P2 top-1 mIoU `0.0238`.
- Non-target bucket (all 160): P1 top-1 R50 `0.1938`, P2 top-1 R50
  `0.2313`; P1 top-1 mIoU `0.2538`, P2 top-1 mIoU `0.2826`.
- Non-target union R50: P1 `0.1875`, P2 `0.2500` (P1 union mIoU
  `0.2900`, P2 union mIoU `0.2870`) after changing the P2 probability
  calibration from `mask_p * exist_p` to the threshold-preserving
  `min(mask_p, exist_p)`.
- Phase-1-aligned first 40: non-target P1 top-1 R50 `0.1750`, P2 top-1
  R50 `0.3250`; target remains `0.0000` for both.
- Fold-0 target diagnosis: in the first 40 target anchors GT mean area is
  `0.0031`; P1/P2 predicted areas are `0.052 / 0.074`. P2's 32-track
  oracle-best track still has R50 `0.0`, confirming the target failure is
  mask resolution/learning rather than only track selection.

Interpretation: P2 provides a positive signal on the easier/non-target
bucket, and the `min(mask_p, exist_p)` calibration removes part of the
union threshold error. The hard target bucket is still not solved: tiny
GT masks need small-target resolution/area-balanced training. This
checkpoint is not a final P2 replacement.

## Small-Target High-Resolution Extension (v2.1)

Follow-up targeting the fold-0 tiny-object failure:

- added a trainable 392 -> 49x49 RGB high-resolution stem fused with the
  DINO visual feature before the P1/P2 mask pixel heads;
- changed clip sampling to 35% small-target frames (area < 1%), 15% empty
  frames, and 50% uniform frames;
- continued from `causal_object_query_tracker_p2_v1/caqt_p2.pt`; the old
  checkpoint initializes all shared parameters and leaves only the new
  high-resolution stem/fusion parameters randomly initialized;
- training config remains `resolution=392, clip_len=8, steps=300,
  epochs=5, batch_size=1`, strictly causal K8;
- output directory on remote:
  `causal_object_query_tracker_p2_hr_v1/`.

This v2.1 run is a targeted continuation experiment; it does not replace
the v2 checkpoint until its formal fold-0 evaluation is completed.

## v2.1 Formal Fold-0 Evaluation

Checkpoint: remote `causal_object_query_tracker_p2_hr_v1/caqt_p2.pt`

- Target bucket (160): P1/P2 top-1 R50 `0.0125/0.0125`; P2 top-1 mIoU
  improved to `0.0511` from v2.0 `0.0238`.
- Target first-40: P2 top-1 mIoU `0.0945`; target R50 becomes nonzero
  (`0.025`).
- Non-target bucket (160): P2 top-1 R50 `0.1813`, top-1 mIoU `0.2343`,
  both below v2.0 (`0.2313 / 0.2826`).
- Non-target P1 top-1 R50 also fell to `0.0313`, indicating the
  small-target-biased continuation caused representation drift on the
  easier/non-target distribution.

Conclusion: small-target high-resolution training helps the previously
zero target bucket, but 35% small-target sampling for 5 full epochs
over-corrects and degrades non-target retention. v2.1 is not a final
replacement; the next step is a lighter retention-aware continuation
(lower small-target ratio / frozen backbone or P1 retention) rather than
discarding the high-resolution branch.

## Retention-Aware Continuation (v2.2)

To preserve v2.0's non-target performance while keeping the high-resolution
P2 branch:

- P1 mask head is restored to the original low-resolution visual path;
- high-resolution RGB stem/fusion is used only by the P2 mask head;
- shared DINOv2/CLIP, P1 decoder, P1 class head, and P1 pixel head are
  frozen during continuation;
- only high-resolution P2 parameters and P2 temporal track heads train;
- clip sampling changes to 15% small-target, 10% empty, and 75% uniform;
- initialization takes shared/P1 parameters from v2.0
  (`causal_object_query_tracker_p2_v1/caqt_p2.pt`) and only the highres
  branch parameters from v2.1
  (`causal_object_query_tracker_p2_hr_v1/caqt_p2.pt`);
- output directory on remote:
  `causal_object_query_tracker_p2_retain_v1/`.

This version intentionally protects P1 and the non-target distribution; its
formal fold-0 evaluation must confirm both target gains and retention before
replacing either prior checkpoint.

## v2.2 Retention-Aware Formal Fold-0 Evaluation

Checkpoint: remote `causal_object_query_tracker_p2_retain_v1/caqt_p2.pt`

- P1 is byte-for-byte behaviorally preserved relative to v2.0 on fold0:
  target/non-target top-1 R50 `0.0 / 0.19375`, non-target union R50
  `0.1875`, non-target union mIoU `0.2900`.
- P2 non-target top-1 R50 `0.2563`, union R50 `0.2563`, top-1/union mIoU
  `0.3096`; this is the strongest non-target result so far.
- P2 target top-1/union R50 remains `0.0`; target mIoU is `0.0266`, slightly
  better than v2.0 (`0.0238`) but below v2.1 (`0.0511`).

Conclusion: v2.2 is the best retention checkpoint for non-target and is the
preferred base for the next target-specific stage. The target R50 problem is
not solved; it requires either stronger target sampling/optimization of the
P2 high-resolution branch or an explicit high-resolution target-query
objective, without unfreezing the whole P1 path.

## Target-Curriculum Continuation (v2.3)

Starting from the v2.2 retention checkpoint with P1/backbone frozen:

- sampling returns to 35% small-target, 15% empty, 50% uniform;
- only the P2 high-resolution branch/track-set heads are updated;
- remote output directory: `causal_object_query_tracker_p2_curriculum_v1/`;
- same `resolution=392, clip_len=8, steps=300, epochs=5` schedule.

Purpose: test whether v2.2's retained P1 protection allows stronger
target-focused P2 training without repeating v2.1's non-target degradation.

## v2.3 Target-Curriculum Formal Fold-0 Evaluation

Checkpoint: remote `causal_object_query_tracker_p2_curriculum_v1/caqt_p2.pt`

- P1 stays exactly at the v2.2 fold0 metrics on both target and non-target.
- Target P2 top-1/union R50 remains `0.0`; target P2 mIoU moves from
  `0.02659` to `0.02758` (`+0.00099`).
- Non-target P2 top-1/union R50 falls from `0.25625` to `0.25000`
  (`-0.00625`), and top-1 mIoU falls from `0.30956` to `0.29238`
  (`-0.01718`).
- The phase-1 non-target subset shows the same regression: R50
  `0.325 -> 0.300`, mIoU `0.3643 -> 0.3365`.

Conclusion: v2.3 fails the non-degradation requirement. The stronger target
curriculum produces only a tiny target-mIoU gain while still losing the
retention advantage, so v2.2 remains the preferred checkpoint. Do not use
v2.3 as the next base or tune its sampling weights on the formal fold.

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
