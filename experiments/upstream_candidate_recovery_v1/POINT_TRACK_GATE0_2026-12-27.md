# Mixed-Seed SAM3 Point-Track Gate 0 (Preliminary)

Date: 2026-12-27

## Decision

The frozen-feature P1 selector plateaued at roughly `+0.5` J&F. More
classifiers, thresholds, text encoders, source decoupling, P1 rich features,
motion summaries, and exact-J&F targets did not produce a stable gain toward
the `+1.8` gate. We therefore stopped adding arbitration heads on the old
branch features and switched to a stronger multi-instance point-track
generator followed by text re-identification. The current extractor is a
mixed-seed exploratory pool: its P1 seeds depend on an expression task, so
it must not be described as a truly language-free generator. A same-budget
AMG-plus-grid control with shared video-level candidates is still required.

## Protocol

- Only MeViS `train529` folds 1-4 are used for development.
- `v4` and `extra223` remain sealed. No official evaluation was run.
- SAM3 is seeded only from frame 0 and requested to propagate forward; no
  backward propagation is requested.
- Full-video causality is not yet proved. The point-prompt path uses tracker
  partial propagation and still needs a same-prefix parity check on videos
  truncated at frames 8/16/... to rule out future-state effects.
- The mixed-seed bank contains expression-dependent P1 seeds. A pure
  AMG-plus-grid control with identical object budget and shared per-video
  candidate IDs/masks is a separate required experiment.
- Candidate seeds come from:
  1. interior points of nonempty P1 frame-0 branch masks;
  2. interior points of four-view Zoom-AMG frame-0 masks from frozen SAM2;
  3. a sparse uniform grid fallback.
- Seeds are deduplicated and capped before adding independent SAM3 `obj_id`
  point prompts.

## Files

- `extract_sam3_point_track_gate0_v1.py`: resumable forward-only extraction.
- `audit_sam3_point_track_gate0_v1.py`: frame coverage, task-macro coverage,
  track purity, greedy multi-track union coverage, and token availability.
- `point_track_gate0_pilot_audit_v1.json`: full per-task audit artifact for
  the 12-task pilot.

## 12-Task Stratified Pilot

Task indices:

`13, 17, 21, 29, 31, 40, 6, 8, 10, 18, 20, 22`

Three tasks were selected from each of folds 1-4 with the target visible on
frame 0. Task 29 has two target instances and task 40 has a six-car target
group.

This is a preliminary 12-video pilot only, not a formal fixed-budget Gate 0.
The merged pilot uses symlinks from multiple seed configurations with
different seed counts. Its metrics cannot be used to claim a `max_objects=48`
pass or to train a selector.

### Aggregate results

| Metric | Value |
| --- | ---: |
| GT-present frames | 591 |
| Single-track oracle covered frames | 531 |
| Single-track frame coverage | 89.85% |
| Greedy track-union covered frames | 532 |
| Track-union frame coverage | **90.02%** |
| Task-macro single-track coverage | 85.44% |
| Task-macro union coverage | 85.71% |
| Tasks with any positive track | 10 / 12 |
| Competitive tasks (positive + negative tracks) | 10 / 12 |
| `obj_ptr` finite/nonzero rate | 100% |
| `maskmem_mean` finite/nonzero rate | 100% |

For the 11 tasks other than the tiny multi-car group, coverage ranges from
71.0% to 100%; nine tasks exceed 92%.

### Failure localization

The only zero-coverage task is task 40 (`cars are driving on street`), whose
six target instances occupy 36/9216 pixels (0.39%) at frame 0. Only two of
57 seeds landed inside the target union; the track masks produced on those
hits were valid individual cars, but the complete six-instance group was
never discovered. This is retained as an explicit small-group discovery
failure rather than hidden by averaging.

Other audit cautions:

- Per-frame coverage is not stable-track performance. Task 13 has 90/90
  frame coverage, but its best fixed trajectory has only 55.42 exact96 J&F
  with the complete GT-present denominator, far below P1's 97.51.
- The audit script's current track-purity summary counts returned frames
  only. It does not yet penalize missing GT-present frames or GT-empty false
  positives, and union GT is not an instance-level matching metric for
  plural expressions.
- `out_probs` from the current SAM3 point-prompt path is constant `1.0` and
  must not be used as a quality score.
- The existing `node_jf_exact_v1.npz` P1-branch labels are inconsistent
  with the current exact96 scorer. Any new training must use the separately
  recomputed `node_jf_recomputed.npz` and verify parity before use.

## Full Extension

A resumable folds 1-4 extraction was launched with three GPU shards:

```bash
python extract_sam3_point_track_gate0_v1.py \
  --shard-index <0|1|2> --shard-count 3 \
  --max-objects 48 --grid-per-side 3 --amg-seeds 32 \
  --out-dir point_track_gate0_folds1to4_v1
```

Remote output directory:

`/mnt/data0/qiaomai/Documents/reports/upstream_candidate_recovery_v1/point_track_gate0_folds1to4_v1`

The extraction skips existing task files and writes each task atomically, so
it can be resumed after interruption.

## Next Gate

1. Finish the existing 409-video extraction without restarting healthy
   shards. Verify shard exit status, manifest completeness, unique keys,
   frame order, missing masks/tokens, and cache hashes.
2. Evaluate fixed trajectories and fixed trajectory sets with the complete
   GT-present denominator, missing frames counted as zero, and GT-empty
   false positives reported separately. Add instance-level matching for
   plural expressions, ID persistence, fragmentation, birth delay, and
   per-video normalization.
3. Compare old P1+SAM3+AMG, new point-track pool, and their union under the
   same action budget, with EMPTY separated. Report exact96 oracle gain,
   per-frame and fixed-track-set coverage, fold results, and video-level
   bootstrap intervals.
4. Run a same-budget pure AMG-plus-grid control and prefix-truncation causal
   parity audit. Do not train a re-identification selector until the new
   trajectory pool shows significant independent stable-track evidence.
5. Only after a passed G0 may G1 train a lightweight text-to-track identity
   selector on strict video-grouped OOF. The `+1.8` train529 OOF gate and all
   sealed-dataset constraints remain unchanged.

