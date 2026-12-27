# Language-Free SAM3 Point-Track Gate 0

Date: 2026-12-27

## Decision

The frozen-feature P1 selector plateaued at roughly `+0.5` J&F. More
classifiers, thresholds, text encoders, source decoupling, P1 rich features,
motion summaries, and exact-J&F targets did not produce a stable gain toward
the `+1.8` gate. We therefore stopped adding arbitration heads on the old
branch features and switched to a stronger language-free multi-instance
trajectory generator followed by text re-identification.

## Protocol

- Only MeViS `train529` folds 1-4 are used for development.
- `v4` and `extra223` remain sealed. No official evaluation was run.
- SAM3 is seeded only from frame 0 and propagated forward; no backward or
  future-frame propagation is used.
- Text is not used to generate the trajectory bank.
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

1. Audit all folds 1-4 and require at least 90% coverage and at least 300
   competitive tasks before training a selector.
2. Train text-to-track re-identification on the language-free trajectory
   bank with video-grouped OOF only.
3. Keep explicit null/empty supervision and require positive worst fold and
   worst slice.
4. Only after reaching strict train529 OOF `>= +1.8` may historical
   regression sets be used for anti-regression checks and official
   submission preparation.

