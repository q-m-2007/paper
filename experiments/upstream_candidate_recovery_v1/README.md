# Upstream Candidate Recovery v1

Date: 2026-12-26

This directory records the decision chain for moving P1 improvement from
late arbitration to upstream candidate/representation recovery.

## Protocol

- Strict causal K=8 clips; within-clip interaction is allowed, future clips
  and future-frame evidence outside the current clip are forbidden.
- Only MeViS `train529` is used for development and model selection.
- `valid793`, Ref-DAVIS17, and Ref-YTVOS are not used to select rules or
  thresholds. `v4` and `extra223` remain sealed.
- P1 action semantics remain `0/1/2/3/4/6`.
- No online Qwen.
- `CLIP_diff` and `box_score_diff` are not used as arbitration features.

## Result 1: cached Track-Bank is not the upstream fix

Audit: `cached_source_audit_v1.json`

On the 6,339 train529 frames where GT is present but no legal P1 action has
mask IoU >= 0.5:

- Existing cached Track-Bank candidates cover 5,296/6,339 frames (83.5%),
  but only 702 frames (11.1%) contain a candidate with IoU >= 0.5.
- Oracle replacement over these candidates is +3.64 exact96 J&F.
- Prior deployable Track-Bank recovery, after removing GT-derived features,
  reached only +0.0028 J&F on valid793. The old +2.4 result depended on the
  GT-derived `base_score96` feature and cannot be restored.

Decision: do not train another selector on the old Track-Bank pool.

## Result 2: SAM2 AMG materially fills the upstream gap

Audit: `amg16_gap_report_v1.json`

Current-frame frozen SAM2 AMG (`points_per_side=16`) was run over all 6,339
train529 upstream-gap frames, with complete 529-expression exact96
denominators:

- 3,622/6,339 frames (57.14%) have an AMG candidate with IoU >= 0.5.
- `loc_valid` and `loc_invalid` coverage is nearly identical:
  57.4% vs 57.0%.
- Oracle replacement is +11.54 J&F (`61.27 -> 72.81`).
- For GT area <1%, coverage is 37.1% with 39.7 oracle J&F per gap frame.
- SAM2 quality Top-1 always-replace is -1.59 J&F, so candidate ranking is
  the remaining bottleneck.

Decision: AMG16 is a viable new candidate source; it must be paired with a
new query-conditioned identity signal and clip-level selection.

## Result 3: single-frame relative AMG features are insufficient

Pilot: 1,057 evenly sampled gap frames across 285 tasks.

- Candidate-level video-grouped linear-probe AUROC: 0.807.
- Frame Top-1 hits only 39.5% of positive frames and always-replace remains
  -2.52 J&F.
- The apparent AUROC is dominated by area/boundary shortcuts; frame-level
  identity ranking does not separate same-scene distractors reliably.

Decision: do not add another head on these single-frame AMG features.

## Result 4: ReferDINO provides query-conditioned evidence, not a safe
## unconditional replacement

Pilot: same 1,057 gap frames, clean Ref-YTVOS ReferDINO checkpoint (COCO /
Ref-YouTube-VOS training data only), evaluated on 902 causal K=8 windows:

- Clip Top-1 mean delta: +9.38 J&F.
- Outcome: 448 Win / 341 Lose / 268 Tie.
- Query oracle mean delta: +31.47 J&F; 759 frames positive.
- Top-1 query score AUROC for Win: only 0.598.
- Both ReferDINO Top-1 and AMG oracle are positive on 423 frames.

Decision: ReferDINO is useful as a query-conditioned upstream
representation/candidate, but it cannot be applied unconditionally. The
next gate is video-grouped 5-fold OOF on all train529 frames comparing
ReferDINO Top-1 with P1 using only causal comparison features. If that fails,
use ReferDINO query evidence to rank AMG candidates rather than replacing P1
directly.

## Result 5: frozen-feature post-hoc selectors remain negative

- ReferDINO Top-1 with causal comparison features, video-grouped 5-fold OOF:
  best raw0-only `+0.005` J&F (`all_hgb`); best unrestricted `+0.086`
  (`relation_ridge`), whose worst fold is negative.
- Query-box evidence raises AMG candidate-level AUROC to 0.830 and candidate
  Top-1 positive hit to 43-46%, but net replacement remains negative or
  fragile.
- A 2-layer permutation-equivariant set transformer over AMG candidates
  reaches only 35.9% Top-1 positive hit and `+3.49` J&F on the conditional
  gap pilot.

Decision: stop adding post-hoc gates or heads on frozen outputs.

## Result 6: causal LoRA fine-tuning is the first moving upstream direction

The official ReferDINO code already uses LoRA rank 32 with frozen Swin-B.
Starting from the clean `ryt_swinb.pth` checkpoint:

- trainable parameters: 15.34M;
- K=8 causal-clip training memory: about 12.9 GB;
- train529 fold0 hard-gap eval, clean base: `+6.243` J&F (106W/77L);
- uniform 100 steps: `+5.759` J&F (negative);
- hard/regular 50:50 curriculum, 200 steps with 4-clip accumulation:
  **`+7.880`** J&F (118W/74L), query oracle `28.21 -> 30.26`.

The official MeViS-trained ReferDINO checkpoint scores `+18.76` J&F on the
same hard-gap family (diagnostic only; not OOF), showing substantial
architecture headroom. Next step is longer hard-clip training followed by
mixed DAVIS/YTVOS **train-only** data; external inner/outer splits and all
sealed MeViS splits remain excluded.

## Result 7: hard-clip LoRA improves candidate ranking but not P1 action

Held train529 fold0, 264 hard-gap frames:

| Model | Mean gap delta J&F | Win/Lose/Tie | R@0.5 | Query oracle |
| --- | ---: | ---: | ---: | ---: |
| clean `ryt_swinb` | +6.243 | 106/77/81 | 0.144 | 28.21 |
| hard200 | +7.880 | 118/74/72 | 0.148 | 30.26 |
| hard400 | **+8.034** | 115/75/74 | **0.155** | **31.274** |
| hard400 + 360-step 100 | +7.664 | 116/74/74 | 0.152 | 30.685 |
| hard400 + external 40% 200 | +7.521 | 115/75/74 | 0.148 | 30.801 |

On all 6,196 held fold0 frames:

- gap subset improves `+6.822 -> +8.584` J&F (`631/465 -> 668/463`)
  for hard400;
- whole-fold P1 macro stays essentially unchanged (`-0.008`), while
  unconditional ReferDINO replacement is `-13.95`.

Thus hard-clip LoRA learns real upstream target information, but cannot be
used without a P1-aware action model.

## Result 8: every post-hoc gate remains negative

On the held fold0 output of the fine-tuned model, using internal
video-grouped 5-fold gate OOF:

- scalar/query/relation Ridge, HGB, Logistic: best is query Ridge
  `-0.253` J&F; relation HGB `-0.997`;
- shared 256-d query/mask bilinear verifier: fixed dot `-4.90`, scalar
  Ridge `-1.73`, MLP regression `-2.64`;
- direct continuous query mask-logit support (inside candidate minus
  inside P1): scalar Ridge `-1.15`, HGB `-1.91`.

Decision: the failure is not missing a scalar feature. The action decision
must be trained jointly with the candidate generator.

## Mainline decision

Do not restore any frozen-feature gate, threshold search, AMG-only head, or
post-hoc ReferDINO switch policy.

The next architecture is a **P1-aware causal query tracker**:

1. retain the clean LoRA initialization and causal K=8 hard-clip training;
2. add P1 mask/object pointer as an explicit reference query in the same
   candidate set;
3. train mask quality, target identity and switch utility jointly with
   Hungarian matching across train529 folds + DAVIS/YTVOS train-only views;
4. require full video-grouped 5-fold OOF macro gain at least +1.8 with
   positive worst fold before any valid793 or official submission.

## 2026-12-27 continuation snapshot

The later joint utility-head, window-trajectory, DIS optical-flow, and
clip-set selector work is recorded in `HANDOFF_2026-12-27.md`. Read that
file first when continuing this project. It documents the current best
status, failed/negative branches, remote artifact paths, known evaluation
pitfalls, and the recommended next experiments.

The subsequent decision to stop P1-selector patching and pivot to the SAM3
point-track gate is recorded in `POINT_TRACK_GATE0_2026-12-27.md`. The
12-task mixed-seed pilot reaches 90.02% track-union frame coverage, but it
is preliminary rather than a formal Gate 0 pass. Read
`DOT_TRACK_REID_HANDOFF_2026-12-27.md` before using the extraction:
language independence, fixed-track metrics, instance-level matching, and
causal prefix parity still require audit.
