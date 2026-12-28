# Candidate-Selection Failure Diagnosis

## Scope

Read-only/offline diagnosis on MeViS train529 only.  No sealed split,
official test, or new full529 run was used.  The Top-16 logs are used only
to find typical faults; the Top-16/VLM route remains closed.

## 1. Where selection fails

Across 3,278 natural clips in the closed HGB-L1 Top-16 log:

- `1,519` clips contain at least one positive-gain candidate;
- only `212 / 1,519 = 14.0%` select the oracle-best candidate;
- `679` select a negative candidate, `512` keep P1 while a positive candidate
  exists, and `116` select a positive but suboptimal candidate;
- among the 1,519 positive clips, `800` eliminate the best candidate in a
  four-candidate group and `507` lose it in the final selection.

This is not merely an upstream candidate-absence problem: failure remains
`86.0%` among clips that already have a positive candidate.

## 2. The old gain objective is contaminated

`labels = candidate_jf > P1_jf` can mark a mask with no IoU match as
positive because exact96 J&F includes tolerant boundary F-measure.

- Hybrid full529 candidate cache: `9,092 / 63,632 = 14.3%` beneficial rows
  occur on frames where `any_match = 0` (no candidate has IoU >= 0.5).
- Pure AMG+grid cache: `6,898 / 23,642 = 29.2%` beneficial rows occur on
  frames with `any_match = 0`.
- Example: task 245 / clip 1, candidate `58` is a tiny boundary-only mask
  with mean GT IoU `0.0`, yet gets `target_total_gain = +21.62` J&F on one
  frame.  It is not a true identity match.

Therefore J&F-gain labels are not valid identity-selection labels.  They
reward boundary artifacts, mask area and P1 proximity.  The next selector
must be trained on instance identity, not gain.

## 3. Direct identity head using raw SAM3 tokens still fails

We built a small pure-AMG+grid probe:

- candidates: language-agnostic pure SAM3 tracks, 100 training videos
  (20 per fold), 9 held-out evaluation videos including four typical error
  videos;
- labels: per-record GT instance IoU >= 0.5 (not J&F gain);
- inputs: only normalized `obj_ptr` (256d) + `maskmem_mean` (64d) and
  mean-pooled RoBERTa tokens (768d);
- labels and text are strictly separated: no P1 gain, no P1 geometry, no
  GT in runtime features.

Dataset: `115,941` candidate rows, `3,733` positive rows, `5,074` frame
groups.  On 56 held-out clips with a stable candidate:

- random top-1 chance: `3.9%`;
- track-only head: `17.9%` clip top-1;
- real text head: `21.4%`;
- random text head: `21.4%`.

The head learns a visual-object/continuity prior, but **text gives no
incremental identity signal**.  On the four targeted failure videos,
real-text clip Top-1 is `0/1` (task224), `4/11` (task464), `1/18`
(task245), `4/10` (task130); the known correct identities are often ranked
low.

## 4. Single-candidate VLM also fails on the same typical errors

As a representation check, Qwen3-VL 4B was asked one candidate at a time
"does Candidate A match the expression?" on the pure AMG+grid pool
(offline diagnostic only, not online):

| Case | Correct candidate rank among pure tracks |
|---|---:|
| task 464 clip 4 | 34 / 37 |
| task 245 clip 1 | 15 / 36 |
| task 130 clip 7 | 17 / 39 |
| task 224 clip 3 | 8 / 18 (no candidate has IoU>=0.5) |

The correct target is not selected Top-1 in any case.  A generic VLM with
colored mask overlays is therefore not a reliable identity judge either.

## 5. Root cause and next falsifiable mechanism

**Primary bottleneck: A, missing mask-region vision-language
representation.**  `obj_ptr`/`maskmem` are SAM tracking-memory vectors,
not language-grounded object semantics.  Candidate geometry/quality
features can rank stability and P1 agreement, but contain no pixel phrase
binding.  Multi-candidate composition (C) amplifies the resulting ranking
noise; it is not the root cause.  The existing gain objective (D) is also
invalid as an identity label because of boundary-F artifacts.

The next minimal test should be a **mask-region phrase-to-track binding
head** on frozen dense vision features:

1. Use a frozen dense vision-language image encoder (first choice: local
   ReferDINO/SAMWISE dense visual features; if unavailable, a small
   dual encoder such as SigLIP/CLIP with a learned projection; no online
   Qwen).
2. Pool **inside-mask patch tokens** for each candidate at 4 current-clip
   frames; preserve temporal ordering and relative motion as time tokens.
3. Keep full text tokens (word + motion words), not one sentence mean.
4. Learn token-to-region attention with identity labels only:
   candidate-GT IoU >= 0.5 is positive; same-video different-target tracks
   are hard negatives; target-absent/weak-coverage frames are a separate
   class, never mislabeled as negative identity.
5. Use supervised contrastive/listwise identity loss plus an in-mask /
   out-mask response contrast; do not train a J&F gain head.
6. Evaluate only a fixed small set of real same-video different-target
   pairs and the typical errors first, with candidate colors/
   positions swapped.

Predeclared mini-gate before any full529:

- identity AUROC >= 0.80;
- caption swap reversal >= 80% and both-direction Top-1 >= 65%;
- shuffled-caption AUROC drop >= 0.10;
- pixel-mask binding must beat whole-box/mean-token ablation by >= 0.05
  AUROC or 10pp Top-1;
- Top-1 + current-clip KEEP Oracle gate >= +1.8 J&F on the small
  development pairs.

If any gate fails, stop this representation hypothesis; do not run
full529 and do not add another gate or threshold scan.
