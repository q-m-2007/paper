# Literature Review: Selecting the Text-Matching Candidate

## Current failure boundary

The experiments rule out several cheap shortcuts:

- gain/J&F labels are contaminated by tolerant boundary F (`14.3%` of
  hybrid and `29.2%` of pure beneficial rows have no IoU>=0.5 candidate on
  the frame);
- mean-pooled raw SAM3 `obj_ptr/maskmem + RoBERTa` identity head has no
  text advantage (`real = random = 21.4%` clip Top-1);
- multi-candidate and single-candidate generic VLM overlay checks fail on
  typical errors;
- the available pre-CMT mask-pooled feature + phrase-binding head fails
  all early gates (`AUROC 0.498`, shuffled-caption AUROC `0.519`).

These negatives apply to **frozen, mean-pooled/post-hoc selector
shortcuts**. They do not prove that identity selection is unsolvable.

## Primary-source findings

| Work | Candidate visual representation | Text representation | Identity supervision / training | What we did not reproduce |
|---|---|---|---|---|
| **SOLA** ([paper](https://arxiv.org/abs/2412.01136), [code](https://github.com/cvlab-kaist/SOLA)) | Sequential SAM2 `obj_ptr` tokens (256d), preserving motion/time; within-track motion attention and same-frame object attention | Full RoBERTa token sequence (not mean pooled) plus learned negative anchors | GT track mIoU pseudo-labels (official default positive `mIoU > 0.7`), BCE + alignment contrastive, fixed inference threshold | We averaged tokens over the clip and used raw RoBERTa means; we also trained on J&F gain, not identity mIoU |
| **SAMWISE** ([paper](https://arxiv.org/abs/2411.17646), [code](https://github.com/ClaudiaCuttano/SAMWISE)) | Frozen Hiera/SAM2 intermediate **dense visual features**, fused text at multiple layers, not a final candidate vector | RoBERTa `[CLS]` plus verb/motion prompt and token-level VTA/TVA interaction | Direct mask Dice + binary focal; CME self-supervision over memory/no-memory predictions | A frozen post-hoc head cannot recover text-conditioned features discarded by the final mask |
| **ReferDINO** ([paper](https://arxiv.org/abs/2501.14607), [code](https://github.com/iSEE-Laboratory/ReferDINO)) | GroundingDINO cross-modal image features + 256d object queries, boxes and dense mask features | BERT tokens and per-frame cross-modal text features | Trajectory Hungarian matching, classification focal + box L1/GIoU + mask Dice/focal/projection; multi-target thresholding | Its native query score used as a frozen replacement for P1 lost 15.28 J&F on full529; this is not a fair test of causal retraining |
| **DeRVOS** ([CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Cheng_DeRVOS_Decoupling_Consistent_Trajectory_Generation_and_Multimodal_Understanding_for_Referring_CVPR_2026_paper.html)) | A strong temporal-consistent trajectory generator (DVIS++-style object queries) separate from the multimodal branch | Unified multimodal encoder; word/motion/sentence channels | Decoupled trajectory consistency from multimodal understanding, with cross-frame motion-guided track attention | Our scheduler used frozen SAM3 memory; no learned trajectory-consistent object queries or unified vision-language encoder |

The common pattern is consistent: successful identity selection uses
either **sequential identity tokens with identity supervision** or
**dense cross-modal mask grounding**. It is not a threshold on pooled
track quality.

## Recommendation

Stop all variants of post-hoc gain ranking and generic VLM tournaments.
The one remaining high-value route is a bounded **SOLA-style causal
track selector**:

1. Keep the language-agnostic pure SAM3/AMG candidate bank and K=8 current
   clip visibility. Do not use P1 gain, P1 overlap or native score=1 as
   identity features.
2. Keep each track's **per-frame temporal token sequence**; add
   same-frame object attention and temporal/motion attention. Do not
   average the trajectory into one vector.
3. Keep **full RoBERTa word/motion tokens** and cross-attend them to the
   track sequence; do not use a sentence mean.
4. Supervise identity only: candidate track-GT instance mIoU pseudo-label
   (initially `>= 0.5`, with multi-positive targets), same-video
   different-target tracks as hard negatives, target-absent/weak-coverage
   frames separated.
5. Use external **train-only** views already available (`DAVIS train 40
   videos/199 expressions`, `YTVOS train 400 videos/840 expressions`) in
   addition to MeViS train529 folds to increase hard-negative diversity;
   do not use valid/test splits or tune on external labels.
6. Run the same small 60-pair gate before any full529 run: identity
   AUROC >=0.80, caption-swap reversal >=80%, both-direction Top-1 >=65%,
   shuffled-caption AUROC drop >=0.10, pixel-binding ablation >=0.05
   AUROC or +10pp Top-1, and Top1+Oracle-gate >=+1.8.

If this SOLA-style sequential selector still fails the small gate, the
evidence says the problem is not "another missing gate": move to an
end-to-end causal dense text-mask grounding branch (SAMWISE/ReferDINO
style with lightweight adaptation) or stop this line. Do not return to
gain labels, mean-pooled raw tokens, or threshold sweeping.
