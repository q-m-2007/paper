# Text-Counterfactual Identity MVP

## Question

Can a fixed causal candidate pool be disambiguated by the referring
text, or is the missing information absent from the current clip?

## Protocol

- Source: MeViS train529 videos only; no `valid793`, `v4`, `extra223`,
  external validation or official test read.
- Pair construction: 354 singleton primary/alternate different-anno
  pairs; 274 passed both-target co-visibility and fixed-candidate
  quality filters; 100 pairs selected by seed-2026 video hash with
  exactly 20 per fold.
- Fixed pool: current `clip_reseed_full529_sorted_union_v1`; candidate A
  and B are the oracle-best diagnostic tracks for primary and alternate
  targets within the selected current clip.  Mean target IoU `0.852 /
  0.858`; mutual candidate overlap `0.00027`.  GT is diagnostic-only
  and not a deployment feature.
- Controls: no text, correct primary expression, swapped alternate
  expression; every pair evaluated in both A/B role orders.
- Independent validator: frozen local Qwen3-VL 4B offline, four frames
  current clip vs four frames full video; 1200 calls; GPU1 only; not
  an online component and not a candidate architecture.

## Results (counterbalanced)

| Scope | Correct A | Swapped B | Both correct | Text-order margin shift (CI95) | Role-swap consistency |
|---|---:|---:|---:|---:|---:|
| current clip (4 frames) | 64% | 69% | 40% | +0.539 [0.378, 0.699] | 69.7% |
| full video (4 frames) | 64% | 64% | 38% | +0.500 [0.335, 0.662] | 71.3% |

Text-order sensitivity was `77%` in current clip and `68%` in full video.
No-text counterbalanced margin was `-0.136` (clip) / `-0.052` (full).

## Diagnostic Gain

On the 100 selected clips, Qwen correct-text decisions followed by an
Oracle gate produced mean clip ΔJ&F `+14.916` (clip4) and `+15.640`
(fullvideo4); a perfect primary-target candidate Oracle is `+30.461`.
These are selected-clip diagnostic headroom values, not full529
deployable gains.

## Decision

The current clip contains a real and statistically reliable identity
signal; full-video context does not improve the correct-text rate.
The bottleneck is therefore the causal mask-region text identity
representation and its A/B bias, not missing temporal evidence.
Continue with a lightweight causal text-region track aligner trained on
real different-target pairs with role-swap augmentation; do not switch
to offline processing and do not use Qwen online.
