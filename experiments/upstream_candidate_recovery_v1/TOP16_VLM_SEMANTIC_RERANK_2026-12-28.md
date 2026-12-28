# Top-16 Causal Semantic Reranking MVP

## Protocol

- Split: MeViS train529, video-grouped five folds, full 529 tasks / 28,247
  frames, exact96 expression-macro J&F.
- Shortlist: frozen HGB-L1 OOF ranking, `3,278` clips and `52,441` rows
  (`2,676` clips with 16 rows, one 14-row clip, one 11-row clip); no GT
  filter and no legacy `gate >= 0` prefilter.
- Actions: selected track replaces P1 only on its nonempty eligible frames
  inside the current 8-frame clip; P1 is retained elsewhere, and P1 itself
  appears as an option in the final selection.
- VLM: frozen local Qwen3-VL 4B, offline diagnostic only and never online;
  four-candidate group tournament (`4 x 4`) followed by a final containing
  the four group winners plus P1.
- Controls: no text, the actual expression, and a real same-video
  different-target expression; `2,736/3,278` clips have a strictly
  disjoint-target swap expression, while the remaining 542 keep P1.
- Visual control: group and final slot permutations depend only on
  `clip_index`/group, so all three text conditions see exactly the same
  frames, masks, order, letters and colors.
- Output audit: `9,834` choices, `46,457` calls, all expected keys present,
  all group-order checks (`24,054/24,054`) identical across text
  conditions, all final probabilities valid and all selections in the
  shortlist or P1.

## Results

P1 exact96 all-frame task-macro baseline: `61.26771`.

| Control | Actual J&F | Actual Δ | Oracle-gated Δ |
|---|---:|---:|---:|
| no text | 53.39564 | -7.87207 | +0.79943 |
| real text | 54.91261 | -6.35510 | +0.71261 |
| swapped text | 53.38081 | -7.88690 | +0.47930 |

Real-text actual ΔJ&F folds:
`-7.070 / -6.359 / -5.437 / -7.082 / -5.639`; W/L/T `69/401/59`;
10,000-draw video bootstrap CI `[-7.037, -5.681]`.

Real-text Oracle-gated ΔJ&F folds:
`+0.636 / +0.585 / +0.767 / +0.873 / +0.737`; W/L/T `216/0/313`;
bootstrap CI `[+0.537, +0.899]`.

The matched P1 denominator and action semantics reproduce the predeclared
Top-16 perfect oracle `+3.56113` (`3.619 / 3.217 / 4.379 / 3.700 / 3.011`).
The VLM + Oracle gate realizes only `+0.71261`, well below `+1.8`.

## Controls and Interpretation

- Paired real-minus-no-text actual J&F: `+1.52` (CI `[+0.84, +2.21]`);
  paired Oracle-gated difference: `-0.09` (CI `[-0.27, +0.09]`).
- Paired real-minus-swapped actual J&F: `+1.53` (CI `[+0.67, +2.42]`);
  paired Oracle-gated difference: `+0.23` (CI `[+0.01, +0.44]`).
- Swapped-text selection changed from real text on `70.5%` of the 2,736
  legal swap clips; on the 412 tasks with a legal swap, swapped actual Δ is
  `-10.13` and Oracle-gated Δ is `+0.62`.
- Real text reduces damage relative to no-text/swapped, but does not make
  the selected identity precise enough. The final Top-1+Oracle-gate result
  is below the predeclared `+1.8` stop line, so this route is stopped; no
  risk-threshold fitting or cross-domain tuning is launched.

## Limitations

- HGB-L1's feature table includes primary-expression query features, so
  `no_text` measures the incremental effect of removing VLM text on a
  text-conditioned shortlist, not an end-to-end language-neutral system.
- Independent audit marked the shortlist protocol **FAIL under strict
  K=8**: numeric persistent `object_id` was present in the HGB feature
  table and used as the top-16 boundary tie-break.  Reversing the
  boundary ID changes the aggregate Top-16 oracle by only `0.00294`
  J&F, so the stop result is unlikely to be rescued, but this run is
  limited to the frozen implementation and cannot be generalized to all
  strict-K8 Top-16 semantic rerankers.  Any future attempt must remove
  numeric IDs from HGB input and use a current-clip content hash for
  ties.
- Candidate masks are fixed top-16 tracklets; these results do not change
  the upstream generator or P1 itself.
