# Route Log

- Closed: frozen P1 shallow selector and local threshold patches. They did
  not establish reliable cross-domain gain.
- Closed as valid online evidence: full-video default SAM3 point tracking
  (`max_obj_ptrs=min(total_frames,16)`).
- Archived route: strict-K8 causal clip-start AMG+grid reseeding. It passed
  the 48-task mechanism MVP and prefix test, and the full529 candidate pool
  is complete, but the selector gate closed without a qualifying A result.
- G1 text-track re-identification remains closed until candidate coverage,
  identity linking, and replacement-gate evidence pass.
- Two-consecutive-no-evidence rule: triggered; the current route is closed
  pending a new independent decision signal or supervision signal.

## 2026-12-28 five-fold closure

- Completed the full529 strict-K8 candidate recovery and audit: static pure
  fold0 120/120, clip-reseed fold0 120/120, linked full529 529/529,
  sorted union 529/529; all v2 integrity/config/order checks PASS.
- Registered the seven train529 videos that previously had no fold into
  fold0 while preserving all existing folds1-4; manifest metadata is in
  `tasks_train529_fold0_completed_v1.json.meta.json`.
- CPUCC/GPUCC parity on task1 was exact across all 821 records (masks,
  object IDs, ptr, maskmem, logits, scores); mixed implementation config is
  therefore not a confound for the tested task.
- Executed and rejected: geometry+motion tracklet HGB (`+0.0055`, worst
  `-0.1417`), listwise MLP (`+0.0589`, two folds negative), raw
  `obj_ptr/maskmem` text-attention transformer (`-1.9029`, all folds
  negative), crop-CLIP/MaskCLIP alignment (large negative), and top-k union
  with OOF candidate scores (negative).
- Two consecutive completed rounds produced no qualifying A result. Per the
  stopping rule, model changes are frozen here; reopening requires a new
  independently validated representation or supervision signal, not another
  threshold scan on the same features.
- Target remains unmet: actual train529 five-fold `ΔJ&F >= +1.8`, all folds
  positive, risk slices not degraded. No official submission was run.

## 2026-12-28 causal clip set route

- Corrected the set-oracle protocol: v1 initialized absent clips to empty;
  v2 also allowed an empty selected set to replace P1, mixing in
  GT-empty emptying.  v3 requires a non-empty selected set; v4 adds
  `--p1-nonempty-only` to freeze every P1-empty frame.
- Independent audit of v3/v4 PASSED NPZ-to-report arithmetic, five-fold
  denominators, empty-set protection, P1-empty isolation, K=8 clip
  grouping and absence of GT feature leakage.  The valid limited claim is
  that current-clip non-empty set actions have large causal GT-oracle
  headroom (`+14.43` all-frame in v4), not that the route has a deployable
  selector.
- Reopened a bounded set-selector direction because it changes the action
  space from one-track/KEEP to current-clip multi-track SET/KEEP.
  Predeclared fixed arms: A0 P1, A1 replace k=1, A2 replace k<=4,
  A3 union_p1 k<=4; fixed SET margin `0.5` J&F and fixed probability
  thresholds; no outer-fold threshold search.
- Running: full529 label build and minimal DeepSets OOF training, followed
  by exact96 deployed-mask evaluation.  Stop immediately if neither A2
  nor A3 reaches `+1.8` with every fold positive; do not expand the model
  or add gates after a negative result.

### 2026-12-28 set-selector decision

- Audited code fixes applied before formal evaluation: recursive
  `z_*/rank_*` feature parsing, fold/manifest assertions, P1-empty
  freezing, arm-to-policy binding, actionable flip-rate denominator and
  four fixed risk slices.
- Formal five-fold OOF exact96 results: A1 `-1.45845` J&F (worst fold
  `-2.52162`), A2 `-1.57914` (`-2.35433`), A2-safe fallback `-1.51695`
  (`-2.33994`), A3 `-0.71148` (`-1.72892`); all fail the target and risk
  slices.  Set-selector route is closed; no fifth model or threshold scan.

## 2026-12-28 text-counterfactual identity MVP

- Built 354 same-video singleton different-target candidates from
  train529; 274 passed the fixed candidate-quality/simultaneous-clip
  filter; selected 100 pairs with 20 per fold using a seed-2026 video
  hash.  Candidate A/B mean IoU with respective targets was `0.852 /
  0.858`, mean mutual overlap `0.00027`; GT was used only for diagnostic
  pair construction.
- Offline independent validator: local Qwen3-VL 4B (`2 x 100 pairs x
  3 controls x 2 role orders`), 4-frame current clip and 4-frame
  full-video diagnostic; 1200 scored rows, `~127 s` inference, peak
  `19.3 GB` on GPU1, no online use.
- Counterbalanced current clip: correct A `64%` CI `[54,74]`, swapped B
  `69%` CI `[60,78]`, both correct `40%`, margin shift `+0.539` CI
  `[0.378,0.699]`, text-order sensitivity `77%`.
- Counterbalanced full video: correct `64%`, swapped `64%`, both `38%`,
  margin shift `+0.500` CI `[0.335,0.662]`.  Full video does not improve
  correct identity accuracy, so the current clip has the needed
  information; the missing ingredient is representation/decision
  quality and bias removal.
- Next route is open only for a lightweight causal mask-region
  vision-language identity model with real different-target pairs and
  role-swap hard negatives.  Reopen criteria remain actual five-fold
  OOF ΔJ&F >= +1.8, all folds positive, no risk-slice degradation.

