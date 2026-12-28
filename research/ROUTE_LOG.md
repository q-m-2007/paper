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
- The next route was opened only for a lightweight causal mask-region
  vision-language identity model with real different-target pairs and
  role-swap hard negatives.  Reopen criteria remain actual five-fold
  OOF ΔJ&F >= +1.8, all folds positive, no risk-slice degradation.

## 2026-12-28 13:55 | Top16 VLM semantic reranking stop

- Froze the natural-distribution HGB-L1 Top16 shortlist:
  `3278` clips, `52441` rows, no GT filter and no old gate prefilter;
  Top16 perfect + P1 oracle `+3.56113` (folds
  `3.619/3.217/4.379/3.700/3.011`).
- Ran frozen Qwen3-VL 4B offline group tournament (4 candidates per
  group, final with P1) on all `3278 x 3` controls.  Protocol audit
  passed `9834` choices and `46457` calls; visual order was identical
  across text controls (`24054/24054` checks).
- Full529 exact96: real text actual `-6.35510`, Oracle gate `+0.71261`
  (W/L/T `216/0/313`, bootstrap CI `[+0.537,+0.899]`); no-text actual
  `-7.87207`, gate `+0.79943`; swapped actual `-7.88690`, gate `+0.47930`.
- Real text improved raw actual decisions relative to no text/swap
  (paired CIs positive), but did not release enough Oracle headroom.
  Because real-text Top1+Oracle gate is below `+1.8`, the predeclared
  stop rule triggers.  Stop this route; do not tune thresholds, train
  a new gate, or start cross-domain calibration from this result.
- Independent audit passes the evaluation arithmetic and stop decision,
  but flags numeric persistent `object_id` in the HGB shortlist input
  and tie-break as non-compliant with strict K=8.  Sensitivity is small
  (`0.00294` J&F), so the stop conclusion remains implementation-level;
  future work must remove numeric IDs and use current-clip content
  hashes before revisiting this direction.

## 2026-12-28 14:15 | Candidate-selection root-cause diagnosis

- Top16 error autopsy: among 1,519 positive clips, only 212 select the
  oracle-best candidate; 800 lose it in a four-way group and 507 in final.
- Gain supervision is contaminated by tolerance boundary F: 14.3% of
  hybrid and 29.2% of pure beneficial rows have no IoU>=0.5 candidate on
  the frame.  A tiny boundary-only mask can get +21.62 J&F with IoU 0.
- Small pure-SAM3 direct identity probe: raw `obj_ptr/maskmem` + mean
  RoBERTa yields real-text Top-1 21.4% = random-text 21.4% (track-only
  17.9%, random chance 3.9%).  Single-candidate Qwen also misses the
  typical correct tracks (best ranks 34/37, 15/36, 17/39, 8/18).
- Route status: no full run.  Only the small mask-region phrase-to-track
  binding hypothesis remains open, with predeclared AUROC>=0.80,
  swap-reversal>=80%, shuffled-text drop>=0.10, pixel-vs-mean ablation,
  and Top1+Oracle-gate>=+1.8 gates.

### 2026-12-28 14:15 mask-region phrase binding small gate

- Ran the predeclared small probe on 155 tasks (train80 5-fold OOF,
  hard80 fixed holdout) with caption-independent dense mask-region visual
  features and full RoBERTa tokens; phrase-token binding vs matched mean
  ablation.
- Hard80 phrase AUROC `0.4983` (gate >=0.80), shuffled AUROC `0.5187`
  (no drop), phrase-minus-mean AUROC `+0.0061` (gate >=0.05), Top1
  `+6.43pp` (gate >=10pp).  All early gates fail.
- Predeclared decision: `STOP_REPRESENTATION_ROUTE`.  No exchange-text
  or Oracle-gate test, no full529 run.  This rejects the available
  SAMWISE pre-CMT feature cache, not all pretrained cross-modal encoders.

### 2026-12-28 | Literature pivot

- Current frozen mean-pooled/post-hoc routes are exhausted.  SOLA,
  SAMWISE, ReferDINO and DeRVOS all rely on sequential instance tokens
  and/or dense cross-modal mask features with identity supervision.
- Recommended next bounded route: SOLA-style causal sequential track
  selector (per-frame tokens + temporal/object attention + full text
  tokens + mIoU identity pseudo-labels) on pure language-agnostic
  candidates; external train-only views can expand hard negatives after
  the 60-pair small gate passes.
- No new experiment or full529 run was started from this literature-only
  round.

## 2026-12-28 14:37 | SOLA-style raw-token small gate closed

- First rerun was invalid: independent review found the nominal mean arm
  did not share object attention, track-text attention, score head, or
  paired random initialization. It is retained as invalid evidence only.
- Repaired matched control: 100 training videos, 9 held-out videos, 72
  clips, 2,145 tracks; identity labels are clip-mean mask IoU >= 0.5.
  Sequence versus mean differs only in temporal MHA over K=8.
- Result: sequence real/shuffled clip-macro AUROC `0.92298 / 0.92896`
  (drop `-0.00599`), Top-1 on all 72 clips `27.78%`, and sequence versus
  mean AUROC `+0.07450` but Top-1 only `+2.78pp`. Independent audit
  confirmed the arithmetic and matched control.
- The predeclared shuffle-drop and Top-1 gates fail. Decision:
  `STOP_REPRESENTATION_ROUTE`; do not run exchange-text, Oracle-gate,
  full529, or threshold/epoch scans on this representation.
- Reopen condition: a new mechanism must supply a genuinely pretrained
  text-conditioned dense visual/mask representation, not another head on
  raw SAM3 pointer/memory plus RoBERTa.

## 2026-12-28 15:26 | Multi-semantic SAMWISE decoder prompt route: inconclusive

- Built an independent process-local interface that captures full adapted
  text tokens after CMT, leaves original state/CMT/memory unchanged, and
  injects `[CLS,entity,action,relation]` into the shared mask decoder.
- M0 untrained probe: 20 pairs, paired both baseline `60%`, repeat_cls4
  `60%`, rule semantic `55%`, role-permuted `55%`; true/permuted margins
  indistinguishable. No untrained role-prompt gain.
- M1 naive run was invalid (semantic loss `5.24 -> 72.4 -> 93.6` and an
  evaluation sign bug). M1b zero-init `out_proj` + final LayerNorm run was
  measured after fixing current-clip mask filtering and identity AUROC:
  baseline / repeat_cls4 / semantic paired both `65/65/55%`, AUROC
  `0.8756/0.8525/0.8425`, target IoU `0.6032/0.5772/0.5193`.
- Nominal gate FAIL. Because semantic training loss still spiked to
  `41.63`, classify as engineering/optimization INCONCLUSIVE, not B/C
  mechanism rejection. No full529 or external evaluation.
- Reopen only with exact K8 clips, a stabilized/bounded interface using
  the 464 verified moments, and a new predeclared contract. Do not scan
  epochs, thresholds, or module sizes on this run.

## 2026-12-28 15:45 | SSA joint-alignment pre-audit: BLOCKED

- Read `DOT_SSA_MVP_TASKBOOK_2026-12-28.md` and verified official
  `Tavarich/SSA` commit `02f4046`: four ordered stage adapters are
  required, not a single res4 adapter.
- Wrote `PREREGISTRATION_DRAFT.md` v3 and `asset_provenance.json` with
  exact input/resize/padding/mask mapping, matched four-stage branch
  controls, S0/S1 leakage separation and fixed S1 scores/gates.
- Independent audit returned `BLOCKED_ASSET_AND_ADAPTER_SOURCE`:
  `open_clip_torch` is missing, exact ConvNeXt-Large FC-CLIP weights are
  not downloaded/verified, and no admissible trained SSA adapter source
  is selected. The hf-mirror HEAD is reachable but is not an asset gate.
- No SSA GPU job or feature extraction was started. Next gate is asset
  acquisition/hash verification plus a reviewer-approved adapter source
  choice; until then, keep this route blocked rather than calling it
  mechanism NO-GO.

## 2026-12-28 16:18 | P1/P2 frozen CCMF R0 (source pass, external blocked)

- Reopened the original P1/P2 route under the explicit rescue taskbook.
  Used only the frozen 2026-12-18 models and saved source OOF score
  tables; no fold-model in-sample scoring, no new training, no official
  submission.
- Seven model hashes matched the frozen manifest. Coverage hard assertions
  passed: 529 tasks, 28,247 unique frames, contiguous `frame_pos`, exact
  label/score alignment.
- Source exact96 macro J&F: P1 `61.2677108`; `clear_only +0.446874`;
  `a_only +1.107328`; `b_only +0.257517`; `ccmf_only +1.364845`;
  `full_no_b +1.553683`; `full +1.827290`. The full and full_no_b values
  reproduce the old frozen numbers to zero floating-point difference.
- The full gain is not uniform: fixed `natural32` is `+0.492611`, while
  `high_p1_ge80` is `-0.596397` (CI `[-1.0155, -0.2456]`) and worst
  task is `-27.9177`. The result is not promotable without risk repair.
- External R0 diagnosed a concrete blocker: exact 436/512/496/573 frozen
  feature tables are absent for DAVIS/YTVOS train; existing
  `p2_cross_domain_train_v3` has a different adopted-P1 schema. The
  earlier three-frame DAVIS mask mismatch was a parity-checker index bug;
  corrected true linked-slot indexing gives zero differences on sampled
  DAVIS and YTVOS videos.
- Artifacts and independent audit: `experiments/p1p2_ccmf_rescue_mvp_v1/`.

## 2026-12-28 R1 pixel-correction value objective | gate FAIL

- Scope: exactly one targeted learning-objective test on the old candidate
  pool and 496 clean features. No threshold sweep, epoch sweep, feature
  addition, candidate rewrite, or official/external label read.
- Fixed sample: 260 r1-train tasks (52 per video fold), video-isolated
  fresh32, R0 diagnostics excluded from fitting, high-P1 diagnostic 210.
  The fixed source gate required natural `+1.8`, error24 `+3.0`, all folds
  positive, value beating old matched, A preservation, high-P1
  preservation, and AUROC improvement.
- Run2 predictions were preserved and independently replayed after a
  J/F-vs-J&F unit bug in the raw report was found. Corrected values:
  - `value_matched`: r1-train `-0.3018`, fresh32 `-0.7770`,
    error24 `+2.4341`, high-P1 `-0.7070`;
  - folds `-1.6288 / +0.2859 / +0.1450 / +0.5914 / -0.9024`;
  - AUROC worse than old matched on both natural slices;
  - explicit A head recovered only 0/1 IoU-qualified r1 examples.
- Independent audit: **PASS for the evaluation replay; gate FAIL**.
- Decision: `STOP_PIXEL_CORRECTION_OBJECTIVE`. Do not tune this objective
  or reopen threshold/epoch loops. R0 `full +1.827290` remains historical
  source-only evidence because natural32 and high-P1 already failed.

## 2026-12-28 delayed target commitment diagnostic | no causal signal

- Question: could delaying P1→candidate commitment while accumulating
  K=8 evidence improve target selection without losing high-P1/natural
  gains? Read-only diagnostic used frozen CCMF scores and exact96
  train529 only; no training, no new threshold, no sealed splits.
- Baseline reproduction was exact for R0 `ccmf_only`, `a_only`, `b_only`.
  Fixed causal policies relative to m0 all529:
  `wait8 -0.018912`, same-branch `roll8 -0.044311`, same-branch
  `persist2 -0.095693`; no policy met the positive all529 criterion.
- Oracle first-positive timing headroom was `+0.390179` all529 and
  `+0.320129` high-P1, but it is non-deployable; all-negative-action
  removal headroom was `+0.723999/+0.540652`, which measures ranking
  filtering rather than waiting.
- 117 tasks had a good candidate before first positive commit (median
  recognition lag 15 frames), 352 tasks had a good candidate but never
  connected to a positive commit, and late-positive prefix P1 J&F was
  only 38.19. Waiting keeps a weak P1 while useful candidates are already
  present.
- Verdict: `ORACLE_HEADROOM_NOT_CAUSALLY_OPERATIONALIZED`. Stop the
  delayed-accumulator idea for current P1/P2 features; do not add a wait
  gate. Reopen only with a new identity/ranking signal, not more time or
  another persistence threshold.

## 2026-12-28 SAMWISE memory/no-memory identity audit | signal found

- Read-only audit on the fixed 100 train-side same-video different-target
  counterfactual pairs with current-K8 clips; no training, threshold
  scan, candidate change, or sealed split. M0 baseline parity was exact
  on all 40 overlapping query rows.
- No-memory internal support: AUROC `0.8741`, primary/alternate
  `0.79/0.91`, paired-both `0.72`; memory branch `0.8451`,
  `0.74/0.83`, paired `0.61`; final P1 `0.8428`, `0.73/0.84`,
  paired `0.61`. Dual mean (`0.8706/0.67`) and CME weighting
  (`0.8614/0.66`) do not beat no-memory alone.
- Complementarity over 200 real queries: both correct `155`, memory-only
  `2`, no-memory-only `15`, both wrong `28`; mean branch mask IoU
  `0.7830`, pointer cosine `-0.0839`. CME p_no_mem `0.2127` does not
  arbitrate identity-correct branch cases.
- Text controls: no-memory real abs margin `0.578` vs neutral `0.225`
  and shuffled `0.234`; A preference near chance on controls. Internal
  text-conditioned signal exists.
- Decision: keep P1/P2 claims frozen; next evidence-bearing step is a
  lightweight identity head over SAMWISE no-memory internal features
  with memory-path disagreement as secondary context, not a branch
  average or new hard gate. Full529 natural deployment gain and external
  generalization remain unverified.

## 2026-12-29 | Full793 scope fixed; dev32 frozen-output P1 gate rejected

- User fixed the source objective at native full793 `57.1 -> >=61.5`
  (`+4.4`); internal P1 must remain inside SAMWISE and cannot reuse old
  external P1/P2 architecture.
- Built deterministic 32-video dev32 slice and verified output-neutral
  same-forward M/L capture against original `eval_checkpoint.py` with the
  frozen baseline snapshot (J/F/J&F exact).
- Native/M dev32 `62.7661`; expression/frame/clip oracles
  `66.8062 / 67.8378 / 67.5850`, so headroom exists.
- Zero-fit branch utility, simple weighted logistic, enhanced
  feature/pointer/temporal logistic, and train64-fit/dev32-held-out
  logistic all failed actual dev32 J&F (`-2.246 / -1.873 / -2.354 /
  -3.148`). No full793 run.
- Stop the "freeze baseline + glue gate" P1 implementation. Keep the
  internal dual-branch route open only for a trained baseline-internal
  representation/decision mechanism; no old external architecture.
- Dev32 identity/pixel decomposition: perfect P1 identity-switch oracle
  `+3.0164` expression-macro, P2 same-identity oracle `+0.6191`, full
  fixed-replay branch oracle `+4.0401` expression / `+5.0718` frame.
  Therefore a P1-only frozen gate is structurally insufficient for the
  full793 `+4.4` objective; next work must train internal identity
  representation and keep a P2 same-identity/both-wrong recovery path.
- Follow-up tests closed the remaining frozen-readout variants:
  rank-8 bilinear pooled-feature head inverted sign across dev32/dev64;
  clip-level logistic was negative on train OOF and dev64; naive CMC
  skip-conflict memory writing was `-1.065` on dev32. No full793 run.
  Stop adding gates to frozen SAMWISE representations; next route must
  alter the learned internal representation or a different causal
  control point.

## 2026-12-28 19:23 | Internal pooled text-instance binding MVP failed

- Frozen manifest: 20 unseen-video pairs (40 real queries), four per fold;
  video-disjoint from fixed100, natural32/excluded diagnostics, and
  conflict17. Manifest SHA256:
  `d0f10a14907dcf5ef23d135e1998a4d73488879744620cf04bed1463c6cd60`.
- Same-forward extraction captured memory/no-memory `pix_feat`, all three
  CMT `ca_V2T` pre/post maps, projected full CMT tokens, and final branch
  masks. All 80 role-runs passed hook/plain binary, raw, bank, and gate
  parity.
- Frozen score equal-averaged top-3 token cosine from mask-pooled memory,
  no-memory, and finest-CMT features. It failed every substantive gate:
  hard-negative AUROC `0.46596` (<0.80), real-minus-shuffled `-0.03404`,
  swap reversal `2/20`, bidirectional top-1 `0/20`, and was worse than
  native mask support (`0.85205`, `13/20`, `7/20`).
- Component diagnostics also failed (`s_mem 0.433`, `s_nomem 0.529`,
  `s_cmt 0.439`, history difference `0.425`). This is valid B evidence
  against direct cosine pooling in the captured 256-d spaces, not a
  claim that internal cross-attention itself is useless.
- Decision: close this representation without weight/threshold search;
  no train529 OOF expansion. Next work requires a genuinely different
  pretrained interaction/supervision mechanism, not another pooled-cosine
  variant of these tensors.

## 2026-12-28 | Dense phrase, direct full tokens, and candidate rescoring closed

- Dense phrase-patch extraction was output-neutral, but learned and
  fixed-linear readouts failed train64 video-grouped OOF and dev did not
  unlock.
- Direct full CMT tokens into the original mask decoder were rejected on
  full train64 (`-7.148 J&F`, all folds negative).
- Candidate mask-decoder self-consistency showed a real ranking signal
  (`rec_iou` train AUROC `0.667`, deviation `+0.522`), but fixed-sign
  switching failed dev32 (`-1.019`), and a train-OOF calibrated selector
  also failed dev32 (`-1.114`, 0 wins/3 losses).
- Stop condition reached for frozen-output branch arbitration. Do not
  add another threshold or gate. Future work must target clip-level
  action payoff or a learned baseline-internal representation.

