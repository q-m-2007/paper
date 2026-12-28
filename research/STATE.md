# ICME / RVOS Research State

Updated: 2026-12-28 15:26 CST

- Current route status: stopped at the five-fold selector gate. The
  full529 causal candidate pool and its audits are complete, but no causal
  selector met the required actual `ΔJ&F >= +1.8` with all folds positive.
- Frozen P1 reference: MeViS train529 folds 1–4, all-frame exact96
  expression-macro J&F `60.09645`; strict GT-present task-macro `58.45724`.
- Static pure AMG+grid K=8 Gate 0: FAIL. Frame/one-to-one instance recall
  `66.33%`; GT-Oracle fixed single track `46.85083`; GT-Oracle fixed set
  `64.62320` is non-deployable.
- Failure buckets: late-birth `47.82%` of unmatched instance-frames,
  frame0 miss `37.56%`, post-match drift `14.62%`; small targets `53.12%`.
- Causal clip-start reseed keyframe MVP: static-first 48-candidate union
  +`16.06pp` over static, 21/0/27 W/L/T, CI `[+9.40,+23.50]pp`.
- 48-task clip-local tracker MVP: static recall `32.10%` vs same-budget
  static-priority union `58.74%`, task mean `+23.27pp`, CI
  `[+16.06,+31.07]pp`, 32/0/16 W/L/T, all folds positive.
- Task5 8/16/24 prefix parity: PASS on all record/track arrays;
  `future_clip_violations=0`.
- Full529 strict-K8 pool is complete: static pure fold0 `120/120`,
  clip-reseed fold0 `120/120`, linked full529 `529/529`, sorted union
  `529/529`, and v2 audit PASS on every integrity/config/frame-order check.
- Full529 sorted-union exact96 audit (GT-present task macro): P1
  `59.83933`, new-pool per-frame oracle `83.12230` (`+23.28297`), fixed
  four-track-set GT oracle `74.72474` (`+14.88541`), single-track GT oracle
  `52.63671` (`-7.20261`). Oracle results are diagnostic only.
- Full529 candidate feature table: `1,386,333` rows over `529` tasks and
  `28,247` frames; candidate OOF AUROC `0.75961` (folds `0.75883 / 0.75291
  / 0.75227 / 0.74953 / 0.79584`).
- Five-fold actual selector results: strongest listwise MLP `+0.05891`
  J&F but folds `-0.05655 / -0.19294 / +0.31036 / +0.06098 / +0.24137`
  (worst fold `-0.19294`); geometric/motion HGB best `+0.0055`, not all
  folds positive; raw `obj_ptr/maskmem` text-attention transformer
  `-1.90291`, all folds negative.
- Rejected causal signals: crop-CLIP top-1 (`-34.46` full / `-36.20`
  motion J&F on 409), MaskCLIP patch-pool (`-29.52` mask full / `-28.73`
  mask motion), top-k OOF-score union (`-5.61` at k=1 to `-31.20` at k=8).
- Clean causal clip-set oracle audit (v3/v4, full529, exact96):
  v3 `replace_k4` is `+19.08392` all-frame / `+22.76858`
  GT-present task macro; v4 `--p1-nonempty-only` still gives
  `+14.42542` / `+16.31758`, with all five folds positive.  Independent
  audit PASSED the empty-set fix, causal clip grouping, denominator and
  part aggregation.  These are GT-oracle diagnostics, not deployable gains.
- v2 `replace` mixed GT-oracle empty actions into set selection (about
  `+8.87` J&F of the all-frame number); it is invalid for set-selector
  claims.  v3/v4 fixed this by requiring a non-empty selected set and
  v4 additionally freezes every P1-empty frame.
- Causal clip set selector MVP is CLOSED as a negative result.  With the
  audited 65-feature contract and five-fold video-grouped OOF, actual
  exact96 ΔJ&F was: A1 replace k=1 `-1.45845`; A2 replace k<=4
  `-1.57914`; A2-safe fallback `-1.51695`; A3 union P1 k<=4
  `-0.71148`.  Risk slices degraded, so no arm passed.
- Active mainline: causal text-conditioned track identity recognition.
  The 100-pair same-video different-target counterfactual MVP is
  complete.  On Qwen3-VL 4B offline diagnostic (NOT deployable), all
  100 pairs were counterbalanced for A/B role:
  - current `clip4`: correct-text A acc `64%` [54,74], swapped-text B
    acc `69%` [60,78], paired both correct `40%`, correct-minus-swap
    margin shift `+0.539` CI `[0.378,0.699]`, text-order sensitivity
    `77%`;
  - offline `fullvideo4`: correct `64%`, swapped `64%`, paired both
    `38%`, margin shift `+0.500` CI `[0.335,0.662]`, sensitivity `68%`.
  Current clip is not information-poor: full-video context did not
  improve correct-text accuracy.  The bottleneck is the causal
  mask-region text representation and its A/B position/color bias
  (`role-swap consistency` only `69.7%`), not missing temporal evidence.
- Diagnostic Oracle-gated gain on the 100 selected clips for Qwen
  correct-text decisions is `+14.916` mean clip J&F (full-video
  `+15.640`); primary-candidate perfect Oracle is `+30.461`.  These
  selected clips already isolate candidate recall/quality and are NOT
  a deployable full529 estimate.
- Config provenance gap disclosed: `build_sorted_union_tracks_v1.py`
  records union `config_cpu_connected_components=False`, while linked
  inputs were mixed `True 96 / False 433`.  Audit found negligible
  relation to oracle gain and no causal/denominator effect, but formal
  reports must preserve the source config.
- Follow-up direction: natural-distribution Top-16 semantic reranking
  with a frozen VLM; executed and stopped by gate below.
- Top-16 causal semantic reranking MVP is complete and STOPPED by the
  predeclared gate.  Frozen HGB-L1 shortlist has `3278` clips / `52441`
  records and perfect Top16 +P1 Oracle `+3.56113`.  On full529, frozen
  Qwen3-VL 4B offline tournament (same visual permutation for all text
  controls) gave actual / Oracle-gated ΔJ&F:
  - real text: `-6.35510` / `+0.71261` (5 folds `+0.636 / +0.585 /
    +0.767 / +0.873 / +0.737`; W/L/T `216/0/313`; video bootstrap
    `[+0.537, +0.899]`);
  - no text: `-7.87207` / `+0.79943`;
  - swapped text: `-7.88690` / `+0.47930`.
  Text has a real effect on raw decisions (`real-no_text` actual CI
  `[+0.84,+2.21]`; `real-swapped` actual CI `[+0.67,+2.42]`), but the
  VLM's selected Top-1 + Oracle gate is only `+0.713 < +1.8`; route is
  closed and no risk-threshold fitting or cross-domain tuning is started.
  Independent audit confirms evaluation arithmetic, 529 denominator,
  risk slices and bootstrap; it also marks the shortlist protocol
  non-compliant under strict K=8 because numeric persistent `object_id`
  was present in HGB input and tie-break.  Boundary-ID reversal changes
  Top16 Oracle by only `0.00294` J&F, so the stop conclusion is retained
  for this implementation but is not a universal claim about all strict
  K=8 Top-16 semantic rerankers.
- Historical best verified comparable result remains the audited 409-only
  `clip_set_selector_v2` IoU 2-epoch margin-1.25 arm: `+0.41130` J&F
  (folds `+0.42565 / +0.00230 / +0.04818 / +1.10666`); it is not a
  full529 five-fold result and is still `1.38870` below the target.
- No official evaluation was run; `v4`, `extra223`, `valid793`, external
  valid splits and official hidden test remain sealed. GPU0 untouched.
- Selectability audit: the candidate score ranks candidates substantially
  better than random, but the clip-level KEEP/replace decision remains the
  failure point. G1 remains closed.
- Sealed: valid793, v4, extra223, YTVOS/DAVIS valid, official hidden test.

## 2026-12-28 14:15 candidate-selection diagnosis

- Closed-route logs: `1519` clips have a positive-gain candidate, but
  only `212` select the oracle-best candidate (`14.0%`); `679` select a
  negative candidate, `512` keep P1, `116` select a suboptimal positive.
  `800` lose the best candidate in a group and `507` in the final.
- Gain labels are contaminated by tolerant boundary F: `9092/63632`
  hybrid and `6898/23642` pure beneficial rows occur when no candidate has
  GT IoU>=0.5 on that frame.  One tiny boundary-only mask receives
  `+21.62` J&F with GT IoU `0.0`.
- Small pure-SAM3 direct identity probe (`115941` rows, `100` training
  videos, `9` held-out videos): clip Top-1 chance `3.9%`, track-only
  `17.9%`, real text `21.4%`, random text `21.4%`.  It learns a visual
  prior but no text-identity binding.  Single-candidate offline Qwen also
  fails four typical cases (correct rank `34/37`, `15/36`, `17/39`, `8/18`).
- No full test is authorized from these results.  The next small probe
  must test a mask-region phrase-to-track binding head on frozen dense
  visual features with full text tokens, not another raw-token or
  multi-candidate VLM variant.
- Mask-region phrase binding small gate COMPLETED and FAILED:
  hard80 identity AUROC `0.4983` (required >=0.80), shuffled-caption
  AUROC `0.5187` (no 0.10 drop), phrase vs mean AUROC gain `+0.0061`
  (required >=0.05), Top-1 gain `+6.43pp` (required >=10pp).  Decision:
  STOP_REPRESENTATION_ROUTE; no swap gate, Oracle gate, or full529 run.
- Literature review complete: successful primary methods do not use
  frozen gain-ranked post-hoc heads.  SOLA preserves per-frame SAM2 object
  tokens, full RoBERTa tokens, temporal/object attention and mIoU identity
  pseudo-labels; SAMWISE/ReferDINO fuse text into dense visual/mask
  features; DeRVOS decouples consistent trajectory generation from
  multimodal understanding.  The only recommended next bounded route is
  a SOLA-style causal sequential track selector on the language-agnostic
  pure candidate bank, with external train-only views only after the
  small gate.

## 2026-12-28 14:37 SOLA-style causal identity small gate

- Completed a matched small-sample SOLA-style probe on the pure
  AMG+grid identity dataset: `100` training videos (`429` clips) and
  `9` held-out videos (`72` clips, `56` positive). Labels are clip-mean
  mask IoU `>= 0.5`, not J&F gain.
- The first rerun was invalidated by independent review because its
  nominal mean arm omitted shared modules and did not share random
  initialization. It is retained only as an invalid artifact.
- The repaired experiment changes only temporal MHA over K=8 versus
  active-frame mean. Shared modules, initialization, epoch order,
  object/text cross-attention and score head are matched; dropout is 0.
- Sequence real-text clip-macro AUROC is `0.92298`; shuffled text is
  `0.92896` (drop `-0.00599`, required `>= +0.10`). Sequence Top-1 on
  all 72 clips is `0.27778`; matched mean is `0.25000` (`+2.78pp`,
  required `>= +10pp`).
- Temporal attention itself improves clip-macro AUROC by `+0.07450`
  over mean pooling, but the score is invariant to caption replacement
  and selects the target in only `35.71%` of the 56 positive clips.
- Valid verdict: `STOP_REPRESENTATION_ROUTE`. No exchange-text,
  Oracle-gate, or full529 run was started. Raw SAM3 pointer/memory tokens
  with RoBERTa cannot bind captions to same-scene instances.
- Artifacts and independent audit:
  `experiments/upstream_candidate_recovery_v1/sola_identity_small_matched_v2/`.
  Data and official sealed splits remain untouched; GPU0 untouched.

## 2026-12-28 15:26 SAMWISE multi-semantic prompt interface

- Implemented a process-local multi-token prompt interface around SAMWISE:
  capture full adapted text tokens after CMT, preserve original state and
  memory/CME paths, and inject a four-token
  `[CLS,entity,action,relation]` sparse prompt into the frozen mask decoder.
  The trainable adapter has `397,056` parameters; backbone/CMT/decoder
  parameters are frozen.
- M0 untrained rule-role probe on 20 fixed train529 pairs: frozen CLS and
  repeated CLS both paired `60%`, rule semantic and role-permuted slots both
  paired `55%`; true and permuted margins were numerically identical
  (`0.4113`). Untrained role tokens do not help this decoder.
- M1b trained fold0: 80 training pairs/4 epochs, 20 held-out fold0 pairs.
  Corrected audited held-out metrics (baseline / repeat_cls4 / semantic):
  primary `75/75/70%`, alternate `90/90/85%`, paired both `65/65/55%`,
  identity AUROC `0.8756/0.8525/0.8425`, target IoU
  `0.6032/0.5772/0.5193`.
- Measurement and isolation audit: PASS; nominal gate: FAIL
  (`paired_both` is `-10pp` vs repeat, IoU is `-8.39pp` vs baseline).
  Semantic training loss still spiked to `41.63` at epoch 3 while repeat
  stayed `1.46-1.86`, so the round is classified as
  **INCONCLUSIVE / optimization failure**, not valid B/C evidence against
  role prompts.
- First M1 run was invalidated by loss divergence and an evaluation sign
  bug; it is retained under `m1_invalid_v1/`. Corrected raw query rows are
  in `m1b_fold0_eval_audited_v2/report.json`.
- No full529, external-domain, or official evaluation was run. Next attempt
  must use exact 8-frame clips, the 464 verified training moment labels,
  and a new predeclared stability/decoder-adaptation contract; do not scan
  epochs or thresholds on this invalid setup.

## 2026-12-28 15:45 SSA joint-alignment pre-audit blocked

- Located and read the new official taskbook
  `DOT_SSA_MVP_TASKBOOK_2026-12-28.md` (SHA256
  `3f3cbc500f6f6464b3bdb474628f1a440b7b41214a23d44f997535d7b4fc03e1`);
  no same-mechanism SSA job is running and GPU1-3 remain idle.
- Official SSA code checked at `Tavarich/SSA` commit
  `02f404674bae3a88099cae9509b1b7826e8f86b1`: `ClipStageAdapterV2`
  runs sequentially at res2/res3/res4/res5 and uses dual sentence/word
  branches plus visual residual/gate.
- Pre-audit contract v3 and asset provenance were written under
  `experiments/upstream_candidate_recovery_v1/ssa_joint_alignment_mvp_v1/`.
  It fixes preprocessing/padding, current-clip mask mapping, short clips,
  branch-compute matching, raw scoring, no-text semantics, S0/S1 split
  isolation, S1 decision policy and quantitative gates.
- Independent audit verdict: **BLOCKED_ASSET_AND_ADAPTER_SOURCE**.
  `open_clip_torch` and exact `convnext_large_d_320` LAION weights are
  absent; `hf-mirror.com` HEAD is reachable but nothing was downloaded or
  installed. LAION weights do not supply trained SSA adapters, and a
  random-init frozen adapter is not admissible as SSA evidence.
- No SSA S0/S1 experiment, feature extraction, full529, external, or
  official evaluation was launched. Sealed splits and GPU0 untouched.

## 2026-12-28 16:18 P1/P2 frozen CCMF R0

- Switched back to the explicit P1/P2 rescue taskbook. The frozen
  2026-12-18 `P2-frozen-empty-a-ccmf-v1` manifest and all seven model
  SHA256 values matched the remote files.
- Exact cached source replay used saved video-grouped OOF scores, not
  full-fold model ensembles on training rows. Coverage passed at
  529 tasks / 28,247 unique frames.
- Source results: frozen P1 `61.2677108`; `clear_only +0.446874`;
  `a_only +1.107328`; `b_only +0.257517`; `ccmf_only +1.364845`;
  `full_no_b +1.553683`; `full +1.827290` (exact match to the frozen
  record, all five folds positive).
- Risk result: `high_p1_ge80` (210 tasks) is `-0.596397` for `full`,
  bootstrap 95% CI `[-1.0155, -0.2456]`, worst task `-27.918`.
  Fixed `natural32` is only `+0.492611`; fixed `error24` is `+28.462270`.
- External R0 is blocked. DAVIS/YTVOS train caches have original P1
  decisions, K8 masks and DINO evidence, but not the exact 436/512/496/573
  frozen P2 feature tensors. The different-schema adopted-P1
  `p2_cross_domain_train_v3` pack was not substituted.
- The earlier DAVIS `boxing-fisheye` three-frame mismatch was a
  parity-checker index bug; true linked-slot indexing gives zero
  differences on the sampled DAVIS and YTVOS two-video checks. External
  R0 remains blocked only by missing exact frozen feature tensors, not by
  the sampled P1 cache rollback.
- Independent audit: `PASS` for the frozen source replay only; no
  promotion, main-code change or official submission. Current safe action:
  keep P1; do not enable the frozen P2 globally. Next bounded source target
  is the B component, because B-only is weak and the high-P1 slice is the
  observed regression.

## 2026-12-28 P1/P2 R1 pixel-correction objective: completed, gate FAIL

- The single allowed targeted R1 objective test was implemented under
  `experiments/p1p2_r1_component_correction_v1/` with the exact old
  217,036-row candidate pool, 496 clean features, fixed 260-task
  video-grouped OOF sample, video-isolated `fresh32`, and 210-task
  high-P1 diagnostic. No threshold/epoch scan, new candidate generator,
  sealed split, external valid split, or official evaluation was used.
- Run1 was a pre-fit harness failure (`KeyError: task_exp_id` from the
  wrong metadata object) and is preserved under `run1_harness_failure/`.
  Run2 trained and saved models/predictions, but its evaluation mixed
  J/F fractions `[0,1]` with CLEAR percentage units `[0,100]`; raw
  `run2/r1_report.json` is retained as invalid for metrics.
- Evaluation-only replay from unchanged run2 predictions corrected the
  unit formula to `J&F = 0.5*(J+F)` and passed independent audit.
  Corrected `value_matched` deltas: `r1_train260 -0.301762`,
  `fresh32 -0.777048`, `error24 +2.434112`, `high-P1 -0.707034`.
  `old_matched` on the same slices: `+0.178375`, `-0.291802`,
  `+6.092745`, `-0.454349`. Five r1-train folds were
  `-1.6288 / +0.2859 / +0.1450 / +0.5914 / -0.9024`.
- Candidate positive-vs-nonpositive AUROC was worse than old on both
  natural slices (`r1 0.5088 vs 0.6045`; `fresh 0.4815 vs 0.5716`).
  Explicit A heads selected only one r1 frame with IoU>=0.5 precision
  `0/1`, versus frozen A `40/166` (`0.241` precision).
- Gate decision: `STOP_PIXEL_CORRECTION_OBJECTIVE` (evidence class B).
  R0 full source replay `+1.827290` remains non-promoted because its
  fixed `natural32 +0.492611` and high-P1 `-0.596397` slices fail.
  Current safe deployment remains frozen P1; official and external
  confirmation remain unrun.

## 2026-12-28 P1/P2 delayed target commitment diagnostic: negative timing signal

- Read-only diagnostic on the exact old 217,036-row candidate pool,
  frozen `min(v3,v5)` score, fixed K=8 cache, exact96 labels and train529
  only. `m0` reproduced R0 `ccmf_only 1.364844875`, `a_only 1.107327854`,
  and `b_only 0.257517021` exactly. No model fitting, threshold scan,
  candidate change, or sealed split was used.
- Fixed causal accumulation did not improve all529: `wait8 -0.018912`,
  `roll8_same_branch -0.044311`, `persist2_same_branch -0.095693`
  relative to `m0`. `roll8`/`persist2` had positive high-P1 relative
  deltas (`+0.0695/+0.1793`) but lost overall and failed the positive
  all529 bootstrap-lower-bound gate; `persist2` degraded natural32
  (`-0.2504`).
- GT-only oracle headroom: stop before first positive m0 action
  `+0.390179` all529 / `+0.320129` high-P1; remove all negative actions
  `+0.723999 / +0.540652`. The first oracle is positive but not
  deployably realized; the larger all-negative oracle is ranking/filter
  headroom, not timing.
- 148 tasks had positive m0 actions; 146 first became positive after
  frame 0 (median frame 18), but 117 already had a good candidate before
  commit (median recognition lag 15 frames), and 352 had a good
  candidate never committed. Late-positive prefix P1 J&F was 38.19,
  prefix oracle gap 1.127/task, and 8.39 good-candidate frames were
  present before commit. Waiting keeps a weak provisional P1 while the
  target candidate is already available.
- Verdict: `ORACLE_HEADROOM_NOT_CAUSALLY_OPERATIONALIZED`. Do not train
  a delayed accumulator on these features. This is C evidence that
  target identity/ranking, not waiting time, is the bottleneck.

## 2026-12-28 SAMWISE internal memory/no-memory identity audit

- Read-only audit on the fixed 100 train-side same-video different-target
  counterfactual pairs (400 current-K8 queries; 2,504 valid candidate
  frames), using physical GPU1/2/3 only. No training, threshold search,
  candidate change, or sealed split access. M0 baseline parity on the
  40 overlapping query rows is exact (`max abs support diff=0`).
- The no-memory branch is the strongest internal evidence on this
  diagnostic: target-other AUROC `0.8741`, primary/alternate accuracy
  `0.79/0.91`, paired-both `0.72`; memory branch `0.8451`, `0.74/0.83`,
  paired `0.61`; final P1 `0.8428`, `0.73/0.84`, paired `0.61`.
  Simple dual mean is `0.8706 / 0.67` and CME-weighted is
  `0.8614 / 0.66`; neither beats no-memory alone.
- Complementary real queries: both correct `155/200`, memory-only `2/200`,
  no-memory-only `15/200`, both wrong `28/200`. Mean branch mask IoU
  `0.7830`, pointer cosine `-0.0839`; CME mean p_nomem `0.2127` does
  not separate memory-only from no-memory-only correct cases.
- Text controls for no-memory support: real abs margin `0.578` vs
  neutral `0.225` and cross-video shuffled `0.234`; neutral/shuffled
  A-preference near chance `0.48/0.47`. The internal signal is
  text-conditioned, but this is a GT-enriched mechanism diagnostic, not
  natural full529 J&F or cross-domain proof.
- Next implication: investigate a lightweight identity head using
  SAMWISE's no-memory internal query/mask features and memory-path
  disagreement as secondary evidence; do not simply average branches or
  trust the current CME arbitration. No selector integration is claimed.

## 2026-12-28 19:23 SAMWISE internal identity-binding small MVP

- Frozen 20-pair / 40-query video-disjoint sample (`4` pairs per fold),
  excluding all videos from fixed100, natural32/its excluded tasks, and
  conflict17. Strict causal K=8 from frame 0; no training or threshold
  tuning; GPU0 untouched.
- Captured both decoder-branch pixel features and all three CMT `ca_V2T`
  pre/post response maps plus projected full text tokens for real,
  same-video swapped, neutral, and cross-video shuffled captions.
- Engineering parity: `80/80` role-runs exact on all-frame binary masks,
  raw max diff `0.0`, bank state, and gate statistics.
- Pre-registered zero-fit internal score failed decisively: real
  hard-negative AUROC `0.46596`, swap reversal `2/20`, bidirectional
  top-1 `0/20`; swapped AUROC `0.53404`; neutral/shuffled `0.500`.
  Components were all weak (`s_mem 0.433`, `s_nomem 0.529`,
  `s_cmt 0.439`). Same-candidate native mask support was `0.85205`
  hard-negative AUROC, `13/20` swap reversal, `7/20` bidirectional.
- Decision: **STOP this pooled-cosine text-instance binding
  representation**. Do not expand to train529 OOF and do not tune token
  aggregation, weights, or thresholds. Artifacts are under
  `experiments/samwise_native_identity_binding_small_v1/`.

## 2026-12-29 full793 P1 scope and dev32 proof

- Correct final source target is native SAMWISE full793 (`valid_u`,
  793 expressions / 49,836 expression-frames) `57.1 -> >=61.5`
  (`+4.4 J&F`); official hidden valid remains `>=51.5`. Do not substitute
  train529 exact96 metrics for the full793 source gate.
- Full793 was not run. Built a frozen 32-expression / 32-video dev slice
  (2,239 expression-frames) and verified the same-forward observer against
  the original eval script with the frozen baseline snapshot: J/F/J&F
  differences `0.0 / 1.4e-14 / 0.0`.
- Dev32 native/M `J&F=62.7661`; expression/frame/clip fixed-replay
  oracles `66.8062 / 67.8378 / 67.5850` (`+4.040 / +5.072 / +4.819`).
- Frozen-output internal P1 gates all lost actual dev32 J&F: zero-fit
  branch utility `-2.2458`; dev32-LOVO weighted logistic `-1.8731`;
  enhanced feature/pointer/temporal LOVO `-2.3540`; train64-fit and
  dev32-held-out `-3.1485`. Train64 video-grouped OOF was `-0.3340`.
- Conclusion: the dual branch has enough mathematical headroom, but a
  small glue gate over frozen M/L summary outputs is not effective and
  should not be taken to full793. Continue P1 only by training the
  baseline-internal representation/decision path itself; do not add
  external candidates or old P1/P2 architecture.
- Dev32 decomposition shows a perfect P1 identity-only oracle is
  `65.7825` (`+3.0164` expression-macro), a P2 same-identity quality
  oracle is `+0.6191`, and the full fixed-replay branch oracle is
  `+4.0401` expression-macro (`+5.0718` frame). On this slice even a
  perfect identity-switch P1 cannot alone meet the full793 `+4.4`
  target; internal identity training plus a P2 same-identity correction
  path (or other both-wrong recovery) is required.
- Follow-up closure: pooled `pix_feat`/prompt CLS features gave only
  `0.54-0.55` conflict AUROC; a rank-8 bilinear head was positive on one
  dev slice (`+0.129`) and negative on the other (`-0.048`); clip-level
  logistic arbitration was negative on train OOF and dev64; naive CMC
  skip-conflict memory writing lost `-1.065` on dev32. Frozen-output P1
  gates and naive memory-write gating are now closed; do not run full793.

## 2026-12-28 dense phrase / full token / candidate rescore round

- Built dense causal patch packs and projected CMT tokens for
  train64/dev32/dev64 with exact native smoke parity.
- Learned dense phrase adapter (`-1.605` train64 OOF; fold0 train AUROC
  `0.999` vs held-out `0.459`) and fixed 9-statistic dense linear probe
  (`dense_all -0.069`) failed. Close dense readout on frozen features.
- Passing full CMT tokens directly into the original mask decoder failed
  on full train64: `-7.148 J&F`, 18/42/4 W/L/T, all five folds negative.
  The first-shard `+7.35` was sampling bias.
- Candidate mask-decoder self-consistency `rec_iou` had train64 OOF
  `+0.522` (all folds positive) but dev32 `-1.019` despite AUROC `0.759`.
  A train-OOF calibrated logistic gave train `+0.105`, dev32 `-1.114`
  (0/3/29 W/L/T). High ranking AUROC did not convert to positive switch
  payoff.
- Decision: stop frozen-output branch selection variants; no full793
  run. Next work must optimize clip/expression action payoff or modify
  the learned internal representation.

