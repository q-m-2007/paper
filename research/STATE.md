# ICME / RVOS Research State

Updated: 2026-12-28 02:06 CST

- Current route: strict causal K=8 multi-decoding point-track generation
  followed by language-based identity re-identification.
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
- Running: `clip_reseed_track_full409_v1` on GPU1–3. Never touch GPU0.
- Selectability audit: best frame-level keep/replace AUROC about `0.58`;
  no no-training deployable selector. G1 remains closed.
- Sealed: valid793, v4, extra223, YTVOS/DAVIS valid, official hidden test.

