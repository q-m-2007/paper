# Causal Object-Query Referring Mask Tracker

Phase-1 architecture scaffold for a strictly causal referring video mask
model.

Current implementation:

- trainable DINOv2-S visual encoder (no frozen image features);
- trainable CLIP text transformer;
- 32 learned object queries with visual/text cross-attention;
- 128x128 mask head;
- per-instance Hungarian matching and no-object classification;
- train split excludes `video_fold(video) == 0`, which is held out for
  train529 fold-0 OOF evaluation.

P2 is implemented as the same model's causal K8 track-set refiner in
`p2_temporal.py`, not as a rule on a frozen P1 output:

- 32 persistent track slots, each holding query state, a 32x32 mask-shape
  token, and an existence state in a K8 causal ring buffer;
- per-slot temporal attention over its own history, followed by current-frame
  visual/text/P1 cross-attention and track-set self-attention;
- explicit existence + complete-mask heads for each track slot; multi-instance
  targets are represented as a matched track set rather than a union rule;
- P1 object queries are randomly dropped during training so P2 learns to
  recover independently instead of copying P1;
- P2 is trained with clip-level track matching and a detached-history,
  track-decoder-truncated BPTT schedule, while the current frame remains
  end-to-end differentiable through DINOv2, CLIP text, and both P1/P2 heads.

Run the P2 smoke:

```bash
python train_caqt_p2.py --smoke
```

No future frames, online LLMs, frozen action gates, or post-hoc P2-A/P2-B
rules are used.
