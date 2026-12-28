# Full793 Native SAMWISE Same-Forward Dual-Branch Audit

Date: 2026-12-28. Read-only diagnostic; no training and no model change.

## Scope

- Dataset: MeViS v1 `valid_u` full 793 expressions over 50 videos and
  49,836 expression-frames, using the original-resolution local GT in
  `valid_u/mask_dict.json`.
- Native checkpoint: `weights/samwise_mevis.pth`.
- Baseline code snapshot: `models/samwise.py.bak_causalprompt_20261207`
  (SHA256 `c90f62e4be64c45fc0d304dc1563b32793bc29c1c68771d6dde4f3126f03a928`),
  matching the historical `eval_K8_gate0_off` / full793 report.
- Frozen baseline reference: `J=53.7864979`, `F=60.3165298`,
  `J&F=57.05151385`, `793` expressions, `49,836` expression-frames.
- Evaluation protocol: identical to
  `code/SAMWISE/experiments/eval_checkpoint.py`; frames are processed in
  causal K=8 chunks from frame 0, output logits are bilinearly resized to
  each video's original resolution, thresholded at 0.5, and scored with
  `db_eval_iou` / `db_eval_boundary`. Expression-macro J/F/J&F is the
  acceptance aggregate. GPU0 is untouched; only GPU1/2/3 are used.

## Observed Quantities

At every arrived frame, in the same forward:

1. `native`: the exact output of the baseline model.
2. `M`: `decoder_out_w_mem.masks` immediately after the memory decoder,
   before `apply_decision` and before memory write. History is the native
   memory history.
3. `L`: `decoder_out_no_mem.masks` at the same frame, reusing the native
   call when CME invokes it, otherwise computed as a pure observation
   under inference and after restoring all transient model state.

The observer must be output-neutral. On the full run, native expression
metrics must reproduce the frozen baseline exactly (floating tolerance
`1e-8`). A hook/plain parity check is also run on fixed smoke expressions.

Recorded per-frame fields include M/L/native original-resolution J, F,
J&F, exact96 masks, GT presence/area fraction, predicted area, mask
presence, M/L IoU, oracles, CME invocation/margin/decision, branch
objectness and mask-IoU predictions, and observation-only status.

## Diagnostic Aggregates

- Full793 native, M-only fixed replay, L-only fixed replay.
- Expression, frame, and K8-clip fixed-replay oracles. These are
  non-deployable upper bounds because later memory feedback is not
  replayed after a hypothetical switch.
- M-only/L-only/both/neither target coverage at J >= 0.5.
- GT-empty false-fill counts and rates.
- Error buckets by GT area fraction, target presence, M/L overlap, CME
  invocation, and which branch is better.
- Worst expression/frame losses for M and L relative to native.

No threshold, rule, or P1 policy is selected in this audit. Its purpose
is to measure how much of the `57.1 -> 61.5` (`+4.4`) full793 target is
mathematically reachable from the baseline's native dual-branch outputs
before designing the internal P1 mechanism.
