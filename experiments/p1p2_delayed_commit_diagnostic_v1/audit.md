# Independent Audit

Verdict: **PASS for the delayed-commitment diagnostic; verdict
`ORACLE_HEADROOM_NOT_CAUSALLY_OPERATIONALIZED` confirmed**.

The independent auditor recomputed from `out/per_task.csv` and
`out/diagnostic_arrays.npz` and checked the full source alignment:

- `m0` reproduced R0 CCMF-only, A-only and B-only values exactly.
- `frame_task/frame_pos` are task-contiguous; all 529 tasks and 28,247
  frames are present.
- `wait8`, same-branch `roll8`, and same-branch `persist2` use only
  current and arrived history. Oracle policies were kept out of the
  causal-signal decision.
- The audit independently reproduced all policy deltas, bootstrap
  intervals, oracle headroom, timing counts, and the recognition-lag
  statistics.
- The fixed causal policies did not meet the positive all529 gain
  condition; the verdict follows the contract.
- Local and remote hashes of the report, per-task CSV, diagnostic arrays,
  script, and contract match `out/manifest.json`.

The audit also confirmed that JSON `p1_jf` was not mixed with exact96
labels; only `p1_nonempty/always_nonempty` flags were read from records,
while all J&F metrics came from `exact96_jf.npz`.
