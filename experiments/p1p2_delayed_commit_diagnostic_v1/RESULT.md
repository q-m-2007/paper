# P1/P2 Delayed Target Commitment Diagnostic

## Verdict

- **Status:** completed; **no causal delayed-commitment signal**.
- **Evidence class:** B/C. Waiting to accumulate current evidence does not
  improve all529, while the timing oracle shows only a small non-deployable
  headroom.
- **Decision:** do not train a delayed accumulator or add a wait gate on the
  present P1/P2 features.
- Only `train529` was read. No model fitting, threshold search, candidate
  generation, external valid split, or sealed split was used.

## Baseline Reproduction

The frozen no-CLEAR CCMF policy `m0` reproduced the R0 arms exactly:

| Policy | R0 expected | Diagnostic m0 |
|---|---:|---:|
| CCMF only (A+B) | 1.364844875081019 | 1.364844875081019 |
| A only | 1.107327853893506 | 1.107327853893506 |
| B only | 0.257517021187513 | 0.257517021187513 |

Frozen P1 task-macro J&F is `61.26771077677067` on all 529 tasks.
The timing policies use the same score boundary `1.0`, same A gate,
and same candidate pool as R0; only their temporal commitment rule
changes.

## Causal Policies

Values are exact96 task-macro ΔJ&F in percentage points. `wait8` is a
trivial delay control; `roll8` averages the same-branch score over the
arrived K=8 window; `persist2` requires the same branch to pass the
current evidence condition on two consecutive frames.

| Policy | all529 ΔJ&F | relative to m0 | natural32 relative | high-P1 relative |
|---|---:|---:|---:|---:|
| m0 immediate | 1.364845 | 0.000000 | 0.000000 | 0.000000 |
| wait8 | 1.345933 | -0.018912 | -0.041976 | +0.042187 |
| roll8 same branch | 1.320534 | -0.044311 | +0.002988 | +0.069497 |
| persist2 same branch | 1.269152 | -0.095693 | -0.250369 | +0.179344 |

No fixed causal policy has a positive all529 improvement over m0; the
positive all529 95% bootstrap-lower-bound requirement fails. The small
high-P1 improvement from waiting is therefore a tradeoff that loses
overall gain, not a preserved-gain mechanism.

## Timing Oracle Headroom

The three oracle policies use training-side GT only for diagnosis:

| Oracle diagnostic | all529 gain over m0 | high-P1 gain over m0 |
|---|---:|---:|
| stop before first positive m0 action | +0.390179 (CI 0.2691–0.5297) | +0.320129 (CI 0.1526–0.5139) |
| wait for first good candidate | +0.059733 | +0.076515 |
| remove every negative m0 action | +0.723999 | +0.540652 |

The first-positive timing oracle is positive but not sufficient to make
this a deployable mechanism: even its all529 result is below the
predeclared positive-causal-policy gate because neither causal policy
operation matches it. The all-negative-removal oracle is larger, but it
describes target ranking/filtering, not waiting time.

## Evidence of the Real Bottleneck

- Among 529 tasks, 148 have at least one positive m0 action; 146 have
  their first positive action after frame 0 (median frame `18`,
  normalized median `0.395`). This initially looks like late evidence.
- However, 117 of those tasks already have a positive-gain candidate
  **before** the first positive commit, with median recognition lag
  `15` frames. In 352 tasks a good candidate exists but is never
  committed. The target is often present before the score can identify
  it.
- For late-positive tasks, prefix P1 J&F is `38.194` versus post-prefix
  `42.509`; prefix oracle gap averages `1.127` J&F per task and has
  `8.39` good-candidate frames on average before commit. Waiting keeps
  a weak provisional P1 during exactly the period where a correction is
  available.
- `early8` actions contribute `+0.018912` J&F task-macro, almost all
  risk is in late8 (`+1.345933` aggregate), and early8 has `33` positive
  versus `28` negative action frames. Simple initial warm-up therefore
  protects a little risk but loses overall positive actions.

## Interpretation

The bottleneck is not “the system has not waited long enough.” Current
scores take a long time to commit, but the correct candidate has often
already existed; waiting cannot repair the ranking because the extra
frames mostly contain the same misscoring or weak provisional P1. This
supports the earlier diagnosis that the missing ingredient is
text-to-instance identity/ranking evidence, not temporal patience.

## Artifacts

- `out/report.json`: full metrics, timing structure, oracle diagnostics.
- `out/per_task.csv`: 529 task-level rows.
- `out/diagnostic_arrays.npz`: frame/task flags and timing arrays.
- `out/manifest.json`: hashes of inputs, code, and outputs.
- The first read-only execution was stopped before writing results because
  repeated `npz` decompression in the candidate loop caused a large I/O
  loop. The corrected in-memory load produced the reported outputs; no
  experimental inference or training was involved in that harness failure.
