# E2-0 R1 reproduction and frozen asset audit

Date: 2026-12-24

## Result

The R1 risk-gate implementation used in the preceding generalization work was
located and frozen for E2 comparison.

## Models and thresholds

| Gate | Features | Train actions | OOF selected | Threshold | SHA-256 |
|---|---|---:|---:|---:|---|
| P2-A | 199 common features | 1,641 | 755 | 19.099237 | `feee03a137f89de9e46faf8394a828fd14aa2f6714e498a63cd9232fb806543f` |
| P2-B | 199 common features | 2,679 | 2,519 | -2.087497 | `983b6a263678b2c468b98d352e44e6b15ab7e7478a47cb25f0c864dc01dd8a34` |

Local frozen copies:

- `mevis_generalization_v1/out/p2a_gate.joblib`
- `mevis_generalization_v1/out/p2b_gate.joblib`

The exact source artifacts are:

- `mevis_generalization_v1/train_p2a_gate_save.py`
- `mevis_generalization_v1/train_p2b_gate_save.py`
- `mevis_generalization_v1/apply_p2_gates_actions.py`
- remote R4 action dataset:
  `reports/p3_r4_audit_v1/out/r4_train529_action_dataset.npz`

## Feature relationship

- P2 `semantic_b_clip`: 205 features.
- `semantic_stable`: 181 features.
- R1 input: 199 features = intersection of the train529 436-feature schema
  and the current `semantic_b_clip` schema.
- Of the 181 stable features, 175 are in R1 and 6 are not.
- R1 contains 24 `clip3` features not present in `semantic_stable`.

The exact ordered feature list is in `out/E2_feature_schema.json`.

## Label and threshold units

R1 trains on `gain_apply`, the local frame J&F difference between executing
the original P2 action and keeping/reverting to P1:

```text
gain_apply = Score(M_execute, GT) - Score(M_reject, GT)
```

The values are percentage-point J&F differences on the 0-100 scale:

- observed range: approximately `[-100, +98.8]`
- median: `+1.42`
- IQR: `[-3.03, +35.56]`

Therefore thresholds `19.099237` and `-2.087497` are in raw J&F points, not
normalized probabilities. A new target or loss calibration must not reuse
these thresholds.

## OOF caveat

R1 models use video-grouped five-fold predictions, but the final threshold was
selected from pooled OOF predictions. E2 therefore treats:

- R1-Frozen as valid for independent transfer only;
- R1-Retrain as the in-domain comparator;
- outer-5 / inner-3 nested CV as required for new feature selection.

The full-train R1 model must not be scored on train529 as if it were OOF.

## Action protocol

- P2-A executes the K8 shadow mask when P1 is empty.
- P2-B executes `P1 OR K8_shadow`.
- Rejecting P2-A restores the empty P1 output and may activate frozen
  Zero-Empty-Rescue.
- Rejecting P2-B restores P1; Rescue normally does not trigger because P1 is
  non-empty.
- R1 changes only action admission and does not modify P1 or memory history.
