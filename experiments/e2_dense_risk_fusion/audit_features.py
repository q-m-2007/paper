"""Audit E2 Dense/D5 features for overlap, missingness, and leakage risks."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def corr_abs(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3 or a[mask].std() <= 1e-9 or b[mask].std() <= 1e-9:
        return 0.0
    return float(abs(np.corrcoef(a[mask], b[mask])[0, 1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--r1-gate", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    import joblib

    z = np.load(args.features, allow_pickle=True)
    gate = joblib.load(args.r1_gate)
    old_names = [str(x) for x in z["old_names"]]
    r1_names = list(gate["common_features"])
    r1_idx = [old_names.index(x) for x in r1_names]
    old = z["old_x"][:, r1_idx].astype(np.float32)
    dense = z["dense"].astype(np.float32)
    dense_valid = z["dense_valid"].astype(np.float32)
    d5 = z["d5"].astype(np.float32)
    d5_valid = z["d5_valid"].astype(np.float32)
    dense_names = [str(x) for x in z["dense_names"]]
    dense_valid_names = [str(x) for x in z["dense_valid_names"]]
    d5_names = [str(x) for x in z["d5_names"]]
    d5_valid_names = [str(x) for x in z["d5_valid_names"]]
    groups = {
        "r1_199": (old, r1_names),
        "dense": (dense, dense_names),
        "dense_valid": (dense_valid, dense_valid_names),
        "d5_action": (d5, d5_names),
        "d5_valid": (d5_valid, d5_valid_names),
    }
    seen = {}
    rows = []
    for group, (matrix, names) in groups.items():
        for i, name in enumerate(names):
            values = matrix[:, i]
            finite = np.isfinite(values)
            rounded = np.where(
                finite, np.round(values.astype(np.float64), 8), np.nan
            )
            constant = bool(
                finite.sum() < 2
                or np.nanstd(rounded) <= 1e-9
            )
            signature = None
            if not constant:
                signature = rounded.tobytes()
            duplicate_of = seen.get(signature) if signature else None
            if signature and signature not in seen:
                seen[signature] = f"{group}:{name}"
            max_old_corr = 0.0
            max_old_name = ""
            if group != "r1_199" and finite.sum() >= 3:
                for j, old_name in enumerate(r1_names):
                    c = corr_abs(values, old[:, j])
                    if c > max_old_corr:
                        max_old_corr = c
                        max_old_name = old_name
            rows.append(
                {
                    "group": group,
                    "name": name,
                    "rows": len(values),
                    "missing": int((~finite).sum()),
                    "missing_rate": float((~finite).mean()),
                    "constant": constant,
                    "duplicate_of": duplicate_of or "",
                    "max_abs_corr_with_r1": max_old_corr,
                    "most_correlated_r1_feature": max_old_name,
                    "high_corr_ge_0999": bool(max_old_corr >= 0.999),
                }
            )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "E2_feature_overlap.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    schema = {
        "rows": int(len(z["old_x"])),
        "groups": {
            name: {
                "dim": len(names),
                "missing_rates": [
                    float(row["missing_rate"])
                    for row in rows
                    if row["group"] == name
                ],
                "constant_count": sum(
                    row["constant"] for row in rows if row["group"] == name
                ),
                "duplicate_count": sum(
                    bool(row["duplicate_of"])
                    for row in rows
                    if row["group"] == name
                ),
                "high_corr_r1_count": sum(
                    row["high_corr_ge_0999"]
                    for row in rows
                    if row["group"] == name
                ),
                "names": names,
            }
            for name, (_, names) in groups.items()
        },
        "r1_common_features": r1_names,
        "leakage_boundary": (
            "Dense/D5 are extracted from pre-decision model tensors and "
            "the causal residual region; GT appears only in gain labels."
        ),
    }
    (args.out_dir / "E2_feature_schema.json").write_text(
        json.dumps(schema, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                name: {
                    key: value
                    for key, value in payload.items()
                    if key
                    in (
                        "dim",
                        "constant_count",
                        "duplicate_count",
                        "high_corr_r1_count",
                    )
                }
                for name, payload in schema["groups"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
