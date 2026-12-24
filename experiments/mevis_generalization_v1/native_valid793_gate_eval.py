"""Exact native valid793 replay of the train529 P2-A gate using K8 scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", type=Path, required=True)
    ap.add_argument("--feature-views", type=Path, required=True)
    ap.add_argument("--frame-deltas", type=Path, required=True)
    ap.add_argument("--k8-native", type=Path, required=True)
    ap.add_argument(
        "--current-native-baseline", type=float, default=60.70586861114593
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    bundle = joblib.load(args.gate)
    fv = np.load(args.feature_views, allow_pickle=True)
    names = [str(x) for x in fv["feature_names_semantic_b_clip"]]
    common = bundle["common_features"]
    index = [names.index(x) for x in common]
    p1_ne = fv["p1_nonempty"].astype(bool)
    always_ne = fv["always_nonempty"].astype(bool)
    a_selected = (~p1_ne) & always_ne
    a_rows = np.flatnonzero(a_selected)
    pred = bundle["model"].predict(
        fv["x_semantic_b_clip"][a_rows][:, index].astype(np.float32)
    )
    keep = pred >= float(bundle["threshold"])
    a_keep = np.zeros(len(a_selected), dtype=bool)
    a_keep[a_rows[keep]] = True

    fd = np.load(args.frame_deltas, allow_pickle=True)
    task_id = fd["task_id"].astype(np.int64)
    frame_pos = fd["frame_pos"].astype(np.int64)
    b_selected = fd["b_selected"].astype(bool)
    lookup = {
        (int(task_id[i]), int(frame_pos[i])): i
        for i in range(len(task_id))
    }

    n_tasks = int(task_id.max()) + 1
    changes = np.zeros(n_tasks, dtype=np.float64)
    present = 0
    for task in range(n_tasks):
        path = args.k8_native / f"{task:04d}.npz"
        if not path.exists():
            continue
        present += 1
        with np.load(path, allow_pickle=True) as z:
            pos = z["frame_pos"].astype(np.int64)
            p1 = 50.0 * (
                z["p1_j"].astype(np.float64)
                + z["p1_f"].astype(np.float64)
            )
            p2 = 50.0 * (
                z["p2_j"].astype(np.float64)
                + z["p2_f"].astype(np.float64)
            )
        rows = np.asarray(
            [lookup[(task, int(t))] for t in pos], dtype=np.int64
        )
        is_a = a_selected[rows]
        is_keep = a_keep[rows]
        is_b = b_selected[rows]
        old = np.where(is_a | is_b, p2, p1)
        new = np.where((is_a & is_keep) | (~is_a & is_b), p2, p1)
        changes[task] = float(new.mean() - old.mean())
    report = {
        "version": "mevis_valid793_native_p2a_gate_v1",
        "threshold": float(bundle["threshold"]),
        "tasks": n_tasks,
        "native_tasks_present": present,
        "actions": {
            "a_original": int(a_selected.sum()),
            "a_kept": int(a_keep.sum()),
            "a_rejected": int((a_selected & ~a_keep).sum()),
            "b_unchanged": int(b_selected.sum()),
        },
        "native_no_rescue": {
            "current_p2_known_baseline": float(args.current_native_baseline),
            "gain_gated_vs_current": float(changes.mean()),
            "gated_p2": float(args.current_native_baseline + changes.mean()),
            "paired_expression_std": float(changes.std()),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
