"""Apply the frozen train529 P2-A gate to valid793 action deltas."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np


def task_scores(frame_jf, task, n_tasks, task_frames):
    sums = np.bincount(task, weights=frame_jf, minlength=n_tasks)
    return sums / np.maximum(task_frames, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", type=Path, required=True)
    ap.add_argument("--feature-views", type=Path, required=True)
    ap.add_argument("--frame-deltas", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    bundle = joblib.load(args.gate)
    fv = np.load(args.feature_views, allow_pickle=True)
    names = [str(x) for x in fv["feature_names_semantic_b_clip"]]
    common = bundle["common_features"]
    index = [names.index(x) for x in common]
    p1_nonempty = fv["p1_nonempty"].astype(bool)
    always_nonempty = fv["always_nonempty"].astype(bool)
    a_selected = (~p1_nonempty) & always_nonempty
    rows = np.flatnonzero(a_selected)
    x = fv["x_semantic_b_clip"][rows][:, index].astype(np.float32)
    pred = bundle["model"].predict(x).astype(np.float32)
    keep = pred >= float(bundle["threshold"])
    a_gate = np.zeros(len(a_selected), dtype=bool)
    a_gate[rows[keep]] = True

    fd = np.load(args.frame_deltas, allow_pickle=True)
    task = fd["task_id"].astype(np.int64)
    p1_jf = fd["p1_jf"].astype(np.float64)
    delta = fd["deltas"].astype(np.float64)
    p1_nonempty_fd = fd["p1_nonempty"].astype(bool)
    always_nonempty_fd = fd["always_nonempty"].astype(bool)
    b_selected_fd = fd["b_selected"].astype(bool)
    if not np.array_equal(a_selected, (~p1_nonempty_fd) & always_nonempty_fd):
        raise RuntimeError("A action alignment mismatch")
    n_tasks = int(task.max()) + 1
    task_frames = np.bincount(task, minlength=n_tasks)

    current = p1_jf.copy()
    current[a_selected] += delta[a_selected, 0]
    current[b_selected_fd] += delta[b_selected_fd, 1]

    gated = p1_jf.copy()
    gated[a_gate] += delta[a_gate, 0]
    gated[b_selected_fd] += delta[b_selected_fd, 1]

    p1_task = task_scores(p1_jf, task, n_tasks, task_frames)
    current_task = task_scores(current, task, n_tasks, task_frames)
    gated_task = task_scores(gated, task, n_tasks, task_frames)
    report = {
        "version": "mevis_valid793_p2a_gated_transfer_v1",
        "threshold": float(bundle["threshold"]),
        "actions": {
            "original_a": int(a_selected.sum()),
            "kept_a": int(a_gate.sum()),
            "rejected_a": int((a_selected & ~a_gate).sum()),
            "b_unchanged": int(b_selected_fd.sum()),
        },
        "metrics": {
            "p1": float(p1_task.mean()),
            "current_p2": float(current_task.mean()),
            "a_gated_b_current": float(gated_task.mean()),
            "delta_vs_p1_current": float((current_task - p1_task).mean()),
            "delta_vs_p1_gated": float((gated_task - p1_task).mean()),
            "delta_gated_vs_current": float((gated_task - current_task).mean()),
            "paired_video_std": float((gated_task - current_task).std()),
        },
        "per_expression": {
            "p1": p1_task.tolist(),
            "current_p2": current_task.tolist(),
            "gated": gated_task.tolist(),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
