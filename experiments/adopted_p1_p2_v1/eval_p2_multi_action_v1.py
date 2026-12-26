#!/usr/bin/env python3
"""Evaluate a frozen multi-action P2 bundle on held-out feature tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np


def _predict_proba(models, X: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((len(X), n_classes), dtype=np.float64)
    for model in models:
        probs = model.predict_proba(X)
        out[:, model.classes_.astype(np.int64)] += probs / len(models)
    return out


def _task_frames(task_id: np.ndarray) -> np.ndarray:
    return np.bincount(
        task_id, minlength=int(task_id.max()) + 1
    ).astype(np.float64)


def _effective(X: np.ndarray, names: list[str]) -> np.ndarray:
    idx = {name: i for i, name in enumerate(names)}
    return X[:, idx["p1_always_iou"]] < 1.0 - 1e-7


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--features", type=Path, action="append", required=True)
    parser.add_argument("--deltas", type=Path, action="append", required=True)
    parser.add_argument("--dataset", action="append", required=True)
    parser.add_argument("--baseline", type=float, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not (
        len(args.features) == len(args.deltas) == len(args.dataset) == len(args.baseline)
    ):
        raise ValueError("input list length mismatch")
    bundle = joblib.load(args.bundle)
    model_names = [str(x) for x in bundle["feature_names"]]
    action_order = [str(x) for x in bundle["action_order"]]
    threshold = float(bundle["threshold"])
    report = {
        "bundle": {
            "model": bundle["model_name"],
            "action_order": action_order,
            "threshold": threshold,
        },
        "datasets": {},
    }
    for features_path, deltas_path, dataset, baseline in zip(
        args.features, args.deltas, args.dataset, args.baseline
    ):
        with np.load(features_path, allow_pickle=True) as z:
            f = {k: z[k] for k in z.files}
        with np.load(deltas_path, allow_pickle=True) as z:
            d = {k: z[k] for k in z.files}
        if not np.array_equal(f["task_id"], d["task_id"]):
            raise RuntimeError(("task alignment", dataset))
        if not np.array_equal(f["frame_pos"], d["frame_pos"]):
            raise RuntimeError(("frame alignment", dataset))
        file_names = [str(x) for x in f["feature_names"].astype(str)]
        index = {name: i for i, name in enumerate(file_names)}
        missing = [name for name in model_names if name not in index]
        if missing:
            raise RuntimeError(("missing features", dataset, missing))
        X_all = f["features"].astype(np.float32)
        X = X_all[:, [index[name] for name in model_names]]
        effective = _effective(X_all, file_names)
        probs = _predict_proba(
            bundle["fold_models"], X, len(action_order)
        )
        action = np.argmax(probs, axis=1)
        confidence = np.max(probs, axis=1)
        selected = effective & (action > 0) & (confidence >= threshold)
        task_id = f["task_id"].astype(np.int64)
        frame_pos = f["frame_pos"].astype(np.int64)
        task_frames = _task_frames(task_id)
        if dataset.lower().startswith("ytvos"):
            selected &= frame_pos > 0
            effective &= frame_pos > 0
            task_frames = np.maximum(task_frames - 1.0, 1.0)
        row_delta = np.zeros(len(action), dtype=np.float64)
        for class_index, action_name in enumerate(action_order):
            if action_name == "base":
                continue
            rows = action == class_index
            row_delta[rows] = d[f"delta_{action_name}"][rows]
        values = np.where(selected, row_delta, 0.0)
        per_task = (
            np.bincount(
                task_id, weights=values, minlength=len(task_frames)
            )
            / np.maximum(task_frames, 1.0)
        )
        action_counts = {
            action_name: int(
                (selected & (action == class_index)).sum()
            )
            for class_index, action_name in enumerate(action_order)
            if class_index > 0
        }
        report["datasets"][dataset] = {
            "baseline_exact96": float(baseline),
            "gated_macro_delta": float(per_task.mean()),
            "gated_exact96": float(baseline + per_task.mean()),
            "selected_frames": int(selected.sum()),
            "effective_frames": int(effective.sum()),
            "action_counts": action_counts,
            "win_tasks_pos": int((per_task > 0).sum()),
            "loss_tasks_neg": int((per_task < 0).sum()),
            "win_tasks_gt_0p5": int((per_task > 0.5).sum()),
            "loss_tasks_lt_minus_0p5": int((per_task < -0.5).sum()),
            "worst_task": float(per_task.min()),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
