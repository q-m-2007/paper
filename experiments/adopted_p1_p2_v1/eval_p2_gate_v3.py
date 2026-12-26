#!/usr/bin/env python3
"""Blind evaluation of a frozen cross-domain P2 gate bundle."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np


def _task_frames(task_id: np.ndarray) -> np.ndarray:
    return np.bincount(
        task_id, minlength=int(task_id.max()) + 1
    ).astype(np.float64)


def _effective(features: np.ndarray, names: list[str]) -> np.ndarray:
    idx = {name: i for i, name in enumerate(names)}
    al = features[:, idx["always_area_frac"]]
    inter = features[:, idx["inter_area_frac"]]
    return (al > 0.0) & (inter < al - 1e-7)


def _predict(model, kind: str, features: np.ndarray) -> np.ndarray:
    if kind in {"reg", "hgb_reg"}:
        return model.predict(features)
    return model.predict_proba(features)[:, 1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--features", type=Path, action="append", required=True)
    parser.add_argument("--dataset", action="append", required=True)
    parser.add_argument("--baseline", type=float, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not (
        len(args.features) == len(args.dataset) == len(args.baseline)
    ):
        raise ValueError("features/dataset/baseline length mismatch")
    bundle = joblib.load(args.bundle)
    names = [str(x) for x in bundle["feature_names"]]
    models = bundle["fold_models"]
    kind = str(bundle["model_kind"])
    threshold = float(bundle["threshold"])
    report = {
        "bundle": {
            "version": bundle["version"],
            "model": bundle["model_name"],
            "model_kind": kind,
            "threshold": threshold,
        },
        "datasets": {},
    }
    for path_s, dataset, baseline in zip(
        args.features, args.dataset, args.baseline
    ):
        with np.load(path_s, allow_pickle=True) as z:
            data = {k: z[k] for k in z.files}
        file_names = [str(x) for x in data["feature_names"].astype(str)]
        file_index = {name: i for i, name in enumerate(file_names)}
        missing = [name for name in names if name not in file_index]
        if missing:
            raise RuntimeError(
                ("missing feature columns", dataset, missing)
            )
        features = data["features"][
            :, [file_index[name] for name in names]
        ].astype(np.float32)
        if not np.isfinite(features).all():
            raise RuntimeError(("non-finite features", dataset))
        delta = data["delta_union"].astype(np.float64)
        task_id = data["task_id"].astype(np.int64)
        frame_pos = data["frame_pos"].astype(np.int64)
        effective = _effective(features, names)
        pred = np.mean(
            [_predict(model, kind, features) for model in models],
            axis=0,
        ).astype(np.float64)
        selected = effective & (pred >= threshold)
        task_frames = _task_frames(task_id)
        evaluation_frames = task_frames.copy()
        if dataset.lower().startswith("ytvos"):
            selected &= frame_pos > 0
            evaluation_frames = np.maximum(evaluation_frames - 1.0, 1.0)
        effective_eval = effective.copy()
        if dataset.lower().startswith("ytvos"):
            effective_eval &= frame_pos > 0
        values = np.where(selected, delta, 0.0)
        per_task = (
            np.bincount(
                task_id, weights=values, minlength=len(evaluation_frames)
            )
            / np.maximum(evaluation_frames, 1.0)
        )
        ungated = (
            np.bincount(
                task_id,
                weights=np.where(effective_eval, delta, 0.0),
                minlength=len(evaluation_frames),
            )
            / np.maximum(evaluation_frames, 1.0)
        )
        mean_delta = float(per_task.mean())
        report["datasets"][dataset] = {
            "baseline_exact96": float(baseline),
            "gated_macro_delta": mean_delta,
            "gated_exact96": float(baseline + mean_delta),
            "ungated_union_macro_delta": float(ungated.mean()),
            "selected_frames": int(selected.sum()),
            "effective_frames": int(effective_eval.sum()),
            "win_tasks_gt_0p5": int((per_task > 0.5).sum()),
            "loss_tasks_lt_minus_0p5": int((per_task < -0.5).sum()),
            "win_tasks_pos": int((per_task > 0).sum()),
            "loss_tasks_neg": int((per_task < 0).sum()),
            "worst_task": float(per_task.min()),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
