#!/usr/bin/env python3
"""Train a compact causal P2 union gate on train529 OOF only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _task_frames(task_id: np.ndarray) -> np.ndarray:
    n = int(task_id.max()) + 1
    return np.bincount(task_id, minlength=n).astype(np.float64)


def _macro_delta(
    delta: np.ndarray,
    task_id: np.ndarray,
    task_frames: np.ndarray,
    selected: np.ndarray,
) -> float:
    values = np.where(selected, delta, 0.0)
    per_task = (
        np.bincount(task_id, weights=values, minlength=len(task_frames))
        / np.maximum(task_frames, 1.0)
    )
    return float(per_task.mean())


def _effective(data: dict[str, np.ndarray]) -> np.ndarray:
    names = [str(x) for x in data["feature_names"]]
    idx = {name: i for i, name in enumerate(names)}
    al = data["features"][:, idx["always_area_frac"]]
    inter = data["features"][:, idx["inter_area_frac"]]
    return (al > 0.0) & (inter < al - 1e-7)


def _fold_assignments(data: dict[str, np.ndarray]) -> np.ndarray:
    task_id = data["task_id"].astype(np.int64)
    n_tasks = int(task_id.max()) + 1
    task_video = np.empty(n_tasks, dtype=object)
    task_fold = np.full(n_tasks, -999, dtype=np.int64)
    for t in range(n_tasks):
        rows = np.flatnonzero(task_id == t)
        vals = np.unique(data["task_fold"][rows].astype(np.int64))
        if len(vals) != 1:
            raise RuntimeError(("inconsistent task fold", t, vals))
        task_fold[t] = int(vals[0])
        task_video[t] = str(data["task_video"][rows[0]])
    video_folds: dict[str, set[int]] = {}
    for video, fold in zip(task_video, task_fold):
        video_folds.setdefault(str(video), set()).add(int(fold))
    if any(len(v) != 1 for v in video_folds.values()):
        raise RuntimeError("task folds leak videos")
    if set(task_fold.tolist()) != set(range(5)):
        raise RuntimeError(("unexpected task folds", sorted(set(task_fold.tolist()))))
    return task_fold


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.train, allow_pickle=True) as z:
        data = {k: z[k] for k in z.files}
    features = data["features"].astype(np.float32)
    if not np.isfinite(features).all():
        raise RuntimeError("non-finite training features")
    delta = data["delta_union"].astype(np.float64)
    task_id = data["task_id"].astype(np.int64)
    task_frames = _task_frames(task_id)
    task_fold = _fold_assignments(data)
    frame_fold = task_fold[task_id]
    effective = _effective(data)
    weights = 1.0 / np.maximum(task_frames[task_id], 1.0)
    # Normalize weights over effective training frames.
    weights = weights / max(float(weights[effective].mean()), 1e-8)
    y_bin = (delta > 0.5).astype(np.int32)
    train_rows = np.flatnonzero(effective)
    print(
        json.dumps(
            {
                "frames": int(len(delta)),
                "effective_frames": int(effective.sum()),
                "tasks": int(len(task_frames)),
                "positive_effective_rate": float(y_bin[train_rows].mean()),
                "ungated_union_macro_delta": _macro_delta(
                    delta, task_id, task_frames, effective
                ),
            },
            indent=2,
        ),
        flush=True,
    )

    model_specs = {
        "lr_c0.05": lambda: make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.05, max_iter=3000, solver="lbfgs", random_state=20261226
            ),
        ),
        "lr_c0.2": lambda: make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.2, max_iter=3000, solver="lbfgs", random_state=20261226
            ),
        ),
        "hgb_clf": lambda: HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.05,
            max_leaf_nodes=7,
            min_samples_leaf=80,
            l2_regularization=50.0,
            early_stopping=False,
            random_state=20261226,
        ),
        "hgb_reg": lambda: HistGradientBoostingRegressor(
            max_iter=120,
            learning_rate=0.05,
            max_leaf_nodes=7,
            min_samples_leaf=80,
            l2_regularization=50.0,
            early_stopping=False,
            random_state=20261226,
        ),
    }
    classifier_thresholds = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]
    reg_thresholds = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
    report = {"models": {}}
    best = None
    for model_name, factory in model_specs.items():
        oof = np.full(len(delta), np.nan, dtype=np.float32)
        fold_models = []
        for fold in range(5):
            fit_rows = train_rows[frame_fold[train_rows] != fold]
            val_rows = train_rows[frame_fold[train_rows] == fold]
            model = factory()
            if model_name == "hgb_reg":
                model.fit(
                    features[fit_rows],
                    delta[fit_rows].astype(np.float32),
                    sample_weight=weights[fit_rows],
                )
                oof[val_rows] = model.predict(features[val_rows])
            else:
                fit_kwargs = {"sample_weight": weights[fit_rows]}
                if hasattr(model, "steps"):
                    fit_kwargs = {
                        f"{model.steps[-1][0]}__sample_weight": weights[fit_rows]
                    }
                model.fit(
                    features[fit_rows],
                    y_bin[fit_rows],
                    **fit_kwargs,
                )
                oof[val_rows] = model.predict_proba(features[val_rows])[:, 1]
            fold_models.append(model)
        valid_oof = np.isfinite(oof[train_rows]).all()
        if not valid_oof:
            raise RuntimeError(("missing OOF", model_name))
        auc = (
            float(roc_auc_score(y_bin[train_rows], oof[train_rows]))
            if len(np.unique(y_bin[train_rows])) > 1
            else 0.5
        )
        thresholds = (
            reg_thresholds if model_name == "hgb_reg" else classifier_thresholds
        )
        rows = []
        for threshold in thresholds:
            selected = effective & (oof >= threshold)
            rows.append(
                {
                    "threshold": float(threshold),
                    "macro_delta": _macro_delta(
                        delta, task_id, task_frames, selected
                    ),
                    "actions": int(selected.sum()),
                }
            )
        best_row = max(rows, key=lambda x: x["macro_delta"])
        report["models"][model_name] = {
            "auroc": auc,
            "threshold_scan": rows,
            "best": best_row,
        }
        # Select model strictly by train OOF macro delta; tie-break simpler LR.
        key = (best_row["macro_delta"], 0 if model_name.startswith("lr_") else -1)
        if best is None or key > best["key"]:
            best = {
                "key": key,
                "model_name": model_name,
                "threshold": float(best_row["threshold"]),
                "macro_delta": float(best_row["macro_delta"]),
                "fold_models": fold_models,
                "oof_auroc": auc,
            }
        print(
            json.dumps(
                {
                    "model": model_name,
                    "auroc": auc,
                    "best": best_row,
                }
            ),
            flush=True,
        )
    if best is None:
        raise RuntimeError("no model")
    report["selected"] = {
        "model": best["model_name"],
        "threshold": best["threshold"],
        "oof_macro_delta": best["macro_delta"],
        "oof_auroc": best["oof_auroc"],
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "train529_gate_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    joblib.dump(
        {
            "version": "p2_gate_v2",
            "model_name": best["model_name"],
            "threshold": best["threshold"],
            "feature_names": data["feature_names"].astype(str).tolist(),
            "fold_models": best["fold_models"],
            "selected": report["selected"],
        },
        args.out_dir / "p2_gate_v2_bundle.joblib",
    )
    print(json.dumps(report["selected"], indent=2))


if __name__ == "__main__":
    main()
