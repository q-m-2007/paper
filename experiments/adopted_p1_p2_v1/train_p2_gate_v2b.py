#!/usr/bin/env python3
"""Train the mask-geometry-only P2 gate on train529 OOF."""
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DROP_FEATURES = {
    "p1_quality",
    "always_quality",
    "always_object_score",
}


def _task_frames(task_id: np.ndarray) -> np.ndarray:
    return np.bincount(
        task_id, minlength=int(task_id.max()) + 1
    ).astype(np.float64)


def _effective(features: np.ndarray, names: list[str]) -> np.ndarray:
    idx = {name: i for i, name in enumerate(names)}
    al = features[:, idx["always_area_frac"]]
    inter = features[:, idx["inter_area_frac"]]
    return (al > 0.0) & (inter < al - 1e-7)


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.train, allow_pickle=True) as z:
        data = {k: z[k] for k in z.files}
    all_names = [str(x) for x in data["feature_names"]]
    keep = [i for i, name in enumerate(all_names) if name not in DROP_FEATURES]
    names = [all_names[i] for i in keep]
    features = data["features"][:, keep].astype(np.float32)
    delta = data["delta_union"].astype(np.float64)
    task_id = data["task_id"].astype(np.int64)
    task_frames = _task_frames(task_id)
    task_fold = np.empty(int(task_id.max()) + 1, dtype=np.int64)
    for t in range(len(task_fold)):
        vals = np.unique(data["task_fold"][task_id == t].astype(np.int64))
        if len(vals) != 1:
            raise RuntimeError(("inconsistent fold", t, vals))
        task_fold[t] = int(vals[0])
    video_folds: dict[str, set[int]] = {}
    for t in range(len(task_fold)):
        row = int(np.flatnonzero(task_id == t)[0])
        video_folds.setdefault(str(data["task_video"][row]), set()).add(
            int(task_fold[t])
        )
    if any(len(v) != 1 for v in video_folds.values()):
        raise RuntimeError("video fold leakage")
    frame_fold = task_fold[task_id]
    effective = _effective(features, names)
    weights = 1.0 / np.maximum(task_frames[task_id], 1.0)
    weights = weights / max(float(weights[effective].mean()), 1e-8)
    y_bin = (delta > 0.5).astype(np.int32)
    train_rows = np.flatnonzero(effective)
    print(
        json.dumps(
            {
                "features": names,
                "effective_frames": int(effective.sum()),
                "ungated_union_macro_delta": _macro_delta(
                    delta, task_id, task_frames, effective
                ),
            },
            indent=2,
        ),
        flush=True,
    )

    specs = {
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
    clf_thresholds = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]
    reg_thresholds = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
    report = {"models": {}}
    best = None
    for name, factory in specs.items():
        oof = np.full(len(delta), np.nan, dtype=np.float32)
        fold_models = []
        for fold in range(5):
            fit_rows = train_rows[frame_fold[train_rows] != fold]
            val_rows = train_rows[frame_fold[train_rows] == fold]
            m = factory()
            if name == "hgb_reg":
                m.fit(
                    features[fit_rows],
                    delta[fit_rows].astype(np.float32),
                    sample_weight=weights[fit_rows],
                )
                oof[val_rows] = m.predict(features[val_rows])
            elif hasattr(m, "steps"):
                m.fit(
                    features[fit_rows],
                    y_bin[fit_rows],
                    logisticregression__sample_weight=weights[fit_rows],
                )
                oof[val_rows] = m.predict_proba(features[val_rows])[:, 1]
            else:
                m.fit(
                    features[fit_rows],
                    y_bin[fit_rows],
                    sample_weight=weights[fit_rows],
                )
                oof[val_rows] = m.predict_proba(features[val_rows])[:, 1]
            fold_models.append(m)
        if not np.isfinite(oof[train_rows]).all():
            raise RuntimeError(("missing OOF", name))
        auc = float(roc_auc_score(y_bin[train_rows], oof[train_rows]))
        thresholds = reg_thresholds if name == "hgb_reg" else clf_thresholds
        scan = []
        for threshold in thresholds:
            selected = effective & (oof >= threshold)
            scan.append(
                {
                    "threshold": float(threshold),
                    "macro_delta": _macro_delta(
                        delta, task_id, task_frames, selected
                    ),
                    "actions": int(selected.sum()),
                }
            )
        best_row = max(scan, key=lambda x: x["macro_delta"])
        report["models"][name] = {"auroc": auc, "scan": scan, "best": best_row}
        key = (best_row["macro_delta"], 0 if name.startswith("lr_") else -1)
        if best is None or key > best["key"]:
            best = {
                "key": key,
                "name": name,
                "threshold": float(best_row["threshold"]),
                "macro_delta": float(best_row["macro_delta"]),
                "auc": auc,
                "fold_models": fold_models,
            }
        print(json.dumps({"model": name, "auroc": auc, "best": best_row}), flush=True)
    report["selected"] = {
        "model": best["name"],
        "threshold": best["threshold"],
        "oof_macro_delta": best["macro_delta"],
        "oof_auroc": best["auc"],
        "features": names,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "train529_gate_v2b_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    joblib.dump(
        {
            "version": "p2_gate_v2b_mask_only",
            "model_name": best["name"],
            "threshold": best["threshold"],
            "feature_names": names,
            "fold_models": best["fold_models"],
            "selected": report["selected"],
        },
        args.out_dir / "p2_gate_v2b_bundle.joblib",
    )
    print(json.dumps(report["selected"], indent=2))


if __name__ == "__main__":
    main()
