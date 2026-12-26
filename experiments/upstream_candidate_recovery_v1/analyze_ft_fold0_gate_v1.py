#!/usr/bin/env python3
"""Video-grouped internal OOF gate for the fine-tuned ReferDINO fold0 model."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from train_referdino_train529_selector_v1 import (
    TASKS,
    build_x,
    evaluate_predictions,
)


def gate_fold(video: str) -> int:
    return int(
        hashlib.sha1(
            ("gate:" + video).encode("utf-8")
        ).hexdigest()[:8],
        16,
    ) % 5


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for path in sorted(args.inputs.glob("ft_*.json")):
        rows.extend(json.loads(path.read_text())["rows"])
    rows.sort(key=lambda row: (int(row["tid"]), int(row["pos"])))
    keys = [(int(row["tid"]), int(row["pos"])) for row in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate rows")
    tasks = json.loads(TASKS.read_text())
    task_frames = np.asarray(
        [int(task["frames"]) for task in tasks], dtype=np.int64
    )
    x, feature_names = build_x(rows)
    p1_jf = np.asarray([row["p1_jf"] for row in rows], dtype=np.float64)
    ref_jf = np.asarray(
        [row["clip_top_jf"] for row in rows], dtype=np.float64
    )
    gain = ref_jf - p1_jf
    folds = np.asarray(
        [gate_fold(str(row["video"])) for row in rows],
        dtype=np.int64,
    )
    raw_zero = np.asarray(
        [int(row["p1_raw_action"]) == 0 for row in rows], dtype=bool
    )
    y_positive = (gain > 0.0).astype(np.int8)
    groups = {
        "query": [
            feature_names.index("top1_query_score"),
            feature_names.index("top2_query_score"),
            feature_names.index("query_score_margin"),
        ],
        "relation": list(range(3, 17))
        + [feature_names.index("raw_0")],
        "all": list(range(len(feature_names))),
    }
    reports = {}
    for group_name, indices in groups.items():
        xx = x[:, indices]
        for model_name in ("ridge", "hgb", "logistic"):
            pred = np.zeros(len(rows), dtype=np.float64)
            for fold in range(5):
                train = folds != fold
                hold = folds == fold
                if model_name == "hgb":
                    model = HistGradientBoostingRegressor(
                        max_iter=120,
                        learning_rate=0.04,
                        max_leaf_nodes=15,
                        min_samples_leaf=100,
                        l2_regularization=50.0,
                        max_features=0.8,
                        random_state=20261227 + fold,
                    )
                    model.fit(
                        xx[train], np.clip(gain[train], -80, 80)
                    )
                    pred[hold] = model.predict(xx[hold])
                else:
                    scaler = StandardScaler().fit(xx[train])
                    train_x = np.clip(
                        scaler.transform(xx[train]), -5, 5
                    )
                    hold_x = np.clip(
                        scaler.transform(xx[hold]), -5, 5
                    )
                    if model_name == "ridge":
                        model = Ridge(alpha=20.0)
                        model.fit(
                            train_x, np.clip(gain[train], -80, 80)
                        )
                        pred[hold] = model.predict(hold_x)
                    else:
                        model = LogisticRegression(
                            C=0.05,
                            max_iter=2000,
                            class_weight="balanced",
                        )
                        model.fit(train_x, y_positive[train])
                        pred[hold] = model.predict_proba(hold_x)[:, 1]
            threshold = 0.5 if model_name == "logistic" else 0.0
            triggered = pred > threshold
            metrics = evaluate_predictions(
                rows,
                p1_jf,
                ref_jf,
                task_frames,
                folds,
                pred,
                threshold,
            )
            # Restrict raw0-only worst fold as well.
            raw0_triggered = triggered & raw_zero
            raw0_chosen = np.where(
                raw0_triggered, ref_jf, p1_jf
            )
            raw0_gains = raw0_chosen - p1_jf
            fold_deltas = {}
            for fold in range(5):
                mask = folds == fold
                if not mask.any():
                    continue
                by_task = {}
                for row, value in zip(
                    [r for r, keep in zip(rows, mask) if keep],
                    raw0_gains[mask],
                ):
                    by_task.setdefault(int(row["tid"]), []).append(
                        float(value)
                    )
                fold_deltas[str(fold)] = float(
                    np.mean(
                        [np.mean(values) for values in by_task.values()]
                    )
                )
            reports[f"{group_name}_{model_name}"] = {
                "threshold": threshold,
                **metrics,
                "raw0_fold_deltas": fold_deltas,
                "raw0_worst_fold": float(
                    min(fold_deltas.values())
                )
                if fold_deltas
                else 0.0,
            }
    report = {
        "scope": {
            "frames": len(rows),
            "tasks": len({int(row["tid"]) for row in rows}),
            "metric": "exact96 J&F, task macro",
            "folds": "video-grouped internal 5-fold gate OOF",
            "model_held_out": True,
            "strictly_causal_k8": True,
            "threshold_search": False,
        },
        "models": reports,
        "feature_names": feature_names,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
