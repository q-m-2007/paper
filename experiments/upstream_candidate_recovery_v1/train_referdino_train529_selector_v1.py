#!/usr/bin/env python3
"""Video-grouped OOF test of ReferDINO clip Top-1 versus P1."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


TASKS = Path(
    "/mnt/data0/qiaomai/Documents/reports/"
    "p1_rgle_v11/out/d17_baseline/tasks.json"
)


def video_fold(video: str) -> int:
    return int(
        hashlib.sha1(video.encode("utf-8")).hexdigest()[:8], 16
    ) % 5


def macro_from_rows(rows: list[dict], value: np.ndarray) -> float:
    by_task: dict[int, list[float]] = {}
    for row, item in zip(rows, value):
        by_task.setdefault(int(row["tid"]), []).append(float(item))
    return float(np.mean([np.mean(values) for values in by_task.values()]))


def action_metrics(
    rows: list[dict],
    chosen_jf: np.ndarray,
    p1_jf: np.ndarray,
    triggered: np.ndarray,
    task_frames: np.ndarray,
) -> dict:
    gains = chosen_jf - p1_jf
    by_task = {}
    base_by_task = {}
    for row, chosen, base in zip(rows, chosen_jf, p1_jf):
        tid = int(row["tid"])
        by_task.setdefault(tid, []).append(float(chosen))
        base_by_task.setdefault(tid, []).append(float(base))
    chosen_macro = float(
        np.mean([np.mean(values) for values in by_task.values()])
    )
    base_macro = float(
        np.mean([np.mean(values) for values in base_by_task.values()])
    )
    selected_gains = gains[triggered]
    return {
        "frames": len(rows),
        "baseline_jf": base_macro,
        "policy_jf": chosen_macro,
        "delta_jf": chosen_macro - base_macro,
        "triggered": int(triggered.sum()),
        "trigger_rate": float(triggered.mean()),
        "wins_gt_0_5": int((selected_gains > 0.5).sum()),
        "losses_lt_minus_0_5": int((selected_gains < -0.5).sum()),
        "ties": int((np.abs(selected_gains) <= 0.5).sum()),
        "triggered_mean_gain": (
            float(selected_gains.mean())
            if len(selected_gains)
            else 0.0
        ),
        "triggered_worst_gain": (
            float(selected_gains.min())
            if len(selected_gains)
            else 0.0
        ),
    }


def build_x(rows: list[dict]) -> tuple[np.ndarray, list[str]]:
    names = [
        "top1_query_score",
        "top2_query_score",
        "query_score_margin",
        "iou_ref_p1",
        "box_iou_ref_p1",
        "log_area_ratio_ref_p1",
        "ref_area_frac",
        "p1_area_frac",
        "ref_clip_stability",
        "p1_quality_mean",
        "p1_quality_max",
        "p1_quality_action",
        "p1_quality_gap",
        "loc_valid",
        "ref_boxfit_loc",
        "p1_boxfit_loc",
        "boxfit_diff_loc",
        "raw_0",
        "raw_1",
        "raw_2",
        "raw_3",
        "raw_4",
        "raw_6",
        "action_0",
        "action_1",
        "action_2",
        "action_3",
        "action_4",
        "action_6",
    ]
    out = []
    for row in rows:
        raw = int(row["p1_raw_action"])
        action = int(row["p1_action"])
        out.append(
            [
                float(row["top1_query_score"]),
                float(row["top2_query_score"]),
                float(row["query_score_margin"]),
                float(row["iou_ref_p1"]),
                float(row["box_iou_ref_p1"]),
                float(row["log_area_ratio_ref_p1"]),
                float(row["ref_area_frac"]),
                float(row["p1_area_frac"]),
                float(row["ref_clip_stability"]),
                float(row["p1_quality_mean"]),
                float(row["p1_quality_max"]),
                float(row["p1_quality_action"]),
                float(row["p1_quality_gap"]),
                float(row["loc_valid"]),
                float(row["ref_boxfit_loc"]),
                float(row["p1_boxfit_loc"]),
                float(row["boxfit_diff_loc"]),
                float(raw == 0),
                float(raw == 1),
                float(raw == 2),
                float(raw == 3),
                float(raw == 4),
                float(raw == 6),
                float(action == 0),
                float(action == 1),
                float(action == 2),
                float(action == 3),
                float(action == 4),
                float(action == 6),
            ]
        )
    return np.asarray(out, dtype=np.float32), names


def evaluate_predictions(
    rows: list[dict],
    p1_jf: np.ndarray,
    ref_jf: np.ndarray,
    task_frames: np.ndarray,
    fold: np.ndarray,
    predicted_gain: np.ndarray,
    threshold: float,
) -> dict:
    triggered = predicted_gain > threshold
    chosen = np.where(triggered, ref_jf, p1_jf)
    overall = action_metrics(
        rows, chosen, p1_jf, triggered, task_frames
    )
    by_fold = {}
    for value in range(5):
        mask = fold == value
        subset_rows = [
            row for row, keep in zip(rows, mask) if keep
        ]
        fold_triggered = triggered[mask]
        by_fold[str(value)] = action_metrics(
            subset_rows,
            chosen[mask],
            p1_jf[mask],
            fold_triggered,
            task_frames,
        )
    active = [
        item["delta_jf"]
        for item in by_fold.values()
        if item["triggered"] > 0
    ]
    overall["by_fold"] = by_fold
    overall["worst_active_fold_delta_jf"] = (
        float(min(active)) if active else 0.0
    )
    overall["all_folds_positive"] = bool(
        active and all(value > 0 for value in active)
    )
    # Restrict changes to old P1 Base frames.
    raw_zero = np.asarray(
        [int(row["p1_raw_action"]) == 0 for row in rows],
        dtype=bool,
    )
    raw_zero_triggered = triggered & raw_zero
    raw_zero_chosen = np.where(
        raw_zero_triggered, ref_jf, p1_jf
    )
    overall["raw_zero_only"] = action_metrics(
        rows,
        raw_zero_chosen,
        p1_jf,
        raw_zero_triggered,
        task_frames,
    )
    return overall


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for path in sorted(args.inputs.glob("ref_*.json")):
        rows.extend(json.loads(path.read_text())["rows"])
    rows.sort(key=lambda row: (int(row["tid"]), int(row["pos"])))
    keys = [(int(row["tid"]), int(row["pos"])) for row in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate rows")
    tasks = json.loads(TASKS.read_text())
    task_frames = np.asarray(
        [int(task["frames"]) for task in tasks], dtype=np.int64
    )
    if len(rows) != int(task_frames.sum()):
        raise RuntimeError(("coverage mismatch", len(rows), task_frames.sum()))

    x, feature_names = build_x(rows)
    p1_jf = np.asarray([row["p1_jf"] for row in rows], dtype=np.float64)
    ref_jf = np.asarray(
        [row["clip_top_jf"] for row in rows], dtype=np.float64
    )
    gain = ref_jf - p1_jf
    fold = np.asarray(
        [video_fold(str(row["video"])) for row in rows], dtype=np.int64
    )
    baseline_macro = macro_from_rows(rows, p1_jf)
    raw_zero = np.asarray(
        [int(row["p1_raw_action"]) == 0 for row in rows], dtype=bool
    )
    gap = np.asarray(
        [float(row["p1_jf"]) < 50.0 for row in rows],
        dtype=bool,
    )
    y_positive = (gain > 0.0).astype(np.int8)
    untied = np.abs(gain) > 0.5

    feature_groups = {
        "query": [
            feature_names.index("top1_query_score"),
            feature_names.index("top2_query_score"),
            feature_names.index("query_score_margin"),
        ],
        "relation": list(range(3, 17)) + [
            feature_names.index("raw_0")
        ],
        "all": list(range(len(feature_names))),
    }
    reports = {}
    for group_name, indices in feature_groups.items():
        xx = x[:, indices]
        for model_name in ("ridge", "hgb", "logistic"):
            pred = np.zeros(len(rows), dtype=np.float64)
            for value in range(5):
                train = fold != value
                hold = fold == value
                if model_name == "hgb":
                    model = HistGradientBoostingRegressor(
                        max_iter=120,
                        learning_rate=0.04,
                        max_leaf_nodes=15,
                        min_samples_leaf=200,
                        l2_regularization=50.0,
                        max_features=0.8,
                        random_state=20261226 + value,
                    )
                    model.fit(xx[train], np.clip(gain[train], -80, 80))
                    pred[hold] = model.predict(xx[hold])
                else:
                    scaler = StandardScaler().fit(xx[train])
                    train_x = np.clip(scaler.transform(xx[train]), -5, 5)
                    hold_x = np.clip(scaler.transform(xx[hold]), -5, 5)
                    if model_name == "ridge":
                        model = Ridge(alpha=20.0)
                        model.fit(train_x, np.clip(gain[train], -80, 80))
                        pred[hold] = model.predict(hold_x)
                    else:
                        model = LogisticRegression(
                            C=0.05,
                            max_iter=2000,
                            class_weight="balanced",
                        )
                        model.fit(train_x, y_positive[train])
                        pred[hold] = model.predict_proba(hold_x)[:, 1]
            threshold = (
                0.5 if model_name == "logistic" else 0.0
            )
            thresholded = pred > threshold
            metrics = evaluate_predictions(
                rows,
                p1_jf,
                ref_jf,
                task_frames,
                fold,
                pred,
                threshold,
            )
            reports[f"{group_name}_{model_name}"] = {
                "threshold": threshold,
                "prediction_auc_gain_gt_0": (
                    float(roc_auc_score(y_positive, pred))
                    if np.std(pred) > 1e-12
                    else None
                ),
                "prediction_auc_untied": (
                    float(
                        roc_auc_score(
                            (gain[untied] > 0).astype(np.int8),
                            pred[untied],
                        )
                    )
                    if np.std(pred[untied]) > 1e-12
                    else None
                ),
                **metrics,
            }

    report = {
        "scope": {
            "dataset": "MeViS train529",
            "frames": len(rows),
            "tasks": 529,
            "metric": "exact96 J&F, expression macro",
            "folds": "video-hash grouped 5-fold",
            "strictly_causal_k8": True,
            "future_clip": False,
            "threshold_search": False,
            "online_qwen": False,
        },
        "baseline": {
            "p1_jf": baseline_macro,
            "raw_zero_frames": int(raw_zero.sum()),
            "p1_below50_frames": int(gap.sum()),
            "referdino_clip_top_always_replace": action_metrics(
                rows,
                ref_jf,
                p1_jf,
                np.ones(len(rows), dtype=bool),
                task_frames,
            ),
            "referdino_clip_top_raw_zero_always_replace": action_metrics(
                rows,
                np.where(raw_zero, ref_jf, p1_jf),
                p1_jf,
                raw_zero,
                task_frames,
            ),
        },
        "feature_names": feature_names,
        "models": reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
