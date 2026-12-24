"""Nested outer-5/inner-3 ablation for E2 natural feature groups."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold


def model(seed: int):
    return HistGradientBoostingRegressor(
        max_iter=35,
        learning_rate=0.05,
        max_leaf_nodes=7,
        min_samples_leaf=30,
        l2_regularization=30,
        max_features=0.35,
        max_bins=32,
        early_stopping=False,
        random_state=seed,
    )


def weighted_gain(pred, gain, task, task_frames, tasks_scored):
    per_task = {}
    for ti, value in zip(task[pred], gain[pred]):
        per_task[int(ti)] = per_task.get(int(ti), 0.0) + float(value)
    return sum(
        per_task.get(int(ti), 0.0) / max(float(task_frames[int(ti)]), 1.0)
        for ti in tasks_scored
    ) / max(len(tasks_scored), 1)


def choose_threshold(pred, gain, task, task_frames, tasks_scored):
    best = (-np.inf, -1e9)
    for threshold in np.quantile(pred, np.linspace(0.0, 0.95, 96)):
        selected = pred >= threshold
        value = weighted_gain(
            selected, gain, task, task_frames, tasks_scored
        )
        if value > best[1]:
            best = (float(threshold), value)
    return best


def metrics(pred, selected, gain, task, video, task_frames, tasks_scored):
    positive = gain > 1e-6
    neg = np.maximum(-gain, 0)
    pos = np.maximum(gain, 0)
    per_task = {}
    for ti, value in zip(task[selected], gain[selected]):
        per_task[int(ti)] = per_task.get(int(ti), 0.0) + float(value)
    task_values = {
        int(ti): per_task.get(int(ti), 0.0) / max(float(task_frames[int(ti)]), 1.0)
        for ti in tasks_scored
    }
    return {
        "actions": int(len(gain)),
        "selected": int(selected.sum()),
        "coverage": float(selected.mean()),
        "auroc": float(roc_auc_score(positive.astype(int), pred))
        if positive.any() and (~positive).any()
        else 0.0,
        "auprc": float(average_precision_score(positive.astype(int), pred))
        if positive.any() and (~positive).any()
        else 0.0,
        "sign_accuracy": float(((pred >= 0) == positive).mean()),
        "positive_gain_capture": float(
            pos[selected].sum() / max(pos.sum(), 1e-9)
        ),
        "frozen_gain_retention": float(
            1.0 - neg[selected].sum() / max(neg.sum(), 1e-9)
        ),
        "existing_loss_recovery": float(
            pos[selected].sum() / max(pos.sum(), 1e-9)
        ),
        "newly_introduced_loss": float(neg[selected].sum()),
        "actual_net_gain_sum": float(gain[selected].sum()),
        "expression_macro_net_gain": float(
            np.mean(list(task_values.values()))
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--r1-gate", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    z = np.load(args.features, allow_pickle=True)
    tasks = json.loads(args.tasks.read_text())
    task_frames = np.asarray([int(t["frames"]) for t in tasks], dtype=np.int64)
    old_names = [str(x) for x in z["old_names"]]
    r1_names = list(joblib.load(args.r1_gate)["common_features"])
    r1_idx = [old_names.index(x) for x in r1_names]
    old = z["old_x"][:, r1_idx].astype(np.float32)
    dense = np.concatenate(
        [z["dense"].astype(np.float32), z["dense_valid"].astype(np.float32)],
        axis=1,
    )
    d5 = np.concatenate(
        [z["d5"].astype(np.float32), z["d5_valid"].astype(np.float32)],
        axis=1,
    )
    rng = np.random.default_rng(20261229)
    noise = rng.standard_normal((len(old), dense.shape[1])).astype(np.float32)
    perm = rng.permutation(len(old))
    permuted = np.concatenate([dense[perm], d5[perm]], axis=1)
    groups = {
        "G1R_old199": old,
        "G2_old_dense": np.concatenate([old, dense], 1),
        "G2_old_random_noise": np.concatenate([old, noise], 1),
        "G3_old_d5": np.concatenate([old, d5], 1),
        "G6_old_dense_d5": np.concatenate([old, dense, d5], 1),
        "G6_old_permuted_added": np.concatenate([old, permuted], 1),
        "G9_new_only": np.concatenate([dense, d5], 1),
    }
    category = z["category"].astype(np.int64)
    gain_all = z["gain_apply"].astype(np.float64)
    video_all = z["video"].astype(str)
    task_all = z["task"].astype(np.int64)
    rows = []
    pred_store = {}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for cat, cat_name in ((0, "P2_A"), (1, "P2_B")):
        cat_mask = category == cat
        tasks_scored = sorted(set(int(x) for x in task_all[cat_mask].tolist()))
        videos = video_all[cat_mask]
        gain = gain_all[cat_mask]
        task = task_all[cat_mask]
        outer = list(GroupKFold(n_splits=5).split(old[cat_mask], gain, videos))
        for group, matrix_full in groups.items():
            x = matrix_full[cat_mask]
            pred = np.zeros(len(x), dtype=np.float32)
            selected = np.zeros(len(x), dtype=bool)
            thresholds = []
            for outer_idx, (fit_outer, test) in enumerate(outer):
                x_train, y_train, v_train = x[fit_outer], gain[fit_outer], videos[fit_outer]
                task_train = task[fit_outer]
                inner = GroupKFold(n_splits=3).split(x_train, y_train, v_train)
                inner_pred = np.zeros(len(x_train), dtype=np.float64)
                for inner_idx, (fit, val) in enumerate(inner):
                    m = model(10000 + outer_idx * 10 + inner_idx)
                    m.fit(x_train[fit], y_train[fit])
                    inner_pred[val] = m.predict(x_train[val])
                threshold, _ = choose_threshold(
                    inner_pred,
                    y_train,
                    task_train,
                    task_frames,
                    tasks_scored,
                )
                thresholds.append(threshold)
                final = model(20000 + outer_idx)
                final.fit(x_train, y_train)
                p = final.predict(x[test])
                pred[test] = p
                selected[test] = p >= threshold
            row = metrics(
                pred,
                selected,
                gain,
                task,
                videos,
                task_frames,
                tasks_scored,
            )
            row.update(
                {
                    "category": cat_name,
                    "feature_group": group,
                    "outer_thresholds": json.dumps(thresholds),
                }
            )
            rows.append(row)
            pred_store[f"{cat_name}:{group}:pred"] = pred
            pred_store[f"{cat_name}:{group}:selected"] = selected
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with (args.out_dir / "E2_feature_ablation.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(
        args.out_dir / "E2_nested_predictions.npz", **pred_store
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
