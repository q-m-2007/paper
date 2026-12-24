"""Train and save the train529 P2-A risk gate for frozen transfer."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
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


def weighted_delta(selected, label, task, frames, n_tasks):
    gain = np.where(selected, label, 0.0)
    per_task = np.bincount(task, weights=gain, minlength=n_tasks) / np.maximum(
        frames, 1
    )
    return float(per_task.mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root", type=Path, default=Path("/mnt/data0/qiaomai/Documents")
    )
    ap.add_argument("--fresh-feature-views", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    root = args.root
    train = np.load(
        root / "reports/p3_r4_audit_v1/out/r4_train529_action_dataset.npz",
        allow_pickle=True,
    )
    train_names = [str(x) for x in train["feature_names"]]
    fresh = np.load(args.fresh_feature_views, allow_pickle=True)
    fresh_names = [
        str(x) for x in fresh["feature_names_semantic_b_clip"]
    ]
    common = sorted(set(train_names) & set(fresh_names))
    train_idx = [train_names.index(x) for x in common]

    is_a = train["category"].astype(np.int64) == 0
    x = train["features_before_action"][is_a][:, train_idx].astype(np.float32)
    y = train["gain_apply"][is_a].astype(np.float32)
    video = train["video"][is_a].astype(str)
    task = train["task"][is_a].astype(np.int64)
    frame_deltas = np.load(
        root
        / "reports/p2_identity_metric_v1/supported_always_policy_v1/train_frame_deltas.npz",
        allow_pickle=True,
    )
    frames = np.bincount(
        frame_deltas["task_id"].astype(np.int64)
    ).astype(np.float64)

    oof = np.zeros(len(y), dtype=np.float32)
    for fold, (fit, val) in enumerate(
        GroupKFold(n_splits=5).split(x, y, video)
    ):
        m = model(1000 + fold)
        m.fit(x[fit], y[fit])
        oof[val] = m.predict(x[val])
    best = (0.0, -1e9, 0)
    for threshold in np.quantile(oof, np.linspace(0.0, 0.95, 96)):
        selected = oof >= threshold
        delta = weighted_delta(
            selected, y, task, frames, len(frames)
        )
        if delta > best[1]:
            best = (float(threshold), delta, int(selected.sum()))

    full = model(20261225)
    full.fit(x, y)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "version": "mevis-train529-p2a-gate-v1",
            "model": full,
            "common_features": common,
            "threshold": best[0],
            "oof_weighted_delta": best[1],
            "oof_selected": best[2],
            "train_a_actions": int(is_a.sum()),
        },
        args.out,
    )
    print(
        {
            "feature_count": len(common),
            "threshold": best[0],
            "oof_weighted_delta": best[1],
            "oof_selected": best[2],
        }
    )


if __name__ == "__main__":
    main()
