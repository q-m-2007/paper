#!/usr/bin/env python3
"""Audit unbounded feature contributions for the strict-source selector."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from train_base_switch_ranker_v1 import TRAIN_POOL, _load


ROOT = Path("/mnt/data0/qiaomai/Documents")
REPORTS = ROOT / "reports"
TRAIN_KEYS = REPORTS / "G1/local_bundle/raw/train529_tasks.json"
TARGET_POOLS = {
    "davis": (
        REPORTS
        / "p1p2_zero_empty_cross_dataset_v1/davis/main/p2/features_v1/"
        "pool.npz"
    ),
    "ytvos": (
        REPORTS
        / "p1p2_zero_empty_cross_dataset_v1/ytvos/main/p2/features_v1/"
        "pool.npz"
    ),
}


def _select_indices(names: list[str], pool_names: np.ndarray) -> list[int]:
    pool_names = [str(x) for x in pool_names]
    selected = []
    used: set[int] = set()
    for name in names:
        match = next(
            index
            for index, value in enumerate(pool_names)
            if value == name and index not in used
        )
        selected.append(match)
        used.add(match)
    return selected


def _strict_source_rows(data: dict[str, np.ndarray]) -> np.ndarray:
    allowed = {
        (str(item["video"]), str(item["exp_id"]))
        for item in json.loads(TRAIN_KEYS.read_text())
    }
    ft = data["frame_task"].astype(np.int64)
    videos = data["task_video"][ft].astype(str)
    exp_ids = data["task_exp_id"][ft].astype(str)
    return np.asarray(
        [
            (video, exp) in allowed
            for video, exp in zip(videos.tolist(), exp_ids.tolist())
        ],
        dtype=bool,
    )


def _score_decomposition(
    x: np.ndarray,
    indices: list[int],
    scaler,
    model,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    diff = (x[:, 1:, :] - x[:, 0:1, :])[..., indices].astype(np.float32)
    raw = diff.reshape(-1, diff.shape[-1])
    z = scaler.transform(raw)
    coef = model.coef_[0].astype(np.float32)
    contribution = (z * coef[None]).reshape(len(x), 3, -1)
    score = contribution.sum(-1)
    return score.astype(np.float32), z.reshape(len(x), 3, -1), contribution


def _summary(
    scores: np.ndarray,
    z: np.ndarray,
    contribution: np.ndarray,
    features: list[str],
) -> dict:
    top = scores.argmax(1)
    rows = np.arange(len(scores))
    top_score = scores[rows, top]
    top_z = z[rows, top]
    top_contrib = contribution[rows, top]
    mean_contrib = top_contrib.mean(0)
    max_abs_contrib = np.max(np.abs(top_contrib), axis=0)
    max_abs_z = np.max(np.abs(top_z), axis=0)
    order = np.argsort(max_abs_contrib)[::-1]
    outliers = []
    for index in order[:25]:
        outliers.append(
            {
                "feature": features[index],
                "max_abs_z": float(max_abs_z[index]),
                "max_abs_contribution": float(max_abs_contrib[index]),
                "mean_contribution": float(mean_contrib[index]),
                "positive_contribution_rate": float(
                    np.mean(top_contrib[:, index] > 0)
                ),
            }
        )
    return {
        "frames": int(len(scores)),
        "top_score": {
            "mean": float(top_score.mean()),
            "p50": float(np.quantile(top_score, 0.50)),
            "p90": float(np.quantile(top_score, 0.90)),
            "p95": float(np.quantile(top_score, 0.95)),
            "p99": float(np.quantile(top_score, 0.99)),
            "max": float(top_score.max()),
        },
        "abs_z": {
            "p50": float(np.quantile(np.abs(top_z), 0.50)),
            "p95": float(np.quantile(np.abs(top_z), 0.95)),
            "p99": float(np.quantile(np.abs(top_z), 0.99)),
            "max": float(np.abs(top_z).max()),
        },
        "top_outlier_contributors": outliers,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    features = [str(x) for x in bundle["features"]]
    scaler = bundle["scaler"]
    model = bundle["model"]
    result = {}

    source = _load(TRAIN_POOL)
    source_ids = _select_indices(features, source["feature_names"])
    keep = _strict_source_rows(source)
    x = source["x"][keep].astype(np.float32)
    scores, z, contrib = _score_decomposition(
        x, source_ids, scaler, model
    )
    result["source_train529"] = _summary(
        scores, z, contrib, features
    )

    for dataset, path in TARGET_POOLS.items():
        with np.load(path, allow_pickle=True) as z:
            pool_feature_names = z["feature_names"]
            target_ids = _select_indices(features, pool_feature_names)
            x = z["branch_x"].astype(np.float32)
            raw_code = z["raw_code"].astype(np.int16)
            frame_pos = z["frame_pos"].astype(np.int32)
        x = x[raw_code == 0]
        if dataset == "ytvos":
            pos = frame_pos[raw_code == 0]
            x = x[pos != 0]
        scores, z, contrib = _score_decomposition(
            x, target_ids, scaler, model
        )
        result[dataset] = _summary(
            scores, z, contrib, features
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
