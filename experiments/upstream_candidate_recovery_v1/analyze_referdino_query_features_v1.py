#!/usr/bin/env python3
"""Video-grouped OOF listwise selection over 15 ReferDINO queries."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


RAW_FEATURES = [
    "clip_score",
    "frame_score",
    "clip_rank",
    "score_margin_to_top",
    "bbox_x0",
    "bbox_y0",
    "bbox_x1",
    "bbox_y1",
    "bbox_w",
    "bbox_h",
    "bbox_area",
    "mask_area_frac",
    "log_mask_area",
    "mask_fill",
    "mask_clip_stability",
    "box_clip_stability",
    "iou_with_p1",
    "box_iou_with_p1",
    "area_ratio_p1",
    "log_area_ratio_p1",
    "loc_valid",
    "boxfit_loc",
    "p1_boxfit_loc",
    "boxfit_diff_loc",
    "box_iou_detector_max",
    "p1_box_iou_detector_max",
    "p1_quality_mean",
    "p1_quality_max",
]


def video_fold(video: str) -> int:
    return int(
        hashlib.sha1(video.encode("utf-8")).hexdigest()[:8], 16
    ) % 5


def safe_auc(labels: np.ndarray, score: np.ndarray) -> float | None:
    if len(np.unique(labels)) < 2 or np.std(score) < 1e-12:
        return None
    return float(roc_auc_score(labels, score))


def frame_outcome(frames: list[dict], selected: np.ndarray) -> dict:
    gains = []
    any_positive = 0
    hits = 0
    for frame, chosen in zip(frames, selected):
        all_gains = np.asarray(
            [c["gain"] for c in frame["candidates"]],
            dtype=np.float64,
        )
        gain = float(all_gains[int(chosen)])
        gains.append(gain)
        if all_gains.max() > 0.5:
            any_positive += 1
            hits += int(gain > 0.5)
    gains = np.asarray(gains)
    return {
        "frames": len(frames),
        "mean_gain": float(gains.mean()),
        "median_gain": float(np.median(gains)),
        "total_gain": float(gains.sum()),
        "wins_gt_0_5": int((gains > 0.5).sum()),
        "losses_lt_minus_0_5": int((gains < -0.5).sum()),
        "ties": int((np.abs(gains) <= 0.5).sum()),
        "positive_frame_hits": hits,
        "positive_frame_recall": hits / max(any_positive, 1),
        "worst_gain": float(gains.min()),
    }


def standardized_cv(x: np.ndarray, folds: np.ndarray):
    out = np.zeros_like(x)
    dim = x.shape[-1]
    for fold in range(5):
        train = folds != fold
        hold = folds == fold
        scaler = StandardScaler().fit(x[train].reshape(-1, dim))
        out[train] = np.clip(
            scaler.transform(x[train].reshape(-1, dim)), -5, 5
        ).reshape(-1, x.shape[1], dim)
        out[hold] = np.clip(
            scaler.transform(x[hold].reshape(-1, dim)), -5, 5
        ).reshape(-1, x.shape[1], dim)
    return out


def train_listwise_linear(
    x: np.ndarray,
    best: np.ndarray,
    has_positive: np.ndarray,
    folds: np.ndarray,
) -> np.ndarray:
    logits_all = np.zeros(x.shape[:2], dtype=np.float64)
    for fold in range(5):
        train = (folds != fold) & has_positive
        hold = folds == fold
        model = nn.Linear(x.shape[-1], 1)
        nn.init.zeros_(model.weight)
        nn.init.zeros_(model.bias)
        opt = torch.optim.AdamW(
            model.parameters(), lr=0.04, weight_decay=0.02
        )
        xt = torch.from_numpy(x[train].astype(np.float32))
        target = torch.from_numpy(best[train].astype(np.int64))
        for _ in range(220):
            score = model(xt).squeeze(-1)
            loss = F.cross_entropy(score, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.inference_mode():
            logits_all[hold] = model(
                torch.from_numpy(x[hold].astype(np.float32))
            ).squeeze(-1).numpy()
    return logits_all


def train_binary_logistic(
    x: np.ndarray,
    labels: np.ndarray,
    folds: np.ndarray,
    n_query: int,
) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression

    scores = np.zeros(len(x), dtype=np.float64)
    for fold in range(5):
        train = folds != fold
        hold = folds == fold
        model = LogisticRegression(
            C=0.05,
            max_iter=2000,
            class_weight="balanced",
        )
        model.fit(x[train], labels[train])
        scores[hold] = model.predict_proba(x[hold])[:, 1]
    return scores.reshape(-1, n_query)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    frames = []
    for path in sorted(args.inputs.glob("features_*.json")):
        for entry in json.loads(path.read_text())["rows"]:
            if "candidates" in entry:
                frames.append(entry)
            else:
                frames.extend(entry["rows"])
    frames.sort(key=lambda row: (int(row["tid"]), int(row["pos"])))
    keys = [(int(row["tid"]), int(row["pos"])) for row in frames]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate frames")

    n_frames = len(frames)
    n_query = len(frames[0]["candidates"])
    if any(len(row["candidates"]) != n_query for row in frames):
        raise RuntimeError("query-count mismatch")
    raw = np.zeros((n_frames, n_query, len(RAW_FEATURES)), dtype=np.float32)
    gains = np.zeros((n_frames, n_query), dtype=np.float64)
    for i, frame in enumerate(frames):
        for q, cand in enumerate(frame["candidates"]):
            raw[i, q] = [
                float(cand[name] if name in cand else frame[name])
                for name in RAW_FEATURES
            ]
            gains[i, q] = float(cand["gain"])
    relative = np.zeros_like(raw)
    for i in range(n_frames):
        for f in range(raw.shape[-1]):
            values = raw[i, :, f]
            relative[i, :, f] = (
                values - values.mean()
            ) / max(float(values.std()), 1e-5)
    relative = np.clip(relative, -5, 5)
    x_all = np.concatenate([raw, relative], axis=-1)
    feature_names = RAW_FEATURES + [
        f"relative_{name}" for name in RAW_FEATURES
    ]

    best = gains.argmax(axis=1)
    max_gain = gains.max(axis=1)
    has_positive = max_gain > 0.5
    labels = (gains > 0.5).astype(np.int8)
    folds = np.asarray(
        [video_fold(str(frame["video"])) for frame in frames],
        dtype=np.int64,
    )

    untied = np.abs(gains) > 0.5
    feature_auc = {
        name: safe_auc(labels[untied], x_all[:, :, index][untied])
        for index, name in enumerate(feature_names)
    }
    groups = {
        "score": [
            feature_names.index("clip_score"),
            feature_names.index("frame_score"),
            feature_names.index("clip_rank"),
            feature_names.index("score_margin_to_top"),
            feature_names.index("relative_clip_score"),
            feature_names.index("relative_frame_score"),
            feature_names.index("relative_clip_rank"),
            feature_names.index("relative_score_margin_to_top"),
        ],
        "geometry": list(range(4, 16))
        + [len(RAW_FEATURES) + value for value in range(4, 16)],
        "relation": list(range(16, 28))
        + [len(RAW_FEATURES) + value for value in range(16, 28)],
        "all": list(range(len(feature_names))),
    }
    reports = {}
    for name, indices in groups.items():
        x = standardized_cv(x_all[:, :, indices], folds)
        linear_logits = train_listwise_linear(
            x, best, has_positive, folds
        )
        selected_linear = linear_logits.argmax(axis=1)
        binary_scores = train_binary_logistic(
            x.reshape(-1, len(indices)),
            labels.reshape(-1),
            np.repeat(folds, n_query),
            n_query,
        )
        selected_binary = binary_scores.argmax(axis=1)
        reports[name] = {
            "listwise_linear": frame_outcome(
                frames, selected_linear
            ),
            "binary_logistic": frame_outcome(
                frames, selected_binary
            ),
            "listwise_mean_max_probability": float(
                (
                    np.exp(
                        linear_logits
                        - linear_logits.max(axis=1, keepdims=True)
                    )
                    / np.exp(
                        linear_logits
                        - linear_logits.max(axis=1, keepdims=True)
                    ).sum(axis=1, keepdims=True)
                ).max(axis=1).mean()
            ),
        }

    score_baseline = raw[:, :, RAW_FEATURES.index("clip_score")]
    baseline_selected = score_baseline.argmax(axis=1)
    oracle_selected = gains.argmax(axis=1)
    report = {
        "scope": {
            "frames": n_frames,
            "queries_per_frame": n_query,
            "feature_count": len(feature_names),
            "folds": "video-hash grouped 5-fold",
            "strictly_causal_k8": True,
            "future_clip": False,
            "threshold_search": False,
        },
        "baseline_score_top1": frame_outcome(
            frames, baseline_selected
        ),
        "query_oracle": frame_outcome(frames, oracle_selected),
        "single_feature_auroc": feature_auc,
        "models": reports,
        "feature_names": feature_names,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
