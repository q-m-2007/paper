#!/usr/bin/env python3
"""Five-fold probe for target presence on base-empty candidate frames."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from train_setwise_candidate_ranker_v1 import _load_roi


def _pairwise_cosine(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    unit = vectors / np.maximum(norms, 1e-8)
    cos = np.einsum("nid,njd->nij", unit, unit)
    indices = np.triu_indices(vectors.shape[1], k=1)
    return cos[:, indices[0], indices[1]]


def _build_features(
    static: np.ndarray,
    temporal: np.ndarray,
    clip: np.ndarray,
    shape: np.ndarray,
    identity: np.ndarray,
    roi: np.ndarray,
    roi_valid: np.ndarray,
) -> np.ndarray:
    clip_full = np.concatenate(
        [clip, clip - clip.mean(axis=1, keepdims=True)], axis=-1
    )
    parts = [
        static.reshape(len(static), -1),
        temporal.reshape(len(temporal), -1),
        clip_full.reshape(len(clip_full), -1),
        shape.reshape(len(shape), -1),
        _pairwise_cosine(identity),
        np.linalg.norm(identity, axis=-1),
        _pairwise_cosine(roi[..., :384]),
        roi_valid.astype(np.float32),
        roi_valid.sum(axis=1, keepdims=True).astype(np.float32),
    ]
    return np.nan_to_num(
        np.concatenate(parts, axis=-1).astype(np.float32)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--fold-scores", type=Path, required=True)
    parser.add_argument("--history-features", type=Path, required=True)
    parser.add_argument("--roi-features", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--valid-dataset", type=Path, required=True)
    parser.add_argument("--valid-roi-features", type=Path, action="append", required=True)
    parser.add_argument("--valid-history-features", type=Path, required=True)
    args = parser.parse_args()

    def load_dataset(
        path: Path,
        roi_paths: list[Path],
    ) -> tuple[dict, np.ndarray, np.ndarray]:
        with np.load(path, allow_pickle=True) as z:
            data = {key: z[key] for key in z.files}
        roi = None
        roi_valid = None
        for roi_path in roi_paths:
            roi, roi_valid = _load_roi(
                roi_path, len(data["frame_task"]), roi=roi, valid=roi_valid
            )
        if roi is None:
            raise RuntimeError("missing ROI features")
        identity = data["identity"].astype(np.float32)
        identity = identity - identity.mean(axis=1, keepdims=True)
        identity = identity / np.maximum(
            np.linalg.norm(identity, axis=-1, keepdims=True), 1e-8
        )
        x = _build_features(
            data["static"].astype(np.float32),
            data["temporal"].astype(np.float32),
            data["clip"].astype(np.float32),
            data["shape"].astype(np.float32),
            identity,
            roi,
            roi_valid,
        )
        return data, x, roi_valid

    data, x, _ = load_dataset(args.dataset, args.roi_features)
    with np.load(args.fold_scores, allow_pickle=True) as z:
        rows = z["rows"].astype(np.int64)
        fold_scores = z["fold_scores"].astype(np.float32)
    frame_task = data["frame_task"].astype(np.int64)[rows]
    frame_domain = data["task_domain"][data["frame_task"]][rows]
    frame_fold = data["task_fold"][data["frame_task"]][rows]
    base_empty = data["static"].astype(np.float32)[rows, 0, 0] < 0.5
    candidate_nonempty = data["static"].astype(np.float32)[rows, 1:, 0].max(1) > 0.5
    eligible = base_empty & candidate_nonempty
    y = data["gt_present"].astype(bool)[rows]
    x = x[rows]
    with np.load(args.history_features, allow_pickle=True) as z:
        history = z["features"].astype(np.float32)[rows]
    x = np.concatenate([x, history], axis=-1)
    train_rows = np.flatnonzero(eligible & (frame_fold >= 0))
    task_frames = data["task_frames"].astype(np.float64)
    task_ids = frame_task[train_rows]
    domain_counts = {}
    for domain in sorted(set(frame_domain[train_rows].tolist())):
        domain_counts[domain] = len(
            set(task_ids[frame_domain[train_rows] == domain].tolist())
        )
    weights = np.asarray(
        [
            1.0
            / max(len(domain_counts), 1)
            / max(domain_counts[str(frame_domain[row])], 1)
            / max(task_frames[frame_task[row]], 1.0)
            for row in train_rows
        ],
        dtype=np.float64,
    )
    weights = weights / max(float(weights.mean()), 1e-8)
    oof_prob = np.full(len(train_rows), np.nan, dtype=np.float32)
    models = []
    for held_fold in range(5):
        fit = frame_fold[train_rows] != held_fold
        val = ~fit
        model = HistGradientBoostingClassifier(
            max_iter=180,
            learning_rate=0.04,
            max_leaf_nodes=15,
            min_samples_leaf=30,
            l2_regularization=20.0,
            early_stopping=False,
            random_state=20261226 + held_fold,
        )
        model.fit(
            x[train_rows[fit]],
            y[train_rows[fit]].astype(np.int32),
            sample_weight=weights[fit],
        )
        oof_prob[val] = model.predict_proba(
            x[train_rows[val]]
        )[:, 1]
        models.append(model)
    oof_y = y[train_rows].astype(int)
    oof_metrics = {
        "frames": int(len(oof_y)),
        "present": int(oof_y.sum()),
        "auroc": float(roc_auc_score(oof_y, oof_prob)),
        "pr_auc": float(average_precision_score(oof_y, oof_prob)),
        "recall_at_fpr_1pct": float(
            np.mean(
                oof_prob[oof_y == 1]
                >= np.quantile(oof_prob[oof_y == 0], 0.99)
            )
        ),
        "recall_at_fpr_5pct": float(
            np.mean(
                oof_prob[oof_y == 1]
                >= np.quantile(oof_prob[oof_y == 0], 0.95)
            )
        ),
    }

    valid, valid_x, _ = load_dataset(
        args.valid_dataset, args.valid_roi_features
    )
    with np.load(args.valid_history_features, allow_pickle=True) as z:
        valid_history = z["features"].astype(np.float32)
    valid_x = np.concatenate([valid_x, valid_history], axis=-1)
    valid_rows = np.arange(len(valid["frame_task"]), dtype=np.int64)
    valid_empty = valid["static"].astype(np.float32)[:, 0, 0] < 0.5
    valid_candidate_nonempty = (
        valid["static"].astype(np.float32)[:, 1:, 0].max(1) > 0.5
    )
    valid_eligible = valid_empty & valid_candidate_nonempty
    valid_prob = np.mean(
        [
            model.predict_proba(valid_x)[:, 1]
            for model in models
        ],
        axis=0,
    )
    valid_y = valid["gt_present"].astype(bool)
    valid_metrics = {
        "eligible_frames": int(valid_eligible.sum()),
        "auroc": float(
            roc_auc_score(
                valid_y[valid_eligible].astype(int),
                valid_prob[valid_eligible],
            )
        ),
        "pr_auc": float(
            average_precision_score(
                valid_y[valid_eligible].astype(int),
                valid_prob[valid_eligible],
            )
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out.with_suffix(".npz"),
        rows=train_rows,
        prob=oof_prob,
        valid_prob=valid_prob.astype(np.float32),
    )
    result = {
        "version": "p1_candidate_selector_v1_presence_probe",
        "oof": oof_metrics,
        "valid793": valid_metrics,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
