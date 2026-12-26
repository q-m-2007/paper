#!/usr/bin/env python3
"""Train a relative pairwise candidate selector on frozen MeViS pools."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
TRAIN_POOL = (
    DOC_ROOT
    / "reports/p2_identity_metric_v1/"
    "counterfactual_pool_v4/train_features/pool.npz"
)
VALID_POOL = (
    DOC_ROOT
    / "reports/p2_identity_metric_v1/"
    "valid793_counterfactual_base_v2/features_v1/pool.npz"
)


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as z:
        out = {
            "x": z["branch_x"].astype(np.float32),
            "y": z["branch_jf"].astype(np.float32),
            "frame_task": z["frame_task"].astype(np.int32),
            "task_video": z["task_video"].astype(str),
            "task_exp_id": z["task_exp_id"].astype(str),
            "task_frames": z["task_frames"].astype(np.int32),
            "feature_names": z["feature_names"].astype(str),
        }
        for key in ("raw_code", "p1_jf", "empty_jf"):
            if key in z.files:
                out[key] = z[key]
    return out


def _macro(values: np.ndarray, task: np.ndarray, n_tasks: int) -> float:
    sums = np.zeros(n_tasks, dtype=np.float64)
    counts = np.zeros(n_tasks, dtype=np.int64)
    np.add.at(sums, task, values.astype(np.float64))
    np.add.at(counts, task, 1)
    valid = counts > 0
    return float(np.mean(sums[valid] / counts[valid]))


def _pair_features(
    x: np.ndarray,
    y: np.ndarray,
    margin: float = 0.5,
    max_pairs_per_frame: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    frames = len(x)
    left = []
    right = []
    for first in range(4):
        for second in range(4):
            if first == second:
                continue
            mask = y[:, first] > y[:, second] + margin
            idx = np.flatnonzero(mask)
            if len(idx):
                left.append((idx, np.full(len(idx), first)))
                right.append((idx, np.full(len(idx), second)))
    if left:
        li = np.concatenate([x[0] for x in left])
        lr = np.concatenate([x[1] for x in left])
        ri = np.concatenate([x[0] for x in right])
        rr = np.concatenate([x[1] for x in right])
        # Keep all ordered pairs; both labels are present because each
        # ordered comparison is mirrored.
        diff = x[li, lr] - x[ri, rr]
        labels = np.ones(len(diff), dtype=np.int8)
        return diff.astype(np.float32), labels
    return np.zeros((0, x.shape[-1]), dtype=np.float32), np.zeros(
        0, dtype=np.int8
    )


def _pairwise_diff(
    x: np.ndarray,
    y: np.ndarray,
    margin: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    features = []
    labels = []
    # Use every ordered pair with a strict J&F gap. The reverse pair is
    # generated in the next loop and has the opposite label.
    for first in range(4):
        for second in range(4):
            if first == second:
                continue
            idx = np.flatnonzero(y[:, first] > y[:, second] + margin)
            if len(idx) == 0:
                continue
            diff = x[idx, first] - x[idx, second]
            features.append(diff.astype(np.float32))
            labels.append(np.ones(len(idx), dtype=np.int8))
    if not features:
        return np.zeros((0, x.shape[-1]), dtype=np.float32), np.zeros(
            0, dtype=np.int8
        )
    return np.concatenate(features), np.concatenate(labels)


def _score(x: np.ndarray, scaler: StandardScaler, model: LogisticRegression):
    flat = x.reshape(-1, x.shape[-1])
    flat = scaler.transform(flat)
    return model.decision_function(flat).reshape(len(x), 4)


def _gate(scores: np.ndarray, threshold: float) -> np.ndarray:
    top = scores.argmax(1)
    margin = scores[np.arange(len(scores)), top] - scores[:, 0]
    return np.where((top != 0) & (margin >= threshold), top, 0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--c", type=float, default=0.1)
    parser.add_argument("--pair-margin", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261226)
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    train = _load(TRAIN_POOL)
    valid = _load(VALID_POOL)
    if not np.array_equal(train["feature_names"], valid["feature_names"]):
        raise RuntimeError("feature-name mismatch")
    names = train["feature_names"]
    x_train = train["x"]
    y_train = train["y"]
    x_valid = valid["x"]
    y_valid = valid["y"]
    groups = train["task_video"][train["frame_task"]]

    # All features in the source table are finite; remove exact constants.
    variance = np.std(x_train.reshape(-1, x_train.shape[-1]), axis=0)
    keep = np.isfinite(variance) & (variance > 1e-8)
    x_train = x_train[..., keep]
    x_valid = x_valid[..., keep]
    names = names[keep]
    print(
        json.dumps(
            {
                "stage": "loaded",
                "train_frames": int(len(x_train)),
                "valid_frames": int(len(x_valid)),
                "features": int(len(names)),
                "train_videos": int(len(set(groups.tolist()))),
            }
        ),
        flush=True,
    )

    oof_scores = np.full((len(x_train), 4), np.nan, dtype=np.float32)
    splitter = GroupKFold(n_splits=args.folds)
    for fold, (fit_idx, val_idx) in enumerate(
        splitter.split(x_train, groups=groups)
    ):
        fit_started = time.monotonic()
        diff, labels = _pairwise_diff(
            x_train[fit_idx], y_train[fit_idx], args.pair_margin
        )
        if len(diff) == 0:
            raise RuntimeError("no training pairs")
        # Add reverse examples explicitly so the model has no intercept bias.
        diff = np.concatenate([diff, -diff], axis=0)
        labels = np.concatenate([labels, 1 - labels], axis=0)
        scaler = StandardScaler().fit(diff)
        model = LogisticRegression(
            C=args.c,
            solver="lbfgs",
            max_iter=400,
            fit_intercept=False,
            random_state=args.seed + fold,
        )
        model.fit(scaler.transform(diff), labels)
        oof_scores[val_idx] = _score(
            x_train[val_idx], scaler, model
        )
        print(
            json.dumps(
                {
                    "stage": "fold_done",
                    "fold": fold,
                    "pairs": int(len(diff)),
                    "fit_frames": int(len(fit_idx)),
                    "val_frames": int(len(val_idx)),
                    "elapsed_s": round(time.monotonic() - fit_started, 1),
                }
            ),
            flush=True,
        )
    if np.isnan(oof_scores).any():
        raise RuntimeError("OOF not filled")

    train_base = _macro(y_train[:, 0], train["frame_task"], len(train["task_video"]))
    train_oracle = _macro(
        y_train.max(1), train["frame_task"], len(train["task_video"])
    )
    top_train = oof_scores.argmax(1)
    margin_train = (
        oof_scores[np.arange(len(oof_scores)), top_train] - oof_scores[:, 0]
    )
    thresholds = np.unique(
        np.r_[
            0.0,
            np.quantile(
                margin_train[margin_train > 0],
                [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            )
            if (margin_train > 0).any()
            else [0.0],
        ]
    )
    train_sweep = []
    for threshold in thresholds:
        chosen = _gate(oof_scores, float(threshold))
        train_sweep.append(
            {
                "threshold": float(threshold),
                "macro_jf": _macro(
                    y_train[np.arange(len(y_train)), chosen],
                    train["frame_task"],
                    len(train["task_video"]),
                ),
                "trigger_rate": float(np.mean(chosen != 0)),
                "nonbase": int(np.sum(chosen != 0)),
            }
        )
    candidates = [
        x for x in train_sweep if x["trigger_rate"] <= 0.20
    ]
    selected = (
        max(candidates, key=lambda x: x["macro_jf"])
        if candidates
        else train_sweep[0]
    )

    # Refit a final model for valid793 only after source threshold is frozen.
    diff, labels = _pairwise_diff(
        x_train, y_train, args.pair_margin
    )
    diff = np.concatenate([diff, -diff], axis=0)
    labels = np.concatenate([labels, 1 - labels], axis=0)
    scaler = StandardScaler().fit(diff)
    final = LogisticRegression(
        C=args.c,
        solver="lbfgs",
        max_iter=400,
        fit_intercept=False,
        random_state=args.seed,
    )
    final.fit(scaler.transform(diff), labels)
    valid_scores = _score(x_valid, scaler, final)
    valid_top = valid_scores.argmax(1)
    valid_gate = _gate(valid_scores, selected["threshold"])
    p1_jf = valid.get("p1_jf", y_valid[:, 0])
    raw_code = valid.get("raw_code", np.zeros(len(y_valid), dtype=np.int16))
    replace_base = raw_code == 0
    preserved = np.where(replace_base, y_valid[np.arange(len(y_valid)), valid_gate], p1_jf)

    def vm(values):
        return _macro(values, valid["frame_task"], len(valid["task_video"]))

    report = {
        "stage": "complete",
        "train_oof": {
            "base_macro_jf": train_base,
            "oracle_macro_jf": train_oracle,
            "top1_macro_jf": _macro(
                y_train[np.arange(len(y_train)), top_train],
                train["frame_task"],
                len(train["task_video"]),
            ),
            "threshold_sweep": train_sweep,
            "selected": selected,
        },
        "valid793": {
            "base_macro_jf": vm(y_valid[:, 0]),
            "p1_macro_jf": vm(p1_jf),
            "oracle_macro_jf": vm(y_valid.max(1)),
            "top1_macro_jf": vm(y_valid[np.arange(len(y_valid)), valid_top]),
            "gate_macro_jf": vm(y_valid[np.arange(len(y_valid)), valid_gate]),
            "p1_with_base_replacement_macro_jf": vm(preserved),
            "p1_with_base_replacement_delta": vm(preserved) - vm(p1_jf),
            "trigger_rate": float(np.mean(valid_gate != 0)),
            "base_replaced_frames": int(np.sum((valid_gate != 0) & replace_base)),
            "union_preserved_frames": int(np.sum(raw_code >= 4)),
        },
        "features": [str(x) for x in names],
        "selected_threshold": float(selected["threshold"]),
        "elapsed_seconds": round(time.monotonic() - started, 1),
    }
    (args.out_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    np.savez_compressed(
        args.out_dir / "predictions.npz",
        train_oof_scores=oof_scores,
        valid_scores=valid_scores,
        valid_gate=valid_gate,
        train_frame_task=train["frame_task"],
        valid_frame_task=valid["frame_task"],
    )
    joblib.dump(
        {"scaler": scaler, "model": final, "features": names},
        args.out_dir / "pairwise_ranker.joblib",
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
