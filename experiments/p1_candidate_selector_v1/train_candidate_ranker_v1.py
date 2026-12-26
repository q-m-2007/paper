#!/usr/bin/env python3
"""Train a causal candidate-JF ranker on the frozen P2 counterfactual pool."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold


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


def _load_pool(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as data:
        out = {
            "x": data["branch_x"].astype(np.float32),
            "y": data["branch_jf"].astype(np.float32),
            "frame_task": data["frame_task"].astype(np.int32),
            "frame_pos": data["frame_pos"].astype(np.int32),
            "gt_present": data["gt_present"].astype(bool),
            "task_video": data["task_video"].astype(str),
            "task_exp_id": data["task_exp_id"].astype(str),
            "task_frames": data["task_frames"].astype(np.int32),
            "feature_names": data["feature_names"].astype(str),
        }
        for key in ("raw_code", "p1_jf", "empty_jf"):
            if key in data.files:
                out[key] = data[key]
    return out


def _macro_jf(
    values: np.ndarray,
    frame_task: np.ndarray,
    n_tasks: int,
) -> float:
    sums = np.zeros(n_tasks, dtype=np.float64)
    counts = np.zeros(n_tasks, dtype=np.int64)
    np.add.at(sums, frame_task, values.astype(np.float64))
    np.add.at(counts, frame_task, 1)
    valid = counts > 0
    return float(np.mean(sums[valid] / counts[valid]))


def _choose_with_base_gate(
    scores: np.ndarray,
    threshold: float,
) -> np.ndarray:
    scores = scores.reshape(len(scores), 4)
    top = scores.argmax(axis=1)
    margin = scores[np.arange(len(scores)), top] - scores[:, 0]
    return np.where((top != 0) & (margin >= threshold), top, 0)


def _threshold_grid(margins: np.ndarray) -> np.ndarray:
    positive = margins[np.isfinite(margins) & (margins > 0)]
    if len(positive) == 0:
        return np.asarray([0.0], dtype=np.float64)
    values = np.unique(
        np.r_[
            0.0,
            np.quantile(
                positive,
                [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            ),
        ]
    )
    return values.astype(np.float64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.06)
    parser.add_argument("--max-leaf-nodes", type=int, default=24)
    parser.add_argument("--min-samples-leaf", type=int, default=80)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261226)
    args = parser.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "8")
    os.environ.setdefault("MKL_NUM_THREADS", "8")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    train = _load_pool(TRAIN_POOL)
    valid = _load_pool(VALID_POOL)
    if not np.array_equal(train["feature_names"], valid["feature_names"]):
        raise RuntimeError("feature-name mismatch")

    names = train["feature_names"]
    x_train = train["x"]
    y_train = train["y"]
    groups_train = train["task_video"][train["frame_task"]]
    # HGB accepts all finite float features; remove only exact constants.
    variance = np.std(x_train.reshape(-1, x_train.shape[-1]), axis=0)
    keep = np.isfinite(variance) & (variance > 1e-8)
    names = names[keep]
    x_train = x_train[..., keep]
    x_valid = valid["x"][..., keep]
    print(
        json.dumps(
            {
                "stage": "loaded",
                "train_frames": int(len(x_train)),
                "valid_frames": int(len(x_valid)),
                "features_total": int(len(train["feature_names"])),
                "features_used": int(len(names)),
                "train_videos": int(len(set(train["task_video"].tolist()))),
                "valid_videos": int(len(set(valid["task_video"].tolist()))),
            }
        ),
        flush=True,
    )

    n_train = len(x_train)
    n_branch = 4
    rows = x_train.reshape(n_train * n_branch, x_train.shape[-1])
    target = y_train.reshape(n_train * n_branch)
    row_groups = np.repeat(groups_train, n_branch)
    oof_scores = np.full((n_train, n_branch), np.nan, dtype=np.float32)
    fold_models = []

    splitter = GroupKFold(n_splits=args.folds)
    for fold, (fit_frame, val_frame) in enumerate(
        splitter.split(
            np.arange(n_train),
            groups=groups_train,
        )
    ):
        fit_rows = (
            fit_frame[:, None] * n_branch
            + np.arange(n_branch)[None, :]
        ).reshape(-1)
        val_rows = (
            val_frame[:, None] * n_branch
            + np.arange(n_branch)[None, :]
        ).reshape(-1)
        model = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=args.max_iter,
            learning_rate=args.learning_rate,
            max_leaf_nodes=args.max_leaf_nodes,
            min_samples_leaf=args.min_samples_leaf,
            l2_regularization=1.0,
            random_state=args.seed + fold,
        )
        fit_started = time.monotonic()
        model.fit(rows[fit_rows], target[fit_rows])
        pred = model.predict(rows[val_rows]).reshape(
            len(val_frame), n_branch
        )
        oof_scores[val_frame] = pred.astype(np.float32)
        fold_models.append(model)
        print(
            json.dumps(
                {
                    "stage": "fold_done",
                    "fold": fold,
                    "fit_frames": int(len(fit_frame)),
                    "val_frames": int(len(val_frame)),
                    "elapsed_s": round(time.monotonic() - fit_started, 1),
                }
            ),
            flush=True,
        )

    if np.isnan(oof_scores).any():
        raise RuntimeError("unfilled OOF predictions")
    y_train_float = y_train
    base_train = _macro_jf(
        y_train_float[:, 0], train["frame_task"], len(train["task_video"])
    )
    oracle_train = _macro_jf(
        y_train_float.max(axis=1),
        train["frame_task"],
        len(train["task_video"]),
    )
    base_gate_train = []
    top_oof = oof_scores.argmax(axis=1)
    margin_oof = (
        oof_scores[np.arange(n_train), top_oof] - oof_scores[:, 0]
    )
    for threshold in _threshold_grid(margin_oof):
        chosen = _choose_with_base_gate(oof_scores, float(threshold))
        values = y_train_float[np.arange(n_train), chosen]
        base_gate_train.append(
            {
                "threshold": float(threshold),
                "macro_jf": _macro_jf(
                    values,
                    train["frame_task"],
                    len(train["task_video"]),
                ),
                "trigger_rate": float(np.mean(chosen != 0)),
                "selected_nonbase": int(np.sum(chosen != 0)),
            }
        )
    top1_train = _macro_jf(
        y_train_float[np.arange(n_train), top_oof],
        train["frame_task"],
        len(train["task_video"]),
    )

    # Refit one final source model and score valid793 once.
    final_model = HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=args.max_iter,
        learning_rate=args.learning_rate,
        max_leaf_nodes=args.max_leaf_nodes,
        min_samples_leaf=args.min_samples_leaf,
        l2_regularization=1.0,
        random_state=args.seed,
    )
    final_model.fit(rows, target)
    valid_scores = final_model.predict(
        x_valid.reshape(-1, x_valid.shape[-1])
    ).reshape(len(x_valid), n_branch).astype(np.float32)

    # Source-only conservative choice: best threshold on OOF macro with
    # trigger rate <= 0.20, then reuse it on valid793.
    viable = [
        item
        for item in base_gate_train
        if item["trigger_rate"] <= 0.20
    ]
    selected_threshold = (
        max(viable, key=lambda item: item["macro_jf"])["threshold"]
        if viable
        else 0.0
    )

    v_y = valid["y"].astype(np.float32)
    raw_code = valid.get("raw_code", np.zeros(len(v_y), dtype=np.int16))
    p1_jf = valid.get("p1_jf", v_y[:, 0])
    n_valid = len(v_y)
    v_top = valid_scores.argmax(axis=1)
    v_chosen = _choose_with_base_gate(
        valid_scores, float(selected_threshold)
    )
    valid_top1 = v_top
    valid_gate_jf = v_y[np.arange(n_valid), v_chosen]

    # Conservative deployment behavior: only replace frames where old P1
    # chose Base (0). Keep old P1 for branch/union actions and never create
    # a union action outside the existing P1 semantics.
    preserve = raw_code >= 4
    replace_base = raw_code == 0
    p1_preserve_jf = np.where(replace_base, valid_gate_jf, p1_jf)
    raw = raw_code
    active = replace_base & (valid_gate_jf != v_y[:, 0])

    report = {
        "stage": "complete",
        "min_valid_raw_code": int(np.min(raw_code)),
        "train_oof": {
            "base_macro_jf": base_train,
            "oracle_macro_jf": oracle_train,
            "top1_macro_jf": top1_train,
            "top1_minus_base": top1_train - base_train,
            "base_gate_sweep": base_gate_train,
            "selected_threshold": float(selected_threshold),
            "selected_base_gate": next(
                item
                for item in base_gate_train
                if abs(item["threshold"] - selected_threshold) < 1e-12
            ),
        },
        "valid793": {
            "base_macro_jf": _macro_jf(
                v_y[:, 0], valid["frame_task"], len(valid["task_video"])
            ),
            "p1_macro_jf": _macro_jf(
                p1_jf, valid["frame_task"], len(valid["task_video"])
            ),
            "oracle_macro_jf": _macro_jf(
                v_y.max(axis=1),
                valid["frame_task"],
                len(valid["task_video"]),
            ),
            "top1_macro_jf": _macro_jf(
                v_y[np.arange(n_valid), valid_top1],
                valid["frame_task"],
                len(valid["task_video"]),
            ),
            "gate_macro_jf": _macro_jf(
                valid_gate_jf,
                valid["frame_task"],
                len(valid["task_video"]),
            ),
            "preserved_p1_jf": _macro_jf(
                p1_preserve_jf,
                valid["frame_task"],
                len(valid["task_video"]),
            ),
            "base_replacement_macro_jf": _macro_jf(
                p1_preserve_jf,
                valid["frame_task"],
                len(valid["task_video"]),
            ),
            "base_replacement_delta_vs_p1": _macro_jf(
                p1_preserve_jf,
                valid["frame_task"],
                len(valid["task_video"]),
            ) - _macro_jf(
                p1_jf, valid["frame_task"], len(valid["task_video"])
            ),
            "selected_nonbase": int(np.sum(v_chosen != 0)),
            "trigger_rate": float(np.mean(v_chosen != 0)),
            "preserved_union_frames": int(np.sum(preserve)),
            "active_changed_frames": int(np.sum(active)),
        },
        "features": [str(value) for value in names],
        "selected_threshold": float(selected_threshold),
        "elapsed_seconds": round(time.monotonic() - started, 1),
    }
    (args.out_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    np.savez_compressed(
        args.out_dir / "predictions.npz",
        train_oof_scores=oof_scores,
        valid_scores=valid_scores,
        valid_chosen=v_chosen,
        valid_top1=v_top,
        train_frame_task=train["frame_task"],
        train_frame_pos=train["frame_pos"],
        valid_frame_task=valid["frame_task"],
        valid_frame_pos=valid["frame_pos"],
    )
    # Persist a lightweight model for reproducible replay.
    import joblib

    joblib.dump(final_model, args.out_dir / "candidate_ranker.joblib")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
