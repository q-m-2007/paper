#!/usr/bin/env python3
"""Train a relative Base-vs-candidate switch classifier on MeViS train."""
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

# Strong candidate-correctness families identified in the frozen P2 audit.
# This is a predeclared feature prior, not a valid793 label fit.
STRONG_FEATURES = (
    "nonempty",
    "log_area",
    "area_frac",
    "bbox_fill",
    "quality",
    "quality_base_delta",
    "quality_mean_delta",
    "quality_max_other_delta",
    "quality_other_mean_delta",
    "quality_rank",
    "quality_softmax",
    "quality_support",
    "quality_iou_support50",
    "quality_iou_support25",
    "quality_id_support70",
    "peer_union_iou_mean",
    "peer_union_iou_max",
    "peer_id_cos_mean",
    "peer_id_cos_max",
    "union_other_iou",
    "intersection_other_iou",
    "majority_iou",
    "quality_weighted_mask_iou",
    "quality_weighted_id_cos",
    "iou_to_0",
    "contain_to_0",
    "id_cos_to_0",
    "p1_last_iou",
    "p1_last_cos",
    "p1_ema_cos",
    "anchor_iou",
    "anchor_cos",
    "trust_iou",
    "trust_cos",
    "proto_iou",
    "proto_cos",
    "quality_ema",
    "quality_mean4",
    "quality_min4",
)
SLOT_SHORTCUT_FEATURES = {
    "role_base",
    "role_fresh",
    "role_box1",
    "role_box2",
    "same_as_current",
    "iou_to_1",
    "iou_to_2",
    "iou_to_3",
    "contain_to_1",
    "contain_to_2",
    "contain_to_3",
    "id_cos_to_1",
    "id_cos_to_2",
    "id_cos_to_3",
}
COMPACT_FEATURES = (
    "quality_max_other_delta",
    "quality_rank",
    "quality_softmax",
    "peer_union_iou_mean",
    "peer_union_iou_max",
    "peer_id_cos_mean",
    "peer_id_cos_max",
    "union_other_iou",
    "majority_iou",
    "quality_weighted_mask_iou",
    "quality_weighted_id_cos",
    "iou_to_0",
    "contain_to_0",
    "id_cos_to_0",
    "p1_last_iou",
    "p1_last_cos",
    "p1_ema_cos",
    "p1_last_iou_margin",
    "p1_last_cos_margin",
    "anchor_cos_margin",
    "trust_cos_margin",
    "dino_m_p1_last_cos",
    "dino_c_p1_last_cos",
    "dino_m_p1_ema_cos",
    "dino_c_p1_ema_cos",
    "dino_m_anchor_cos",
    "dino_c_anchor_cos",
    "same_prev_iou",
    "same_id_cos",
    "branch_ema_id_cos",
    "quality_ema",
    "quality_min4",
)


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as z:
        out = {
            "x": z["branch_x"].astype(np.float32),
            "y": z["branch_jf"].astype(np.float32),
            "frame_task": z["frame_task"].astype(np.int32),
            "frame_pos": z["frame_pos"].astype(np.int32),
            "gt_present": z["gt_present"].astype(bool),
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
    ok = counts > 0
    return float(np.mean(sums[ok] / counts[ok]))


def _make_switch_pairs(
    x: np.ndarray,
    y: np.ndarray,
    margin: float,
) -> tuple[np.ndarray, np.ndarray]:
    # Rows are (candidate 1/2/3 minus Base). No tie rows are learned.
    diff = x[:, 1:, :] - x[:, 0:1, :]
    labels = np.zeros((len(x), 3), dtype=np.int8)
    keep = np.zeros((len(x), 3), dtype=bool)
    for candidate in range(3):
        labels[:, candidate] = (
            y[:, candidate + 1] > y[:, 0] + margin
        )
        worse = y[:, 0] > y[:, candidate + 1] + margin
        keep[:, candidate] = labels[:, candidate] | worse
    return (
        diff[keep].astype(np.float32),
        labels[keep].astype(np.int8),
    )


def _score_switch(
    x: np.ndarray,
    scaler: StandardScaler,
    model: LogisticRegression,
    clip_z: float,
) -> np.ndarray:
    diff = (x[:, 1:, :] - x[:, 0:1, :]).reshape(
        len(x) * 3, x.shape[-1]
    )
    z = scaler.transform(diff)
    if clip_z > 0:
        z = np.clip(z, -clip_z, clip_z)
    scores = model.decision_function(z)
    return scores.reshape(len(x), 3).astype(np.float32)


def _choose_switch(
    scores: np.ndarray,
    threshold: float,
) -> np.ndarray:
    # Action 0 is Base; actions 1/2/3 map to candidates 1/2/3.
    top_local = scores.argmax(axis=1)
    top_score = scores[np.arange(len(scores)), top_local]
    out = np.where(top_score >= threshold, top_local + 1, 0)
    return out.astype(np.int16)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--feature-mode",
        choices=(
            "all",
            "strong",
            "static",
            "equivariant",
            "compact",
        ),
        default="strong",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--c", type=float, default=0.1)
    parser.add_argument("--pair-margin", type=float, default=0.5)
    parser.add_argument(
        "--train-keys",
        type=Path,
        default=None,
        help="Optional JSON task list restricting source fitting to train529.",
    )
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument(
        "--clip-z",
        type=float,
        default=0.0,
        help="Optional source-only winsorization of standardized pair diffs.",
    )
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    train = _load(TRAIN_POOL)
    valid = _load(VALID_POOL)
    if not np.array_equal(train["feature_names"], valid["feature_names"]):
        raise RuntimeError("feature-order mismatch")
    names_all = [str(value) for value in train["feature_names"]]
    if args.feature_mode == "strong":
        selected_names = [name for name in STRONG_FEATURES if name in names_all]
        indices = [names_all.index(name) for name in selected_names]
    elif args.feature_mode == "static":
        # build_branch_verifier_data._branch_static_features emits 66
        # current-frame features; the remaining 57 are temporal/trace.
        selected_names = names_all[:66]
        indices = list(range(66))
    elif args.feature_mode == "equivariant":
        # Fixed-Base comparisons are legitimate because action 0 is
        # semantically Base. Relations to branch slots 1/2/3 and role flags
        # are not: they expose the branch index and let source role priors
        # masquerade as target-identity evidence.
        indices = [
            index
            for index, name in enumerate(names_all)
            if name not in SLOT_SHORTCUT_FEATURES
        ]
        selected_names = [names_all[index] for index in indices]
    elif args.feature_mode == "compact":
        selected_names = [
            name for name in COMPACT_FEATURES if name in names_all
        ]
        indices = [names_all.index(name) for name in selected_names]
    else:
        selected_names = names_all
        indices = list(range(len(names_all)))

    x_train = train["x"][..., indices]
    x_valid = valid["x"][..., indices]
    y_train = train["y"]
    y_valid = valid["y"]
    source_task_keep = np.ones(len(y_train), dtype=bool)
    if args.train_keys is not None:
        keys = json.loads(args.train_keys.read_text())
        allowed = {
            (str(item["video"]), str(item["exp_id"])) for item in keys
        }
        row_keys = zip(
            train["task_video"][train["frame_task"]].tolist(),
            train["task_exp_id"][train["frame_task"]].tolist(),
        )
        source_task_keep = np.asarray(
            [(str(v), str(e)) in allowed for v, e in row_keys],
            dtype=bool,
        )
    x_train = x_train[source_task_keep]
    y_train = y_train[source_task_keep]
    frame_task = train["frame_task"][source_task_keep]
    groups = train["task_video"][frame_task]
    variance = np.std(x_train.reshape(-1, x_train.shape[-1]), axis=0)
    keep = np.isfinite(variance) & (variance > 1e-8)
    x_train = x_train[..., keep]
    x_valid = x_valid[..., keep]
    selected_names = [name for name, ok in zip(selected_names, keep) if ok]
    n_source_tasks = len(set(frame_task.tolist()))
    n_train = len(x_train)
    print(
        json.dumps(
            {
                "stage": "loaded",
                "train_frames": int(n_train),
                "valid_frames": int(len(x_valid)),
                "features": int(len(selected_names)),
                "feature_mode": args.feature_mode,
                "train_task_count": int(n_source_tasks),
            }
        ),
        flush=True,
    )

    oof_scores = np.full((n_train, 3), np.nan, dtype=np.float32)
    splitter = GroupKFold(n_splits=args.folds)
    for fold, (fit_frame, val_frame) in enumerate(
        splitter.split(x_train, groups=groups)
    ):
        fit_started = time.monotonic()
        diff, labels = _make_switch_pairs(
            x_train[fit_frame],
            y_train[fit_frame],
            args.pair_margin,
        )
        scaler = StandardScaler().fit(diff)
        fit_z = scaler.transform(diff)
        if args.clip_z > 0:
            fit_z = np.clip(fit_z, -args.clip_z, args.clip_z)
        model = LogisticRegression(
            C=args.c,
            solver="lbfgs",
            max_iter=500,
            fit_intercept=False,
            random_state=args.seed + fold,
        )
        model.fit(fit_z, labels)
        oof_scores[val_frame] = _score_switch(
            x_train[val_frame], scaler, model, args.clip_z
        )
        print(
            json.dumps(
                {
                    "stage": "fold_done",
                    "fold": fold,
                    "pairs": int(len(diff)),
                    "fit_frames": int(len(fit_frame)),
                    "val_frames": int(len(val_frame)),
                    "elapsed_s": round(time.monotonic() - fit_started, 1),
                }
            ),
            flush=True,
        )
    if np.isnan(oof_scores).any():
        raise RuntimeError("OOF not filled")

    base_train = _macro(
        y_train[:, 0], frame_task, len(train["task_video"])
    )
    oracle_train = _macro(
        y_train.max(1), frame_task, len(train["task_video"])
    )
    top_margin = oof_scores.max(1)
    thresholds = np.unique(
        np.r_[
            -1.0,
            0.0,
            np.quantile(
                top_margin[top_margin > 0],
                [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            )
            if (top_margin > 0).any()
            else [0.0],
        ]
    )
    sweep = []
    for threshold in thresholds:
        chosen = _choose_switch(oof_scores, float(threshold))
        jf = y_train[np.arange(n_train), chosen]
        sweep.append(
            {
                "threshold": float(threshold),
                "macro_jf": _macro(jf, frame_task, len(train["task_video"])),
                "trigger_rate": float(np.mean(chosen != 0)),
                "nonbase": int(np.sum(chosen != 0)),
            }
        )
    feasible = [x for x in sweep if x["trigger_rate"] <= 0.20]
    selected = (
        max(feasible, key=lambda x: x["macro_jf"])
        if feasible
        else sweep[0]
    )
    print(
        json.dumps(
            {
                "stage": "threshold_selected",
                "threshold": selected["threshold"],
                "macro_jf": selected["macro_jf"],
                "trigger_rate": selected["trigger_rate"],
            }
        ),
        flush=True,
    )

    # Refit only on source after freezing threshold, then one valid793 pass.
    diff, labels = _make_switch_pairs(
        x_train, y_train, args.pair_margin
    )
    scaler = StandardScaler().fit(diff)
    fit_z = scaler.transform(diff)
    if args.clip_z > 0:
        fit_z = np.clip(fit_z, -args.clip_z, args.clip_z)
    model = LogisticRegression(
        C=args.c,
        solver="lbfgs",
        max_iter=500,
        fit_intercept=False,
        random_state=args.seed,
    )
    model.fit(fit_z, labels)
    valid_scores = _score_switch(
        x_valid, scaler, model, args.clip_z
    )
    valid_gate = _choose_switch(valid_scores, selected["threshold"])
    p1_jf = valid.get("p1_jf", y_valid[:, 0])
    raw_code = valid.get("raw_code", np.zeros(len(y_valid), dtype=np.int16))
    replace_base = raw_code == 0
    policy_jf = np.where(
        replace_base,
        y_valid[np.arange(len(y_valid)), valid_gate],
        p1_jf,
    )

    def vm(values):
        return _macro(values, valid["frame_task"], len(valid["task_video"]))

    report = {
        "stage": "complete",
        "feature_mode": args.feature_mode,
        "clip_z": float(args.clip_z),
        "source_train_keys": str(args.train_keys)
        if args.train_keys is not None
        else None,
        "features": selected_names,
        "train_oof": {
            "base_macro_jf": base_train,
            "oracle_macro_jf": oracle_train,
            "top1_macro_jf": _macro(
                y_train[np.arange(n_train), _choose_switch(oof_scores, 0.0)],
                frame_task,
                len(train["task_video"]),
            ),
            "sweep": sweep,
            "selected": selected,
        },
        "valid793": {
            "base_macro_jf": vm(y_valid[:, 0]),
            "p1_macro_jf": vm(p1_jf),
            "oracle_macro_jf": vm(y_valid.max(1)),
            "base_replacement_macro_jf": vm(policy_jf),
            "base_replacement_delta_vs_p1": vm(policy_jf) - vm(p1_jf),
            "trigger_rate": float(np.mean(valid_gate != 0)),
            "base_replaced_frames": int(
                np.sum((valid_gate != 0) & replace_base)
            ),
            "union_preserved_frames": int(np.sum(raw_code >= 4)),
        },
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
        valid_frame_task=valid["frame_task"],
    )
    joblib.dump(
        {
            "scaler": scaler,
            "model": model,
            "features": selected_names,
            "clip_z": float(args.clip_z),
        },
        args.out_dir / "base_switch_ranker.joblib",
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
