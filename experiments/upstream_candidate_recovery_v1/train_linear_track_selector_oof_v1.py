#!/usr/bin/env python3
"""OOF diagnostic for causal candidate ranking plus expected-gain gate."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DOC = Path("/mnt/data0/qiaomai/Documents")
ROOT = DOC / "reports/upstream_candidate_recovery_v1"


REF_KEYS = (
    "p1_quality_mean",
    "p1_quality_max",
    "p1_quality_action",
    "p1_quality_gap",
    "loc_valid",
    "boxfit_diff_loc",
    "top1_query_score",
    "query_score_margin",
    "ref_clip_stability",
    "ref_area_frac",
    "log_area_ratio_ref_p1",
    "ref_clip_weighted_box_iou",
)


def load_referdino(ref_dir: Path) -> dict[tuple[int, int], dict]:
    rows = {}
    for path in sorted(ref_dir.glob("ref_*.json")):
        data = json.loads(path.read_text())
        for row in data["rows"]:
            rows[(int(row["tid"]), int(row["pos"]))] = row
    return rows


def evaluate_threshold(
    frames: dict[int, dict],
    predictions: dict[int, float],
    selected_jf: dict[int, float],
    threshold: float,
    folds: tuple[int, ...],
) -> dict:
    by_task: dict[int, list[int]] = {}
    for fid, row in frames.items():
        by_task.setdefault(int(row["task"]), []).append(fid)
    task_deltas = []
    fold_deltas = {fold: [] for fold in folds}
    wins = losses = ties = replacements = 0
    per_task = []
    for task_id, fids in sorted(by_task.items()):
        deltas = []
        for fid in fids:
            row = frames[fid]
            out = float(row["p1_full"])
            if (
                row["gt_present"]
                and row["p1_nonempty"]
                and fid in predictions
                and predictions[fid] >= threshold
            ):
                out = float(selected_jf[fid])
                replacements += 1
            deltas.append(out - float(row["p1_full"]))
        delta = float(np.mean(deltas))
        task_deltas.append(delta)
        fold_deltas[int(frames[fids[0]]["fold"])].append(delta)
        wins += int(delta > 1e-9)
        losses += int(delta < -1e-9)
        ties += int(abs(delta) <= 1e-9)
        per_task.append(
            {"task": task_id, "delta": delta}
        )
    return {
        "threshold": float(threshold),
        "delta_jf": float(np.mean(task_deltas)),
        "by_fold": {
            str(fold): float(np.mean(values))
            for fold, values in fold_deltas.items()
        },
        "wins": int(wins),
        "losses": int(losses),
        "ties": int(ties),
        "replacements": int(replacements),
        "per_task": per_task,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--candidate-features", type=Path, required=True
    )
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=ROOT / "point_track_gate0_k8_pure_full_audit_v2",
    )
    parser.add_argument(
        "--ref-dir",
        type=Path,
        default=ROOT / "referdino_train529_v1",
    )
    parser.add_argument(
        "--candidate-gain-threshold",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--gain-epsilon",
        type=float,
        default=1e-6,
        help="Strict improvement margin used for positive candidate labels.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(
        args.candidate_features, allow_pickle=False
    ) as data:
        X = data["features"].astype(np.float32)
        labels = data["labels"].astype(np.int64)
        folds = data["folds"].astype(np.int64)
        frame_ids = data["frame_ids"].astype(np.int64)
        candidate_jfs = data["candidate_jfs"].astype(
            np.float32
        )
        candidate_gains = data["gains"].astype(
            np.float32
        )
        gt_present_candidates = data[
            "gt_present"
        ].astype(bool)
        feature_names = data["feature_names"].astype(
            str
        ).tolist()
    # Candidate scorer is fit only on GT-present candidate rows.
    candidate_positive_threshold = (
        args.candidate_gain_threshold + args.gain_epsilon
    )
    candidate_binary_labels = (
        candidate_gains > candidate_positive_threshold
    ).astype(np.int64)
    candidate_oof = np.full(len(labels), np.nan, dtype=np.float64)
    candidate_folds = tuple(
        int(value) for value in np.unique(folds).tolist()
    )
    for fold in candidate_folds:
        train = (
            (folds != fold)
            & gt_present_candidates
        )
        test = folds == fold
        model = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                (
                    "lr",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        C=0.2,
                    ),
                ),
            ]
        )
        model.fit(
            X[train],
            candidate_binary_labels[train],
        )
        candidate_oof[test] = model.predict_proba(
            X[test]
        )[:, 1]
    # Aggregate top candidate per frame.
    order = np.argsort(frame_ids, kind="stable")
    sorted_fids = frame_ids[order]
    sorted_scores = candidate_oof[order]
    sorted_jf = candidate_jfs[order]
    sorted_X = X[order]
    unique_frames, starts, counts = np.unique(
        sorted_fids, return_index=True, return_counts=True
    )
    top_candidates = {}
    for fid, start, count in zip(
        unique_frames.tolist(),
        starts.tolist(),
        counts.tolist(),
    ):
        scores = sorted_scores[start : start + count]
        best = int(np.argmax(scores))
        sorted_scores_local = np.sort(scores)
        row = sorted_X[start + best]
        top_candidates[int(fid)] = {
            "score": float(scores[best]),
            "margin": float(
                sorted_scores_local[-1]
                - (
                    sorted_scores_local[-2]
                    if count > 1
                    else 0.0
                )
            ),
            "candidate_jf": float(
                sorted_jf[start + best]
            ),
            "count": int(count),
            "p1_iou": float(
                row[feature_names.index("p1_iou")]
            ),
            "logit_z": float(
                row[feature_names.index("logit_z")]
            ),
            "p1_rank": float(
                row[
                    feature_names.index(
                        "p1_iou_rank_norm"
                    )
                ]
            ),
        }
    frames = {}
    with (args.audit_dir / "per_frame.csv").open() as handle:
        for row in csv.DictReader(handle):
            fid = int(row["task"]) * 100000 + int(
                row["position"]
            )
            present = row["gt_present"] == "True"
            p1_nonempty = (
                row["p1_mask_nonempty"] == "True"
            )
            p1_full = (
                float(row["p1_jf_gt_present"])
                if present
                else (0.0 if p1_nonempty else 100.0)
            )
            frames[fid] = {
                "task": int(row["task"]),
                "fold": int(row["fold"]),
                "gt_present": present,
                "p1_nonempty": p1_nonempty,
                "p1_full": p1_full,
            }
    referdino = load_referdino(args.ref_dir)
    frame_rows = []
    frame_features = []
    frame_gains = []
    frame_folds = []
    frame_fids = []
    selected_jf = {}
    for fid, row in frames.items():
        if (
            not row["gt_present"]
            or not row["p1_nonempty"]
            or fid not in top_candidates
        ):
            continue
        candidate = top_candidates[fid]
        task_id, pos = fid // 100000, fid % 100000
        ref = referdino.get((task_id, pos))
        values = [
            candidate["score"],
            candidate["margin"],
            candidate["count"],
            candidate["p1_iou"],
            candidate["logit_z"],
            candidate["p1_rank"],
        ]
        values += [
            float(ref.get(key, 0.0) or 0.0)
            if ref is not None
            else 0.0
            for key in REF_KEYS
        ]
        frame_features.append(values)
        gain = float(
            candidate["candidate_jf"] - row["p1_full"]
        )
        frame_gains.append(gain)
        frame_folds.append(row["fold"])
        frame_fids.append(fid)
        selected_jf[fid] = candidate["candidate_jf"]
        frame_rows.append(
            {
                "frame_id": fid,
                "task": row["task"],
                "fold": row["fold"],
                "p1_jf": row["p1_full"],
                "selected_candidate_jf": candidate[
                    "candidate_jf"
                ],
                "actual_gain": gain,
            }
        )
    frame_features = np.asarray(
        frame_features, dtype=np.float32
    )
    frame_gains = np.asarray(
        frame_gains, dtype=np.float64
    )
    frame_folds = np.asarray(frame_folds, dtype=np.int64)
    frame_fold_values = tuple(
        int(value) for value in np.unique(frame_folds).tolist()
    )
    regression_predictions = np.zeros(
        len(frame_gains), dtype=np.float64
    )
    for fold in frame_fold_values:
        train = frame_folds != fold
        test = frame_folds == fold
        model = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("ridge", Ridge(alpha=10.0)),
            ]
        )
        model.fit(
            frame_features[train], frame_gains[train]
        )
        regression_predictions[test] = model.predict(
            frame_features[test]
        )
    predictions = {
        int(fid): float(score)
        for fid, score in zip(
            frame_fids,
            regression_predictions.tolist(),
        )
    }
    thresholds = (0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0)
    threshold_results = {
        str(threshold): evaluate_threshold(
            frames,
            predictions,
            selected_jf,
            threshold,
            frame_fold_values,
        )
        for threshold in thresholds
    }
    report = {
        "protocol": {
            "strictly_causal_k8": True,
            "candidate_model": (
                "fold-OOF standardized LogisticRegression on "
                "GT-present candidate rows; positive label is strict "
                f"gain > {candidate_positive_threshold:g}"
            ),
            "frame_gate_model": (
                "fold-OOF Ridge regression predicting top "
                "candidate exact96 J&F gain over P1"
            ),
            "replacement_slice": (
                "GT-present frames with nonempty P1 mask"
            ),
            "gt_empty_policy": (
                "GT-empty never replaced; full-frame P1 score used"
            ),
            "diagnostic_only": (
                "Threshold sweep is OOF development diagnostics "
                "and must not be treated as frozen deployment."
            ),
        },
        "candidate_rows_gt_present": int(
            gt_present_candidates.sum()
        ),
        "candidate_auc_oof": float(
            roc_auc_score(
                candidate_binary_labels[gt_present_candidates],
                candidate_oof[
                    gt_present_candidates
                ],
            )
        ),
        "frame_gate_rows": len(frame_gains),
        "frame_gate_mae": float(
            mean_absolute_error(
                frame_gains, regression_predictions
            )
        ),
        "frame_gate_corr": float(
            np.corrcoef(
                frame_gains, regression_predictions
            )[0, 1]
        ),
        "p1_full_task_macro": float(
            np.mean(
                [
                    np.mean(
                        [
                            row["p1_full"]
                            for row in frames.values()
                            if row["task"] == task_id
                        ]
                    )
                    for task_id in sorted(
                        {row["task"] for row in frames.values()}
                    )
                ]
            )
        ),
        "threshold_results": threshold_results,
        "frame_rows_sample": frame_rows[:20],
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    np.savez_compressed(
        args.output_dir / "frame_scores.npz",
        frame_ids=frame_fids,
        frame_folds=frame_folds,
        frame_gains=frame_gains,
        predictions=regression_predictions,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
