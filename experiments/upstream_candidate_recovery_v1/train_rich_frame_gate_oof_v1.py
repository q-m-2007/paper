#!/usr/bin/env python3
"""OOF diagnostic for stronger frame-level replace/keep gain models.

This script does not train or save a deployable selector. It evaluates
strictly causal, video-grouped OOF predictions on the frozen candidate
feature table. Candidate ranking is fixed to the stored OOF candidate score
(or a fold-local logistic fit when absent); only the decision to replace P1
with that frame's top-ranked candidate is modeled.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
)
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

TOP1_CANDIDATE_KEYS = (
    "object_score_logit",
    "log_mask_area",
    "logit_rel_mean",
    "logit_margin_top",
    "logit_z",
    "area_rel_median",
    "area_rank_norm",
    "track_age_frames",
    "track_observation_ratio",
    "track_gap_penalty",
    "prev_mask_iou",
    "area_stability_prev",
    "obj_ptr_cos_prev",
    "maskmem_cos_prev",
    "area_stability_so_far",
    "logit_mean_so_far",
    "logit_delta_mean_past",
    "p1_iou",
    "p1_dice",
    "p1_inter_over_p1",
    "p1_iou_rank_norm",
    "p1_proxy_logit_gap",
    "grid_seed",
)

SUMMARY_CANDIDATE_KEYS = (
    "p1_iou",
    "p1_iou_rank_norm",
    "logit_rel_mean",
    "logit_z",
    "log_mask_area",
    "prev_mask_iou",
    "track_age_frames",
)


def load_referdino(ref_dir: Path) -> dict[tuple[int, int], dict]:
    rows = {}
    for path in sorted(ref_dir.glob("ref_*.json")):
        data = json.loads(path.read_text())
        for row in data["rows"]:
            rows[(int(row["tid"]), int(row["pos"]))] = row
    return rows


def safe_entropy(probabilities: np.ndarray) -> float:
    if probabilities.size == 0:
        return 0.0
    p = np.asarray(probabilities, dtype=np.float64)
    p = np.maximum(p, 1e-9)
    return float(-np.sum(p * np.log(p)))


def build_frame_table(
    candidate_features: Path,
    audit_dir: Path,
    ref_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    with np.load(candidate_features, allow_pickle=False) as data:
        X = data["features"].astype(np.float32)
        labels = data["labels"].astype(np.int64)
        folds = data["folds"].astype(np.int64)
        frame_ids = data["frame_ids"].astype(np.int64)
        candidate_jfs = data["candidate_jfs"].astype(np.float32)
        gains = data["gains"].astype(np.float32)
        gt_present = data["gt_present"].astype(bool)
        feature_names = data["feature_names"].astype(str).tolist()
        if "oof_candidate_scores" in data.files:
            candidate_scores = data[
                "oof_candidate_scores"
            ].astype(np.float64)
        else:
            candidate_scores = None

    if candidate_scores is None:
        candidate_scores = np.full(
            len(labels), np.nan, dtype=np.float64
        )
        for fold in sorted(np.unique(folds).tolist()):
            train = (folds != fold) & gt_present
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
                            C=1.0,
                        ),
                    ),
                ]
            )
            model.fit(X[train], labels[train])
            candidate_scores[test] = model.predict_proba(
                X[test]
            )[:, 1]

    assert len(labels) == len(X) == len(folds) == len(frame_ids)
    assert len(candidate_jfs) == len(gains) == len(gt_present)
    assert np.all(labels[~gt_present] == 0)

    order = np.argsort(frame_ids, kind="stable")
    sorted_fids = frame_ids[order]
    sorted_scores = candidate_scores[order]
    sorted_jfs = candidate_jfs[order]
    sorted_gains = gains[order]
    sorted_X = X[order]
    sorted_gt_present = gt_present[order]
    unique_frames, starts, counts = np.unique(
        sorted_fids, return_index=True, return_counts=True
    )
    feature_index = {
        name: index for index, name in enumerate(feature_names)
    }
    top1_indices = {
        name: feature_index[name]
        for name in TOP1_CANDIDATE_KEYS
        if name in feature_index
    }
    summary_indices = {
        name: feature_index[name]
        for name in SUMMARY_CANDIDATE_KEYS
        if name in feature_index
    }

    frames: dict[int, dict] = {}
    with (audit_dir / "per_frame.csv").open() as handle:
        for row in csv.DictReader(handle):
            fid = int(row["task"]) * 100000 + int(row["position"])
            present = row["gt_present"] == "True"
            p1_nonempty = row["p1_mask_nonempty"] == "True"
            p1_full = (
                float(row["p1_jf_gt_present"])
                if present
                else (0.0 if p1_nonempty else 100.0)
            )
            frames[fid] = {
                "task": int(row["task"]),
                "position": int(row["position"]),
                "fold": int(row["fold"]),
                "gt_present": present,
                "p1_nonempty": p1_nonempty,
                "p1_full": p1_full,
            }

    referdino = load_referdino(ref_dir)
    rows: list[list[float]] = []
    targets: list[float] = []
    row_folds: list[int] = []
    row_frame_ids: list[int] = []
    selected_jf: dict[int, float] = {}
    rank_top1_recall = []
    column_names: list[str] | None = None

    for fid, start, count in zip(
        unique_frames.tolist(),
        starts.tolist(),
        counts.tolist(),
    ):
        fid = int(fid)
        frame = frames.get(fid)
        if frame is None:
            continue
        if (
            not frame["gt_present"]
            or not frame["p1_nonempty"]
        ):
            continue
        if count == 0:
            continue
        local = np.arange(start, start + count)
        scores = sorted_scores[local]
        ranking = np.argsort(-scores, kind="stable")
        ranked_rows = local[ranking]
        top_rows = ranked_rows[: min(3, len(ranked_rows))]
        top_features = sorted_X[top_rows]
        top_scores = sorted_scores[top_rows]
        top_jfs = sorted_jfs[local]
        top_gains = sorted_gains[local]
        best_local = int(ranking[0])
        best_row = int(local[best_local])
        actual_gain = float(sorted_gains[best_row])
        selected_jf[fid] = float(sorted_jfs[best_row])

        best_positive = float(np.max(top_gains) > 1e-6)
        rank_top1_recall.append(
            (
                best_positive,
                float(scores[best_local] >= np.max(scores) - 1e-12),
            )
        )

        task = frame["task"]
        position = frame["position"]
        ref = referdino.get((task, position))
        values: list[tuple[str, float]] = [
            ("top1_score", float(scores[best_local])),
            (
                "top2_score",
                float(top_scores[1])
                if len(top_scores) > 1
                else 0.0,
            ),
            (
                "top3_score",
                float(top_scores[2])
                if len(top_scores) > 2
                else 0.0,
            ),
            (
                "score_margin",
                float(top_scores[0] - top_scores[1])
                if len(top_scores) > 1
                else float(top_scores[0]),
            ),
            (
                "score_entropy",
                safe_entropy(scores),
            ),
            ("candidate_count", float(count)),
            (
                "score_gt_097",
                float(np.mean(scores >= 0.97)),
            ),
            (
                "score_gt_098",
                float(np.mean(scores >= 0.98)),
            ),
            (
                "score_gt_099",
                float(np.mean(scores >= 0.99)),
            ),
        ]
        values.extend(
            (
                f"top1_{name}",
                float(sorted_X[best_row, index]),
            )
            for name, index in top1_indices.items()
        )
        for name, index in summary_indices.items():
            top_values = sorted_X[top_rows, index].astype(
                np.float64
            )
            finite = top_values[np.isfinite(top_values)]
            values.extend(
                [
                    (
                        f"top3_mean_{name}",
                        float(np.mean(finite))
                        if finite.size
                        else float("nan"),
                    ),
                    (
                        f"top3_min_{name}",
                        float(np.min(finite))
                        if finite.size
                        else float("nan"),
                    ),
                    (
                        f"top3_max_{name}",
                        float(np.max(finite))
                        if finite.size
                        else float("nan"),
                    ),
                ]
            )
        values.extend(
            (
                f"ref_{key}",
                float(ref.get(key, 0.0) or 0.0)
                if ref is not None
                else 0.0,
            )
            for key in REF_KEYS
        )
        names = [name for name, _ in values]
        if column_names is None:
            column_names = names
        elif names != column_names:
            raise RuntimeError("inconsistent frame feature schema")
        rows.append([value for _, value in values])
        targets.append(actual_gain)
        row_folds.append(frame["fold"])
        row_frame_ids.append(fid)

    assert column_names is not None
    return (
        np.asarray(rows, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
        np.asarray(row_folds, dtype=np.int64),
        np.asarray(row_frame_ids, dtype=np.int64),
        column_names,
    )


def evaluate_policy(
    frames: dict[int, dict],
    frame_ids: np.ndarray,
    predictions: np.ndarray,
    selected_jf: dict[int, float],
    folds: tuple[int, ...],
    threshold: float,
) -> dict:
    by_task: dict[int, list[int]] = {}
    for fid, row in frames.items():
        by_task.setdefault(int(row["task"]), []).append(fid)
    prediction_lookup = {
        int(fid): float(pred)
        for fid, pred in zip(frame_ids.tolist(), predictions.tolist())
    }
    per_task = []
    fold_values = {fold: [] for fold in folds}
    wins = losses = ties = 0
    replacements = 0
    triggered_gains = []
    for task_id, fids in sorted(by_task.items()):
        deltas = []
        for fid in fids:
            row = frames[fid]
            out = float(row["p1_full"])
            if (
                row["gt_present"]
                and row["p1_nonempty"]
                and fid in prediction_lookup
                and prediction_lookup[fid] >= threshold
                and fid in selected_jf
            ):
                out = float(selected_jf[fid])
                replacements += 1
                triggered_gains.append(
                    out - float(row["p1_full"])
                )
            deltas.append(out - float(row["p1_full"]))
        delta = float(np.mean(deltas))
        per_task.append({"task": task_id, "delta": delta})
        fold_values[int(frames[fids[0]]["fold"])].append(delta)
        wins += int(delta > 1e-9)
        losses += int(delta < -1e-9)
        ties += int(abs(delta) <= 1e-9)
    gain_array = np.asarray(triggered_gains, dtype=np.float64)
    return {
        "threshold": float(threshold),
        "delta_jf": float(np.mean([row["delta"] for row in per_task])),
        "by_fold": {
            str(fold): float(np.mean(values))
            for fold, values in fold_values.items()
            if values
        },
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "replacements": replacements,
        "triggered_mean_gain": (
            float(gain_array.mean()) if gain_array.size else 0.0
        ),
        "triggered_positive_rate": (
            float(np.mean(gain_array > 1e-6))
            if gain_array.size
            else 0.0
        ),
        "triggered_worst_gain": (
            float(gain_array.min()) if gain_array.size else 0.0
        ),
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
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    X, y, folds, frame_ids, feature_names = build_frame_table(
        args.candidate_features,
        args.audit_dir,
        args.ref_dir,
    )
    frames: dict[int, dict] = {}
    with (args.audit_dir / "per_frame.csv").open() as handle:
        for row in csv.DictReader(handle):
            fid = int(row["task"]) * 100000 + int(row["position"])
            present = row["gt_present"] == "True"
            p1_nonempty = row["p1_mask_nonempty"] == "True"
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

    selected_jf: dict[int, float] = {}
    with np.load(
        args.candidate_features, allow_pickle=False
    ) as data:
        candidate_scores = data[
            "oof_candidate_scores"
        ].astype(np.float64)
        candidate_frame_ids = data["frame_ids"].astype(np.int64)
        candidate_jfs = data["candidate_jfs"].astype(np.float32)
    order = np.argsort(candidate_frame_ids, kind="stable")
    sorted_fids = candidate_frame_ids[order]
    sorted_scores = candidate_scores[order]
    sorted_jfs = candidate_jfs[order]
    unique_frames, starts, counts = np.unique(
        sorted_fids, return_index=True, return_counts=True
    )
    for fid, start, count in zip(
        unique_frames.tolist(),
        starts.tolist(),
        counts.tolist(),
    ):
        local = np.arange(start, start + count)
        best = int(np.argmax(sorted_scores[local]))
        selected_jf[int(fid)] = float(
            sorted_jfs[int(local[best])]
        )

    fold_values = tuple(
        int(value) for value in np.unique(folds).tolist()
    )
    model_specs = {
        "ridge10": lambda: Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("model", Ridge(alpha=10.0)),
            ]
        ),
        "hgb_l2": lambda: Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        loss="squared_error",
                        learning_rate=0.05,
                        max_iter=200,
                        max_leaf_nodes=15,
                        l2_regularization=1.0,
                        min_samples_leaf=40,
                        random_state=0,
                    ),
                ),
            ]
        ),
        "hgb_l1": lambda: Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        loss="absolute_error",
                        learning_rate=0.05,
                        max_iter=200,
                        max_leaf_nodes=15,
                        l2_regularization=1.0,
                        min_samples_leaf=40,
                        random_state=0,
                    ),
                ),
            ]
        ),
        "extra_trees": lambda: Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                (
                    "model",
                    ExtraTreesRegressor(
                        n_estimators=300,
                        max_depth=16,
                        min_samples_leaf=20,
                        max_features=0.7,
                        n_jobs=-1,
                        random_state=0,
                    ),
                ),
            ]
        ),
    }

    model_reports = {}
    thresholds = (
        -5.0,
        -2.0,
        0.0,
        0.5,
        1.0,
        2.0,
        3.0,
        5.0,
        8.0,
        10.0,
        15.0,
    )
    predictions_by_model = {}
    for model_name, factory in model_specs.items():
        oof = np.zeros(len(y), dtype=np.float64)
        by_fold = {}
        for fold in fold_values:
            train = folds != fold
            test = folds == fold
            model = factory()
            model.fit(X[train], y[train])
            oof[test] = model.predict(X[test])
            fold_rmse = float(
                np.sqrt(np.mean((oof[test] - y[test]) ** 2))
            )
            by_fold[str(fold)] = {
                "rows": int(test.sum()),
                "mae": float(mean_absolute_error(y[test], oof[test])),
                "rmse": fold_rmse,
                "corr": float(np.corrcoef(y[test], oof[test])[0, 1]),
            }
        predictions_by_model[model_name] = oof
        model_reports[model_name] = {
            "mae": float(mean_absolute_error(y, oof)),
            "rmse": float(np.sqrt(np.mean((oof - y) ** 2))),
            "corr": float(np.corrcoef(y, oof)[0, 1]),
            "auc_gain_gt_0": float(
                roc_auc_score((y > 1e-6).astype(int), oof)
            ),
            "by_fold": by_fold,
            "threshold_results": {
                str(threshold): evaluate_policy(
                    frames,
                    frame_ids,
                    oof,
                    selected_jf,
                    fold_values,
                    threshold,
                )
                for threshold in thresholds
            },
        }

    report = {
        "protocol": {
            "strictly_causal_k8": True,
            "training_rows": (
                "GT-present frames with nonempty P1 and at least one "
                "candidate; top-1 candidate fixed by stored OOF candidate "
                "score; frame gates are fit fold-locally on other folds."
            ),
            "diagnostic_only": True,
            "no_deployable_model_saved": True,
            "no_new_signals": True,
        },
        "rows": int(len(y)),
        "features": feature_names,
        "target_summary": {
            "mean": float(y.mean()),
            "positive_rate": float(np.mean(y > 1e-6)),
            "p10": float(np.quantile(y, 0.1)),
            "p25": float(np.quantile(y, 0.25)),
            "p50": float(np.quantile(y, 0.5)),
            "p75": float(np.quantile(y, 0.75)),
            "p90": float(np.quantile(y, 0.9)),
        },
        "models": model_reports,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    np.savez_compressed(
        args.output_dir / "frame_scores.npz",
        frame_ids=frame_ids,
        targets=y,
        folds=folds,
        **{
            f"pred_{name}": values
            for name, values in predictions_by_model.items()
        },
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
