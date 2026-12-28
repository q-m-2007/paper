#!/usr/bin/env python3
"""Strictly causal clip-level tracklet selection OOF diagnostic.

Unlike the per-frame gate, this script aggregates raw causal candidate
features within each current 8-frame clip and selects at most one tracklet
for that clip.  P1 is kept on every frame outside the selected tracklet.
No stored second-level OOF score is used; all model predictions are outer
video-grouped OOF from raw candidate features.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DOC = Path("/mnt/data0/qiaomai/Documents")
ROOT = DOC / "reports/upstream_candidate_recovery_v1"
CLIP_SIZE = 8

AGGREGATE_FEATURES = (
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
)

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


def unpack96(packed: np.ndarray) -> np.ndarray:
    packed = np.asarray(packed, dtype=np.uint8)
    if packed.shape[-1] == 1152:
        reshaped = packed.reshape(*packed.shape[:-1], 96, 12)
    elif packed.shape[-2:] == (96, 12):
        reshaped = packed
    else:
        raise ValueError(f"unexpected packed shape: {packed.shape}")
    return np.unpackbits(
        reshaped, axis=-1, bitorder="big"
    )[..., :96].astype(bool)

RELATIVE_KEYS = (
    "mean_object_score_logit",
    "mean_logit_z",
    "mean_log_mask_area",
    "mean_p1_iou",
    "mean_prev_mask_iou",
    "mean_maskmem_cos_prev",
    "eligible_frames",
    "mean_ref_top1_query_score",
    "mean_ref_boxfit_diff_loc",
    "motion_mean_speed",
    "motion_net_speed",
    "motion_straightness",
    "clip_score_available",
    "clip_full_cos",
    "clip_full_p1_cos",
    "clip_full_diff",
    "clip_motion_cos",
    "clip_motion_p1_cos",
    "clip_motion_diff",
)


def load_frames(per_frame_path: Path) -> dict[int, dict]:
    frames = {}
    with per_frame_path.open() as handle:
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
    return frames


def load_referdino(ref_dir: Path) -> dict[tuple[int, int], dict]:
    rows = {}
    for path in sorted(ref_dir.glob("ref_*.json")):
        data = json.loads(path.read_text())
        for row in data["rows"]:
            rows[(int(row["tid"]), int(row["pos"]))] = row
    return rows


def load_clip_scores(
    score_dir: Path | None,
) -> dict[int, dict[tuple[int, int, int], dict[str, float]]]:
    if score_dir is None:
        return {}
    results = {}
    for path in sorted(score_dir.glob("task_*_clip_scores.npz")):
        with np.load(path, allow_pickle=False) as data:
            task = int(data["task"].item())
            rows = {}
            for index in range(len(data["object_id"])):
                key = (
                    int(data["online_clip"][index]),
                    int(data["object_id"][index]),
                    int(data["raw_clip_id"][index]),
                )
                rows[key] = {
                    "full_cos": float(data["full_cos"][index]),
                    "full_p1_cos": float(
                        data["full_p1_cos"][index]
                    ),
                    "full_diff": float(data["full_diff"][index]),
                    "motion_cos": float(data["motion_cos"][index]),
                    "motion_p1_cos": float(
                        data["motion_p1_cos"][index]
                    ),
                    "motion_diff": float(data["motion_diff"][index]),
                }
            results[task] = rows
    return results


def task_row_ranges(task_ids: np.ndarray) -> dict[int, tuple[int, int]]:
    order = np.argsort(task_ids, kind="stable")
    sorted_tasks = task_ids[order]
    unique, starts, counts = np.unique(
        sorted_tasks, return_index=True, return_counts=True
    )
    return {
        int(task): (
            int(order[start]),
            int(order[start + count - 1] + 1),
        )
        for task, start, count in zip(
            unique.tolist(), starts.tolist(), counts.tolist()
        )
    }


def build_tracklet_table(
    candidate_features: Path,
    track_dir: Path,
    audit_dir: Path,
    ref_dir: Path,
    clip_scores: dict[
        int, dict[tuple[int, int, int], dict[str, float]]
    ] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], list[dict]]:
    frames = load_frames(audit_dir / "per_frame.csv")
    referdino = load_referdino(ref_dir)
    with np.load(
        candidate_features, allow_pickle=False
    ) as data:
        feature_names = data["feature_names"].astype(str).tolist()
        feature_index = {
            name: index for index, name in enumerate(feature_names)
        }
        aggregate_indices = {
            name: feature_index[name]
            for name in AGGREGATE_FEATURES
            if name in feature_index
        }
        X = data["features"].astype(np.float32)
        task_ids = data["task_ids"].astype(np.int64)
        frame_ids = data["frame_ids"].astype(np.int64)
        folds = data["folds"].astype(np.int64)
        gains = data["gains"].astype(np.float32)

    ranges = task_row_ranges(task_ids)
    task_frame_counts: dict[int, int] = defaultdict(int)
    for fid, row in frames.items():
        task_frame_counts[int(row["task"])] = max(
            task_frame_counts[int(row["task"])],
            int(row["position"]) + 1,
        )

    tracklet_rows: list[dict] = []
    alignment_failures = 0

    for task_index in sorted(ranges):
        start_row, end_row = ranges[task_index]
        task_path = track_dir / (
            f"task_{task_index:04d}_sam3_points.npz"
        )
        with np.load(task_path, allow_pickle=False) as archive:
            positions = archive["frame_pos"].astype(np.int64)
            object_ids = archive["obj_id"].astype(np.int64)
            clip_ids = archive["clip_id"].astype(np.int64)
            packed = archive["packed_masks"]
            nonempty = np.any(
                packed.reshape(len(packed), -1) != 0, axis=1
            )
        masks = unpack96(packed)
        areas = masks.reshape(len(masks), -1).sum(axis=1)
        coordinates = np.arange(96, dtype=np.float64)
        centroid_x = (
            masks.sum(axis=1) @ coordinates
        ) / np.maximum(areas, 1.0)
        centroid_y = (
            masks.sum(axis=2) @ coordinates
        ) / np.maximum(areas, 1.0)
        by_frame: dict[int, list[int]] = defaultdict(list)
        for record_index, position in enumerate(positions.tolist()):
            if bool(nonempty[record_index]):
                by_frame[int(position)].append(record_index)

        rows_by_frame: dict[int, list[int]] = defaultdict(list)
        for row_index in range(start_row, end_row):
            fid = int(frame_ids[row_index])
            pos = fid - task_index * 100000
            rows_by_frame[pos].append(row_index)

        entries_by_tracklet: dict[
            tuple[int, int], list[int]
        ] = defaultdict(list)
        record_by_row: dict[int, int] = {}
        raw_clip_by_tracklet: dict[
            tuple[int, int], int
        ] = {}
        for pos, row_indices in rows_by_frame.items():
            record_indices = by_frame.get(pos, [])
            if len(row_indices) != len(record_indices):
                alignment_failures += max(
                    abs(len(row_indices) - len(record_indices)), 1
                )
                continue
            for row_index, record_index in zip(
                row_indices, record_indices
            ):
                record_by_row[int(row_index)] = int(record_index)
                fid = int(frame_ids[row_index])
                if not frames[fid]["p1_nonempty"]:
                    continue
                raw_clip = int(clip_ids[record_index])
                if raw_clip >= 100000:
                    online_clip = raw_clip - 100000
                else:
                    online_clip = pos // CLIP_SIZE
                key = (online_clip, int(object_ids[record_index]))
                entries_by_tracklet[key].append(row_index)
                raw_clip_by_tracklet[key] = raw_clip

        # Relative mask motion inside each current clip. Frame-level median
        # displacement across visible tracklets removes common camera drift.
        clip_positions: dict[int, dict[int, tuple[float, float]]] = (
            defaultdict(dict)
        )
        for (online_clip, object_id), row_indices in entries_by_tracklet.items():
            for row_index in row_indices:
                record_index = record_by_row[int(row_index)]
                pos = int(frame_ids[row_index]) - task_index * 100000
                clip_positions[online_clip][
                    (int(object_id), pos)
                ] = (
                    float(centroid_x[record_index]),
                    float(centroid_y[record_index]),
                )
        background_shift: dict[tuple[int, int], tuple[float, float]] = {}
        for online_clip, position_map in clip_positions.items():
            positions_in_clip = sorted(
                {pos for _, pos in position_map}
            )
            for left_pos, right_pos in zip(
                positions_in_clip[:-1], positions_in_clip[1:]
            ):
                shifts = []
                for (object_id, pos), (x0, y0) in position_map.items():
                    if pos != left_pos:
                        continue
                    right = position_map.get(
                        (object_id, right_pos)
                    )
                    if right is None:
                        continue
                    dx = (right[0] - x0) / max(
                        right_pos - left_pos, 1
                    )
                    dy = (right[1] - y0) / max(
                        right_pos - left_pos, 1
                    )
                    shifts.append((dx, dy))
                if shifts:
                    values = np.asarray(shifts, dtype=np.float64)
                    background_shift[
                        (online_clip, left_pos)
                    ] = (
                        float(np.median(values[:, 0])),
                        float(np.median(values[:, 1])),
                    )

        clip_rows: dict[int, list[dict]] = defaultdict(list)
        for (online_clip, object_id), row_indices in entries_by_tracklet.items():
            if not row_indices:
                continue
            row_array = np.asarray(row_indices, dtype=np.int64)
            fids = frame_ids[row_array]
            if len(fids) == 0:
                continue
            clip_length = min(
                CLIP_SIZE,
                max(task_frame_counts[task_index] - online_clip * CLIP_SIZE, 1),
            )
            feature_values: dict[str, float] = {
                "online_clip": float(online_clip),
                "is_static": float(
                    raw_clip_by_tracklet[
                        (online_clip, object_id)
                    ]
                    < 100000
                ),
                "eligible_frames": float(len(row_indices)),
                "clip_coverage": float(
                    len(row_indices) / max(clip_length, 1)
                ),
                "object_id": float(object_id),
            }
            position_map = {
                pos: clip_positions[online_clip][
                    (int(object_id), pos)
                ]
                for pos in range(
                    online_clip * CLIP_SIZE,
                    min(
                        online_clip * CLIP_SIZE + CLIP_SIZE,
                        task_frame_counts[task_index],
                    ),
                )
                if (int(object_id), pos)
                in clip_positions[online_clip]
            }
            ordered_positions = sorted(position_map)
            relative_vectors = []
            for left_pos, right_pos in zip(
                ordered_positions[:-1], ordered_positions[1:]
            ):
                gap = max(right_pos - left_pos, 1)
                x0, y0 = position_map[left_pos]
                x1, y1 = position_map[right_pos]
                bg_x, bg_y = background_shift.get(
                    (online_clip, left_pos), (0.0, 0.0)
                )
                relative_vectors.append(
                    (
                        (x1 - x0) / gap - bg_x,
                        (y1 - y0) / gap - bg_y,
                    )
                )
            if relative_vectors:
                vectors = np.asarray(
                    relative_vectors, dtype=np.float64
                )
                speeds = np.linalg.norm(vectors, axis=1)
                net = vectors.sum(axis=0)
                path_length = float(speeds.sum())
                net_speed = float(np.linalg.norm(net))
                feature_values.update(
                    {
                        "motion_mean_dx": float(
                            np.mean(vectors[:, 0])
                        ),
                        "motion_mean_dy": float(
                            np.mean(vectors[:, 1])
                        ),
                        "motion_mean_speed": float(
                            np.mean(speeds)
                        ),
                        "motion_max_speed": float(
                            np.max(speeds)
                        ),
                        "motion_net_dx": float(net[0]),
                        "motion_net_dy": float(net[1]),
                        "motion_net_speed": net_speed,
                        "motion_path_length": path_length,
                        "motion_straightness": float(
                            net_speed / max(path_length, 1e-6)
                        ),
                        "motion_direction_consistency": float(
                            np.mean(
                                [
                                    float(
                                        np.dot(
                                            vectors[i],
                                            vectors[i + 1],
                                        )
                                        / max(
                                            speeds[i]
                                            * speeds[i + 1],
                                            1e-8,
                                        )
                                    )
                                    for i in range(
                                        len(vectors) - 1
                                    )
                                ]
                            )
                            if len(vectors) > 1
                            else 1.0
                        ),
                    }
                )
            else:
                for name in (
                    "motion_mean_dx",
                    "motion_mean_dy",
                    "motion_mean_speed",
                    "motion_max_speed",
                    "motion_net_dx",
                    "motion_net_dy",
                    "motion_net_speed",
                    "motion_path_length",
                    "motion_straightness",
                    "motion_direction_consistency",
                ):
                    feature_values[name] = 0.0
            for name, index in aggregate_indices.items():
                values = X[row_array, index].astype(np.float64)
                finite = values[np.isfinite(values)]
                feature_values[f"mean_{name}"] = (
                    float(np.mean(finite))
                    if finite.size
                    else float("nan")
                )
                feature_values[f"min_{name}"] = (
                    float(np.min(finite))
                    if finite.size
                    else float("nan")
                )
                feature_values[f"max_{name}"] = (
                    float(np.max(finite))
                    if finite.size
                    else float("nan")
                )
                feature_values[f"std_{name}"] = (
                    float(np.std(finite))
                    if finite.size > 1
                    else 0.0
                )
            ref_values = []
            for fid in fids.tolist():
                row_frame = frames[int(fid)]
                ref = referdino.get(
                    (
                        int(row_frame["task"]),
                        int(row_frame["position"]),
                    )
                )
                ref_values.append(
                    [
                        float(ref.get(key, 0.0) or 0.0)
                        if ref is not None
                        else 0.0
                        for key in REF_KEYS
                    ]
                )
            ref_matrix = np.asarray(ref_values, dtype=np.float64)
            ref_mean = (
                ref_matrix.mean(axis=0)
                if ref_matrix.size
                else np.zeros(len(REF_KEYS), dtype=np.float64)
            )
            for key, value in zip(REF_KEYS, ref_mean.tolist()):
                feature_values[f"mean_ref_{key}"] = value
            clip_row = (
                (clip_scores or {})
                .get(task_index, {})
                .get(
                    (
                        online_clip,
                        object_id,
                        raw_clip_by_tracklet[
                            (online_clip, object_id)
                        ],
                    )
                )
            )
            if clip_row is None:
                feature_values["clip_score_available"] = 0.0
                for name in (
                    "full_cos",
                    "full_p1_cos",
                    "full_diff",
                    "motion_cos",
                    "motion_p1_cos",
                    "motion_diff",
                ):
                    feature_values[f"clip_{name}"] = 0.0
            else:
                feature_values["clip_score_available"] = 1.0
                for name, value in clip_row.items():
                    feature_values[f"clip_{name}"] = float(value)
            target = float(np.sum(gains[row_array]))
            mean_gain = float(np.mean(gains[row_array]))
            rollouts = [
                (
                    int(fid),
                    float(gains[row_index]),
                )
                for fid, row_index in zip(
                    fids.tolist(), row_indices
                )
            ]
            row_dict = {
                "task": task_index,
                "fold": int(folds[row_indices[0]]),
                "online_clip": online_clip,
                "object_id": object_id,
                "target_total_gain": target,
                "target_mean_gain": mean_gain,
                "entries": rollouts,
                "features": feature_values,
            }
            tracklet_rows.append(row_dict)
            clip_rows[online_clip].append(row_dict)

        # Add current-clip context and within-clip relative ranks.
        for online_clip, rows in clip_rows.items():
            clip_fids = {
                fid
                for row in rows
                for fid, _ in row["entries"]
            }
            clip_ref_values = []
            for fid in clip_fids:
                row_frame = frames[int(fid)]
                ref = referdino.get(
                    (
                        int(row_frame["task"]),
                        int(row_frame["position"]),
                    )
                )
                clip_ref_values.append(
                    [
                        float(ref.get(key, 0.0) or 0.0)
                        if ref is not None
                        else 0.0
                        for key in REF_KEYS
                    ]
                )
            clip_ref_matrix = np.asarray(
                clip_ref_values, dtype=np.float64
            )
            clip_ref_mean = (
                clip_ref_matrix.mean(axis=0)
                if clip_ref_matrix.size
                else np.zeros(len(REF_KEYS), dtype=np.float64)
            )
            ns_tracklets = len(rows)
            ns_static = sum(
                1 for row in rows if row["features"]["is_static"] > 0.5
            )
            for row in rows:
                f = row["features"]
                f["clip_tracklets"] = float(ns_tracklets)
                f["clip_static_tracklets"] = float(ns_static)
                f["clip_reseed_tracklets"] = float(
                    ns_tracklets - ns_static
                )
                for key, value in zip(REF_KEYS, clip_ref_mean.tolist()):
                    f[f"clip_ref_{key}"] = value
            for key in RELATIVE_KEYS:
                if not rows or key not in rows[0]["features"]:
                    continue
                values = np.asarray(
                    [row["features"][key] for row in rows],
                    dtype=np.float64,
                )
                finite = values[np.isfinite(values)]
                mean = float(np.mean(finite)) if finite.size else 0.0
                std = float(np.std(finite)) if finite.size else 1.0
                order = np.argsort(
                    np.where(np.isfinite(values), values, -np.inf),
                    kind="stable",
                )
                ranks = np.empty(len(rows), dtype=np.float64)
                ranks[order] = np.arange(
                    len(rows), dtype=np.float64
                ) / max(len(rows) - 1, 1)
                for row_position, row in enumerate(rows):
                    value = row["features"][key]
                    row["features"][f"z_{key}"] = (
                        float((value - mean) / max(std, 1e-6))
                        if np.isfinite(value)
                        else 0.0
                    )
                    row["features"][f"rank_{key}"] = float(
                        ranks[row_position]
                    )

    if alignment_failures:
        raise RuntimeError(
            f"candidate/track alignment failures: {alignment_failures}"
        )

    feature_names = sorted(tracklet_rows[0]["features"])
    for row in tracklet_rows:
        if sorted(row["features"]) != feature_names:
            raise RuntimeError("inconsistent tracklet feature schema")
    matrix = np.asarray(
        [
            [row["features"][name] for name in feature_names]
            for row in tracklet_rows
        ],
        dtype=np.float32,
    )
    targets = np.asarray(
        [row["target_total_gain"] for row in tracklet_rows],
        dtype=np.float32,
    )
    row_folds = np.asarray(
        [row["fold"] for row in tracklet_rows],
        dtype=np.int64,
    )
    row_tasks = np.asarray(
        [row["task"] for row in tracklet_rows],
        dtype=np.int64,
    )
    metadata = [
        {
            "task": row["task"],
            "fold": row["fold"],
            "online_clip": row["online_clip"],
            "object_id": row["object_id"],
            "target_total_gain": row["target_total_gain"],
            "target_mean_gain": row["target_mean_gain"],
            "entries": row["entries"],
        }
        for row in tracklet_rows
    ]
    return (
        matrix,
        targets,
        row_folds,
        row_tasks,
        feature_names,
        metadata,
    )


def evaluate_selected(
    frames: dict[int, dict],
    metadata: list[dict],
    predictions: np.ndarray,
    threshold: float,
    folds: tuple[int, ...],
) -> dict:
    by_clip: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, row in enumerate(metadata):
        by_clip[(row["task"], row["online_clip"])].append(index)

    delta_by_frame: dict[int, float] = {}
    selected_clips = 0
    selected_frames = 0
    selected_gains = []
    for key, indices in by_clip.items():
        best_index = max(
            indices,
            key=lambda index: (
                float(predictions[index]),
                len(metadata[index]["entries"]),
                -int(metadata[index]["object_id"]),
            ),
        )
        if float(predictions[best_index]) < threshold:
            continue
        selected_clips += 1
        for fid, gain in metadata[best_index]["entries"]:
            delta_by_frame[int(fid)] = float(gain)
            selected_frames += 1
            selected_gains.append(float(gain))

    by_task: dict[int, list[int]] = defaultdict(list)
    for fid, row in frames.items():
        by_task[int(row["task"])].append(fid)
    task_deltas = []
    fold_values: dict[int, list[float]] = defaultdict(list)
    wins = losses = ties = 0
    for task, fids in sorted(by_task.items()):
        values = [delta_by_frame.get(fid, 0.0) for fid in fids]
        delta = float(np.mean(values))
        task_deltas.append(delta)
        fold_values[int(frames[fids[0]]["fold"])].append(delta)
        wins += int(delta > 1e-9)
        losses += int(delta < -1e-9)
        ties += int(abs(delta) <= 1e-9)
    gains_array = np.asarray(selected_gains, dtype=np.float64)
    return {
        "threshold": float(threshold),
        "delta_jf": float(np.mean(task_deltas)),
        "by_fold": {
            str(fold): float(np.mean(values))
            for fold, values in sorted(fold_values.items())
        },
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "selected_clips": selected_clips,
        "selected_frames": selected_frames,
        "selected_mean_gain": (
            float(gains_array.mean()) if gains_array.size else 0.0
        ),
        "selected_positive_rate": (
            float(np.mean(gains_array > 1e-6))
            if gains_array.size
            else 0.0
        ),
        "selected_worst_gain": (
            float(gains_array.min()) if gains_array.size else 0.0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--candidate-features", type=Path, required=True
    )
    parser.add_argument("--track-dir", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument(
        "--ref-dir",
        type=Path,
        default=ROOT / "referdino_train529_v1",
    )
    parser.add_argument("--clip-score-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    clip_scores = load_clip_scores(args.clip_score_dir)
    X, y, folds, tasks, feature_names, metadata = build_tracklet_table(
        args.candidate_features,
        args.track_dir,
        args.audit_dir,
        args.ref_dir,
        clip_scores,
    )
    frames = load_frames(args.audit_dir / "per_frame.csv")
    fold_values = tuple(
        int(value) for value in np.unique(folds).tolist()
    )

    model_specs = {
        "ridge100": lambda: Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("model", Ridge(alpha=100.0)),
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
                        max_iter=180,
                        max_leaf_nodes=15,
                        l2_regularization=2.0,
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
                        max_iter=180,
                        max_leaf_nodes=15,
                        l2_regularization=2.0,
                        min_samples_leaf=40,
                        random_state=0,
                    ),
                ),
            ]
        ),
    }
    model_reports = {}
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
            by_fold[str(fold)] = {
                "rows": int(test.sum()),
                "mae": float(
                    mean_absolute_error(y[test], oof[test])
                ),
                "corr": float(
                    np.corrcoef(y[test], oof[test])[0, 1]
                ),
            }
        predictions_by_model[model_name] = oof
        model_reports[model_name] = {
            "mae": float(mean_absolute_error(y, oof)),
            "corr": float(np.corrcoef(y, oof)[0, 1]),
            "auc_target_gt_0": float(
                roc_auc_score((y > 1e-6).astype(int), oof)
            ),
            "by_fold": by_fold,
            "threshold_results": {
                str(threshold): evaluate_selected(
                    frames,
                    metadata,
                    oof,
                    threshold,
                    fold_values,
                )
                for threshold in (-2.0, 0.0, 1.0, 2.0, 5.0, 10.0)
            },
        }

    # Clip-level Oracle diagnostic: best tracklet per clip by actual total gain.
    oracle_predictions = np.asarray(
        [row["target_total_gain"] for row in metadata],
        dtype=np.float64,
    )
    oracle_report = evaluate_selected(
        frames, metadata, oracle_predictions, 0.0, fold_values
    )

    report = {
        "protocol": {
            "strictly_causal_k8": True,
            "clip_level_bidirectional": True,
            "rows": "one row per current-clip tracklet",
            "target": "sum of exact96 J&F gain over P1 for its eligible frames",
            "features": (
                "raw causal candidate features aggregated within each "
                "current clip plus clip context and current-clip relative ranks"
            ),
            "selection": (
                "at most one tracklet per current clip; P1 retained on all "
                "other frames and on every GT-empty frame"
            ),
            "outer_oof": "video-grouped fold holdout",
            "diagnostic_only": True,
            "no_deployable_model_saved": True,
        },
        "eval_tasks": int(len({row["task"] for row in frames.values()})),
        "tasks_with_tracklets": int(len(np.unique(tasks))),
        "tracklet_rows": int(len(y)),
        "positive_tracklets": int(np.sum(y > 1e-6)),
        "features": feature_names,
        "target_summary": {
            "mean": float(y.mean()),
            "p50": float(np.quantile(y, 0.5)),
            "p90": float(np.quantile(y, 0.9)),
            "p95": float(np.quantile(y, 0.95)),
            "p99": float(np.quantile(y, 0.99)),
            "max": float(np.max(y)),
        },
        "models": model_reports,
        "clip_top1_oracle": oracle_report,
        "notes": {
            "gt_policy": (
                "gt_present is never used to construct tracklets, features, "
                "or select actions; GT is only used for offline labels and "
                "post-hoc evaluation buckets"
            ),
            "p1_empty_policy": (
                "frames with empty P1 stay at P1; this condition is runtime "
                "visible and independent of GT"
            ),
        },
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    np.savez_compressed(
        args.output_dir / "tracklet_scores.npz",
        task=tasks,
        fold=folds,
        target=y,
        **{
            f"pred_{name}": values
            for name, values in predictions_by_model.items()
        },
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
