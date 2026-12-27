#!/usr/bin/env python3
"""Read-only selectability audit for strict-K8 pure AMG+grid tracks.

This script does not train a model and does not use a GPU.  It asks whether
causally available candidate features can rank a track above frozen P1 when
such a track exists, separately from whether the candidate pool contains one.

All candidate features use only the current frame and past observations for
the same track.  GT is used only to compute offline evaluation labels and
oracle references.  P1 masks are read from the frozen baseline cache.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.stats import rankdata

from audit_point_track_gate0_full_v2 import (
    FROZEN,
    MASK_DICT,
    META,
    ROOT,
    TASKS,
    decode_gt,
    unpack96,
)


cv2.setNumThreads(1)

DEFAULT_TRACK_DIR = ROOT / "point_track_gate0_k8_pure_amg_grid_folds1to4_v1"
DEFAULT_AUDIT_DIR = ROOT / "point_track_gate0_k8_pure_full_audit_v2"
DEFAULT_OUTPUT_DIR = ROOT / "point_track_gate0_k8_pure_selectability_v1"
EXPECTED_TASK_COUNT = 409
FOLDS = (1, 2, 3, 4)
MATCH_IOU_THRESHOLD = 0.5
EPS = 1e-9

FEATURES = (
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

FEATURE_DESCRIPTIONS = {
    "object_score_logit": "Current SAM3 object_score_logit; native score is constant 1 and excluded.",
    "log_mask_area": "log(current_nonempty_mask_area_fraction + 1e-6).",
    "logit_rel_mean": "Current logit minus mean current-frame nonempty-candidate logit.",
    "logit_margin_top": "Current logit minus best competing current-frame logit.",
    "logit_z": "Current logit z-score over current-frame nonempty candidates.",
    "area_rel_median": "log mask area minus current-frame median log mask area.",
    "area_rank_norm": "Ascending current-frame area percentile in [0,1].",
    "track_age_frames": "Current frame minus first observed frame for this object id.",
    "track_observation_ratio": "Records observed up to current frame divided by current_frame+1.",
    "track_gap_penalty": "Negative count of missing frames inside the track lifetime so far.",
    "prev_mask_iou": "IoU with the same track's immediately previous record; NaN if none.",
    "area_stability_prev": "Negative absolute log area change from previous record; NaN if none.",
    "obj_ptr_cos_prev": "Cosine similarity of obj_ptr to previous record; NaN if none.",
    "maskmem_cos_prev": "Cosine similarity of maskmem_mean to previous record; NaN if none.",
    "area_stability_so_far": "Negative causal coefficient of variation of area up to current frame.",
    "logit_mean_so_far": "Causal mean of object_score_logit through current frame.",
    "logit_delta_mean_past": "Current logit minus causal mean of prior records; 0 for first record.",
    "p1_iou": "IoU with frozen P1 mask at current frame; 0 if P1 is empty.",
    "p1_dice": "Dice with frozen P1 mask at current frame; 0 if P1 is empty.",
    "p1_inter_over_p1": "Candidate/P1 intersection divided by P1 area; 0 if P1 is empty.",
    "p1_iou_rank_norm": "Ascending rank among current-frame candidates by P1 IoU.",
    "p1_proxy_logit_gap": (
        "Candidate logit minus logit of current frame's highest-P1-overlap candidate; "
        "NaN when P1 is empty or no candidate overlaps P1."
    ),
    "grid_seed": "1 for grid seed source, 0 for AMG seed source.",
}


G: dict[str, Any] = {}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def mask_iou(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=bool)
    right = np.asarray(right, dtype=bool)
    union = int(np.count_nonzero(left | right))
    if union == 0:
        return 1.0
    return float(np.count_nonzero(left & right) / union)


def causal_mann_whitney_auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    valid = np.isfinite(scores)
    scores = scores[valid]
    labels = labels[valid]
    n_pos = int(labels.sum())
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(scores, method="average")
    pos_rank_sum = float(ranks[labels].sum())
    return float(
        (pos_rank_sum - n_pos * (n_pos + 1) / 2.0)
        / (n_pos * n_neg)
    )


def safe_norm(vector: np.ndarray, axis: int = -1) -> np.ndarray:
    norm = np.linalg.norm(vector, axis=axis, keepdims=True)
    return vector / np.maximum(norm, EPS)


def process_task(task_index: int) -> dict[str, Any]:
    tasks = G["tasks"]
    meta = G["meta"]
    mask_dict = G["mask_dict"]
    frozen_lookup = G["frozen_lookup"]
    frame_meta = G["frame_meta"][task_index]
    task = tasks[task_index]
    video = str(task["video"])
    exp_id = str(task["exp_id"])
    n_frames = int(task["frames"])
    fold = int(task["fold"])
    anno_ids = [
        str(value)
        for value in meta[video]["expressions"][exp_id].get("anno_id", [])
    ]
    path = G["track_dir"] / f"task_{task_index:04d}_sam3_points.npz"
    with np.load(path, allow_pickle=False) as data:
        packed = data["packed_masks"].astype(np.uint8)
        positions = data["frame_pos"].astype(np.int64)
        object_ids = data["obj_id"].astype(np.int64)
        logits = data["object_score_logit"].astype(np.float64)
        obj_ptrs = data["obj_ptr"].astype(np.float32)
        maskmems = data["maskmem_mean"].astype(np.float32)
        point_sources = data["point_sources"].astype(str)

    record_count = int(len(positions))
    seed_count = int(len(point_sources))
    masks = unpack96(packed) if record_count else np.zeros((0, 96, 96), dtype=bool)
    areas = masks.reshape(record_count, -1).sum(axis=1).astype(np.float64)
    area_fracs = areas / float(96 * 96)
    nonempty = areas > 0.0

    _, _, gt_unions, _ = decode_gt(mask_dict, anno_ids, n_frames)
    frozen_index = frozen_lookup[(video, exp_id)]
    with np.load(
        FROZEN / "task_masks" / f"{frozen_index:04d}.npz",
        allow_pickle=False,
    ) as frozen:
        p1_masks = unpack96(frozen["p1_masks"])[:n_frames]

    by_object: dict[int, list[int]] = defaultdict(list)
    by_frame: dict[int, list[int]] = defaultdict(list)
    for record_index, (pos, object_id) in enumerate(
        zip(positions.tolist(), object_ids.tolist())
    ):
        by_frame[int(pos)].append(record_index)
        by_object[int(object_id)].append(record_index)

    feature_count = len(FEATURES)
    feature_index = {name: i for i, name in enumerate(FEATURES)}
    record_features = np.full(
        (record_count, feature_count), np.nan, dtype=np.float32
    )
    record_jf = np.zeros(record_count, dtype=np.float64)

    # Causal track-history features, computed one object at a time.
    for object_id, indices in by_object.items():
        indices = sorted(indices, key=lambda i: int(positions[i]))
        first_pos = int(positions[indices[0]]) if indices else 0
        count = 0
        sum_area = 0.0
        sum_area_sq = 0.0
        sum_logit = 0.0
        sum_logit_sq = 0.0
        prev_record: int | None = None
        for record_index in indices:
            pos = int(positions[record_index])
            area = float(area_fracs[record_index])
            logit = float(logits[record_index])
            count += 1
            record_features[record_index, feature_index["track_age_frames"]] = (
                float(pos - first_pos)
            )
            record_features[
                record_index, feature_index["track_observation_ratio"]
            ] = float(count / max(pos + 1, 1))
            gaps = max((pos - first_pos + 1) - count, 0)
            record_features[record_index, feature_index["track_gap_penalty"]] = (
                float(-gaps)
            )
            if prev_record is not None:
                prev_area = float(area_fracs[prev_record])
                record_features[record_index, feature_index["prev_mask_iou"]] = (
                    mask_iou(masks[record_index], masks[prev_record])
                )
                record_features[
                    record_index, feature_index["area_stability_prev"]
                ] = -abs(math.log((area + 1e-6) / (prev_area + 1e-6)))
                record_features[record_index, feature_index["obj_ptr_cos_prev"]] = float(
                    np.dot(obj_ptrs[record_index], obj_ptrs[prev_record])
                )
                record_features[
                    record_index, feature_index["maskmem_cos_prev"]
                ] = float(np.dot(maskmems[record_index], maskmems[prev_record]))
                prior_mean_logit = sum_logit / (count - 1)
                record_features[
                    record_index, feature_index["logit_delta_mean_past"]
                ] = float(logit - prior_mean_logit)
            else:
                record_features[
                    record_index, feature_index["logit_delta_mean_past"]
                ] = 0.0
            sum_area += area
            sum_area_sq += area * area
            sum_logit += logit
            sum_logit_sq += logit * logit
            mean_area = sum_area / count
            mean_logit = sum_logit / count
            var_area = max(sum_area_sq / count - mean_area * mean_area, 0.0)
            cv_area = math.sqrt(var_area) / max(mean_area, EPS)
            record_features[
                record_index, feature_index["area_stability_so_far"]
            ] = float(-cv_area)
            record_features[
                record_index, feature_index["logit_mean_so_far"]
            ] = float(mean_logit)
            prev_record = record_index

    # Per-task feature arrays for candidate-frame records and heuristic scores.
    candidate_rows: list[np.ndarray] = []
    candidate_labels: list[np.ndarray] = []
    candidate_frame_ids: list[np.ndarray] = []
    candidate_frame_flags: list[np.ndarray] = []
    candidate_gains: list[np.ndarray] = []
    candidate_jfs: list[np.ndarray] = []

    present_positions = [
        pos
        for pos, row in enumerate(frame_meta)
        if bool(row["gt_present"])
    ]
    n_present = len(present_positions)
    p1_jf_sum = 0.0
    best_oracle_jf_sum = 0.0
    frame_top1_jf_sum = np.zeros(feature_count, dtype=np.float64)
    frame_top1_distinct_jf_sum = np.zeros(feature_count, dtype=np.float64)

    for pos in present_positions:
        row_meta = frame_meta[pos]
        p1_jf = float(row_meta["p1_jf"])
        p1_jf_sum += p1_jf
        best_oracle_jf_sum += float(row_meta["best_candidate_jf"])
        records = [
            i for i in by_frame.get(pos, []) if bool(nonempty[i])
        ]
        if not records:
            # No executable candidate: any top-1 heuristic outputs empty (0).
            continue
        records_array = np.asarray(records, dtype=np.int64)
        candidate_masks = masks[records_array]
        candidate_jf = np.asarray(
            G["score_masks_fast"](gt_unions[pos], candidate_masks)[2],
            dtype=np.float64,
        )
        record_jf[records_array] = candidate_jf

        logits_frame = logits[records_array]
        log_areas = np.log(area_fracs[records_array] + 1e-6)
        p1_mask = p1_masks[pos]
        p1_nonempty = bool(p1_mask.any())
        p1_area = int(p1_mask.sum())
        p1_ious = np.zeros(len(records_array), dtype=np.float64)
        p1_dices = np.zeros(len(records_array), dtype=np.float64)
        p1_intersections = np.zeros(len(records_array), dtype=np.float64)
        for local_i, record_index in enumerate(records_array.tolist()):
            candidate_mask = masks[record_index]
            intersection = int(np.count_nonzero(candidate_mask & p1_mask))
            union = int(np.count_nonzero(candidate_mask | p1_mask))
            p1_ious[local_i] = (
                float(intersection / union) if union else 0.0
            )
            p1_dices[local_i] = (
                2.0 * intersection / max(int(areas[record_index]) + p1_area, 1)
                if p1_nonempty
                else 0.0
            )
            p1_intersections[local_i] = (
                float(intersection / max(p1_area, 1)) if p1_nonempty else 0.0
            )

        # Current-frame relative features.
        mean_logit = float(np.mean(logits_frame))
        std_logit = float(np.std(logits_frame))
        median_log_area = float(np.median(log_areas))
        logit_order = np.argsort(logits_frame, kind="stable")
        area_order = np.argsort(log_areas, kind="stable")
        p1_order = np.argsort(p1_ious, kind="stable")
        logit_rank = np.empty(len(records_array), dtype=np.float64)
        area_rank = np.empty(len(records_array), dtype=np.float64)
        p1_rank = np.empty(len(records_array), dtype=np.float64)
        logit_rank[logit_order] = np.arange(len(records_array), dtype=np.float64)
        area_rank[area_order] = np.arange(len(records_array), dtype=np.float64)
        p1_rank[p1_order] = np.arange(len(records_array), dtype=np.float64)
        denom_rank = max(len(records_array) - 1, 1)
        top_logit = float(np.max(logits_frame))
        top_logit_indices = np.flatnonzero(logits_frame == top_logit)
        top_logit_index = int(top_logit_indices[0])
        p1_proxy_index = (
            int(np.argmax(p1_ious))
            if p1_nonempty and float(np.max(p1_ious)) > 0.0
            else None
        )
        p1_proxy_logit = (
            float(logits_frame[p1_proxy_index])
            if p1_proxy_index is not None
            else float("nan")
        )

        block = np.empty((len(records_array), feature_count), dtype=np.float32)
        for local_i, record_index in enumerate(records_array.tolist()):
            block[local_i] = record_features[record_index]
            block[local_i, feature_index["object_score_logit"]] = logits_frame[local_i]
            block[local_i, feature_index["log_mask_area"]] = log_areas[local_i]
            block[local_i, feature_index["logit_rel_mean"]] = (
                logits_frame[local_i] - mean_logit
            )
            block[local_i, feature_index["logit_margin_top"]] = (
                logits_frame[local_i] - top_logit
                if local_i != top_logit_index
                else logits_frame[local_i] - (
                    float(np.max(np.delete(logits_frame, top_logit_index)))
                    if len(logits_frame) > 1
                    else logits_frame[local_i]
                )
            )
            block[local_i, feature_index["logit_z"]] = (
                (logits_frame[local_i] - mean_logit) / max(std_logit, EPS)
            )
            block[local_i, feature_index["area_rel_median"]] = (
                log_areas[local_i] - median_log_area
            )
            block[local_i, feature_index["area_rank_norm"]] = (
                area_rank[local_i] / denom_rank
            )
            block[local_i, feature_index["p1_iou"]] = p1_ious[local_i]
            block[local_i, feature_index["p1_dice"]] = p1_dices[local_i]
            block[local_i, feature_index["p1_inter_over_p1"]] = (
                p1_intersections[local_i]
            )
            block[local_i, feature_index["p1_iou_rank_norm"]] = (
                p1_rank[local_i] / denom_rank
            )
            block[local_i, feature_index["p1_proxy_logit_gap"]] = (
                float(logits_frame[local_i] - p1_proxy_logit)
                if p1_proxy_index is not None
                else np.nan
            )
            block[local_i, feature_index["grid_seed"]] = (
                1.0
                if str(point_sources[int(object_ids[record_index])]) == "grid"
                else 0.0
            )

        beneficial = candidate_jf > (p1_jf + 1e-6)
        frame_id = task_index * 100000 + pos
        candidate_rows.append(block.astype(np.float32))
        candidate_labels.append(beneficial.astype(np.uint8))
        candidate_gains.append(
            (candidate_jf - p1_jf).astype(np.float32)
        )
        candidate_jfs.append(candidate_jf.astype(np.float32))
        candidate_frame_ids.append(
            np.full(len(records_array), frame_id, dtype=np.int64)
        )
        candidate_frame_flags.append(
            np.asarray(
                [
                    bool(row_meta["any_match"]),
                    bool(row_meta["matched_complete"]),
                ],
                dtype=np.uint8,
            )
        )

        # Per-frame top-1 causal heuristics.  NaN features are ranked last.
        for f_index in range(feature_count):
            values = block[:, f_index].astype(np.float64)
            ranking_values = np.where(np.isfinite(values), values, -np.inf)
            top_index = int(np.argmax(ranking_values))
            frame_top1_jf_sum[f_index] += float(candidate_jf[top_index])
            if p1_ious[top_index] < MATCH_IOU_THRESHOLD:
                frame_top1_distinct_jf_sum[f_index] += float(
                    candidate_jf[top_index]
                )
            else:
                frame_top1_distinct_jf_sum[f_index] += p1_jf

    # Offline fixed-track and fixed-set heuristics.  Track selection uses the
    # whole video and is therefore diagnostic, not causal online deployment.
    track_counts: dict[int, int] = defaultdict(int)
    track_logit_sums: dict[int, float] = defaultdict(float)
    track_jf_sums: dict[int, float] = defaultdict(float)
    for object_id, indices in by_object.items():
        for record_index in indices:
            if bool(nonempty[record_index]) and bool(
                frame_meta[int(positions[record_index])]["gt_present"]
            ):
                track_counts[int(object_id)] += 1
                track_logit_sums[int(object_id)] += float(logits[record_index])
                track_jf_sums[int(object_id)] += float(record_jf[record_index])
    eligible_objects = [
        object_id for object_id, count in track_counts.items() if count > 0
    ]
    if eligible_objects:
        longest_object = max(
            eligible_objects,
            key=lambda oid: (track_counts[oid], -oid),
        )
        mean_logit_object = max(
            eligible_objects,
            key=lambda oid: (
                track_logit_sums[oid] / max(track_counts[oid], 1),
                -oid,
            ),
        )
        fixed_longest_track_jf = (
            track_jf_sums[longest_object] / max(n_present, 1)
        )
        fixed_mean_logit_track_jf = (
            track_jf_sums[mean_logit_object] / max(n_present, 1)
        )
        top4_objects = sorted(
            eligible_objects,
            key=lambda oid: (
                track_logit_sums[oid] / max(track_counts[oid], 1),
                track_counts[oid],
                -oid,
            ),
            reverse=True,
        )[:4]
    else:
        fixed_longest_track_jf = 0.0
        fixed_mean_logit_track_jf = 0.0
        top4_objects = []

    top4_object_set = set(int(oid) for oid in top4_objects)
    top4_jf_sum = 0.0
    for pos in present_positions:
        union_mask = np.zeros((96, 96), dtype=bool)
        for record_index in by_frame.get(pos, []):
            if (
                int(object_ids[record_index]) in top4_object_set
                and bool(nonempty[record_index])
            ):
                union_mask |= masks[record_index]
        top4_jf_sum += float(
            G["score_masks_fast"](gt_unions[pos], union_mask[None])[2][0]
        )
    fixed_top4_logit_union_jf = top4_jf_sum / max(n_present, 1)

    if candidate_rows:
        candidate_rows_array = np.concatenate(candidate_rows, axis=0)
        candidate_labels_array = np.concatenate(candidate_labels, axis=0)
        candidate_frame_ids_array = np.concatenate(
            candidate_frame_ids, axis=0
        )
        candidate_any_match_array = np.concatenate(
            [np.repeat(flag[0], len(block)) for flag, block in zip(
                candidate_frame_flags, candidate_rows
            )]
        )
        candidate_complete_array = np.concatenate(
            [np.repeat(flag[1], len(block)) for flag, block in zip(
                candidate_frame_flags, candidate_rows
            )]
        )
        candidate_gains_array = np.concatenate(
            candidate_gains
        )
        candidate_jfs_array = np.concatenate(
            candidate_jfs
        )
    else:
        candidate_rows_array = np.zeros((0, feature_count), dtype=np.float32)
        candidate_labels_array = np.zeros(0, dtype=np.uint8)
        candidate_frame_ids_array = np.zeros(0, dtype=np.int64)
        candidate_any_match_array = np.zeros(0, dtype=np.uint8)
        candidate_complete_array = np.zeros(0, dtype=np.uint8)
        candidate_gains_array = np.zeros(
            0, dtype=np.float32
        )
        candidate_jfs_array = np.zeros(
            0, dtype=np.float32
        )

    return {
        "task": task_index,
        "video": video,
        "fold": fold,
        "gt_present_frames": n_present,
        "candidate_row_count": int(len(candidate_rows_array)),
        "p1_jf_macro": p1_jf_sum / max(n_present, 1),
        "best_oracle_jf_macro": best_oracle_jf_sum / max(n_present, 1),
        "frame_top1_jf": (
            frame_top1_jf_sum / max(n_present, 1)
        ).tolist(),
        "frame_top1_if_distinct_jf": (
            frame_top1_distinct_jf_sum / max(n_present, 1)
        ).tolist(),
        "fixed_longest_track_jf": float(fixed_longest_track_jf),
        "fixed_mean_logit_track_jf": float(fixed_mean_logit_track_jf),
        "fixed_top4_logit_union_jf": float(fixed_top4_logit_union_jf),
        "candidate_rows": candidate_rows_array,
        "candidate_labels": candidate_labels_array,
        "candidate_frame_ids": candidate_frame_ids_array,
        "candidate_any_match": candidate_any_match_array,
        "candidate_complete": candidate_complete_array,
        "candidate_gains": candidate_gains_array,
        "candidate_jfs": candidate_jfs_array,
    }


def summarize_population(
    features: np.ndarray,
    labels: np.ndarray,
    frame_ids: np.ndarray,
    frame_meta_by_id: dict[int, dict[str, Any]],
    population_mask: np.ndarray,
) -> dict[str, Any]:
    if not np.any(population_mask):
        return {}
    pop_features = features[population_mask]
    pop_labels = labels[population_mask].astype(bool)
    pop_frame_ids = frame_ids[population_mask]

    # Group rows by frame once so each feature loop only touches small slices.
    order = np.argsort(pop_frame_ids, kind="stable")
    sorted_features = pop_features[order]
    sorted_labels = pop_labels[order]
    sorted_frame_ids = pop_frame_ids[order]
    unique_frames, starts, counts = np.unique(
        sorted_frame_ids, return_index=True, return_counts=True
    )
    frame_has_good = np.zeros(len(unique_frames), dtype=bool)
    for frame_index, (start, count) in enumerate(
        zip(starts.tolist(), counts.tolist())
    ):
        frame_has_good[frame_index] = bool(
            np.any(sorted_labels[start : start + count])
        )

    feature_summary: dict[str, Any] = {}
    for f_index, feature_name in enumerate(FEATURES):
        values = sorted_features[:, f_index].astype(np.float64)
        pooled_auroc = causal_mann_whitney_auroc(
            values, pop_labels
        )

        # Per-frame macro candidate AUROC, only frames with both classes.
        frame_aurocs: list[float] = []
        frame_top1_hits = 0
        frame_top3_hits = 0
        frame_top8_hits = 0
        headroom_frame_count = 0
        frame_detection_scores: list[float] = []
        frame_detection_labels: list[bool] = []
        for start, count in zip(starts.tolist(), counts.tolist()):
            stop = start + count
            local_labels = sorted_labels[start:stop]
            local_scores = values[start:stop]
            if not np.any(local_labels):
                frame_detection_scores.append(
                    float(np.nanmax(local_scores))
                    if np.any(np.isfinite(local_scores))
                    else -np.inf
                )
                frame_detection_labels.append(False)
                continue
            headroom_frame_count += 1
            frame_detection_scores.append(
                float(np.nanmax(local_scores))
                if np.any(np.isfinite(local_scores))
                else -np.inf
            )
            frame_detection_labels.append(True)
            if np.any(~local_labels):
                frame_aurocs.append(
                    causal_mann_whitney_auroc(local_scores, local_labels)
                    or 0.5
                )
            ranking = np.where(np.isfinite(local_scores), local_scores, -np.inf)
            order = np.argsort(-ranking, kind="stable")
            if np.any(local_labels[order[:1]]):
                frame_top1_hits += 1
            if np.any(local_labels[order[:3]]):
                frame_top3_hits += 1
            if np.any(local_labels[order[:8]]):
                frame_top8_hits += 1

        frame_detection_auroc = causal_mann_whitney_auroc(
            np.asarray(frame_detection_scores, dtype=np.float64),
            np.asarray(frame_detection_labels, dtype=bool),
        )
        feature_summary[feature_name] = {
            "candidate_pooled_auroc": pooled_auroc,
            "frame_macro_auroc": (
                float(np.mean(frame_aurocs)) if frame_aurocs else None
            ),
            "frame_macro_auroc_frames": int(len(frame_aurocs)),
            "frame_binary_max_feature_auroc": frame_detection_auroc,
            "positive_candidate_rate": float(pop_labels.mean()),
            "headroom_frames": int(headroom_frame_count),
            "headroom_frame_rate": float(
                headroom_frame_count / max(len(unique_frames), 1)
            ),
            "top1_recall_on_headroom_frames": float(
                frame_top1_hits / max(headroom_frame_count, 1)
            ),
            "top3_recall_on_headroom_frames": float(
                frame_top3_hits / max(headroom_frame_count, 1)
            ),
            "top8_recall_on_headroom_frames": float(
                frame_top8_hits / max(headroom_frame_count, 1)
            ),
        }
    return {
        "candidate_rows": int(len(pop_labels)),
        "frames": int(len(unique_frames)),
        "positive_candidates": int(pop_labels.sum()),
        "headroom_frames": int(frame_has_good.sum()),
        "features": feature_summary,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track-dir", type=Path, default=DEFAULT_TRACK_DIR)
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT_AUDIT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--task-limit",
        type=int,
        default=0,
        help="Smoke-test only: process the first N manifest tasks (0 means all 409).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_dir.resolve() == args.track_dir.resolve():
        raise ValueError("output-dir must differ from track-dir")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tasks = json.loads(TASKS.read_text())
    meta = json.loads(META.read_text())["videos"]
    mask_dict = json.loads(MASK_DICT.read_text())
    frozen_tasks = json.loads((FROZEN / "tasks.json").read_text())
    frozen_lookup = {
        (str(task["video"]), str(task["exp_id"])): index
        for index, task in enumerate(frozen_tasks)
    }
    task_indices = [
        index for index, task in enumerate(tasks) if task.get("fold") in FOLDS
    ]
    if len(task_indices) != EXPECTED_TASK_COUNT:
        raise ValueError((len(task_indices), EXPECTED_TASK_COUNT))
    if args.task_limit > 0:
        task_indices = task_indices[: args.task_limit]

    frame_meta: dict[int, list[dict[str, Any]]] = defaultdict(list)
    with (args.audit_dir / "per_frame.csv").open() as handle:
        for row in csv.DictReader(handle):
            task_index = int(row["task"])
            frame_meta[task_index].append(
                {
                    "position": int(row["position"]),
                    "gt_present": row["gt_present"] == "True",
                    "any_match": int(row["set_tp"]) > 0,
                    "matched_complete": (
                        int(row["gt_instance_count"]) > 0
                        and int(row["set_tp"]) == int(row["gt_instance_count"])
                    ),
                    "p1_jf": float(row["p1_jf_gt_present"]),
                    "best_candidate_jf": float(row["best_track_oracle_jf"]),
                    "gt_instance_count": int(row["gt_instance_count"]),
                    "set_tp": int(row["set_tp"]),
                }
            )
    for task_index in task_indices:
        frame_meta[task_index].sort(key=lambda r: r["position"])
        if len(frame_meta[task_index]) != int(tasks[task_index]["frames"]):
            raise ValueError(
                ("frame length mismatch", task_index, len(frame_meta[task_index]))
            )

    import sys

    sys.path.insert(0, "/mnt/data0/qiaomai/Documents/reports/p2_identity_metric_v1/code")
    from fast_patch_metrics_v1 import score_masks_fast

    G.update(
        {
            "tasks": tasks,
            "meta": meta,
            "mask_dict": mask_dict,
            "frozen_lookup": frozen_lookup,
            "frame_meta": frame_meta,
            "track_dir": args.track_dir,
            "score_masks_fast": score_masks_fast,
        }
    )

    task_results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for order, result in enumerate(pool.map(process_task, task_indices), 1):
            task_results.append(result)
            if order % 20 == 0 or order == len(task_indices):
                print(
                    json.dumps(
                        {
                            "stage": "selectability",
                            "tasks_done": order,
                            "tasks_total": len(task_indices),
                        }
                    ),
                    flush=True,
                )

    features = np.concatenate(
        [row["candidate_rows"] for row in task_results], axis=0
    )
    labels = np.concatenate(
        [row["candidate_labels"] for row in task_results], axis=0
    )
    frame_ids = np.concatenate(
        [row["candidate_frame_ids"] for row in task_results], axis=0
    )
    any_match = np.concatenate(
        [row["candidate_any_match"] for row in task_results], axis=0
    )
    complete = np.concatenate(
        [row["candidate_complete"] for row in task_results], axis=0
    )
    gains = np.concatenate(
        [row["candidate_gains"] for row in task_results], axis=0
    )
    candidate_jfs = np.concatenate(
        [row["candidate_jfs"] for row in task_results], axis=0
    )
    folds_array = np.concatenate(
        [
            np.full(len(row["candidate_rows"]), row["fold"], dtype=np.int64)
            for row in task_results
        ]
    )
    task_ids = (frame_ids // 100000).astype(np.int64)
    np.savez_compressed(
        args.output_dir / "candidate_features.npz",
        feature_names=np.asarray(FEATURES),
        features=features.astype(np.float32),
        labels=labels.astype(np.uint8),
        frame_ids=frame_ids.astype(np.int64),
        task_ids=task_ids,
        folds=folds_array.astype(np.int64),
        any_match=any_match.astype(np.uint8),
        complete=complete.astype(np.uint8),
        gains=gains.astype(np.float32),
        candidate_jfs=candidate_jfs.astype(np.float32),
    )

    frame_meta_by_id: dict[int, dict[str, Any]] = {}
    for task_index in task_indices:
        for row in frame_meta[task_index]:
            frame_meta_by_id[task_index * 100000 + int(row["position"])] = row

    populations = {
        "all_gt_present": np.ones(len(labels), dtype=bool),
        "any_one_to_one_match": any_match.astype(bool),
        "matched_complete": complete.astype(bool),
    }
    population_reports: dict[str, Any] = {}
    for name, mask in populations.items():
        population_reports[name] = summarize_population(
            features, labels, frame_ids, frame_meta_by_id, mask
        )
        population_reports[name]["by_fold"] = {}
        for fold in FOLDS:
            fold_mask = mask & (folds_array == fold)
            population_reports[name]["by_fold"][str(fold)] = summarize_population(
                features, labels, frame_ids, frame_meta_by_id, fold_mask
            )

    task_macro_metrics: dict[str, Any] = {}
    task_macro_metrics["p1"] = float(
        np.mean([row["p1_jf_macro"] for row in task_results])
    )
    task_macro_metrics["per_frame_best_track_oracle"] = float(
        np.mean([row["best_oracle_jf_macro"] for row in task_results])
    )
    v2_report_path = args.audit_dir / "report.json"
    if args.task_limit == 0 and v2_report_path.exists():
        v2_report = json.loads(v2_report_path.read_text())
        v2_macro = v2_report["full_gt_present_summary"]["jf_gt_present"][
            "task_macro"
        ]
        task_macro_metrics["gt_oracle_fixed_single_track"] = float(
            v2_macro["best_fixed_track_gt_oracle_jf"]
        )
        task_macro_metrics["gt_oracle_fixed_four_track_set"] = float(
            v2_macro["fixed_track_set_gt_oracle_jf"]
        )
        task_macro_metrics["old_pool_oracle_abs"] = float(
            v2_macro["old_pool_oracle_abs"]
        )
        task_macro_metrics["new_pool_oracle_abs"] = float(
            v2_macro["new_pool_oracle_abs_no_empty"]
        )
        task_macro_metrics["joint_pool_oracle_abs"] = float(
            v2_macro["joint_pool_oracle_abs_no_empty"]
        )
    task_macro_metrics["fixed_offline_longest_track"] = float(
        np.mean([row["fixed_longest_track_jf"] for row in task_results])
    )
    task_macro_metrics["fixed_offline_mean_logit_track"] = float(
        np.mean([row["fixed_mean_logit_track_jf"] for row in task_results])
    )
    task_macro_metrics["fixed_offline_top4_mean_logit_union"] = float(
        np.mean([row["fixed_top4_logit_union_jf"] for row in task_results])
    )
    feature_heuristics: dict[str, Any] = {}
    for f_index, feature_name in enumerate(FEATURES):
        feature_heuristics[feature_name] = {
            "frame_top1_causal_jf": float(
                np.mean([row["frame_top1_jf"][f_index] for row in task_results])
            ),
            "frame_top1_if_distinct_from_p1_jf": float(
                np.mean(
                    [row["frame_top1_if_distinct_jf"][f_index] for row in task_results]
                )
            ),
            "by_fold_frame_top1_causal_jf": {
                str(fold): float(
                    np.mean(
                        [
                            row["frame_top1_jf"][f_index]
                            for row in task_results
                            if row["fold"] == fold
                        ]
                    )
                )
                for fold in FOLDS
            },
        }
    task_macro_metrics["feature_heuristics"] = feature_heuristics

    report = {
        "protocol": {
            "name": "point_track_gate0_k8_pure_selectability_v1",
            "read_only_audit": True,
            "gpu_used": False,
            "training": False,
            "strict_causal_k": 8,
            "task_limit": int(args.task_limit),
            "candidate_label": (
                "candidate exact96 J&F > frozen P1 exact96 J&F + 1e-6 on the same "
                "GT-present frame"
            ),
            "feature_visibility": (
                "current frame and causal history for the same track; P1 current "
                "mask is frozen baseline output; GT is used only for evaluation labels"
            ),
            "oracle_diagnostics_are_not_deployable": True,
            "feature_orientation": (
                "features are reported in their stated raw/oriented form; no "
                "post-hoc sign flipping or threshold tuning"
            ),
            "topk_denominator": (
                "frames in the stated population that have at least one candidate "
                "with exact96 J&F > P1 J&F"
            ),
            "units": {
                "task_macro": "mean over tasks of exact96 J&F over complete GT-present frames",
                "candidate_auroc": "pooled over candidate-frame rows with binary beneficial label",
                "frame_macro_auroc": "macro over frames having both beneficial and non-beneficial candidates",
                "frame_binary_max_feature_auroc": (
                    "frame has any beneficial candidate vs none, scored by max candidate feature"
                ),
            },
        },
        "artifacts": {
            "track_dir": str(args.track_dir),
            "audit_dir": str(args.audit_dir),
            "output_dir": str(args.output_dir),
            "tasks_json": str(TASKS),
            "tasks_sha256": file_sha256(TASKS),
            "meta_sha256": file_sha256(META),
            "mask_dict_sha256": file_sha256(MASK_DICT),
            "audit_per_frame_sha256": file_sha256(args.audit_dir / "per_frame.csv"),
            "script_sha256": file_sha256(Path(__file__)),
        },
        "counts": {
            "tasks": len(task_results),
            "gt_present_frames": int(len(np.unique(frame_ids))),
            "candidate_rows": int(len(labels)),
            "beneficial_candidate_rows": int(labels.sum()),
        },
        "feature_descriptions": FEATURE_DESCRIPTIONS,
        "task_macro_metrics": task_macro_metrics,
        "populations": population_reports,
        "per_task": task_results,
    }

    # Keep per-task rows compact in JSON.
    for row in report["per_task"]:
        row.pop("candidate_rows", None)
        row.pop("candidate_labels", None)
        row.pop("candidate_frame_ids", None)
        row.pop("candidate_any_match", None)
        row.pop("candidate_complete", None)

    def sanitize(value: Any) -> Any:
        if isinstance(value, dict):
            return {str(k): sanitize(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [sanitize(v) for v in value]
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, Path):
            return str(value)
        return value

    with (args.output_dir / "report.json").open("w") as handle:
        json.dump(
            sanitize(report),
            handle,
            indent=2,
            ensure_ascii=True,
            allow_nan=False,
        )

    # Small CSV for quick inspection.
    with (args.output_dir / "feature_summary.csv").open("w", newline="") as handle:
        fieldnames = [
            "population",
            "feature",
            "candidate_pooled_auroc",
            "frame_macro_auroc",
            "frame_binary_max_feature_auroc",
            "top1_recall_on_headroom_frames",
            "top3_recall_on_headroom_frames",
            "top8_recall_on_headroom_frames",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for pop_name in populations:
            for feature_name in FEATURES:
                row = population_reports[pop_name]["features"][feature_name]
                writer.writerow(
                    {
                        "population": pop_name,
                        "feature": feature_name,
                        **{
                            key: row.get(key)
                            for key in fieldnames
                            if key in row
                        },
                    }
                )
    print(
        json.dumps(
            {
                "stage": "done",
                "output_report": str(args.output_dir / "report.json"),
                "tasks": len(task_results),
                "candidate_rows": int(len(labels)),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
