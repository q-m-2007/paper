#!/usr/bin/env python3
"""Read-only selectability and presence audit including GT-empty frames.

This extends audit_point_track_selectability_v1.py to materialize the same
strictly causal candidate features on every frame, while keeping the frozen
P1 baseline and all GT-derived labels strictly offline.  A lightweight
four-fold out-of-fold candidate model is fitted only on GT-present rows for
diagnostic candidate ranking and frame-level presence/keep-replace analysis.
No deployable model is trained and no GPU is used.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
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
DEFAULT_OUTPUT_DIR = ROOT / "point_track_gate0_k8_pure_selectability_with_empty_v1"
EXPECTED_TASK_COUNT = 409
FOLDS = (1, 2, 3, 4)
MATCH_IOU_THRESHOLD = 0.5
EPS = 1e-9
OPERATING_FPRS = (("fpr_le_1pct", 0.01), ("fpr_le_5pct", 0.05))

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


def causal_mann_whitney_auroc(
    scores: np.ndarray,
    labels: np.ndarray,
) -> float | None:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    valid = np.isfinite(scores) | np.isneginf(scores) | np.isposinf(scores)
    scores = scores[valid]
    labels = labels[valid]
    n_pos = int(labels.sum())
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(scores, method="average")
    pos_rank_sum = float(ranks[labels].sum())
    return float(
        (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    )


def threshold_repr(value: float | None) -> float | str | None:
    if value is None:
        return None
    if math.isfinite(value):
        return float(value)
    if value > 0:
        return "+inf"
    if value < 0:
        return "-inf"
    return None


def select_operating_point(
    scores: np.ndarray,
    labels: np.ndarray,
    max_fpr: float,
) -> tuple[dict[str, Any], float | None]:
    """Choose threshold maximizing recall subject to FPR <= max_fpr.

    Tied scores are handled by predicting positive for score >= threshold.
    The threshold operates on OOF diagnostic scores and is not a frozen
    deployment threshold.
    """

    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    n_pos = int(labels.sum())
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return (
            {
                "max_fpr": float(max_fpr),
                "threshold": None,
                "recall": None,
                "achieved_fpr": None,
                "tp": None,
                "fn": None,
                "fp": None,
                "tn": None,
                "defined": False,
            },
            None,
        )

    pos_scores = np.sort(scores[labels])
    neg_scores = np.sort(scores[~labels])
    thresholds = np.concatenate(
        (np.asarray([np.inf], dtype=np.float64), np.unique(scores))
    )
    tp = len(pos_scores) - np.searchsorted(pos_scores, thresholds, side="left")
    fp = len(neg_scores) - np.searchsorted(neg_scores, thresholds, side="left")
    recall = tp.astype(np.float64) / float(n_pos)
    fpr = fp.astype(np.float64) / float(n_neg)
    valid = np.flatnonzero(fpr <= max_fpr + 1e-12)
    # Primary: max recall; secondary: min FPR; tertiary: highest threshold.
    order = np.lexsort(
        (-thresholds[valid], fpr[valid], -recall[valid])
    )
    chosen = int(valid[order[0]])
    threshold = float(thresholds[chosen])
    result = {
        "max_fpr": float(max_fpr),
        "threshold": threshold_repr(threshold),
        "recall": float(recall[chosen]),
        "achieved_fpr": float(fpr[chosen]),
        "tp": int(tp[chosen]),
        "fn": int(n_pos - tp[chosen]),
        "fp": int(fp[chosen]),
        "tn": int(n_neg - fp[chosen]),
        "defined": True,
    }
    return result, threshold


def binary_frame_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
) -> tuple[dict[str, Any], dict[str, float | None]]:
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    operating_points: dict[str, Any] = {}
    raw_thresholds: dict[str, float | None] = {}
    for name, max_fpr in OPERATING_FPRS:
        result, threshold = select_operating_point(scores, labels, max_fpr)
        operating_points[name] = result
        raw_thresholds[name] = threshold
    return (
        {
            "frames": int(len(labels)),
            "positive_frames": int(labels.sum()),
            "negative_frames": int((~labels).sum()),
            "auroc": causal_mann_whitney_auroc(scores, labels),
            "operating_points": operating_points,
        },
        raw_thresholds,
    )


def apply_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float | None,
) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    if threshold is None:
        return {
            "threshold": None,
            "gt_present_recall": None,
            "gt_empty_false_positive_rate": None,
            "gt_present_recalled": None,
            "gt_empty_false_positives": None,
            "defined": False,
        }
    if math.isinf(threshold) and threshold > 0:
        predicted = np.zeros(len(scores), dtype=bool)
    elif math.isinf(threshold) and threshold < 0:
        predicted = np.ones(len(scores), dtype=bool)
    else:
        predicted = scores >= threshold
    tp = int(np.count_nonzero(predicted & labels))
    fp = int(np.count_nonzero(predicted & ~labels))
    return {
        "threshold": threshold_repr(threshold),
        "gt_present_recall": (float(tp / n_pos) if n_pos else None),
        "gt_empty_false_positive_rate": (
            float(fp / n_neg) if n_neg else None
        ),
        "gt_present_recalled": tp,
        "gt_present_total": n_pos,
        "gt_empty_false_positives": fp,
        "gt_empty_total": n_neg,
        "defined": True,
    }


def p1_empty_block(
    p1_empty_mask: np.ndarray,
    gt_present_labels: np.ndarray,
    existence_scores: np.ndarray,
    global_raw_thresholds: dict[str, float | None],
    has_candidate: np.ndarray,
) -> dict[str, Any]:
    subset = np.asarray(p1_empty_mask, dtype=bool)
    subset_labels = np.asarray(gt_present_labels, dtype=bool)[subset]
    subset_scores = np.asarray(existence_scores, dtype=np.float64)[subset]
    subset_has_candidate = np.asarray(has_candidate, dtype=bool)[subset]
    local, _ = binary_frame_metrics(subset_labels, subset_scores)
    local["gt_present_frames"] = local["positive_frames"]
    local["gt_empty_frames"] = local["negative_frames"]
    local["frames_without_nonempty_candidate"] = int(
        (~subset_has_candidate).sum()
    )
    local["at_all_frame_operating_thresholds"] = {
        name: apply_threshold(
            subset_labels, subset_scores, global_raw_thresholds[name]
        )
        for name, _ in OPERATING_FPRS
    }
    return local


def evaluate_presence_and_keep_replace(
    frame_ids: np.ndarray,
    frame_folds: np.ndarray,
    frame_gt_present: np.ndarray,
    frame_p1_empty: np.ndarray,
    frame_has_candidate: np.ndarray,
    frame_has_headroom: np.ndarray,
    candidate_frame_ids: np.ndarray,
    candidate_oof_scores: np.ndarray,
) -> dict[str, Any]:
    """Evaluate frame existence and GT-present keep/replace diagnostics."""

    frame_ids = np.asarray(frame_ids, dtype=np.int64)
    if len(frame_ids) == 0 or np.any(np.diff(frame_ids) <= 0):
        raise ValueError("frame ids must be nonempty, unique, and sorted")

    existence_scores = np.full(len(frame_ids), -np.inf, dtype=np.float64)
    if len(candidate_frame_ids):
        mapped = np.searchsorted(frame_ids, candidate_frame_ids)
        if np.any(mapped >= len(frame_ids)) or np.any(
            frame_ids[mapped] != candidate_frame_ids
        ):
            raise ValueError("candidate frame id missing from frame metadata")
        np.maximum.at(
            existence_scores, mapped, candidate_oof_scores.astype(np.float64)
        )

    gt_present_labels = np.asarray(frame_gt_present, dtype=bool)
    overall_presence, global_thresholds = binary_frame_metrics(
        gt_present_labels, existence_scores
    )
    overall_presence["gt_present_frames"] = overall_presence["positive_frames"]
    overall_presence["gt_empty_frames"] = overall_presence["negative_frames"]
    overall_presence["frames_without_nonempty_candidate"] = int(
        (~np.asarray(frame_has_candidate, dtype=bool)).sum()
    )
    overall_presence["gt_present_frames_without_nonempty_candidate"] = int(
        (
            gt_present_labels
            & ~np.asarray(frame_has_candidate, dtype=bool)
        ).sum()
    )
    overall_presence["gt_empty_frames_without_nonempty_candidate"] = int(
        (
            ~gt_present_labels
            & ~np.asarray(frame_has_candidate, dtype=bool)
        ).sum()
    )

    presence_by_fold: dict[str, Any] = {}
    p1_empty_by_fold: dict[str, Any] = {}
    for fold in FOLDS:
        fold_mask = frame_folds == fold
        fold_metrics, _ = binary_frame_metrics(
            gt_present_labels[fold_mask],
            existence_scores[fold_mask],
        )
        fold_metrics["gt_present_frames"] = fold_metrics["positive_frames"]
        fold_metrics["gt_empty_frames"] = fold_metrics["negative_frames"]
        fold_metrics["frames_without_nonempty_candidate"] = int(
            (
                fold_mask
                & ~np.asarray(frame_has_candidate, dtype=bool)
            ).sum()
        )
        presence_by_fold[str(fold)] = fold_metrics
        p1_empty_by_fold[str(fold)] = p1_empty_block(
            frame_p1_empty[fold_mask],
            gt_present_labels[fold_mask],
            existence_scores[fold_mask],
            global_thresholds,
            frame_has_candidate[fold_mask],
        )

    p1_empty_only = p1_empty_block(
        frame_p1_empty,
        gt_present_labels,
        existence_scores,
        global_thresholds,
        frame_has_candidate,
    )
    p1_empty_only["by_fold"] = p1_empty_by_fold

    # Among GT-present frames, test whether the same maximum OOF candidate
    # score can tell frames containing a beneficial candidate from frames
    # where P1 should be kept.  This is a diagnostic, not a frozen gate.
    present_mask = gt_present_labels
    present_scores = existence_scores[present_mask]
    headroom_labels = np.asarray(frame_has_headroom, dtype=bool)[present_mask]
    keep_replace, _ = binary_frame_metrics(
        headroom_labels, present_scores
    )
    keep_replace["population"] = "GT-present frames only"
    keep_replace["positive_label"] = "at least one beneficial nonempty candidate"
    keep_replace["negative_label"] = "no beneficial nonempty candidate"
    keep_replace["by_fold"] = {}
    for fold in FOLDS:
        fold_present = present_mask & (frame_folds == fold)
        fold_metrics, _ = binary_frame_metrics(
            np.asarray(frame_has_headroom, dtype=bool)[fold_present],
            existence_scores[fold_present],
        )
        keep_replace["by_fold"][str(fold)] = fold_metrics

    return {
        "presence_all_frames": {
            "positive_label": "GT-present",
            "negative_label": "GT-empty",
            "existence_score": (
                "maximum OOF candidate-model score among nonempty candidates "
                "in the frame; -inf when no nonempty candidate exists"
            ),
            "overall": overall_presence,
            "by_fold": presence_by_fold,
            "threshold_note": (
                "Recall@FPR thresholds are ROC diagnostic operating points "
                "computed on the same OOF population, not frozen deployment "
                "thresholds."
            ),
        },
        "p1_empty_only": {
            "definition": "frozen P1 mask is empty on the frame",
            "overall": p1_empty_only,
            "threshold_note": (
                "local operating points use GT-empty P1-empty frames as "
                "negatives; all-frame thresholds are copied from the global "
                "presence operating points."
            ),
        },
        "keep_replace_among_gt_present": keep_replace,
    }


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
    masks = unpack96(packed) if record_count else np.zeros((0, 96, 96), dtype=bool)
    areas = masks.reshape(record_count, -1).sum(axis=1).astype(np.float64)
    area_fracs = areas / float(96 * 96)
    nonempty = areas > 0.0

    _, _, gt_unions, gt_present_decoded = decode_gt(
        mask_dict, anno_ids, n_frames
    )
    frozen_index = frozen_lookup[(video, exp_id)]
    with np.load(
        FROZEN / "task_masks" / f"{frozen_index:04d}.npz",
        allow_pickle=False,
    ) as frozen:
        p1_masks = unpack96(frozen["p1_masks"])[:n_frames]

    for pos, row in enumerate(frame_meta):
        if bool(row["gt_present"]) != bool(gt_present_decoded[pos]):
            raise ValueError(
                ("gt_present mismatch between audit and mask decode", task_index, pos)
            )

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

    # Causal track-history features are identical for GT-present and GT-empty.
    for object_id, indices in by_object.items():
        indices = sorted(indices, key=lambda i: int(positions[i]))
        first_pos = int(positions[indices[0]]) if indices else 0
        count = 0
        sum_area = 0.0
        sum_area_sq = 0.0
        sum_logit = 0.0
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

    candidate_rows: list[np.ndarray] = []
    candidate_labels: list[np.ndarray] = []
    candidate_frame_ids: list[np.ndarray] = []
    candidate_gt_present: list[np.ndarray] = []
    candidate_any_match: list[np.ndarray] = []
    candidate_complete: list[np.ndarray] = []
    candidate_gains: list[np.ndarray] = []
    candidate_jfs: list[np.ndarray] = []

    present_positions = [
        pos for pos, row in enumerate(frame_meta) if bool(row["gt_present"])
    ]
    n_present = len(present_positions)
    p1_jf_sum = 0.0
    best_oracle_jf_sum = 0.0
    frame_top1_jf_sum = np.zeros(feature_count, dtype=np.float64)
    frame_top1_distinct_jf_sum = np.zeros(feature_count, dtype=np.float64)

    frame_p1_empty = np.zeros(n_frames, dtype=np.uint8)
    frame_has_candidate = np.zeros(n_frames, dtype=np.uint8)
    frame_has_headroom = np.zeros(n_frames, dtype=np.uint8)

    for pos in range(n_frames):
        row_meta = frame_meta[pos]
        is_present = bool(row_meta["gt_present"])
        p1_mask = p1_masks[pos]
        p1_nonempty = bool(p1_mask.any())
        if bool(row_meta["p1_mask_nonempty"]) != p1_nonempty:
            raise ValueError(
                ("p1_mask_nonempty mismatch between audit and frozen mask", task_index, pos)
            )
        frame_p1_empty[pos] = int(not p1_nonempty)

        if is_present:
            p1_jf = float(row_meta["p1_jf"])
            p1_jf_sum += p1_jf
            best_oracle_jf_sum += float(row_meta["best_candidate_jf"])
        else:
            # Actual exact96 score on GT-empty: empty prediction is perfect.
            p1_jf = 100.0 if not p1_nonempty else 0.0

        records = [i for i in by_frame.get(pos, []) if bool(nonempty[i])]
        frame_has_candidate[pos] = int(bool(records))
        if not records:
            continue

        records_array = np.asarray(records, dtype=np.int64)
        candidate_masks = masks[records_array]
        if is_present:
            candidate_jf = np.asarray(
                G["score_masks_fast"](gt_unions[pos], candidate_masks)[2],
                dtype=np.float64,
            )
            record_jf[records_array] = candidate_jf
        else:
            candidate_jf = np.zeros(len(records_array), dtype=np.float64)

        logits_frame = logits[records_array]
        log_areas = np.log(area_fracs[records_array] + 1e-6)
        p1_area = int(p1_mask.sum())
        p1_ious = np.zeros(len(records_array), dtype=np.float64)
        p1_dices = np.zeros(len(records_array), dtype=np.float64)
        p1_intersections = np.zeros(len(records_array), dtype=np.float64)
        for local_i, record_index in enumerate(records_array.tolist()):
            candidate_mask = masks[record_index]
            intersection = int(np.count_nonzero(candidate_mask & p1_mask))
            union = int(np.count_nonzero(candidate_mask | p1_mask))
            p1_ious[local_i] = float(intersection / union) if union else 0.0
            p1_dices[local_i] = (
                2.0 * intersection / max(int(areas[record_index]) + p1_area, 1)
                if p1_nonempty
                else 0.0
            )
            p1_intersections[local_i] = (
                float(intersection / max(p1_area, 1)) if p1_nonempty else 0.0
            )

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
                else logits_frame[local_i]
                - (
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

        if is_present:
            beneficial = candidate_jf > (p1_jf + 1e-6)
        else:
            beneficial = np.zeros(len(records_array), dtype=bool)
        if is_present and bool(np.any(beneficial)):
            frame_has_headroom[pos] = 1

        frame_id = task_index * 100000 + pos
        candidate_rows.append(block.astype(np.float32))
        candidate_labels.append(beneficial.astype(np.uint8))
        candidate_gains.append((candidate_jf - p1_jf).astype(np.float32))
        candidate_jfs.append(candidate_jf.astype(np.float32))
        candidate_frame_ids.append(
            np.full(len(records_array), frame_id, dtype=np.int64)
        )
        candidate_gt_present.append(
            np.full(len(records_array), int(is_present), dtype=np.uint8)
        )
        candidate_any_match.append(
            np.full(
                len(records_array),
                int(is_present and bool(row_meta["any_match"])),
                dtype=np.uint8,
            )
        )
        candidate_complete.append(
            np.full(
                len(records_array),
                int(is_present and bool(row_meta["matched_complete"])),
                dtype=np.uint8,
            )
        )

        if is_present:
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

    # Offline fixed-track and fixed-set heuristics remain GT-present diagnostics.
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
            eligible_objects, key=lambda oid: (track_counts[oid], -oid)
        )
        mean_logit_object = max(
            eligible_objects,
            key=lambda oid: (
                track_logit_sums[oid] / max(track_counts[oid], 1),
                -oid,
            ),
        )
        fixed_longest_track_jf = track_jf_sums[longest_object] / max(n_present, 1)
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
        candidate_frame_ids_array = np.concatenate(candidate_frame_ids, axis=0)
        candidate_gt_present_array = np.concatenate(
            candidate_gt_present, axis=0
        )
        candidate_any_match_array = np.concatenate(
            candidate_any_match, axis=0
        )
        candidate_complete_array = np.concatenate(candidate_complete, axis=0)
        candidate_gains_array = np.concatenate(candidate_gains, axis=0)
        candidate_jfs_array = np.concatenate(candidate_jfs, axis=0)
    else:
        candidate_rows_array = np.zeros((0, feature_count), dtype=np.float32)
        candidate_labels_array = np.zeros(0, dtype=np.uint8)
        candidate_frame_ids_array = np.zeros(0, dtype=np.int64)
        candidate_gt_present_array = np.zeros(0, dtype=np.uint8)
        candidate_any_match_array = np.zeros(0, dtype=np.uint8)
        candidate_complete_array = np.zeros(0, dtype=np.uint8)
        candidate_gains_array = np.zeros(0, dtype=np.float32)
        candidate_jfs_array = np.zeros(0, dtype=np.float32)

    return {
        "task": task_index,
        "video": video,
        "fold": fold,
        "gt_present_frames": n_present,
        "gt_empty_frames": int(n_frames - n_present),
        "p1_empty_frames": int(frame_p1_empty.sum()),
        "candidate_row_count": int(len(candidate_rows_array)),
        "candidate_rows_gt_present": int(candidate_gt_present_array.sum()),
        "candidate_rows_gt_empty": int(
            len(candidate_rows_array) - candidate_gt_present_array.sum()
        ),
        "p1_jf_macro": p1_jf_sum / max(n_present, 1),
        "best_oracle_jf_macro": best_oracle_jf_sum / max(n_present, 1),
        "frame_top1_jf": (frame_top1_jf_sum / max(n_present, 1)).tolist(),
        "frame_top1_if_distinct_jf": (
            frame_top1_distinct_jf_sum / max(n_present, 1)
        ).tolist(),
        "fixed_longest_track_jf": float(fixed_longest_track_jf),
        "fixed_mean_logit_track_jf": float(fixed_mean_logit_track_jf),
        "fixed_top4_logit_union_jf": float(fixed_top4_logit_union_jf),
        "candidate_rows": candidate_rows_array,
        "candidate_labels": candidate_labels_array,
        "candidate_frame_ids": candidate_frame_ids_array,
        "candidate_gt_present": candidate_gt_present_array,
        "candidate_any_match": candidate_any_match_array,
        "candidate_complete": candidate_complete_array,
        "candidate_gains": candidate_gains_array,
        "candidate_jfs": candidate_jfs_array,
        "frame_ids": (
            task_index * 100000 + np.arange(n_frames, dtype=np.int64)
        ),
        "frame_gt_present": np.asarray(
            [int(bool(row["gt_present"])) for row in frame_meta],
            dtype=np.uint8,
        ),
        "frame_p1_empty": frame_p1_empty,
        "frame_has_candidate": frame_has_candidate,
        "frame_has_headroom": frame_has_headroom,
    }


def summarize_score_ranking(
    scores: np.ndarray,
    labels: np.ndarray,
    frame_ids: np.ndarray,
    population_mask: np.ndarray,
) -> dict[str, Any]:
    if not np.any(population_mask):
        return {}
    pop_scores = np.asarray(scores, dtype=np.float64)[population_mask]
    pop_labels = np.asarray(labels, dtype=bool)[population_mask]
    pop_frame_ids = np.asarray(frame_ids, dtype=np.int64)[population_mask]
    order = np.argsort(pop_frame_ids, kind="stable")
    sorted_scores = pop_scores[order]
    sorted_labels = pop_labels[order]
    sorted_frame_ids = pop_frame_ids[order]
    unique_frames, starts, counts = np.unique(
        sorted_frame_ids, return_index=True, return_counts=True
    )
    frame_aurocs: list[float] = []
    frame_top1_hits = 0
    frame_top3_hits = 0
    frame_top8_hits = 0
    headroom_frame_count = 0
    for start, count in zip(starts.tolist(), counts.tolist()):
        stop = start + count
        local_labels = sorted_labels[start:stop]
        local_scores = sorted_scores[start:stop]
        if not np.any(local_labels):
            continue
        headroom_frame_count += 1
        if np.any(~local_labels):
            frame_aurocs.append(
                causal_mann_whitney_auroc(local_scores, local_labels) or 0.5
            )
        ranking = np.where(np.isfinite(local_scores), local_scores, -np.inf)
        rank_order = np.argsort(-ranking, kind="stable")
        if np.any(local_labels[rank_order[:1]]):
            frame_top1_hits += 1
        if np.any(local_labels[rank_order[:3]]):
            frame_top3_hits += 1
        if np.any(local_labels[rank_order[:8]]):
            frame_top8_hits += 1
    return {
        "candidate_rows": int(len(pop_labels)),
        "frames": int(len(unique_frames)),
        "positive_candidates": int(pop_labels.sum()),
        "headroom_frames": int(headroom_frame_count),
        "candidate_pooled_auroc": causal_mann_whitney_auroc(
            pop_scores, pop_labels
        ),
        "frame_macro_auroc": (
            float(np.mean(frame_aurocs)) if frame_aurocs else None
        ),
        "frame_macro_auroc_frames": int(len(frame_aurocs)),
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


def summarize_population(
    features: np.ndarray,
    labels: np.ndarray,
    frame_ids: np.ndarray,
    population_mask: np.ndarray,
) -> dict[str, Any]:
    if not np.any(population_mask):
        return {}
    pop_features = features[population_mask]
    pop_labels = labels[population_mask].astype(bool)
    pop_frame_ids = frame_ids[population_mask]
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
        pooled_auroc = causal_mann_whitney_auroc(values, pop_labels)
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
        feature_summary[feature_name] = {
            "candidate_pooled_auroc": pooled_auroc,
            "frame_macro_auroc": (
                float(np.mean(frame_aurocs)) if frame_aurocs else None
            ),
            "frame_macro_auroc_frames": int(len(frame_aurocs)),
            "frame_binary_max_feature_auroc": causal_mann_whitney_auroc(
                np.asarray(frame_detection_scores, dtype=np.float64),
                np.asarray(frame_detection_labels, dtype=bool),
            ),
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


def fit_imputer_and_scaler(
    train_features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_features = train_features.shape[1]
    medians = np.zeros(n_features, dtype=np.float64)
    for column in range(n_features):
        values = train_features[:, column]
        finite = np.isfinite(values)
        medians[column] = (
            float(np.median(values[finite])) if np.any(finite) else 0.0
        )
    imputed = train_features.copy()
    nonfinite = ~np.isfinite(imputed)
    if np.any(nonfinite):
        row_idx, col_idx = np.nonzero(nonfinite)
        imputed[row_idx, col_idx] = medians[col_idx]
    means = imputed.mean(axis=0)
    stds = imputed.std(axis=0)
    stds = np.where(stds > 1e-8, stds, 1.0)
    return medians, means, stds


def apply_imputer_and_scaler(
    features: np.ndarray,
    medians: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
) -> np.ndarray:
    transformed = features.astype(np.float64, copy=True)
    nonfinite = ~np.isfinite(transformed)
    if np.any(nonfinite):
        row_idx, col_idx = np.nonzero(nonfinite)
        transformed[row_idx, col_idx] = medians[col_idx]
    transformed -= means
    transformed /= stds
    return transformed


def fit_oof_candidate_model(
    features: np.ndarray,
    labels: np.ndarray,
    folds: np.ndarray,
    candidate_gt_present: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit diagnostic OOF LogisticRegression on GT-present candidate rows."""

    from sklearn.linear_model import LogisticRegression

    oof_scores = np.full(len(features), np.nan, dtype=np.float32)
    fold_reports: dict[str, Any] = {}
    present_mask = candidate_gt_present.astype(bool)
    positive_mask = labels.astype(bool)

    for fold in FOLDS:
        train_mask = present_mask & (folds != fold)
        test_mask = folds == fold
        train_y = positive_mask[train_mask].astype(np.uint8)
        n_train = int(train_mask.sum())
        n_pos = int(train_y.sum())
        n_neg = int(n_train - n_pos)
        if n_pos == 0 or n_neg == 0:
            raise ValueError(
                (
                    "OOF fold training requires both classes",
                    fold,
                    n_pos,
                    n_neg,
                )
            )
        medians, means, stds = fit_imputer_and_scaler(
            features[train_mask].astype(np.float64)
        )
        x_train = apply_imputer_and_scaler(
            features[train_mask], medians, means, stds
        )
        model = LogisticRegression(
            solver="lbfgs",
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            tol=1e-6,
            random_state=0,
        )
        model.fit(x_train, train_y)
        if np.any(test_mask):
            x_test = apply_imputer_and_scaler(
                features[test_mask], medians, means, stds
            )
            oof_scores[test_mask] = model.predict_proba(x_test)[:, 1].astype(
                np.float32
            )
        test_present = test_mask & present_mask
        test_empty = test_mask & ~present_mask
        fold_reports[str(fold)] = {
            "train_candidate_rows_gt_present": n_train,
            "train_positive_rows": n_pos,
            "train_negative_rows": n_neg,
            "test_candidate_rows_total": int(test_mask.sum()),
            "test_candidate_rows_gt_present": int(test_present.sum()),
            "test_candidate_rows_gt_empty": int(test_empty.sum()),
            "lbfgs_iterations": int(np.max(np.asarray(model.n_iter_))),
            "model_intercept": float(model.intercept_[0]),
        }

    if np.any(~np.isfinite(oof_scores)):
        raise ValueError("OOF candidate scores contain missing/nonfinite rows")
    model_report = {
        "model": "LogisticRegression",
        "library": "sklearn.linear_model",
        "solver": "lbfgs",
        "C": 1.0,
        "class_weight": "balanced",
        "max_iter": 1000,
        "tol": 1e-6,
        "preprocessing": (
            "fold-train median imputation of nonfinite feature values, then "
            "fold-train standardization; no target encoding"
        ),
        "training_rows": "GT-present candidate rows from the other folds only",
        "scored_rows": "all nonempty candidate rows in the held-out fold, including GT-empty frames",
        "formal_deployable_model_saved": False,
        "by_fold": fold_reports,
    }
    return oof_scores, model_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track-dir", type=Path, default=DEFAULT_TRACK_DIR)
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT_AUDIT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=8)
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

    video_folds: dict[str, set[int]] = defaultdict(set)
    for index in task_indices:
        video_folds[str(tasks[index]["video"])].add(int(tasks[index]["fold"]))
    split_videos = [video for video, folds in video_folds.items() if len(folds) > 1]
    if split_videos:
        raise ValueError(("video appears in multiple folds", split_videos[:5]))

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
                    "p1_mask_nonempty": row["p1_mask_nonempty"] == "True",
                }
            )
    for task_index in task_indices:
        frame_meta[task_index].sort(key=lambda r: r["position"])
        if len(frame_meta[task_index]) != int(tasks[task_index]["frames"]):
            raise ValueError(
                ("frame length mismatch", task_index, len(frame_meta[task_index]))
            )
        if [r["position"] for r in frame_meta[task_index]] != list(
            range(int(tasks[task_index]["frames"]))
        ):
            raise ValueError(("non-contiguous frame positions", task_index))

    sys.path.insert(0, str(ROOT.parent / "p2_identity_metric_v1/code"))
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
                            "stage": "selectability_with_empty",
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
    gt_present_rows = np.concatenate(
        [row["candidate_gt_present"] for row in task_results], axis=0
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

    if np.any(labels[gt_present_rows == 0] != 0):
        raise ValueError("GT-empty candidate rows must have beneficial label 0")
    if np.any(gains[gt_present_rows == 0] > 1e-6):
        raise ValueError("GT-empty candidate rows must not have positive gain")

    oof_candidate_scores, oof_model_report = fit_oof_candidate_model(
        features,
        labels,
        folds_array,
        gt_present_rows,
    )

    np.savez_compressed(
        args.output_dir / "candidate_features.npz",
        feature_names=np.asarray(FEATURES),
        features=features.astype(np.float32),
        labels=labels.astype(np.uint8),
        frame_ids=frame_ids.astype(np.int64),
        task_ids=task_ids,
        folds=folds_array.astype(np.int64),
        gains=gains.astype(np.float32),
        candidate_jfs=candidate_jfs.astype(np.float32),
        gt_present=gt_present_rows.astype(np.uint8),
        any_match=any_match.astype(np.uint8),
        complete=complete.astype(np.uint8),
        oof_candidate_scores=oof_candidate_scores.astype(np.float32),
    )

    populations = {
        "all_gt_present": gt_present_rows.astype(bool),
        "any_one_to_one_match": (
            gt_present_rows.astype(bool) & any_match.astype(bool)
        ),
        "matched_complete": (
            gt_present_rows.astype(bool) & complete.astype(bool)
        ),
    }
    population_reports: dict[str, Any] = {}
    for name, mask in populations.items():
        population_reports[name] = summarize_population(
            features, labels, frame_ids, mask
        )
        population_reports[name]["by_fold"] = {}
        for fold in FOLDS:
            population_reports[name]["by_fold"][str(fold)] = summarize_population(
                features,
                labels,
                frame_ids,
                mask & (folds_array == fold),
            )

    oof_candidate_ranking = {
        "overall": summarize_score_ranking(
            oof_candidate_scores,
            labels,
            frame_ids,
            gt_present_rows.astype(bool),
        ),
        "by_fold": {
            str(fold): summarize_score_ranking(
                oof_candidate_scores,
                labels,
                frame_ids,
                gt_present_rows.astype(bool) & (folds_array == fold),
            )
            for fold in FOLDS
        },
    }

    frame_ids_all = np.concatenate([row["frame_ids"] for row in task_results])
    frame_folds = np.concatenate(
        [
            np.full(len(row["frame_ids"]), row["fold"], dtype=np.int64)
            for row in task_results
        ]
    )
    frame_gt_present = np.concatenate(
        [row["frame_gt_present"] for row in task_results]
    )
    frame_p1_empty = np.concatenate(
        [row["frame_p1_empty"] for row in task_results]
    )
    frame_has_candidate = np.concatenate(
        [row["frame_has_candidate"] for row in task_results]
    )
    frame_has_headroom = np.concatenate(
        [row["frame_has_headroom"] for row in task_results]
    )
    presence_eval = evaluate_presence_and_keep_replace(
        frame_ids_all,
        frame_folds,
        frame_gt_present,
        frame_p1_empty,
        frame_has_candidate,
        frame_has_headroom,
        frame_ids,
        oof_candidate_scores,
    )

    task_macro_metrics: dict[str, Any] = {}
    task_macro_metrics["p1"] = float(
        np.mean([row["p1_jf_macro"] for row in task_results])
    )
    task_macro_metrics["per_frame_best_track_oracle"] = float(
        np.mean([row["best_oracle_jf_macro"] for row in task_results])
    )
    v2_report_path = args.audit_dir / "report.json"
    if v2_report_path.exists():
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
            "name": "point_track_gate0_k8_pure_selectability_with_empty_v1",
            "read_only_audit": True,
            "gpu_used": False,
            "deployable_model_trained_or_saved": False,
            "diagnostic_oof_model_only": True,
            "strict_causal_k": 8,
            "candidate_label_gt_present": (
                "candidate exact96 J&F > frozen P1 exact96 J&F + 1e-6 on the "
                "same GT-present frame"
            ),
            "gt_empty_label_policy": (
                "all nonempty candidates have candidate J&F=0 and beneficial "
                "label=0; P1 exact96 score is actual: 100 when P1 is empty, "
                "0 when P1 is nonempty"
            ),
            "feature_visibility": (
                "same current-frame and causal track-history features for all "
                "frames, including GT-empty; P1 current mask is frozen baseline "
                "output; GT is used only for offline labels/evaluation"
            ),
            "oof_candidate_model_protocol": (
                "four-fold video-grouped OOF; each held-out fold is scored by "
                "a LogisticRegression fit only on GT-present candidate rows "
                "from the other folds; GT-empty rows never contribute labels "
                "or weights to model fitting"
            ),
            "presence_score_definition": (
                "maximum OOF candidate-model score among nonempty candidates "
                "in the frame; -inf when no nonempty candidate exists"
            ),
            "oracle_diagnostics_are_not_deployable": True,
            "feature_orientation": (
                "features are reported in their stated raw/oriented form; no "
                "post-hoc sign flipping or threshold tuning"
            ),
            "topk_denominator": (
                "GT-present frames in the stated population that have at least "
                "one candidate with exact96 J&F > P1 J&F"
            ),
            "units": {
                "task_macro": "mean over tasks of exact96 J&F over complete GT-present frames",
                "candidate_auroc": "pooled over GT-present candidate-frame rows with binary beneficial label",
                "frame_macro_auroc": "macro over GT-present frames having both beneficial and non-beneficial candidates",
                "frame_binary_max_feature_auroc": (
                    "GT-present frame has any beneficial candidate vs none, "
                    "scored by max raw candidate feature with -inf for no candidate"
                ),
                "presence_auroc": "GT-present vs GT-empty frame-level OOF diagnostic",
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
            "audit_per_frame_sha256": file_sha256(
                args.audit_dir / "per_frame.csv"
            ),
            "script_sha256": file_sha256(Path(__file__)),
            "candidate_features_npz": str(
                args.output_dir / "candidate_features.npz"
            ),
        },
        "counts": {
            "tasks": len(task_results),
            "frames_all": int(len(frame_ids_all)),
            "gt_present_frames": int(frame_gt_present.sum()),
            "gt_empty_frames": int(len(frame_gt_present) - frame_gt_present.sum()),
            "p1_empty_frames_all": int(frame_p1_empty.sum()),
            "p1_empty_gt_present_frames": int(
                (frame_p1_empty.astype(bool) & frame_gt_present.astype(bool)).sum()
            ),
            "p1_empty_gt_empty_frames": int(
                (
                    frame_p1_empty.astype(bool)
                    & ~frame_gt_present.astype(bool)
                ).sum()
            ),
            "frames_with_nonempty_candidate": int(frame_has_candidate.sum()),
            "candidate_rows_all_frames": int(len(labels)),
            "candidate_rows_gt_present": int(gt_present_rows.sum()),
            "candidate_rows_gt_empty": int(
                len(gt_present_rows) - gt_present_rows.sum()
            ),
            "beneficial_candidate_rows": int(labels.sum()),
        },
        "feature_descriptions": FEATURE_DESCRIPTIONS,
        "task_macro_metrics_gt_present": task_macro_metrics,
        "populations_gt_present_candidate_ranking": population_reports,
        "oof_candidate_model": oof_model_report,
        "oof_candidate_ranking_gt_present": oof_candidate_ranking,
        "presence_and_keep_replace": presence_eval,
        "per_task": task_results,
    }

    for row in report["per_task"]:
        for key in (
            "candidate_rows",
            "candidate_labels",
            "candidate_frame_ids",
            "candidate_gt_present",
            "candidate_any_match",
            "candidate_complete",
            "candidate_gains",
            "candidate_jfs",
            "frame_ids",
            "frame_gt_present",
            "frame_p1_empty",
            "frame_has_candidate",
            "frame_has_headroom",
        ):
            row.pop(key, None)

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
                "output_features": str(
                    args.output_dir / "candidate_features.npz"
                ),
                "tasks": len(task_results),
                "candidate_rows_all_frames": int(len(labels)),
                "candidate_rows_gt_present": int(gt_present_rows.sum()),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
