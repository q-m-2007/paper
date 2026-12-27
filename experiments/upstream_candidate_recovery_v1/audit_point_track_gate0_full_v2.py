#!/usr/bin/env python3
"""Strict K8 full-denominator Gate 0 audit, version 2.

This audit keeps GT-present J&F separate from GT-empty false positives and
EMPTY-oracle diagnostics. Missing point-track NPZ files score zero over the
complete GT-present denominator instead of dropping the task.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pycocotools import mask as coco_mask
from scipy.optimize import linear_sum_assignment


cv2.setNumThreads(1)

DOC = Path("/mnt/data0/qiaomai/Documents")
ROOT = DOC / "reports/upstream_candidate_recovery_v1"
DEFAULT_TRACK_DIR = ROOT / "point_track_gate0_k8_folds1to4_v1"
DEFAULT_OUTPUT = ROOT / "point_track_gate0_k8_full_audit_v2"
TASKS = DOC / "reports/p1_rgle_v11/out/d17_baseline/tasks.json"
FROZEN = (
    DOC
    / "reports/p2_identity_metric_v1/k8_always_train529_v1/tasks/"
    "cache249_plus_extra200_plus_v3"
)
META = DOC / "data/MeViS_v1/train/meta_expressions.json"
MASK_DICT = DOC / "data/MeViS_v1/train/mask_dict.json"
OLD_AUDIT = ROOT / "clip_set_selector_v2/dot_cpu_audit_20261227_1921"

sys.path.insert(0, str(DOC / "reports/p2_identity_metric_v1/code"))
from fast_patch_metrics_v1 import score_masks_fast  # noqa: E402


EXPECTED_TASK_COUNT = 409
FOLDS = (1, 2, 3, 4)
MATCH_IOU_THRESHOLD = 0.5
FIXED_SET_SIZE = 4
FIXED_SET_SHORTLIST_SIZE = 8

REQUIRED_NPZ_FIELDS = (
    "packed_masks",
    "frame_pos",
    "obj_id",
    "score",
    "obj_ptr",
    "maskmem_mean",
    "object_score_logit",
    "seed_points",
    "point_sources",
    "task",
)

CONFIG_FIELDS = (
    "config_seed_mode",
    "config_max_objects",
    "config_grid_per_side",
    "config_amg_seeds",
    "config_max_obj_ptrs",
    "config_cuda_visible_devices",
    "config_cpu_connected_components",
    "config_trim_memory",
    "config_expandable_segments",
    "config_script_sha256",
)

AUDIT_FIELDS = (
    "audit_emitted_records",
    "audit_saved_records",
    "audit_missing_mask_frame_events",
    "audit_missing_token_events",
)

GT_PRESENT_JF_KEYS = (
    "p1_exact96_jf",
    "old_pool_oracle_abs",
    "best_track_oracle_jf",
    "all_track_union_jf",
    "new_pool_oracle_abs_no_empty",
    "joint_pool_oracle_abs_no_empty",
    "all_track_union_action_oracle_abs",
    "all_track_union_joint_pool_oracle_abs",
    "best_fixed_track_gt_oracle_jf",
    "fixed_track_set_gt_oracle_jf",
)

G: dict[str, Any] = {}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value)!r}")


def sanitize_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): sanitize_json(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [sanitize_json(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def unpack96(packed: np.ndarray) -> np.ndarray:
    packed = np.asarray(packed, dtype=np.uint8)
    if packed.shape[-2:] == (96, 12):
        reshaped = packed
    elif packed.shape[-1] == 1152:
        reshaped = packed.reshape(*packed.shape[:-1], 96, 12)
    else:
        raise ValueError(("unexpected packed shape", packed.shape))
    return np.unpackbits(
        reshaped, axis=-1, bitorder="big"
    )[..., :96].astype(bool)


def mask_iou(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=bool)
    right = np.asarray(right, dtype=bool)
    union = int(np.count_nonzero(left | right))
    if union == 0:
        return 1.0
    return float(np.count_nonzero(left & right) / union)


def decode_gt(
    mask_dict: dict,
    anno_ids: list[str],
    n_frames: int,
) -> tuple[
    list[dict[str, Any]],
    list[list[tuple[int, np.ndarray]]],
    np.ndarray,
    np.ndarray,
]:
    """Decode GT while retaining stable anno_id slots across frames."""
    instance_meta = [
        {"slot": slot, "anno_id": str(anno_id)}
        for slot, anno_id in enumerate(anno_ids)
    ]
    gt_by_frame: list[list[tuple[int, np.ndarray]]] = [
        [] for _ in range(n_frames)
    ]
    gt_unions = np.zeros((n_frames, 96, 96), dtype=bool)
    present = np.zeros(n_frames, dtype=bool)
    for pos in range(n_frames):
        for slot, anno_id in enumerate(anno_ids):
            sequence = mask_dict.get(str(anno_id))
            if (
                not isinstance(sequence, list)
                or pos >= len(sequence)
                or sequence[pos] is None
            ):
                continue
            decoded = coco_mask.decode(sequence[pos])
            mask = (
                cv2.resize(
                    np.asarray(decoded, dtype=np.uint8),
                    (96, 96),
                    interpolation=cv2.INTER_NEAREST,
                )
                > 0
            )
            if not mask.any():
                continue
            gt_by_frame[pos].append((slot, mask))
            gt_unions[pos] |= mask
            present[pos] = True
    return instance_meta, gt_by_frame, gt_unions, present


def one_to_one_match(
    gt_items: list[tuple[int, np.ndarray]],
    candidate_masks: np.ndarray,
    threshold: float = MATCH_IOU_THRESHOLD,
) -> dict[str, Any]:
    """Maximum-cardinality one-to-one GT/candidate matching at IoU>=threshold."""
    n_gt = len(gt_items)
    n_candidates = len(candidate_masks)
    nonempty_indices = (
        np.flatnonzero(
            np.any(candidate_masks.reshape(n_candidates, -1), axis=1)
        )
        if n_candidates
        else np.zeros(0, dtype=np.int64)
    )
    n_predictions = int(len(nonempty_indices))
    record_to_slot: dict[int, int] = {}
    record_to_iou: dict[int, float] = {}
    slot_to_record: dict[int, int] = {}
    if n_gt and n_predictions:
        iou_matrix = np.zeros((n_gt, n_predictions), dtype=np.float64)
        for gt_index, (_, gt_mask) in enumerate(gt_items):
            for pred_index, record_index in enumerate(
                nonempty_indices.tolist()
            ):
                iou_matrix[gt_index, pred_index] = mask_iou(
                    gt_mask, candidate_masks[record_index]
                )
        # Maximize matching cardinality above threshold first; use IoU only
        # as a tiny tie-breaker among same-cardinality valid matchings.
        valid = iou_matrix >= threshold
        cost = np.where(
            valid, -(1.0 + 1e-6 * iou_matrix), 0.0
        )
        row_indices, col_indices = linear_sum_assignment(cost)
        for gt_index, pred_index in zip(
            row_indices.tolist(), col_indices.tolist()
        ):
            pair_iou = float(iou_matrix[gt_index, pred_index])
            if pair_iou < threshold:
                continue
            record_index = int(nonempty_indices[pred_index])
            slot = int(gt_items[gt_index][0])
            record_to_slot[record_index] = slot
            record_to_iou[record_index] = pair_iou
            slot_to_record[slot] = record_index
    tp = len(record_to_slot)
    recall = float(tp / n_gt) if n_gt else 0.0
    precision = (
        float(tp / n_predictions) if n_predictions else 0.0
    )
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if precision + recall > 0.0
        else 0.0
    )
    return {
        "tp": int(tp),
        "gt_count": int(n_gt),
        "nonempty_prediction_count": int(n_predictions),
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "record_to_slot": record_to_slot,
        "record_to_iou": record_to_iou,
        "slot_to_record": slot_to_record,
    }


def read_scalar(archive: Any, key: str) -> Any:
    value = np.asarray(archive[key])
    if value.size != 1:
        raise ValueError((key, "expected scalar", value.shape))
    item = value.reshape(-1)[0]
    if isinstance(item, np.generic):
        item = item.item()
    if isinstance(item, bytes):
        item = item.decode("utf-8")
    if isinstance(item, (np.bool_, bool)):
        return bool(item)
    if isinstance(item, (np.integer, int)):
        return int(item)
    if isinstance(item, (np.floating, float)):
        return float(item)
    return str(item)


def unique_counter_dict(values: list[Any]) -> dict[str, int]:
    counts = Counter(
        json.dumps(
            value,
            ensure_ascii=True,
            sort_keys=True,
            default=json_default,
        )
        for value in values
    )
    return dict(sorted(counts.items()))


def mean_or_none(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def quantile_or_none(
    values: list[float], quantile: float
) -> float | None:
    return (
        float(np.quantile(np.asarray(values, dtype=np.float64), quantile))
        if values
        else None
    )


def task_macro(
    task_rows: list[dict[str, Any]],
    metric_key: str,
) -> tuple[float | None, int]:
    values = [
        float(row["jf_metrics_gt_present"][metric_key])
        for row in task_rows
        if row["jf_metrics_gt_present"].get(metric_key) is not None
    ]
    return mean_or_none(values), len(values)


def frame_micro(
    frame_rows: list[dict[str, Any]],
    field: str,
) -> float | None:
    values = [
        float(row[field])
        for row in frame_rows
        if row["gt_present"] and row.get(field) is not None
    ]
    return mean_or_none(values)


def task_delta_value(
    task_row: dict[str, Any],
    metric_key: str,
    baseline_key: str = "p1_exact96_jf",
) -> float | None:
    metrics = task_row["jf_metrics_gt_present"]
    left = metrics.get(metric_key)
    right = metrics.get(baseline_key)
    if left is None or right is None:
        return None
    return float(left) - float(right)


def video_cluster_bootstrap(
    task_rows: list[dict[str, Any]],
    value_fn: Any,
    draws: int,
    seed: int,
) -> list[float] | None:
    """Bootstrap videos, retaining all expressions from each sampled video."""
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in task_rows:
        value = value_fn(row)
        if value is None:
            continue
        grouped[str(row["video"])].append(float(value))
    video_values = [
        grouped[video] for video in sorted(grouped)
    ]
    if not video_values:
        return None
    rng = np.random.default_rng(seed)
    draws_values = np.empty(draws, dtype=np.float64)
    for draw in range(draws):
        chosen = rng.integers(
            0, len(video_values), size=len(video_values)
        )
        flat = [
            value
            for video_index in chosen.tolist()
            for value in video_values[video_index]
        ]
        draws_values[draw] = float(np.mean(flat))
    return [
        float(np.quantile(draws_values, 0.025)),
        float(np.quantile(draws_values, 0.975)),
    ]


def greedy_fixed_track_set(
    track_reports: list[dict[str, Any]],
    by_object: dict[int, list[int]],
    positions_raw: np.ndarray,
    masks: np.ndarray,
    gt_unions: np.ndarray,
    present_positions: np.ndarray,
    empty_positions: np.ndarray,
) -> dict[str, Any]:
    """GT-oracle diagnostic: greedy exact96 J&F set over a J&F shortlist."""
    shortlist = sorted(
        track_reports,
        key=lambda row: (
            row["mean_jf_complete_present"],
            row["one_to_one_matched_frames"],
            -row["obj_id"],
        ),
        reverse=True,
    )[:FIXED_SET_SHORTLIST_SIZE]
    lookup: dict[int, dict[int, int]] = {
        int(object_id): {
            int(positions_raw[index]): int(index)
            for index in by_object.get(int(object_id), [])
        }
        for object_id in [row["obj_id"] for row in shortlist]
    }
    selected_ids: list[int] = []
    current_jf = 0.0
    n_present = int(len(present_positions))
    if n_present:
        for _ in range(min(FIXED_SET_SIZE, len(shortlist))):
            remaining = [
                row["obj_id"]
                for row in shortlist
                if row["obj_id"] not in selected_ids
            ]
            if not remaining:
                break
            sums = np.zeros(len(remaining), dtype=np.float64)
            for pos in present_positions.tolist():
                base_union = np.zeros((96, 96), dtype=bool)
                for object_id in selected_ids:
                    record_index = lookup[object_id].get(pos)
                    if record_index is not None:
                        base_union |= masks[record_index]
                trial_unions = np.empty(
                    (len(remaining), 96, 96), dtype=bool
                )
                for trial_index, object_id in enumerate(remaining):
                    record_index = lookup[object_id].get(pos)
                    trial_mask = (
                        masks[record_index]
                        if record_index is not None
                        else np.zeros((96, 96), dtype=bool)
                    )
                    trial_unions[trial_index] = base_union | trial_mask
                values = score_masks_fast(
                    gt_unions[pos], trial_unions
                )[2]
                sums += np.asarray(values, dtype=np.float64)
            candidate_jf = sums / n_present
            best_index = int(np.argmax(candidate_jf))
            best_jf = float(candidate_jf[best_index])
            if best_jf <= current_jf + 1e-12:
                break
            selected_ids.append(int(remaining[best_index]))
            current_jf = best_jf

    union_iou_sum = 0.0
    if n_present:
        for pos in present_positions.tolist():
            union = np.zeros((96, 96), dtype=bool)
            for object_id in selected_ids:
                record_index = lookup[object_id].get(pos)
                if record_index is not None:
                    union |= masks[record_index]
            union_iou_sum += mask_iou(union, gt_unions[pos])
    selected_union_iou = (
        float(union_iou_sum / n_present) if n_present else 0.0
    )

    empty_fp_frames = 0
    for pos in empty_positions.tolist():
        has_mask = False
        for object_id in selected_ids:
            record_index = lookup[object_id].get(pos)
            if (
                record_index is not None
                and bool(masks[record_index].any())
            ):
                has_mask = True
                break
        empty_fp_frames += int(has_mask)
    return {
        "gt_oracle_diagnostic": True,
        "deployable": False,
        "selection_objective": "exact96_jf_gt_present",
        "report_objective": "exact96_jf_gt_present",
        "candidate_shortlist": [
            int(row["obj_id"]) for row in shortlist
        ],
        "shortlist_size_limit": FIXED_SET_SHORTLIST_SIZE,
        "max_set_size": FIXED_SET_SIZE,
        "selected_obj_ids": selected_ids,
        "jf_gt_present": float(current_jf),
        "selected_union_iou_gt_present": selected_union_iou,
        "empty_fp_frames": int(empty_fp_frames),
        "empty_fp_rate": float(
            empty_fp_frames / max(len(empty_positions), 1)
        ),
        "limitation": (
            "GT-selected greedy set over a top-J&F shortlist; not a "
            "deployed selector and not a global optimal-set bound."
        ),
    }


def audit_task(task_index: int) -> dict[str, Any]:
    tasks = G["tasks"]
    meta = G["meta"]
    mask_dict = G["mask_dict"]
    frozen_lookup = G["frozen_lookup"]
    old_pool_gain = G["old_pool_gain"]
    task = tasks[task_index]
    video = str(task["video"])
    exp_id = str(task["exp_id"])
    n_frames = int(task["frames"])
    fold = int(task["fold"])
    anno_ids = [
        str(value)
        for value in meta[video]["expressions"][exp_id].get(
            "anno_id", []
        )
    ]
    path = G["track_dir"] / (
        f"task_{task_index:04d}_sam3_points.npz"
    )
    file_available = path.exists()

    config_values: dict[str, Any] = {}
    config_presence = {key: False for key in CONFIG_FIELDS}
    audit_values: dict[str, Any] = {}
    audit_presence = {key: False for key in AUDIT_FIELDS}

    if file_available:
        with np.load(path, allow_pickle=False) as data:
            missing_required_fields = [
                key for key in REQUIRED_NPZ_FIELDS if key not in data.files
            ]
            if missing_required_fields:
                raise ValueError(
                    (task_index, "missing required fields", missing_required_fields)
                )
            packed = data["packed_masks"].astype(np.uint8)
            positions_raw = data["frame_pos"].astype(np.int64)
            object_ids = data["obj_id"].astype(np.int64)
            scores = data["score"].astype(np.float32)
            pointers = data["obj_ptr"].astype(np.float32)
            memories = data["maskmem_mean"].astype(np.float32)
            object_logits = data["object_score_logit"].astype(np.float32)
            seed_points = data["seed_points"].astype(np.float32)
            point_sources = data["point_sources"].astype(str)
            stored_task = read_scalar(data, "task")
            for key in CONFIG_FIELDS:
                if key in data.files:
                    config_presence[key] = True
                    config_values[key] = read_scalar(data, key)
            for key in AUDIT_FIELDS:
                if key in data.files:
                    audit_presence[key] = True
                    audit_values[key] = read_scalar(data, key)
            file_hash = file_sha256(path)
    else:
        packed = np.zeros((0, 1152), dtype=np.uint8)
        positions_raw = np.zeros(0, dtype=np.int64)
        object_ids = np.zeros(0, dtype=np.int64)
        scores = np.zeros(0, dtype=np.float32)
        pointers = np.zeros((0, 256), dtype=np.float32)
        memories = np.zeros((0, 64), dtype=np.float32)
        object_logits = np.zeros(0, dtype=np.float32)
        seed_points = np.zeros((0, 2), dtype=np.float32)
        point_sources = np.zeros(0, dtype=str)
        stored_task = None
        file_hash = None

    record_count = int(len(positions_raw))
    seed_count = int(len(seed_points))
    seed_sources = [str(source) for source in point_sources.tolist()]
    source_counts = dict(
        sorted(Counter(seed_sources).items())
    )
    masks = (
        unpack96(packed)
        if record_count
        else np.zeros((0, 96, 96), dtype=bool)
    )
    nonempty_mask_rows = (
        np.any(masks.reshape(record_count, -1), axis=1)
        if record_count
        else np.zeros(0, dtype=bool)
    )
    zero_mask_records = int(record_count - nonempty_mask_rows.sum())
    unique_keys = {
        (int(pos), int(obj))
        for pos, obj in zip(positions_raw, object_ids)
    }
    per_object_frame_order_ok = True
    by_object_order: dict[int, list[int]] = defaultdict(list)
    for pos, object_id in zip(
        positions_raw.tolist(), object_ids.tolist()
    ):
        by_object_order[int(object_id)].append(int(pos))
    for positions in by_object_order.values():
        if any(
            left >= right
            for left, right in zip(positions, positions[1:])
        ):
            per_object_frame_order_ok = False
            break

    if record_count:
        ptr_finite_nonzero = int(
            np.sum(
                np.isfinite(pointers).all(axis=1)
                & (np.linalg.norm(pointers, axis=1) > 1e-6)
            )
        )
        maskmem_finite_nonzero = int(
            np.sum(
                np.isfinite(memories).all(axis=1)
                & (np.linalg.norm(memories, axis=1) > 1e-6)
            )
        )
    else:
        ptr_finite_nonzero = 0
        maskmem_finite_nonzero = 0

    seed_point_finite_in_bounds = bool(
        not seed_count
        or (
            np.isfinite(seed_points).all()
            and bool(np.all(seed_points >= 0.0))
            and bool(np.all(seed_points <= 1.0))
        )
    )
    integrity = {
        "available": file_available,
        "missing_file": not file_available,
        "path": str(path),
        "file_sha256": file_hash,
        "required_fields_present": file_available,
        "record_count": record_count,
        "seed_count": seed_count,
        "point_source_count": int(len(point_sources)),
        "point_source_count_matches_seed_count": bool(
            len(point_sources) == seed_count
        ),
        "packed_shape": list(packed.shape),
        "shape_ok": bool(
            packed.shape == (record_count, 1152)
            and pointers.shape == (record_count, 256)
            and memories.shape == (record_count, 64)
            and object_logits.shape == (record_count,)
            and object_ids.shape == (record_count,)
            and scores.shape == (record_count,)
        ),
        "frame_range_ok": bool(
            record_count == 0
            or (
                int(positions_raw.min()) >= 0
                and int(positions_raw.max()) < n_frames
            )
        ),
        "frame_order_ok": bool(
            record_count == 0
            or bool(np.all(np.diff(positions_raw) >= 0))
        ),
        "per_object_frame_order_ok": per_object_frame_order_ok,
        "duplicate_keys": int(record_count - len(unique_keys)),
        "object_id_range_ok": bool(
            record_count == 0
            or (
                int(object_ids.min()) >= 0
                and (
                    seed_count == 0
                    or int(object_ids.max()) < seed_count
                )
            )
        ),
        "stored_task_matches": bool(
            stored_task is None
            or int(stored_task) == task_index
        ),
        "seed_point_finite_in_bounds": seed_point_finite_in_bounds,
        "ptr_finite_nonzero": ptr_finite_nonzero,
        "maskmem_finite_nonzero": maskmem_finite_nonzero,
        "object_logit_finite": bool(
            np.isfinite(object_logits).all()
        ),
        "score_min": float(scores.min()) if len(scores) else None,
        "score_max": float(scores.max()) if len(scores) else None,
        "score_unique": int(len(np.unique(scores))) if len(scores) else 0,
        "zero_mask_records": zero_mask_records,
        "zero_mask_rate": float(
            zero_mask_records / max(record_count, 1)
        ),
        "positive_mask_records": int(nonempty_mask_rows.sum()),
        "seed_sources": source_counts,
        "expected_seed_frame_slots": int(seed_count * n_frames),
        "missing_seed_frame_slots": int(
            max(seed_count * n_frames - record_count, 0)
        ),
        "missing_seed_frame_slot_rate": float(
            max(seed_count * n_frames - record_count, 0)
            / max(seed_count * n_frames, 1)
        ),
    }

    config_issues: list[str] = []
    if not file_available:
        config_issues.append("missing_npz")
        config_issues.append("missing_all_config_fields")
    else:
        missing_config = [
            key for key, present in config_presence.items() if not present
        ]
        if missing_config:
            config_issues.append("missing_config_fields")
        if "config_max_obj_ptrs" in config_values:
            if int(config_values["config_max_obj_ptrs"]) != 8:
                config_issues.append("max_obj_ptrs_not_8")
        if "config_seed_mode" in config_values:
            if str(config_values["config_seed_mode"]) not in {
                "mixed",
                "pure_amg_grid",
                "pure_amg_grid_clip_reseed",
                "pure_amg_grid_clip_reseed_linked",
            }:
                config_issues.append("invalid_seed_mode")
            if (
                str(config_values["config_seed_mode"]).startswith(
                    "pure_amg_grid"
                )
                and any(
                    source.startswith("p1_branch_")
                    for source in seed_sources
                )
            ):
                config_issues.append(
                    "pure_mode_contains_p1_branch_sources"
                )

    audit_issues: list[str] = []
    audit_complete = all(audit_presence.values())
    audit_triangle_ok = False
    if not file_available:
        audit_issues.append("missing_npz")
        audit_issues.append("missing_all_audit_fields")
    elif not audit_complete:
        audit_issues.append("missing_audit_fields")
    else:
        emitted = int(audit_values["audit_emitted_records"])
        saved = int(audit_values["audit_saved_records"])
        missing_tokens = int(
            audit_values["audit_missing_token_events"]
        )
        if saved != record_count:
            audit_issues.append("audit_saved_not_equal_npz_records")
        if emitted - saved != missing_tokens:
            audit_issues.append(
                "emitted_minus_saved_not_equal_missing_tokens"
            )
        if int(audit_values["audit_missing_mask_frame_events"]) < 0:
            audit_issues.append("negative_missing_mask_frame_events")
        audit_triangle_ok = not any(
            issue in {
                "audit_saved_not_equal_npz_records",
                "emitted_minus_saved_not_equal_missing_tokens",
                "negative_missing_mask_frame_events",
            }
            for issue in audit_issues
        )

    instance_meta, gt_by_frame, gt_unions, present = decode_gt(
        mask_dict, anno_ids, n_frames
    )
    present_positions = np.flatnonzero(present)
    empty_positions = np.flatnonzero(~present)
    n_present = int(len(present_positions))

    frozen_index = frozen_lookup[(video, exp_id)]
    with np.load(
        FROZEN / "task_masks" / f"{frozen_index:04d}.npz",
        allow_pickle=False,
    ) as frozen:
        p1_masks = unpack96(frozen["p1_masks"])
    if len(p1_masks) < n_frames:
        raise ValueError(
            (task_index, "p1 mask shorter than task frames", len(p1_masks), n_frames)
        )
    p1_masks = p1_masks[:n_frames]

    by_frame: dict[int, list[int]] = defaultdict(list)
    by_object: dict[int, list[int]] = defaultdict(list)
    for record_index, (pos, object_id) in enumerate(
        zip(positions_raw.tolist(), object_ids.tolist())
    ):
        by_frame[int(pos)].append(record_index)
        by_object[int(object_id)].append(record_index)

    record_jf = np.zeros(record_count, dtype=np.float64)
    record_matched_slot = np.full(record_count, -1, dtype=np.int64)
    record_matched_iou = np.zeros(record_count, dtype=np.float64)
    matched_slots_by_frame: dict[int, list[int]] = defaultdict(list)
    frame_rows: list[dict[str, Any]] = []
    old_pool_missing_present_frames = 0

    for pos in range(n_frames):
        records = by_frame.get(pos, [])
        masks_at_frame = (
            masks[records]
            if records
            else np.zeros((0, 96, 96), dtype=bool)
        )
        nonempty_prediction_count = int(
            sum(bool(mask.any()) for mask in masks_at_frame)
        )
        union_mask = (
            np.logical_or.reduce(masks_at_frame, axis=0)
            if records
            else np.zeros((96, 96), dtype=bool)
        )
        p1_mask = p1_masks[pos]
        p1_nonempty = bool(p1_mask.any())
        if present[pos]:
            score_stack = []
            if records:
                score_stack.extend(masks_at_frame)
            score_stack.append(union_mask)
            score_stack.append(p1_mask)
            scored = score_masks_fast(
                gt_unions[pos],
                np.asarray(score_stack, dtype=bool),
            )[2]
            scored = np.asarray(scored, dtype=np.float64)
            if records:
                record_jf[records] = scored[: len(records)]
            all_track_union_jf = float(scored[len(records)])
            p1_jf_all = float(scored[len(records) + 1])
            best_track_jf = (
                float(record_jf[records].max())
                if records
                else 0.0
            )
            matches = one_to_one_match(
                gt_by_frame[pos], masks_at_frame
            )
            for local_index, slot in matches[
                "record_to_slot"
            ].items():
                global_index = int(records[local_index])
                record_matched_slot[global_index] = int(slot)
                record_matched_iou[global_index] = float(
                    matches["record_to_iou"][local_index]
                )
                matched_slots_by_frame[pos].append(int(slot))
            set_tp = int(matches["tp"])
            set_recall = float(matches["recall"])
            set_precision = float(matches["precision"])
            set_f1 = float(matches["f1"])
            gt_instance_count = int(matches["gt_count"])
        else:
            p1_jf_all = float(
                score_masks_fast(
                    gt_unions[pos], p1_mask[None]
                )[2][0]
            )
            best_track_jf = 0.0
            all_track_union_jf = 0.0
            set_tp = 0
            set_recall = 0.0
            set_precision = 0.0
            set_f1 = 0.0
            gt_instance_count = 0

        if (task_index, pos) in old_pool_gain:
            old_gain = float(old_pool_gain[(task_index, pos)])
        else:
            old_gain = 0.0
            if present[pos]:
                old_pool_missing_present_frames += 1
        old_pool_abs_all_frames = float(p1_jf_all + old_gain)

        if present[pos]:
            p1_jf_present = p1_jf_all
            old_pool_abs_present = old_pool_abs_all_frames
            new_pool_abs_no_empty = max(
                p1_jf_present, best_track_jf
            )
            joint_pool_abs_no_empty = max(
                new_pool_abs_no_empty, old_pool_abs_present
            )
            all_track_union_action_abs = max(
                p1_jf_present, all_track_union_jf
            )
            all_track_union_joint_pool_abs = max(
                all_track_union_action_abs, old_pool_abs_present
            )
        else:
            p1_jf_present = 0.0
            old_pool_abs_present = 0.0
            new_pool_abs_no_empty = 0.0
            joint_pool_abs_no_empty = 0.0
            all_track_union_action_abs = 0.0
            all_track_union_joint_pool_abs = 0.0

        empty_fp_p1 = bool(
            not present[pos] and p1_nonempty
        )
        empty_fp_new_tracks = bool(
            not present[pos] and nonempty_prediction_count > 0
        )
        frame_rows.append(
            {
                "task": task_index,
                "video": video,
                "expression": str(task["expression"]),
                "fold": fold,
                "position": pos,
                "gt_present": bool(present[pos]),
                "gt_instance_count": gt_instance_count,
                "candidate_record_count": len(records),
                "candidate_nonempty_count": nonempty_prediction_count,
                "set_tp": set_tp,
                "set_recall": set_recall,
                "set_precision": set_precision,
                "set_f1": set_f1,
                "p1_jf_gt_present": p1_jf_present,
                "old_pool_gain_vs_p1_raw": old_gain,
                "old_pool_oracle_abs_gt_present": old_pool_abs_present,
                "best_track_oracle_jf": best_track_jf,
                "all_track_union_jf": all_track_union_jf,
                "new_pool_oracle_abs_no_empty": new_pool_abs_no_empty,
                "joint_pool_oracle_abs_no_empty": joint_pool_abs_no_empty,
                "all_track_union_action_oracle_abs": (
                    all_track_union_action_abs
                ),
                "all_track_union_joint_pool_oracle_abs": (
                    all_track_union_joint_pool_abs
                ),
                "empty_action_oracle_jf_separate": (
                    100.0 if not present[pos] else 0.0
                ),
                "p1_empty_correct_jf_separate": (
                    p1_jf_all if not present[pos] else 0.0
                ),
                "old_pool_oracle_abs_all_frames_separate": (
                    old_pool_abs_all_frames
                ),
                "p1_empty_false_positive": empty_fp_p1,
                "new_track_empty_false_positive": empty_fp_new_tracks,
                "p1_mask_nonempty": p1_nonempty,
                "all_track_union_mask_nonempty": bool(
                    union_mask.any()
                ),
                "fixed_track_set_gt_oracle_jf": 0.0,
            }
        )

    slot_present_positions: dict[int, list[int]] = {
        int(item["slot"]): [] for item in instance_meta
    }
    for pos in range(n_frames):
        for slot, _ in gt_by_frame[pos]:
            slot_present_positions[int(slot)].append(pos)

    track_object_ids = sorted(
        set(range(seed_count)) | set(by_object.keys())
    )
    track_reports: list[dict[str, Any]] = []
    for object_id in track_object_ids:
        records = sorted(
            by_object.get(object_id, []),
            key=lambda index: int(positions_raw[index]),
        )
        frames = positions_raw[records].astype(np.int64)
        complete_jf = (
            float(
                sum(float(record_jf[index]) for index in records)
                / n_present
            )
            if n_present
            else 0.0
        )
        matched_records = [
            (
                int(positions_raw[index]),
                int(record_matched_slot[index]),
                float(record_matched_iou[index]),
            )
            for index in records
            if int(record_matched_slot[index]) >= 0
        ]
        matched_records.sort(key=lambda item: item[0])
        slots = [item[1] for item in matched_records]
        switch_count = sum(
            left != right
            for left, right in zip(slots, slots[1:])
        )
        slot_counts = Counter(slots)
        slot_iou_sums: dict[int, float] = defaultdict(float)
        for _, slot, matched_iou in matched_records:
            slot_iou_sums[slot] += matched_iou
        dominant_slot: int | None = None
        if slot_counts:
            dominant_slot = max(
                slot_counts,
                key=lambda slot: (
                    slot_counts[slot],
                    slot_iou_sums[slot],
                    -slot,
                ),
            )
        dominant_positions = {
            pos
            for pos, slot, _ in matched_records
            if slot == dominant_slot
        }
        target_positions = (
            slot_present_positions.get(dominant_slot, [])
            if dominant_slot is not None
            else []
        )
        matched_sequence = [
            int(pos in dominant_positions) for pos in target_positions
        ]
        matched_segments = 0
        previous = 0
        for value in matched_sequence:
            if value and not previous:
                matched_segments += 1
            previous = value
        fragmentation = max(matched_segments - 1, 0)
        first_match_frame = (
            int(matched_records[0][0])
            if matched_records
            else None
        )
        first_dominant_match_frame = (
            int(min(dominant_positions))
            if dominant_positions
            else None
        )
        track_birth_delay = (
            int(first_dominant_match_frame - target_positions[0])
            if (
                first_dominant_match_frame is not None
                and target_positions
            )
            else None
        )
        empty_fp_frames = sum(
            bool(masks[index].any())
            for index in records
            if not present[int(positions_raw[index])]
        )
        record_time_fragments = (
            int(np.sum(np.diff(frames) > 1))
            if len(frames) > 1
            else 0
        )
        source = (
            seed_sources[object_id]
            if 0 <= object_id < len(seed_sources)
            else None
        )
        track_reports.append(
            {
                "obj_id": int(object_id),
                "seed_source": source,
                "record_count": int(len(records)),
                "unique_frames": int(len(set(frames.tolist()))),
                "mean_jf_complete_present": complete_jf,
                "one_to_one_matched_records": int(len(matched_records)),
                "one_to_one_matched_frames": int(
                    len({item[0] for item in matched_records})
                ),
                "dominant_gt_slot": dominant_slot,
                "dominant_gt_anno_id": (
                    str(anno_ids[dominant_slot])
                    if dominant_slot is not None
                    else None
                ),
                "dominant_match_fraction": float(
                    slot_counts[dominant_slot]
                    / max(len(matched_records), 1)
                )
                if dominant_slot is not None
                else 0.0,
                "matched_segments_on_gt_lifetime": int(matched_segments),
                "matched_fragmentation_on_gt_lifetime": int(
                    fragmentation
                ),
                "gt_instance_switches": int(switch_count),
                "gt_instance_switch_rate": float(
                    switch_count
                    / max(len(matched_records) - 1, 1)
                ),
                "first_one_to_one_match_frame": first_match_frame,
                "first_dominant_match_frame": first_dominant_match_frame,
                "first_present_to_first_dominant_match_delay": (
                    track_birth_delay
                ),
                "record_time_fragments": int(record_time_fragments),
                "empty_fp_frames": int(empty_fp_frames),
                "empty_fp_rate": float(
                    empty_fp_frames / max(len(empty_positions), 1)
                ),
            }
        )

    matched_frames_by_slot: dict[int, set[int]] = defaultdict(set)
    for pos, slots in matched_slots_by_frame.items():
        for slot in slots:
            matched_frames_by_slot[int(slot)].add(int(pos))
    gt_instance_reports: list[dict[str, Any]] = []
    for item in instance_meta:
        slot = int(item["slot"])
        positions = slot_present_positions.get(slot, [])
        matched_positions = sorted(
            matched_frames_by_slot.get(slot, set())
        )
        first_present = int(positions[0]) if positions else None
        first_matched = (
            int(matched_positions[0]) if matched_positions else None
        )
        birth_delay = (
            int(first_matched - first_present)
            if (
                first_present is not None
                and first_matched is not None
            )
            else None
        )
        matching_tracks = [
            row
            for row in track_reports
            if row["dominant_gt_slot"] == slot
        ]
        best_track = (
            max(
                matching_tracks,
                key=lambda row: (
                    row["one_to_one_matched_frames"],
                    row["mean_jf_complete_present"],
                    -row["obj_id"],
                ),
            )
            if matching_tracks
            else None
        )
        gt_instance_reports.append(
            {
                "slot": slot,
                "anno_id": item["anno_id"],
                "present_frame_count": int(len(positions)),
                "first_present_frame": first_present,
                "last_present_frame": (
                    int(positions[-1]) if positions else None
                ),
                "one_to_one_matched_frame_count": int(
                    len(matched_positions)
                ),
                "first_one_to_one_match_frame": first_matched,
                "birth_delay_frames": birth_delay,
                "never_one_to_one_matched": bool(
                    not matched_positions
                ),
                "matched_rate_when_present": float(
                    len(matched_positions) / max(len(positions), 1)
                ),
                "best_dominant_track_obj_id": (
                    int(best_track["obj_id"])
                    if best_track is not None
                    else None
                ),
            }
        )

    best_fixed_track = (
        max(
            track_reports,
            key=lambda row: (
                row["mean_jf_complete_present"],
                row["one_to_one_matched_frames"],
                -row["obj_id"],
            ),
        )
        if track_reports
        else None
    )
    best_fixed_track_diagnostic = (
        {
            "gt_oracle_diagnostic": True,
            "deployable": False,
            "selection_objective": "exact96_jf_gt_present",
            "report_objective": "exact96_jf_gt_present",
            "obj_id": int(best_fixed_track["obj_id"]),
            "jf_gt_present": float(
                best_fixed_track["mean_jf_complete_present"]
            ),
            "limitation": (
                "Best single track selected on the complete GT-present "
                "video score; diagnostic upper reference only."
            ),
        }
        if best_fixed_track is not None
        else None
    )
    fixed_set_diagnostic = greedy_fixed_track_set(
        track_reports,
        by_object,
        positions_raw,
        masks,
        gt_unions,
        present_positions,
        empty_positions,
    )
    for row in frame_rows:
        if present[int(row["position"])]:
            selected_ids = set(
                fixed_set_diagnostic["selected_obj_ids"]
            )
            union = np.zeros((96, 96), dtype=bool)
            pos = int(row["position"])
            for object_id in selected_ids:
                for record_index in by_object.get(object_id, []):
                    if int(positions_raw[record_index]) == pos:
                        union |= masks[record_index]
                        break
            row["fixed_track_set_gt_oracle_jf"] = float(
                score_masks_fast(gt_unions[pos], union[None])[2][0]
            )

    def present_mean(field: str) -> float | None:
        if not n_present:
            return None
        return float(
            np.mean(
                [
                    float(row[field])
                    for row in frame_rows
                    if row["gt_present"]
                ]
            )
        )

    p1_present_jf = present_mean("p1_jf_gt_present")
    jf_metrics = {
        "p1_exact96_jf": p1_present_jf,
        "old_pool_oracle_abs": present_mean(
            "old_pool_oracle_abs_gt_present"
        ),
        "best_track_oracle_jf": present_mean(
            "best_track_oracle_jf"
        ),
        "all_track_union_jf": present_mean("all_track_union_jf"),
        "new_pool_oracle_abs_no_empty": present_mean(
            "new_pool_oracle_abs_no_empty"
        ),
        "joint_pool_oracle_abs_no_empty": present_mean(
            "joint_pool_oracle_abs_no_empty"
        ),
        "all_track_union_action_oracle_abs": present_mean(
            "all_track_union_action_oracle_abs"
        ),
        "all_track_union_joint_pool_oracle_abs": present_mean(
            "all_track_union_joint_pool_oracle_abs"
        ),
        "best_fixed_track_gt_oracle_jf": (
            float(
                best_fixed_track["mean_jf_complete_present"]
            )
            if best_fixed_track is not None
            else 0.0
        ),
        "fixed_track_set_gt_oracle_jf": (
            float(fixed_set_diagnostic["jf_gt_present"])
            if file_available
            else 0.0
        ),
    }

    present_frame_rows = [
        row for row in frame_rows if row["gt_present"]
    ]
    instance_recall_micro = (
        float(
            sum(row["set_tp"] for row in present_frame_rows)
            / max(
                sum(row["gt_instance_count"] for row in present_frame_rows),
                1,
            )
        )
        if present_frame_rows
        else None
    )
    candidate_nonempty_total = sum(
        row["candidate_nonempty_count"] for row in present_frame_rows
    )
    matched_total = sum(
        row["set_tp"] for row in present_frame_rows
    )
    set_precision_micro = (
        float(matched_total / candidate_nonempty_total)
        if candidate_nonempty_total
        else 0.0
    )
    attributed_tracks = [
        row
        for row in track_reports
        if row["dominant_gt_slot"] is not None
    ]

    task_result = {
        "task": task_index,
        "video": video,
        "expression": str(task["expression"]),
        "fold": fold,
        "frames": n_frames,
        "gt_present_frames": n_present,
        "gt_empty_frames": int(len(empty_positions)),
        "missing_file": not file_available,
        "integrity": integrity,
        "config": {
            "values": config_values,
            "field_presence": config_presence,
            "all_fields_present": bool(all(config_presence.values())),
            "issues": sorted(set(config_issues)),
        },
        "extraction_audit": {
            "values": audit_values,
            "field_presence": audit_presence,
            "all_fields_present": bool(audit_complete),
            "triangle_consistent": bool(audit_triangle_ok),
            "issues": sorted(set(audit_issues)),
        },
        "old_pool_missing_present_frames": int(
            old_pool_missing_present_frames
        ),
        "jf_metrics_gt_present": jf_metrics,
        "set_matching_gt_present": {
            "gt_instance_count": int(
                sum(
                    row["gt_instance_count"]
                    for row in present_frame_rows
                )
            ),
            "one_to_one_tp": int(matched_total),
            "candidate_nonempty_count": int(candidate_nonempty_total),
            "instance_recall_micro": instance_recall_micro,
            "set_precision_micro": set_precision_micro,
            "set_recall_frame_macro": (
                mean_or_none(
                    [
                        float(row["set_recall"])
                        for row in present_frame_rows
                    ]
                )
                if present_frame_rows
                else None
            ),
            "set_precision_frame_macro": (
                mean_or_none(
                    [
                        float(row["set_precision"])
                        for row in present_frame_rows
                    ]
                )
                if present_frame_rows
                else None
            ),
            "set_f1_frame_macro": (
                mean_or_none(
                    [
                        float(row["set_f1"])
                        for row in present_frame_rows
                    ]
                )
                if present_frame_rows
                else None
            ),
            "frames_with_any_one_to_one_match": int(
                sum(row["set_tp"] > 0 for row in present_frame_rows)
            ),
            "frames_with_full_instance_match": int(
                sum(
                    row["gt_instance_count"] > 0
                    and row["set_tp"] == row["gt_instance_count"]
                    for row in present_frame_rows
                )
            ),
        },
        "tracks": {
            "seeded_objects": seed_count,
            "observed_objects": len(by_object),
            "attributed_tracks": len(attributed_tracks),
            "details": track_reports,
            "gt_instances": gt_instance_reports,
        },
        "best_fixed_track_gt_oracle_diagnostic": (
            best_fixed_track_diagnostic
        ),
        "fixed_track_set_gt_oracle_diagnostic": fixed_set_diagnostic,
        "frame_oracle_coverage": (
            float(
                np.mean(
                    [
                        row["set_tp"] > 0
                        for row in present_frame_rows
                    ]
                )
            )
            if present_frame_rows
            else None
        ),
        "instance_oracle_coverage": instance_recall_micro,
        "frame_rows": frame_rows,
    }
    return task_result


def summarize_jf(
    task_rows: list[dict[str, Any]],
    frame_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    macro: dict[str, float | None] = {}
    denominators: dict[str, int] = {}
    for key in GT_PRESENT_JF_KEYS:
        value, count = task_macro(task_rows, key)
        macro[key] = value
        denominators[key] = count
    p1_macro = macro["p1_exact96_jf"]
    deltas = {
        key: (
            float(value - p1_macro)
            if value is not None and p1_macro is not None
            else None
        )
        for key, value in macro.items()
        if key != "p1_exact96_jf"
    }
    micro = {
        key: frame_micro(frame_rows, key)
        for key in (
            "p1_jf_gt_present",
            "old_pool_oracle_abs_gt_present",
            "best_track_oracle_jf",
            "all_track_union_jf",
            "new_pool_oracle_abs_no_empty",
            "joint_pool_oracle_abs_no_empty",
            "all_track_union_action_oracle_abs",
            "all_track_union_joint_pool_oracle_abs",
            "fixed_track_set_gt_oracle_jf",
        )
    }
    return {
        "primary_aggregation": (
            "exact96 expression-macro over GT-present frames; every "
            "present frame is in each task denominator and missing NPZ "
            "candidate scores are zero"
        ),
        "task_macro": macro,
        "task_macro_task_denominator": denominators,
        "delta_vs_p1_task_macro": deltas,
        "frame_micro": micro,
    }


def aggregate_fold_summary(
    task_rows: list[dict[str, Any]],
    frame_rows: list[dict[str, Any]],
    draws: int,
    seed: int,
) -> dict[str, Any]:
    jf = summarize_jf(task_rows, frame_rows)
    coverage_values = [
        float(row["frame_oracle_coverage"])
        for row in task_rows
        if row.get("frame_oracle_coverage") is not None
    ]
    instance_values = [
        float(row["instance_oracle_coverage"])
        for row in task_rows
        if row.get("instance_oracle_coverage") is not None
    ]
    bootstrap_delta = {
        key: video_cluster_bootstrap(
            task_rows,
            lambda row, metric_key=key: task_delta_value(
                row, metric_key
            ),
            draws,
            seed,
        )
        for key in GT_PRESENT_JF_KEYS
        if key != "p1_exact96_jf"
    }
    return {
        "tasks": len(task_rows),
        "videos": len(
            {str(row["video"]) for row in task_rows}
        ),
        "missing_npz_tasks": sum(
            bool(row.get("missing_file")) for row in task_rows
        ),
        "gt_present_frames": int(
            sum(row["gt_present_frames"] for row in task_rows)
        ),
        "gt_empty_frames": int(
            sum(row["gt_empty_frames"] for row in task_rows)
        ),
        "frame_oracle_coverage": mean_or_none(coverage_values),
        "instance_oracle_coverage": mean_or_none(
            instance_values
        ),
        "jf_gt_present": jf,
        "bootstrap_ci_delta_vs_p1": bootstrap_delta,
    }


def aggregate_config(
    task_rows: list[dict[str, Any]],
    expected_seed_mode_arg: str,
) -> dict[str, Any]:
    field_presence = {
        key: int(
            sum(
                bool(row["config"]["field_presence"].get(key))
                for row in task_rows
            )
        )
        for key in CONFIG_FIELDS
    }
    unique_values: dict[str, dict[str, int]] = {}
    for key in CONFIG_FIELDS:
        unique_values[key] = unique_counter_dict(
            [
                row["config"]["values"][key]
                for row in task_rows
                if key in row["config"]["values"]
            ]
        )
    observed_seed_modes = sorted(
        {
            str(row["config"]["values"]["config_seed_mode"])
            for row in task_rows
            if "config_seed_mode" in row["config"]["values"]
        }
    )
    if expected_seed_mode_arg == "auto":
        expected_seed_mode = (
            observed_seed_modes[0]
            if len(observed_seed_modes) == 1
            else None
        )
    else:
        expected_seed_mode = expected_seed_mode_arg
    mismatch_tasks: list[int] = []
    p1_source_tasks: list[int] = []
    all_config_tasks = 0
    strict_k8_tasks = 0
    for row in task_rows:
        config = row["config"]
        values = config["values"]
        if all(config["field_presence"].values()):
            all_config_tasks += 1
        if (
            all(config["field_presence"].values())
            and expected_seed_mode is not None
            and int(values.get("config_max_obj_ptrs", -1)) == 8
            and str(values.get("config_seed_mode"))
            == expected_seed_mode
        ):
            strict_k8_tasks += 1
        if (
            expected_seed_mode is not None
            and "config_seed_mode" in values
            and str(values["config_seed_mode"])
            != expected_seed_mode
        ):
            mismatch_tasks.append(int(row["task"]))
        if any(
            source.startswith("p1_branch_")
            for source in row["integrity"]["seed_sources"]
        ):
            p1_source_tasks.append(int(row["task"]))
    issue_counts = Counter(
        issue
        for row in task_rows
        for issue in row["config"]["issues"]
    )
    exception_tasks = (137, 187, 217, 412)
    exception_configs = {}
    for row in task_rows:
        if int(row["task"]) in exception_tasks:
            exception_configs[str(row["task"])] = {
                "video": row["video"],
                "fold": row["fold"],
                "values": row["config"]["values"],
                "field_presence": row["config"]["field_presence"],
                "issues": row["config"]["issues"],
                "seed_count": row["integrity"]["seed_count"],
                "seed_sources": row["integrity"]["seed_sources"],
            }
    return {
        "field_presence_tasks": field_presence,
        "unique_values": unique_values,
        "observed_seed_modes": observed_seed_modes,
        "expected_seed_mode": expected_seed_mode,
        "seed_mode_mismatch_tasks": sorted(mismatch_tasks),
        "tasks_containing_p1_branch_sources": len(p1_source_tasks),
        "tasks_with_all_config_fields": int(all_config_tasks),
        "tasks_passing_config_k8_and_seed_mode": int(strict_k8_tasks),
        "issue_counts": dict(sorted(issue_counts.items())),
        "exception_task_configs": exception_configs,
    }


def aggregate_track_quota_audit(
    task_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    field_presence = {
        key: int(
            sum(
                bool(
                    row["extraction_audit"]["field_presence"].get(
                        key
                    )
                )
                for row in task_rows
            )
        )
        for key in AUDIT_FIELDS
    }
    available = [
        row for row in task_rows if not row["missing_file"]
    ]
    audit_complete = [
        row
        for row in available
        if row["extraction_audit"]["all_fields_present"]
    ]
    emitted_records = sum(
        int(
            row["extraction_audit"]["values"][
                "audit_emitted_records"
            ]
        )
        for row in audit_complete
    )
    saved_records = sum(
        int(
            row["extraction_audit"]["values"][
                "audit_saved_records"
            ]
        )
        for row in audit_complete
    )
    missing_mask_frame_events = sum(
        int(
            row["extraction_audit"]["values"][
                "audit_missing_mask_frame_events"
            ]
        )
        for row in audit_complete
    )
    missing_token_events = sum(
        int(
            row["extraction_audit"]["values"][
                "audit_missing_token_events"
            ]
        )
        for row in audit_complete
    )
    expected_slots = sum(
        int(row["integrity"]["expected_seed_frame_slots"])
        for row in available
    )
    saved_slots = sum(
        int(row["integrity"]["record_count"])
        for row in available
    )
    zero_mask_records = sum(
        int(row["integrity"]["zero_mask_records"])
        for row in available
    )
    positive_mask_records = sum(
        int(row["integrity"]["positive_mask_records"])
        for row in available
    )
    return {
        "tasks_available": len(available),
        "tasks_with_all_audit_fields": len(audit_complete),
        "audit_field_presence_tasks": field_presence,
        "tasks_with_consistent_audit_triangle": int(
            sum(
                bool(row["extraction_audit"]["triangle_consistent"])
                for row in available
            )
        ),
        "expected_seed_frame_slots": int(expected_slots),
        "saved_records": int(saved_slots),
        "positive_mask_records": int(positive_mask_records),
        "zero_mask_records": int(zero_mask_records),
        "zero_mask_rate": float(
            zero_mask_records / max(saved_slots, 1)
        ),
        "missing_seed_frame_slots": int(
            max(expected_slots - saved_slots, 0)
        ),
        "missing_seed_frame_slot_rate": float(
            max(expected_slots - saved_slots, 0)
            / max(expected_slots, 1)
        ),
        "audit_covered_tasks": len(audit_complete),
        "audit_emitted_records": (
            int(emitted_records) if audit_complete else None
        ),
        "audit_saved_records": (
            int(saved_records) if audit_complete else None
        ),
        "audit_emitted_minus_saved": (
            int(emitted_records - saved_records)
            if audit_complete
            else None
        ),
        "audit_missing_mask_frame_events": (
            int(missing_mask_frame_events)
            if audit_complete
            else None
        ),
        "audit_missing_token_events": (
            int(missing_token_events)
            if audit_complete
            else None
        ),
        "audit_triangle_formula": (
            "emitted_records - saved_records == missing_token_events; "
            "audit_saved_records == NPZ record_count"
        ),
    }


def aggregate_integrity(
    task_rows: list[dict[str, Any]],
    frame_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    available = [
        row for row in task_rows if not row["missing_file"]
    ]
    total_records = sum(
        int(row["integrity"]["record_count"])
        for row in available
    )
    score_values = sorted(
        {
            round(float(value), 8)
            for row in available
            for value in (
                row["integrity"]["score_min"],
                row["integrity"]["score_max"],
            )
            if value is not None
        }
    )
    seed_source_totals = Counter()
    for row in available:
        seed_source_totals.update(row["integrity"]["seed_sources"])
    sorted_hashes = sorted(
        (
            int(row["task"]),
            str(row["integrity"]["file_sha256"]),
        )
        for row in available
    )
    manifest_digest = hashlib.sha256(
        "\n".join(
            f"{task_index}:{digest}"
            for task_index, digest in sorted_hashes
        ).encode("utf-8")
    ).hexdigest()
    present_rows = [
        row for row in frame_rows if row["gt_present"]
    ]
    empty_rows = [
        row for row in frame_rows if not row["gt_present"]
    ]
    gt_instance_total = int(
        sum(row["gt_instance_count"] for row in present_rows)
    )
    matched_total = int(sum(row["set_tp"] for row in present_rows))
    candidate_nonempty_total = int(
        sum(row["candidate_nonempty_count"] for row in present_rows)
    )
    per_frame_recall = [
        float(row["set_recall"]) for row in present_rows
    ]
    per_frame_precision = [
        float(row["set_precision"]) for row in present_rows
    ]
    return {
        "tasks": len(task_rows),
        "tasks_available": len(available),
        "missing_npz_tasks": int(
            sum(bool(row["missing_file"]) for row in task_rows)
        ),
        "missing_npz_task_indices": sorted(
            [
                int(row["task"])
                for row in task_rows
                if row["missing_file"]
            ]
        ),
        "shape_ok_all_available": all(
            row["integrity"]["shape_ok"] for row in available
        ),
        "frame_range_ok_all_available": all(
            row["integrity"]["frame_range_ok"] for row in available
        ),
        "frame_order_ok_all_available": all(
            row["integrity"]["frame_order_ok"] for row in available
        ),
        "per_object_frame_order_ok_all_available": all(
            row["integrity"]["per_object_frame_order_ok"]
            for row in available
        ),
        "object_id_range_ok_all_available": all(
            row["integrity"]["object_id_range_ok"]
            for row in available
        ),
        "stored_task_matches_all_available": all(
            row["integrity"]["stored_task_matches"]
            for row in available
        ),
        "seed_point_finite_in_bounds_all_available": all(
            row["integrity"]["seed_point_finite_in_bounds"]
            for row in available
        ),
        "duplicate_keys": int(
            sum(
                row["integrity"]["duplicate_keys"]
                for row in available
            )
        ),
        "records": int(total_records),
        "ptr_finite_nonzero_rate": float(
            sum(
                row["integrity"]["ptr_finite_nonzero"]
                for row in available
            )
            / max(total_records, 1)
        ),
        "maskmem_finite_nonzero_rate": float(
            sum(
                row["integrity"]["maskmem_finite_nonzero"]
                for row in available
            )
            / max(total_records, 1)
        ),
        "object_logit_finite_all_available": all(
            row["integrity"]["object_logit_finite"]
            for row in available
        ),
        "score_observed_values": score_values,
        "score_constant_one": bool(
            score_values == [1.0]
        ),
        "seed_source_totals": dict(sorted(seed_source_totals.items())),
        "sorted_file_hash_manifest_sha256": manifest_digest,
        "manifest_formula": (
            "sha256 of sorted task_index:file_sha256 pairs"
        ),
        "set_matching_gt_present": {
            "gt_instance_count": gt_instance_total,
            "one_to_one_tp": matched_total,
            "candidate_nonempty_count": candidate_nonempty_total,
            "instance_recall_micro": float(
                matched_total / max(gt_instance_total, 1)
            ),
            "set_precision_micro": float(
                matched_total / max(candidate_nonempty_total, 1)
            ),
            "set_recall_frame_macro": mean_or_none(
                per_frame_recall
            ),
            "set_precision_frame_macro": mean_or_none(
                per_frame_precision
            ),
            "frames_with_any_one_to_one_match": int(
                sum(row["set_tp"] > 0 for row in present_rows)
            ),
            "frames_with_full_instance_match": int(
                sum(
                    row["gt_instance_count"] > 0
                    and row["set_tp"] == row["gt_instance_count"]
                    for row in present_rows
                )
            ),
        },
        "gt_empty_separate": {
            "gt_empty_frames": len(empty_rows),
            "p1_empty_false_positive_frames": int(
                sum(row["p1_empty_false_positive"] for row in empty_rows)
            ),
            "p1_empty_false_positive_rate": float(
                sum(row["p1_empty_false_positive"] for row in empty_rows)
                / max(len(empty_rows), 1)
            ),
            "new_track_empty_false_positive_frames": int(
                sum(
                    row["new_track_empty_false_positive"]
                    for row in empty_rows
                )
            ),
            "new_track_empty_false_positive_rate": float(
                sum(
                    row["new_track_empty_false_positive"]
                    for row in empty_rows
                )
                / max(len(empty_rows), 1)
            ),
            "p1_exact96_jf_on_empty_frames_separate": mean_or_none(
                [
                    float(row["p1_empty_correct_jf_separate"])
                    for row in empty_rows
                ]
            ),
            "explicit_empty_action_oracle_jf_on_empty_frames": (
                mean_or_none(
                    [
                        float(
                            row[
                                "empty_action_oracle_jf_separate"
                            ]
                        )
                        for row in empty_rows
                    ]
                )
            ),
            "main_gt_present_jf_excludes_these_frames": True,
        },
    }


def aggregate_track_diagnostics(
    task_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    tracks = [
        track
        for row in task_rows
        for track in row["tracks"]["details"]
    ]
    attributed = [
        track
        for track in tracks
        if track["dominant_gt_slot"] is not None
    ]
    gt_instances = [
        instance
        for row in task_rows
        for instance in row["tracks"]["gt_instances"]
    ]
    matched_instances = [
        instance
        for instance in gt_instances
        if not instance["never_one_to_one_matched"]
    ]
    birth_delays = [
        int(instance["birth_delay_frames"])
        for instance in matched_instances
        if instance["birth_delay_frames"] is not None
    ]
    track_birth_delays = [
        int(track["first_present_to_first_dominant_match_delay"])
        for track in attributed
        if track[
            "first_present_to_first_dominant_match_delay"
        ]
        is not None
    ]
    fragmentations = [
        int(track["matched_fragmentation_on_gt_lifetime"])
        for track in attributed
    ]
    switches = [
        int(track["gt_instance_switches"]) for track in attributed
    ]
    segments = [
        int(track["matched_segments_on_gt_lifetime"])
        for track in attributed
    ]
    return {
        "seeded_tracks": len(tracks),
        "observed_tracks": int(
            sum(track["record_count"] > 0 for track in tracks)
        ),
        "gt_instance_tracks_attributed": len(attributed),
        "matched_fragmentation_mean": mean_or_none(
            [float(value) for value in fragmentations]
        ),
        "matched_fragmentation_p50": quantile_or_none(
            [float(value) for value in fragmentations], 0.5
        ),
        "matched_fragmentation_p90": quantile_or_none(
            [float(value) for value in fragmentations], 0.9
        ),
        "matched_segments_mean": mean_or_none(
            [float(value) for value in segments]
        ),
        "gt_instance_switch_mean": mean_or_none(
            [float(value) for value in switches]
        ),
        "gt_instance_switch_p90": quantile_or_none(
            [float(value) for value in switches], 0.9
        ),
        "attributed_tracks_with_zero_switch_rate": (
            float(
                sum(value == 0 for value in switches)
                / max(len(switches), 1)
            )
            if switches
            else None
        ),
        "track_birth_delay_mean": mean_or_none(
            [float(value) for value in track_birth_delays]
        ),
        "gt_instances": len(gt_instances),
        "gt_instances_never_one_to_one_matched": len(
            gt_instances
        )
        - len(matched_instances),
        "gt_instance_birth_delay_mean_matched": mean_or_none(
            [float(value) for value in birth_delays]
        ),
        "gt_instance_birth_delay_p90_matched": quantile_or_none(
            [float(value) for value in birth_delays], 0.9
        ),
    }


def aggregate_fixed_oracle_diagnostics(
    task_rows: list[dict[str, Any]],
    frame_rows: list[dict[str, Any]],
    draws: int,
    seed: int,
) -> dict[str, Any]:
    best_single = [
        float(
            row["jf_metrics_gt_present"][
                "best_fixed_track_gt_oracle_jf"
            ]
            or 0.0
        )
        for row in task_rows
    ]
    fixed_set = [
        float(
            row["jf_metrics_gt_present"][
                "fixed_track_set_gt_oracle_jf"
            ]
            or 0.0
        )
        for row in task_rows
    ]
    empty_frames = [
        row for row in frame_rows if not row["gt_present"]
    ]
    selected_counts = [
        len(
            row["fixed_track_set_gt_oracle_diagnostic"][
                "selected_obj_ids"
            ]
        )
        for row in task_rows
    ]
    fixed_set_empty_fp = sum(
        int(
            row["fixed_track_set_gt_oracle_diagnostic"][
                "empty_fp_frames"
            ]
        )
        for row in task_rows
    )
    return {
        "gt_oracle_diagnostic": True,
        "deployable": False,
        "mean_best_fixed_track_jf_gt_present": mean_or_none(
            best_single
        ),
        "mean_fixed_track_set_jf_gt_present": mean_or_none(
            fixed_set
        ),
        "mean_selected_track_count": mean_or_none(
            [float(value) for value in selected_counts]
        ),
        "tasks_selecting_at_least_one_track": int(
            sum(value > 0 for value in selected_counts)
        ),
        "fixed_track_set_empty_fp_frames": int(
            fixed_set_empty_fp
        ),
        "fixed_track_set_empty_fp_rate": float(
            fixed_set_empty_fp / max(len(empty_frames), 1)
        ),
        "selection_objective": "exact96_jf_gt_present",
        "report_objective": "exact96_jf_gt_present",
        "shortlist_size_limit": FIXED_SET_SHORTLIST_SIZE,
        "max_set_size": FIXED_SET_SIZE,
        "bootstrap_ci_delta_vs_p1": {
            "best_fixed_track_gt_oracle_jf": (
                video_cluster_bootstrap(
                    task_rows,
                    lambda row: task_delta_value(
                        row,
                        "best_fixed_track_gt_oracle_jf",
                    ),
                    draws,
                    seed,
                )
            ),
            "fixed_track_set_gt_oracle_jf": (
                video_cluster_bootstrap(
                    task_rows,
                    lambda row: task_delta_value(
                        row,
                        "fixed_track_set_gt_oracle_jf",
                    ),
                    draws,
                    seed,
                )
            ),
        },
        "not_deployed_reason": (
            "Both fixed single-track and fixed-set choices use full-video "
            "GT J&F to select tracks. They are ceiling diagnostics only."
        ),
        "fixed_set_limitation": (
            "Greedy forward selection over the top-J&F shortlist, stopping "
            "when exact96 GT-present J&F does not improve. It is neither "
            "deployed nor a global optimal-set bound."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--track-dir", type=Path, default=DEFAULT_TRACK_DIR
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT
    )
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument(
        "--expected-seed-mode",
        choices=(
            "auto",
            "mixed",
            "pure_amg_grid",
            "pure_amg_grid_clip_reseed",
            "pure_amg_grid_clip_reseed_linked",
        ),
        default="auto",
    )
    parser.add_argument("--bootstrap-draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("workers must be >= 1")
    if args.bootstrap_draws < 1:
        raise ValueError("bootstrap-draws must be >= 1")
    if args.output_dir.resolve() == args.track_dir.resolve():
        raise ValueError("output-dir must differ from track-dir")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tasks = json.loads(TASKS.read_text())
    meta = json.loads(META.read_text())["videos"]
    mask_dict = json.loads(MASK_DICT.read_text())
    frozen_tasks = json.loads(
        (FROZEN / "tasks.json").read_text()
    )
    frozen_lookup = {
        (str(task["video"]), str(task["exp_id"])): index
        for index, task in enumerate(frozen_tasks)
    }
    old_pool_gain: dict[tuple[int, int], float] = {}
    with (OLD_AUDIT / "per_frame.csv").open() as handle:
        reader = csv.DictReader(handle)
        if "pool_oracle" not in (reader.fieldnames or []):
            raise ValueError("old audit per_frame.csv lacks pool_oracle")
        for row in reader:
            old_pool_gain[
                (int(row["task"]), int(row["position"]))
            ] = float(row["pool_oracle"])
    task_indices = [
        index
        for index, task in enumerate(tasks)
        if task.get("fold") in FOLDS
    ]
    if len(task_indices) != EXPECTED_TASK_COUNT:
        raise ValueError(
            (
                "fixed task manifest mismatch",
                len(task_indices),
                EXPECTED_TASK_COUNT,
            )
        )
    fold_counts = Counter(
        int(tasks[index]["fold"]) for index in task_indices
    )
    G.update(
        {
            "tasks": tasks,
            "meta": meta,
            "mask_dict": mask_dict,
            "frozen_lookup": frozen_lookup,
            "old_pool_gain": old_pool_gain,
            "track_dir": args.track_dir,
        }
    )

    with ProcessPoolExecutor(
        max_workers=args.workers
    ) as pool:
        results = []
        for order, result in enumerate(
            pool.map(audit_task, task_indices), 1
        ):
            results.append(result)
            if order % 20 == 0 or order == len(task_indices):
                print(
                    json.dumps(
                        {
                            "stage": "audit_v2",
                            "tasks_done": order,
                            "tasks_total": len(task_indices),
                        }
                    ),
                    flush=True,
                )

    all_frame_rows: list[dict[str, Any]] = []
    per_task: list[dict[str, Any]] = []
    for result in results:
        frame_rows = result.pop("frame_rows")
        all_frame_rows.extend(frame_rows)
        per_task.append(result)

    frame_fieldnames = list(all_frame_rows[0].keys())
    with (args.output_dir / "per_frame.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=frame_fieldnames
        )
        writer.writeheader()
        writer.writerows(all_frame_rows)
    with (args.output_dir / "per_task.jsonl").open("w") as handle:
        for row in per_task:
            handle.write(
                json.dumps(
                    sanitize_json(row),
                    ensure_ascii=True,
                    allow_nan=False,
                    default=json_default,
                )
                + "\n"
            )

    full_summary = aggregate_fold_summary(
        per_task,
        all_frame_rows,
        args.bootstrap_draws,
        args.seed,
    )
    by_fold: dict[str, Any] = {}
    for fold in FOLDS:
        fold_tasks = [
            row for row in per_task if row["fold"] == fold
        ]
        fold_frames = [
            row for row in all_frame_rows if row["fold"] == fold
        ]
        by_fold[str(fold)] = aggregate_fold_summary(
            fold_tasks,
            fold_frames,
            args.bootstrap_draws,
            args.seed,
        )
    config_summary = aggregate_config(
        per_task, args.expected_seed_mode
    )
    quota_summary = aggregate_track_quota_audit(per_task)
    integrity_summary = aggregate_integrity(
        per_task, all_frame_rows
    )
    track_summary = aggregate_track_diagnostics(per_task)
    fixed_oracle_summary = aggregate_fixed_oracle_diagnostics(
        per_task,
        all_frame_rows,
        args.bootstrap_draws,
        args.seed,
    )

    script_hash = file_sha256(Path(__file__))
    full_audit_checks = {
        "fixed_manifest_409": len(per_task)
        == EXPECTED_TASK_COUNT,
        "all_npz_present": integrity_summary[
            "missing_npz_tasks"
        ]
        == 0,
        "all_required_npz_fields_present": all(
            row["integrity"]["required_fields_present"]
            for row in per_task
        ),
        "shape_ok": integrity_summary[
            "shape_ok_all_available"
        ],
        "frame_range_ok": integrity_summary[
            "frame_range_ok_all_available"
        ],
        "frame_order_ok": integrity_summary[
            "frame_order_ok_all_available"
        ],
        "per_object_frame_order_ok": integrity_summary[
            "per_object_frame_order_ok_all_available"
        ],
        "duplicate_keys_zero": integrity_summary[
            "duplicate_keys"
        ]
        == 0,
        "object_id_range_ok": integrity_summary[
            "object_id_range_ok_all_available"
        ],
        "all_config_fields_present": config_summary[
            "tasks_with_all_config_fields"
        ]
        == EXPECTED_TASK_COUNT,
        "all_configs_k8_and_seed_mode_consistent": (
            config_summary["tasks_passing_config_k8_and_seed_mode"]
            == EXPECTED_TASK_COUNT
        ),
        "all_audit_fields_present": quota_summary[
            "tasks_with_all_audit_fields"
        ]
        == EXPECTED_TASK_COUNT,
        "audit_triangle_consistent_all": quota_summary[
            "tasks_with_consistent_audit_triangle"
        ]
        == EXPECTED_TASK_COUNT,
    }

    report = {
        "protocol": {
            "name": "point_track_gate0_full_audit_v2",
            "strict_causal_k": 8,
            "task_manifest_count_fixed": EXPECTED_TASK_COUNT,
            "metric": "exact96_jf_from_score_masks_fast",
            "main_jf_denominator": (
                "complete GT-present frames per task; expression-macro "
                "over tasks with GT-present frames; missing NPZ candidate "
                "scores are 0"
            ),
            "gt_empty_policy": (
                "excluded from main J&F and reported separately with "
                "false-positive rates and an explicit EMPTY oracle"
            ),
            "old_pool_policy": (
                "pool_oracle is gain relative to P1; absolute old-pool "
                "score is P1 exact96 J&F + raw gain"
            ),
            "instance_matching": (
                "per-frame one-to-one matching via "
                "scipy.optimize.linear_sum_assignment at IoU>=0.5; GT "
                "slots retain stable anno_id identity"
            ),
            "union_policy": (
                "all-track union and its action/joint pools are reported "
                "separately and never silently inserted into new or joint "
                "action spaces"
            ),
            "fixed_oracle_policy": (
                "fixed single-track and fixed-set results are full-video "
                "GT-oracle diagnostics, not deployable selectors"
            ),
            "bootstrap_unit": (
                "video cluster; all expressions from sampled videos are "
                "retained"
            ),
            "bootstrap_draws": int(args.bootstrap_draws),
            "seed": int(args.seed),
        },
        "artifacts": {
            "track_dir": str(args.track_dir),
            "output_dir": str(args.output_dir),
            "tasks_json": str(TASKS),
            "tasks_sha256": file_sha256(TASKS),
            "meta_sha256": file_sha256(META),
            "mask_dict_sha256": file_sha256(MASK_DICT),
            "old_audit_per_frame": str(
                OLD_AUDIT / "per_frame.csv"
            ),
            "old_audit_per_frame_sha256": file_sha256(
                OLD_AUDIT / "per_frame.csv"
            ),
            "script_path": str(Path(__file__)),
            "script_sha256": script_hash,
        },
        "fold_distribution": {
            str(fold): int(fold_counts.get(fold, 0))
            for fold in FOLDS
        },
        "full_gt_present_summary": full_summary,
        "by_fold": by_fold,
        "config_validation": config_summary,
        "track_quota_audit": quota_summary,
        "integrity_and_set_matching": integrity_summary,
        "id_tracking_and_birth": track_summary,
        "fixed_track_oracle_diagnostics": fixed_oracle_summary,
        "full_audit_checks": full_audit_checks,
        "full_audit_checks_all_true": all(
            bool(value) for value in full_audit_checks.values()
        ),
        "limitations": [
            (
                "This script audits the extracted packages and does not "
                "run prefix-causality parity; prefix parity remains a "
                "separate required Gate 0 check."
            ),
            (
                "Fixed single-track and fixed-set J&F select tracks with "
                "GT. They are diagnostic upper references only."
            ),
            (
                "The fixed-set search is greedy over a top-J&F shortlist "
                "and is not a global optimal-set bound."
            ),
            (
                "GT instance slots are derived from anno_id order for "
                "this manifest; overlapping or duplicate GT anno masks can "
                "make IoU assignment ambiguous."
            ),
            (
                "Track fragmentation is measured on the attributed GT "
                "instance lifetime using one-to-one matches. Unmatched "
                "GT-present intervals split segments; GT-absent intervals "
                "do not."
            ),
            (
                "GT-empty oracle scores are conditional diagnostics on "
                "empty frames only and are never added to GT-present J&F."
            ),
        ],
    }
    report = sanitize_json(report)
    (args.output_dir / "report.json").write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=True,
            allow_nan=False,
            default=json_default,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "p1_jf": report["full_gt_present_summary"][
                    "jf_gt_present"
                ]["task_macro"]["p1_exact96_jf"],
                "new_pool_delta": report[
                    "full_gt_present_summary"
                ]["jf_gt_present"]["delta_vs_p1_task_macro"][
                    "new_pool_oracle_abs_no_empty"
                ],
                "joint_pool_delta": report[
                    "full_gt_present_summary"
                ]["jf_gt_present"]["delta_vs_p1_task_macro"][
                    "joint_pool_oracle_abs_no_empty"
                ],
                "full_audit_checks_all_true": report[
                    "full_audit_checks_all_true"
                ],
                "output_dir": str(args.output_dir),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
