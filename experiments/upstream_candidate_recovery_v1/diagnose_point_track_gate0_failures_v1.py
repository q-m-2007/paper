#!/usr/bin/env python3
"""Mutually exclusive failure buckets for strict-K8 pure AMG+grid Gate 0.

Pre-registered unmatched GT instance-frame bucket order (first match wins):

1. late_birth_small
   first_present_frame > 0 and gt_area_fraction < 0.01.
2. late_birth_normal
   first_present_frame > 0 and gt_area_fraction >= 0.01.
3. frame0_seed_miss_small
   first_present_frame == 0, not previously one-to-one matched, area < 0.01.
4. frame0_seed_miss_normal
   first_present_frame == 0, not previously one-to-one matched, area >= 0.01.
5. post_match_drift_small
   first_present_frame == 0, previously one-to-one matched, area < 0.01.
6. post_match_drift_normal
   first_present_frame == 0, previously one-to-one matched, area >= 0.01.

Because late-birth buckets have higher priority, an unmatched instance with
first_present_frame > 0 remains in late_birth_* even if it was matched earlier.
The post_match_drift_* buckets therefore apply to frame-0-origin instances.

Separate non-generation categories:
- audit_missing_mask_frame_gap:
  unmatched GT instance-frames on task frames inferred as
  audit_missing_mask_frame_events. These are excluded from generation buckets.
- matched_complete:
  GT-present frames whose every GT instance is one-to-one matched; reported
  separately, including frames that still have positive J&F headroom.
- gt_empty_separate:
  GT-empty frames, excluded from the main GT-present diagnostics.

Area is measured on the 96x96 nearest-resampled GT instance mask.
"Previously matched" means matched by this or an earlier frame before the
current frame; it is updated only after classifying the current frame.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pycocotools import mask as coco_mask
from scipy.optimize import linear_sum_assignment


cv2.setNumThreads(1)

DOC = Path("/mnt/data0/qiaomai/Documents")
ROOT = DOC / "reports/upstream_candidate_recovery_v1"
DEFAULT_TRACK_DIR = ROOT / "point_track_gate0_k8_pure_amg_grid_folds1to4_v1"
DEFAULT_AUDIT_DIR = ROOT / "point_track_gate0_k8_pure_full_audit_v2"
DEFAULT_OUTPUT_DIR = ROOT / "point_track_gate0_k8_pure_failure_diagnosis_v1"
DEFAULT_OLD_POOL_CSV = (
    ROOT
    / "clip_set_selector_v2/dot_cpu_audit_20261227_1921/per_frame.csv"
)
TASKS = DOC / "reports/p1_rgle_v11/out/d17_baseline/tasks.json"
META = DOC / "data/MeViS_v1/train/meta_expressions.json"
MASK_DICT = DOC / "data/MeViS_v1/train/mask_dict.json"

EXPECTED_TASK_COUNT = 409
FOLDS = (1, 2, 3, 4)
MATCH_IOU_THRESHOLD = 0.5
SMALL_AREA_FRACTION = 0.01
MASK_PIXELS = 96 * 96

GENERATION_BUCKETS = (
    ("late_birth_small", 1),
    ("late_birth_normal", 2),
    ("frame0_seed_miss_small", 3),
    ("frame0_seed_miss_normal", 4),
    ("post_match_drift_small", 5),
    ("post_match_drift_normal", 6),
)
GENERATION_PRIORITY = dict(GENERATION_BUCKETS)
AUDIT_GAP_BUCKET = "audit_missing_mask_frame_gap"
MATCHED_COMPLETE = "matched_complete"
GT_EMPTY = "gt_empty_separate"
ALL_REPORT_BUCKETS = tuple(name for name, _ in GENERATION_BUCKETS) + (
    AUDIT_GAP_BUCKET,
    MATCHED_COMPLETE,
)

REQUIRED_NPZ_FIELDS = (
    "packed_masks",
    "frame_pos",
    "obj_id",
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


def sanitize_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): sanitize_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes"}:
        return True
    if text in {"0", "false", "f", "no"}:
        return False
    raise ValueError(("invalid boolean", value))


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


def decode_gt(
    mask_dict: dict[str, Any],
    anno_ids: list[str],
    n_frames: int,
) -> tuple[
    list[list[tuple[int, np.ndarray]]],
    list[int | None],
    list[int | None],
]:
    gt_by_frame: list[list[tuple[int, np.ndarray]]] = [
        [] for _ in range(n_frames)
    ]
    first_present: list[int | None] = [None] * len(anno_ids)
    last_present: list[int | None] = [None] * len(anno_ids)
    for slot, anno_id in enumerate(anno_ids):
        sequence = mask_dict.get(str(anno_id))
        if not isinstance(sequence, list):
            continue
        for pos in range(min(n_frames, len(sequence))):
            rle = sequence[pos]
            if rle is None:
                continue
            decoded = coco_mask.decode(rle)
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
            if first_present[slot] is None:
                first_present[slot] = pos
            last_present[slot] = pos
    return gt_by_frame, first_present, last_present


def iou_matrix_and_match(
    gt_items: list[tuple[int, np.ndarray]],
    candidate_masks: np.ndarray,
) -> tuple[np.ndarray, dict[int, tuple[int, float]]]:
    n_gt = len(gt_items)
    n_candidates = int(len(candidate_masks))
    if not n_gt or not n_candidates:
        return (
            np.zeros((n_gt, n_candidates), dtype=np.float64),
            {},
        )
    gt_flat = np.stack(
        [mask.reshape(-1) for _, mask in gt_items], axis=0
    ).astype(np.float32)
    candidate_flat = candidate_masks.reshape(
        n_candidates, -1
    ).astype(np.float32)
    intersection = np.rint(
        gt_flat @ candidate_flat.T
    ).astype(np.int64)
    gt_area = gt_flat.sum(axis=1, dtype=np.int64)
    candidate_area = candidate_flat.sum(axis=1, dtype=np.int64)
    union = (
        gt_area[:, None]
        + candidate_area[None, :]
        - intersection
    )
    iou = np.zeros_like(intersection, dtype=np.float64)
    np.divide(
        intersection,
        union,
        out=iou,
        where=union > 0,
    )
    valid = iou >= MATCH_IOU_THRESHOLD
    cost = np.where(
        valid,
        -(1.0 + 1e-6 * iou),
        0.0,
    )
    row_indices, col_indices = linear_sum_assignment(cost)
    matches: dict[int, tuple[int, float]] = {}
    for gt_index, pred_index in zip(
        row_indices.tolist(), col_indices.tolist()
    ):
        pair_iou = float(iou[gt_index, pred_index])
        if pair_iou < MATCH_IOU_THRESHOLD:
            continue
        matches[int(gt_items[gt_index][0])] = (
            int(pred_index),
            pair_iou,
        )
    return iou, matches


def classify_unmatched_generation_bucket(
    first_present_frame: int,
    area_fraction: float,
    previously_matched: bool,
) -> str:
    small = area_fraction < SMALL_AREA_FRACTION
    if first_present_frame > 0:
        return (
            "late_birth_small"
            if small
            else "late_birth_normal"
        )
    if not previously_matched:
        return (
            "frame0_seed_miss_small"
            if small
            else "frame0_seed_miss_normal"
        )
    return (
        "post_match_drift_small"
        if small
        else "post_match_drift_normal"
    )


def load_track_masks(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, bool]:
    if not path.exists():
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros((0, 96, 96), dtype=bool),
            False,
        )
    with np.load(path, allow_pickle=False) as data:
        missing = [
            field for field in REQUIRED_NPZ_FIELDS
            if field not in data.files
        ]
        if missing:
            raise ValueError((path.name, "missing fields", missing))
        positions = data["frame_pos"].astype(np.int64)
        packed = data["packed_masks"].astype(np.uint8)
    if len(positions) != len(packed):
        raise ValueError((path.name, "position/mask length mismatch"))
    masks = (
        unpack96(packed)
        if len(packed)
        else np.zeros((0, 96, 96), dtype=bool)
    )
    return positions, masks, True


def _init_worker(payload: dict[str, Any]) -> None:
    G.clear()
    G.update(payload)


def diagnose_task(task_index: int) -> dict[str, Any]:
    tasks = G["tasks"]
    meta = G["meta"]
    mask_dict = G["mask_dict"]
    task = tasks[task_index]
    video = str(task["video"])
    exp_id = str(task["exp_id"])
    expression = str(task["expression"])
    n_frames = int(task["frames"])
    fold = int(task["fold"])
    anno_ids = [
        str(value)
        for value in meta[video]["expressions"][exp_id].get(
            "anno_id", []
        )
    ]
    audit_frames = G["audit_frames_by_task"][task_index]
    audit_task = G["audit_task_by_index"][task_index]
    extraction_values = audit_task["extraction_audit"]["values"]
    reported_missing_mask_frames = int(
        extraction_values["audit_missing_mask_frame_events"]
    )

    gt_by_frame, first_present, last_present = decode_gt(
        mask_dict, anno_ids, n_frames
    )
    track_path = G["track_dir"] / (
        f"task_{task_index:04d}_sam3_points.npz"
    )
    positions, masks, file_available = load_track_masks(track_path)
    if len(positions) and (
        int(positions.min()) < 0
        or int(positions.max()) >= n_frames
    ):
        raise ValueError((task_index, "track frame out of range"))

    by_frame: dict[int, list[int]] = defaultdict(list)
    for record_index, position in enumerate(positions.tolist()):
        by_frame[int(position)].append(int(record_index))
    zero_record_positions = [
        pos
        for pos in range(n_frames)
        if not by_frame.get(pos)
    ]
    exact_missing_event_mapping = bool(
        file_available
        and reported_missing_mask_frames
        == len(zero_record_positions)
    )
    inferred_missing_frames = (
        set(zero_record_positions)
        if exact_missing_event_mapping
        else set()
    )

    previously_matched_slots: set[int] = set()
    gap_rows: list[dict[str, Any]] = []
    present_frame_rows: list[dict[str, Any]] = []
    total_gt_instance_frames = 0
    matched_instance_frames = 0
    missing_event_gt_present_frames = 0
    missing_event_gt_empty_frames = 0
    missing_event_gt_instance_frames = 0
    missing_event_unmatched_instance_frames = 0

    for pos in range(n_frames):
        audit_row = audit_frames[pos]
        gt_items = gt_by_frame[pos]
        records = by_frame.get(pos, [])
        candidate_masks = (
            masks[records]
            if records
            else np.zeros((0, 96, 96), dtype=bool)
        )
        nonempty_candidate_mask = (
            np.any(candidate_masks.reshape(len(candidate_masks), -1), axis=1)
            if len(candidate_masks)
            else np.zeros(0, dtype=bool)
        )
        candidate_nonempty = candidate_masks[
            nonempty_candidate_mask
        ]

        if len(gt_items) != int(audit_row["gt_instance_count"]):
            raise ValueError(
                (
                    task_index,
                    pos,
                    "gt_instance_count mismatch",
                    len(gt_items),
                    audit_row["gt_instance_count"],
                )
            )
        if len(records) != int(audit_row["candidate_record_count"]):
            raise ValueError(
                (task_index, pos, "candidate_record_count mismatch")
            )
        if len(candidate_nonempty) != int(
            audit_row["candidate_nonempty_count"]
        ):
            raise ValueError(
                (task_index, pos, "candidate_nonempty_count mismatch")
            )

        iou_matrix, matches = iou_matrix_and_match(
            gt_items, candidate_nonempty
        )
        if len(matches) != int(audit_row["set_tp"]):
            raise ValueError(
                (
                    task_index,
                    pos,
                    "one-to-one match count differs from audit v2",
                    len(matches),
                    audit_row["set_tp"],
                )
            )
        matched_slots = set(matches)
        matched_count = len(matches)
        total_gt_instance_frames += len(gt_items)
        matched_instance_frames += matched_count
        is_gt_present = bool(gt_items)
        gt_present_flag = bool(audit_row["gt_present"])
        if is_gt_present != gt_present_flag:
            raise ValueError(
                (task_index, pos, "gt_present mismatch")
            )

        if pos in inferred_missing_frames:
            if is_gt_present:
                missing_event_gt_present_frames += 1
            else:
                missing_event_gt_empty_frames += 1
            missing_event_gt_instance_frames += len(gt_items)

        p1_jf = float(audit_row["p1_jf_gt_present"])
        new_oracle = float(
            audit_row["new_pool_oracle_abs_no_empty"]
        )
        if is_gt_present:
            raw_delta = new_oracle - p1_jf
            if raw_delta < -1e-5:
                raise ValueError(
                    (
                        task_index,
                        pos,
                        "new pool oracle below P1",
                        raw_delta,
                    )
                )
            positive_headroom = max(raw_delta, 0.0)
        else:
            raw_delta = 0.0
            positive_headroom = 0.0

        frame_gap_rows: list[dict[str, Any]] = []
        for gt_index, (slot, gt_mask) in enumerate(gt_items):
            if slot in matched_slots:
                continue
            first_present_frame = int(first_present[slot])
            gt_area_pixels = int(np.count_nonzero(gt_mask))
            area_fraction = float(gt_area_pixels / MASK_PIXELS)
            previously_matched = slot in previously_matched_slots
            if pos in inferred_missing_frames:
                bucket = AUDIT_GAP_BUCKET
                priority: int | None = None
            else:
                bucket = classify_unmatched_generation_bucket(
                    first_present_frame,
                    area_fraction,
                    previously_matched,
                )
                priority = GENERATION_PRIORITY[bucket]
            best_iou = (
                float(iou_matrix[gt_index].max())
                if iou_matrix.size
                else 0.0
            )
            row = {
                "task": int(task_index),
                "video": video,
                "expression": expression,
                "fold": fold,
                "frame_position": int(pos),
                "slot": int(slot),
                "anno_id": str(anno_ids[slot]),
                "bucket": bucket,
                "priority": priority,
                "first_present_frame": first_present_frame,
                "last_present_frame": int(last_present[slot]),
                "previously_matched_before_frame": bool(
                    previously_matched
                ),
                "gt_area_pixels": gt_area_pixels,
                "gt_area_fraction": area_fraction,
                "best_iou": best_iou,
                "candidate_record_count": int(len(records)),
                "candidate_nonempty_count": int(
                    len(candidate_nonempty)
                ),
                "p1_jf_gt_present": p1_jf,
                "new_pool_oracle_abs_no_empty": new_oracle,
                "frame_headroom_delta": float(raw_delta),
                "frame_positive_headroom": float(positive_headroom),
            }
            frame_gap_rows.append(row)

        if not is_gt_present:
            primary_bucket = GT_EMPTY
        elif not frame_gap_rows:
            primary_bucket = MATCHED_COMPLETE
        elif any(
            row["bucket"] == AUDIT_GAP_BUCKET
            for row in frame_gap_rows
        ):
            primary_bucket = AUDIT_GAP_BUCKET
        else:
            primary_bucket = min(
                frame_gap_rows,
                key=lambda row: (
                    GENERATION_PRIORITY[row["bucket"]],
                    row["slot"],
                ),
            )["bucket"]

        for row in frame_gap_rows:
            row["frame_primary_bucket"] = primary_bucket
        gap_rows.extend(frame_gap_rows)
        if pos in inferred_missing_frames:
            missing_event_unmatched_instance_frames += len(
                frame_gap_rows
            )

        if is_gt_present:
            present_frame_rows.append(
                {
                    "task": int(task_index),
                    "video": video,
                    "fold": fold,
                    "frame_position": int(pos),
                    "primary_bucket": primary_bucket,
                    "gt_instance_count": int(len(gt_items)),
                    "matched_instance_count": int(matched_count),
                    "p1_jf_gt_present": p1_jf,
                    "new_pool_oracle_abs_no_empty": new_oracle,
                    "frame_headroom_delta": float(raw_delta),
                    "frame_positive_headroom": float(
                        positive_headroom
                    ),
                }
            )

        previously_matched_slots.update(matched_slots)

    all_slot_unmatched: dict[int, list[int]] = defaultdict(list)
    slot_bucket_unmatched: dict[tuple[int, str], list[int]] = defaultdict(
        list
    )
    for row in gap_rows:
        slot = int(row["slot"])
        pos = int(row["frame_position"])
        all_slot_unmatched[slot].append(pos)
        slot_bucket_unmatched[(slot, str(row["bucket"]))].append(pos)
    for row in gap_rows:
        slot = int(row["slot"])
        bucket = str(row["bucket"])
        all_positions = all_slot_unmatched[slot]
        bucket_positions = slot_bucket_unmatched[(slot, bucket)]
        row["instance_first_unmatched_frame"] = int(
            min(all_positions)
        )
        row["instance_last_unmatched_frame"] = int(
            max(all_positions)
        )
        row["instance_bucket_first_unmatched_frame"] = int(
            min(bucket_positions)
        )
        row["instance_bucket_last_unmatched_frame"] = int(
            max(bucket_positions)
        )

    generation_unmatched = sum(
        row["bucket"] in GENERATION_PRIORITY for row in gap_rows
    )
    audit_gap_unmatched = sum(
        row["bucket"] == AUDIT_GAP_BUCKET for row in gap_rows
    )
    task_summary = {
        "task": int(task_index),
        "video": video,
        "expression": expression,
        "fold": fold,
        "frames": n_frames,
        "gt_present_frames": int(len(present_frame_rows)),
        "gt_empty_frames": int(n_frames - len(present_frame_rows)),
        "total_gt_instance_frames": int(total_gt_instance_frames),
        "matched_instance_frames": int(matched_instance_frames),
        "unmatched_instance_frames": int(len(gap_rows)),
        "generation_unmatched_instance_frames": int(
            generation_unmatched
        ),
        "audit_gap_unmatched_instance_frames": int(
            audit_gap_unmatched
        ),
        "reported_missing_mask_frame_events": int(
            reported_missing_mask_frames
        ),
        "zero_record_frame_count": int(len(zero_record_positions)),
        "exact_missing_event_frame_mapping": bool(
            exact_missing_event_mapping
        ),
        "inferred_missing_event_gt_present_frames": int(
            missing_event_gt_present_frames
        ),
        "inferred_missing_event_gt_empty_frames": int(
            missing_event_gt_empty_frames
        ),
        "inferred_missing_event_gt_instance_frames": int(
            missing_event_gt_instance_frames
        ),
        "inferred_missing_event_unmatched_instance_frames": int(
            missing_event_unmatched_instance_frames
        ),
    }
    task219_detail = None
    if task_index == 219:
        frame_219 = present_frame_rows
        task219_detail = {
            "task": int(task_index),
            "video": video,
            "expression": expression,
            "fold": fold,
            "frames": n_frames,
            "reported_missing_mask_frame_events": int(
                reported_missing_mask_frames
            ),
            "zero_record_frame_count": int(len(zero_record_positions)),
            "exact_missing_event_frame_mapping": bool(
                exact_missing_event_mapping
            ),
            "inferred_missing_event_frames": [
                int(value) for value in zero_record_positions
            ],
            "gt_present_frames_among_inferred_events": int(
                missing_event_gt_present_frames
            ),
            "gt_empty_frames_among_inferred_events": int(
                missing_event_gt_empty_frames
            ),
            "gt_instance_frames_among_inferred_events": int(
                missing_event_gt_instance_frames
            ),
            "unmatched_gt_instance_frames_among_inferred_events": int(
                missing_event_unmatched_instance_frames
            ),
            "task_total_gt_instance_frames": int(
                total_gt_instance_frames
            ),
            "task_matched_instance_frames": int(
                matched_instance_frames
            ),
            "task_unmatched_instance_frames_generation": int(
                generation_unmatched
            ),
            "task_unmatched_instance_frames_audit_gap": int(
                audit_gap_unmatched
            ),
            "task_matched_complete_frames": int(
                sum(
                    row["primary_bucket"] == MATCHED_COMPLETE
                    for row in frame_219
                )
            ),
            "task_matched_complete_positive_headroom_frames": int(
                sum(
                    row["primary_bucket"] == MATCHED_COMPLETE
                    and row["frame_positive_headroom"] > 0.0
                    for row in frame_219
                )
            ),
            "task_matched_complete_positive_headroom_delta_sum": float(
                sum(
                    row["frame_positive_headroom"]
                    for row in frame_219
                    if row["primary_bucket"] == MATCHED_COMPLETE
                )
            ),
            "coverage_bucket_effect_of_missing_mask_frames": int(
                missing_event_unmatched_instance_frames
            ),
        }

    return {
        "task_summary": task_summary,
        "gap_rows": gap_rows,
        "present_frame_rows": present_frame_rows,
        "task219_detail": task219_detail,
    }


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


def make_representative(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    row = min(
        rows,
        key=lambda item: (
            float(item["best_iou"]),
            -float(item["gt_area_fraction"]),
            int(item["task"]),
            int(item["frame_position"]),
            int(item["slot"]),
        ),
    )
    keys = (
        "task",
        "video",
        "expression",
        "fold",
        "frame_position",
        "slot",
        "anno_id",
        "bucket",
        "first_present_frame",
        "last_present_frame",
        "instance_first_unmatched_frame",
        "instance_last_unmatched_frame",
        "gt_area_pixels",
        "gt_area_fraction",
        "best_iou",
        "previously_matched_before_frame",
        "candidate_record_count",
        "candidate_nonempty_count",
    )
    return {key: row[key] for key in keys}


def summarize_bucket(
    label: str,
    gap_rows: list[dict[str, Any]],
    frame_rows: list[dict[str, Any]],
    total_gt_instance_frames: int,
    total_unmatched_instance_frames: int,
    total_gt_present_frames: int,
    total_positive_headroom: float,
) -> dict[str, Any]:
    rows = [
        row for row in gap_rows if row["bucket"] == label
    ]
    primary_frames = [
        row for row in frame_rows
        if row["primary_bucket"] == label
    ]
    positive_primary_frames = [
        row for row in primary_frames
        if float(row["frame_positive_headroom"]) > 0.0
    ]
    headroom_sum = float(
        sum(float(row["frame_positive_headroom"]) for row in primary_frames)
    )
    instances = {
        (int(row["task"]), int(row["slot"]), str(row["anno_id"]))
        for row in rows
    }
    tasks = {int(row["task"]) for row in rows}
    videos = {str(row["video"]) for row in rows}
    areas = [float(row["gt_area_fraction"]) for row in rows]
    best_ious = [float(row["best_iou"]) for row in rows]
    frame_positions = [
        float(row["frame_position"]) for row in rows
    ]
    first_present_values = [
        float(row["first_present_frame"]) for row in rows
    ]
    unmatched_count = len(rows)
    is_gap_bucket = label in GENERATION_PRIORITY or (
        label == AUDIT_GAP_BUCKET
    )
    return {
        "bucket": label,
        "priority": GENERATION_PRIORITY.get(label),
        "is_generation_quality_bucket": label in GENERATION_PRIORITY,
        "is_audit_coverage_gap_bucket": label == AUDIT_GAP_BUCKET,
        "is_matched_complete_bucket": label == MATCHED_COMPLETE,
        "total_gt_instance_frames_denominator": int(
            total_gt_instance_frames
        ),
        "unmatched_instance_frames": int(unmatched_count),
        "share_of_total_gt_instance_frames": (
            float(unmatched_count / total_gt_instance_frames)
            if total_gt_instance_frames
            else None
        ),
        "share_of_unmatched_instance_frames": (
            float(unmatched_count / total_unmatched_instance_frames)
            if total_unmatched_instance_frames
            else None
        ),
        "gt_instances_involved": int(len(instances)),
        "tasks_involved": int(len(tasks)),
        "videos_involved": int(len(videos)),
        "affected_task_rate": (
            float(len(tasks) / EXPECTED_TASK_COUNT)
            if is_gap_bucket
            else None
        ),
        "gt_area_fraction_p10": quantile_or_none(areas, 0.1),
        "gt_area_fraction_p50": quantile_or_none(areas, 0.5),
        "gt_area_fraction_p90": quantile_or_none(areas, 0.9),
        "gt_area_fraction_mean": mean_or_none(areas),
        "best_iou_p10": quantile_or_none(best_ious, 0.1),
        "best_iou_p50": quantile_or_none(best_ious, 0.5),
        "best_iou_p90": quantile_or_none(best_ious, 0.9),
        "best_iou_mean": mean_or_none(best_ious),
        "first_present_frame_min": (
            int(min(first_present_values))
            if first_present_values
            else None
        ),
        "first_present_frame_p50": quantile_or_none(
            first_present_values, 0.5
        ),
        "first_present_frame_max": (
            int(max(first_present_values))
            if first_present_values
            else None
        ),
        "unmatched_frame_position_min": (
            int(min(frame_positions)) if frame_positions else None
        ),
        "unmatched_frame_position_p50": quantile_or_none(
            frame_positions, 0.5
        ),
        "unmatched_frame_position_max": (
            int(max(frame_positions)) if frame_positions else None
        ),
        "representative_failure": make_representative(rows),
        "primary_frame_count": int(len(primary_frames)),
        "primary_frame_share_of_gt_present_frames": (
            float(len(primary_frames) / total_gt_present_frames)
            if total_gt_present_frames
            else None
        ),
        "primary_positive_headroom_frame_count": int(
            len(positive_primary_frames)
        ),
        "primary_positive_headroom_frame_share": (
            float(
                len(positive_primary_frames) / len(primary_frames)
            )
            if primary_frames
            else None
        ),
        "primary_positive_headroom_delta_sum": float(headroom_sum),
        "primary_positive_headroom_micro_contribution_over_all_gt_present_frames": (
            float(headroom_sum / total_gt_present_frames)
            if total_gt_present_frames
            else None
        ),
        "share_of_total_positive_headroom": (
            float(headroom_sum / total_positive_headroom)
            if total_positive_headroom > 0.0
            else None
        ),
    }


def summarize_fold(
    fold: int,
    task_rows: list[dict[str, Any]],
    gap_rows: list[dict[str, Any]],
    frame_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    fold_tasks = [
        row for row in task_rows if int(row["fold"]) == fold
    ]
    fold_gaps = [
        row for row in gap_rows if int(row["fold"]) == fold
    ]
    fold_frames = [
        row for row in frame_rows if int(row["fold"]) == fold
    ]
    total_gt_if = int(
        sum(row["total_gt_instance_frames"] for row in fold_tasks)
    )
    total_gt_present = int(
        sum(row["gt_present_frames"] for row in fold_tasks)
    )
    total_headroom = float(
        sum(
            float(row["frame_positive_headroom"])
            for row in fold_frames
        )
    )
    total_unmatched = int(len(fold_gaps))
    buckets: dict[str, Any] = {}
    for label in ALL_REPORT_BUCKETS:
        summary = summarize_bucket(
            label,
            fold_gaps,
            fold_frames,
            total_gt_if,
            total_unmatched,
            total_gt_present,
            total_headroom,
        )
        buckets[label] = {
            key: summary[key]
            for key in (
                "unmatched_instance_frames",
                "share_of_total_gt_instance_frames",
                "share_of_unmatched_instance_frames",
                "gt_instances_involved",
                "tasks_involved",
                "primary_frame_count",
                "primary_positive_headroom_frame_count",
                "primary_positive_headroom_delta_sum",
                "share_of_total_positive_headroom",
            )
        }
    return {
        "fold": fold,
        "tasks": len(fold_tasks),
        "gt_present_frames": total_gt_present,
        "total_gt_instance_frames": total_gt_if,
        "matched_instance_frames": int(
            sum(row["matched_instance_frames"] for row in fold_tasks)
        ),
        "unmatched_instance_frames": total_unmatched,
        "audit_gap_unmatched_instance_frames": int(
            sum(
                row["audit_gap_unmatched_instance_frames"]
                for row in fold_tasks
            )
        ),
        "total_positive_headroom_delta_sum": total_headroom,
        "buckets": buckets,
    }


def build_video_clusters(
    task_rows: list[dict[str, Any]],
    gap_rows: list[dict[str, Any]],
    frame_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    clusters: dict[str, dict[str, Any]] = {}

    def cluster(video: str) -> dict[str, Any]:
        if video not in clusters:
            clusters[video] = {
                "video": video,
                "tasks": set(),
                "gt_instance_frames": 0,
                "gt_present_frames": 0,
                "total_positive_headroom": 0.0,
                "labels": {
                    label: {
                        "gap_frames": 0,
                        "affected_tasks": set(),
                        "instances": set(),
                        "primary_frames": 0,
                        "positive_headroom_frames": 0,
                        "positive_headroom_sum": 0.0,
                    }
                    for label in ALL_REPORT_BUCKETS
                },
            }
        return clusters[video]

    for row in task_rows:
        item = cluster(str(row["video"]))
        item["tasks"].add(int(row["task"]))
        item["gt_instance_frames"] += int(
            row["total_gt_instance_frames"]
        )
        item["gt_present_frames"] += int(row["gt_present_frames"])
    for row in gap_rows:
        item = cluster(str(row["video"]))
        label = item["labels"][str(row["bucket"])]
        label["gap_frames"] += 1
        label["affected_tasks"].add(int(row["task"]))
        label["instances"].add(
            (
                int(row["task"]),
                int(row["slot"]),
                str(row["anno_id"]),
            )
        )
    for row in frame_rows:
        item = cluster(str(row["video"]))
        label = item["labels"][str(row["primary_bucket"])]
        label["primary_frames"] += 1
        headroom = float(row["frame_positive_headroom"])
        item["total_positive_headroom"] += headroom
        if headroom > 0.0:
            label["positive_headroom_frames"] += 1
            label["positive_headroom_sum"] += headroom
    return [clusters[video] for video in sorted(clusters)]


def video_cluster_bootstrap(
    clusters: list[dict[str, Any]],
    draws: int,
    seed: int,
) -> dict[str, Any]:
    labels = ALL_REPORT_BUCKETS
    bucket_metrics: dict[str, dict[str, list[float]]] = {
        label: defaultdict(list) for label in labels
    }
    total_unmatched_share_values: list[float] = []
    total_headroom_values: list[float] = []
    rng = np.random.default_rng(seed)
    n_clusters = len(clusters)
    if not n_clusters:
        return {}
    for _ in range(draws):
        chosen = rng.integers(0, n_clusters, size=n_clusters)
        sampled = [clusters[index] for index in chosen.tolist()]
        total_tasks = sum(len(item["tasks"]) for item in sampled)
        total_gt_if = sum(
            int(item["gt_instance_frames"]) for item in sampled
        )
        total_gt_present = sum(
            int(item["gt_present_frames"]) for item in sampled
        )
        total_headroom = sum(
            float(item["total_positive_headroom"])
            for item in sampled
        )
        total_headroom_values.append(total_headroom)
        total_unmatched = sum(
            int(item["labels"][label]["gap_frames"])
            for item in sampled
            for label in labels
        )
        total_unmatched_share_values.append(
            float(total_unmatched / total_gt_if)
            if total_gt_if
            else 0.0
        )
        for label in labels:
            gap_frames = sum(
                int(item["labels"][label]["gap_frames"])
                for item in sampled
            )
            affected_tasks = sum(
                len(item["labels"][label]["affected_tasks"])
                for item in sampled
            )
            instances = sum(
                len(item["labels"][label]["instances"])
                for item in sampled
            )
            primary_frames = sum(
                int(item["labels"][label]["primary_frames"])
                for item in sampled
            )
            positive_frames = sum(
                int(
                    item["labels"][label][
                        "positive_headroom_frames"
                    ]
                )
                for item in sampled
            )
            headroom = sum(
                float(
                    item["labels"][label]["positive_headroom_sum"]
                )
                for item in sampled
            )
            bucket_metrics[label][
                "unmatched_instance_frames_sum"
            ].append(float(gap_frames))
            bucket_metrics[label][
                "unmatched_share_total_gt_instance_frames"
            ].append(
                float(gap_frames / total_gt_if)
                if total_gt_if
                else 0.0
            )
            bucket_metrics[label]["affected_task_rate"].append(
                float(affected_tasks / total_tasks)
                if total_tasks
                else 0.0
            )
            bucket_metrics[label][
                "unique_instances_per_task"
            ].append(
                float(instances / total_tasks)
                if total_tasks
                else 0.0
            )
            bucket_metrics[label][
                "primary_frame_share"
            ].append(
                float(primary_frames / total_gt_present)
                if total_gt_present
                else 0.0
            )
            bucket_metrics[label][
                "primary_positive_headroom_frame_rate"
            ].append(
                float(positive_frames / primary_frames)
                if primary_frames
                else 0.0
            )
            bucket_metrics[label][
                "primary_positive_headroom_sum"
            ].append(float(headroom))
            bucket_metrics[label][
                "primary_positive_headroom_share"
            ].append(
                float(headroom / total_headroom)
                if total_headroom > 0.0
                else 0.0
            )

    def ci(values: list[float]) -> list[float]:
        array = np.asarray(values, dtype=np.float64)
        return [
            float(np.quantile(array, 0.025)),
            float(np.quantile(array, 0.975)),
        ]

    return {
        "video_clusters": n_clusters,
        "draws": draws,
        "seed": seed,
        "overall": {
            "total_unmatched_share_of_gt_instance_frames_ci95": ci(
                total_unmatched_share_values
            ),
            "total_positive_headroom_delta_sum_ci95": ci(
                total_headroom_values
            ),
        },
        "by_bucket": {
            label: {
                metric: ci(values)
                for metric, values in metrics.items()
            }
            for label, metrics in bucket_metrics.items()
        },
    }


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    field: (
                        json.dumps(row.get(field), ensure_ascii=True)
                        if isinstance(row.get(field), (dict, list))
                        else row.get(field)
                    )
                    for field in fieldnames
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--track-dir", type=Path, default=DEFAULT_TRACK_DIR
    )
    parser.add_argument(
        "--audit-dir", type=Path, default=DEFAULT_AUDIT_DIR
    )
    parser.add_argument(
        "--old-pool-csv", type=Path, default=DEFAULT_OLD_POOL_CSV
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR
    )
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--bootstrap-draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("workers must be >= 1")
    if args.bootstrap_draws < 1:
        raise ValueError("bootstrap-draws must be >= 1")
    if args.output_dir.resolve() in {
        args.track_dir.resolve(),
        args.audit_dir.resolve(),
    }:
        raise ValueError("output-dir must differ from input directories")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tasks = json.loads(TASKS.read_text())
    meta = json.loads(META.read_text())["videos"]
    mask_dict = json.loads(MASK_DICT.read_text())
    task_indices = [
        index
        for index, task in enumerate(tasks)
        if int(task.get("fold", -1)) in FOLDS
    ]
    if len(task_indices) != EXPECTED_TASK_COUNT:
        raise ValueError(
            (
                "fixed manifest mismatch",
                len(task_indices),
                EXPECTED_TASK_COUNT,
            )
        )

    audit_frame_path = args.audit_dir / "per_frame.csv"
    audit_task_path = args.audit_dir / "per_task.jsonl"
    audit_frames_by_task: dict[int, dict[int, dict[str, Any]]] = {
        task_index: {} for task_index in task_indices
    }
    audit_frame_rows: list[dict[str, Any]] = []
    with audit_frame_path.open() as handle:
        reader = csv.DictReader(handle)
        required_frame_fields = {
            "task",
            "position",
            "gt_present",
            "gt_instance_count",
            "candidate_record_count",
            "candidate_nonempty_count",
            "set_tp",
            "p1_jf_gt_present",
            "new_pool_oracle_abs_no_empty",
        }
        missing = required_frame_fields.difference(
            reader.fieldnames or []
        )
        if missing:
            raise ValueError(
                ("audit per_frame missing fields", sorted(missing))
            )
        for row in reader:
            task_index = int(row["task"])
            position = int(row["position"])
            parsed = {
                "task": task_index,
                "position": position,
                "gt_present": parse_bool(row["gt_present"]),
                "gt_instance_count": int(row["gt_instance_count"]),
                "candidate_record_count": int(
                    row["candidate_record_count"]
                ),
                "candidate_nonempty_count": int(
                    row["candidate_nonempty_count"]
                ),
                "set_tp": int(row["set_tp"]),
                "p1_jf_gt_present": float(
                    row["p1_jf_gt_present"]
                ),
                "new_pool_oracle_abs_no_empty": float(
                    row["new_pool_oracle_abs_no_empty"]
                ),
                "old_pool_oracle_abs_gt_present": float(
                    row["old_pool_oracle_abs_gt_present"]
                ),
            }
            if task_index not in audit_frames_by_task:
                raise ValueError(
                    ("unexpected audit task", task_index)
                )
            if position in audit_frames_by_task[task_index]:
                raise ValueError(
                    ("duplicate audit frame", task_index, position)
                )
            audit_frames_by_task[task_index][position] = parsed
            audit_frame_rows.append(parsed)

    audit_task_by_index: dict[int, dict[str, Any]] = {}
    with audit_task_path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            task_index = int(row["task"])
            audit_task_by_index[task_index] = row
    if sorted(audit_task_by_index) != sorted(task_indices):
        raise ValueError("audit per_task does not match fixed manifest")
    for task_index in task_indices:
        if sorted(audit_frames_by_task[task_index]) != list(
            range(int(tasks[task_index]["frames"]))
        ):
            raise ValueError(
                (task_index, "audit per_frame frame positions mismatch")
            )

    old_pool_lookup: dict[tuple[int, int], dict[str, Any]] = {}
    with args.old_pool_csv.open() as handle:
        reader = csv.DictReader(handle)
        required_old_fields = {
            "task",
            "position",
            "present",
            "p1",
            "pool_oracle",
        }
        missing = required_old_fields.difference(
            reader.fieldnames or []
        )
        if missing:
            raise ValueError(
                ("old pool CSV missing fields", sorted(missing))
            )
        for row in reader:
            old_pool_lookup[
                (int(row["task"]), int(row["position"]))
            ] = row

    old_pool_key_missing = 0
    old_pool_present_mismatch = 0
    old_pool_present_unknown = 0
    old_pool_max_abs_delta = 0.0
    old_pool_delta_gt_tol = 0
    for row in audit_frame_rows:
        key = (int(row["task"]), int(row["position"]))
        old = old_pool_lookup.get(key)
        if old is None:
            old_pool_key_missing += 1
            continue
        old_present_raw = str(old["present"]).strip()
        if old_present_raw == "-1":
            old_pool_present_unknown += 1
        else:
            old_present = parse_bool(old_present_raw)
            if old_present != bool(row["gt_present"]):
                old_pool_present_mismatch += 1
        # The frozen CSV stores full-frame p1/pool scores. Its conditional
        # GT-present target is only directly comparable on GT-present rows.
        if bool(row["gt_present"]):
            reconstructed = float(old["p1"]) + float(
                old["pool_oracle"]
            )
            target = float(
                row["old_pool_oracle_abs_gt_present"]
            )
            delta = abs(reconstructed - target)
            old_pool_max_abs_delta = max(
                old_pool_max_abs_delta, delta
            )
            if delta > 1e-4:
                old_pool_delta_gt_tol += 1

    G.update(
        {
            "tasks": tasks,
            "meta": meta,
            "mask_dict": mask_dict,
            "audit_frames_by_task": audit_frames_by_task,
            "audit_task_by_index": audit_task_by_index,
            "track_dir": args.track_dir,
        }
    )
    payload = dict(G)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(payload,),
    ) as pool:
        worker_results = []
        for done, result in enumerate(
            pool.map(diagnose_task, task_indices), 1
        ):
            worker_results.append(result)
            if done % 25 == 0 or done == len(task_indices):
                print(
                    json.dumps(
                        {
                            "stage": "diagnose_point_track",
                            "tasks_done": done,
                            "tasks_total": len(task_indices),
                        }
                    ),
                    flush=True,
                )

    task_rows = [
        result["task_summary"] for result in worker_results
    ]
    gap_rows = [
        row
        for result in worker_results
        for row in result["gap_rows"]
    ]
    frame_rows = [
        row
        for result in worker_results
        for row in result["present_frame_rows"]
    ]
    task219_details = [
        result["task219_detail"]
        for result in worker_results
        if result["task219_detail"] is not None
    ]
    if len(task219_details) != 1:
        raise ValueError("task219 detail missing or duplicated")
    task219_detail = task219_details[0]

    total_tasks = len(task_rows)
    total_frames = int(sum(row["frames"] for row in task_rows))
    total_gt_present_frames = int(
        sum(row["gt_present_frames"] for row in task_rows)
    )
    total_gt_empty_frames = int(
        sum(row["gt_empty_frames"] for row in task_rows)
    )
    total_gt_instance_frames = int(
        sum(
            row["total_gt_instance_frames"]
            for row in task_rows
        )
    )
    matched_instance_frames = int(
        sum(row["matched_instance_frames"] for row in task_rows)
    )
    generation_unmatched = int(
        sum(
            row["generation_unmatched_instance_frames"]
            for row in task_rows
        )
    )
    audit_gap_unmatched = int(
        sum(
            row["audit_gap_unmatched_instance_frames"]
            for row in task_rows
        )
    )
    if matched_instance_frames + generation_unmatched + audit_gap_unmatched != total_gt_instance_frames:
        raise ValueError("instance-frame accounting does not reconcile")
    if len(gap_rows) != generation_unmatched + audit_gap_unmatched:
        raise ValueError("gap row count does not reconcile")
    if len(frame_rows) != total_gt_present_frames:
        raise ValueError("GT-present frame row count mismatch")

    total_positive_headroom = float(
        sum(
            float(row["frame_positive_headroom"])
            for row in frame_rows
        )
    )
    bucket_summaries = {
        label: summarize_bucket(
            label,
            gap_rows,
            frame_rows,
            total_gt_instance_frames,
            len(gap_rows),
            total_gt_present_frames,
            total_positive_headroom,
        )
        for label in ALL_REPORT_BUCKETS
    }

    primary_category_counts = Counter(
        str(row["primary_bucket"]) for row in frame_rows
    )
    if sum(primary_category_counts.values()) != total_gt_present_frames:
        raise ValueError("primary frame category accounting mismatch")
    for label in ALL_REPORT_BUCKETS:
        if primary_category_counts.get(label, 0) != bucket_summaries[
            label
        ]["primary_frame_count"]:
            raise ValueError((label, "primary frame count mismatch"))

    headroom_share_sum = sum(
        float(
            bucket_summaries[label][
                "share_of_total_positive_headroom"
            ]
            or 0.0
        )
        for label in ALL_REPORT_BUCKETS
    )
    if total_positive_headroom > 0.0 and abs(
        headroom_share_sum - 1.0
    ) > 1e-8:
        raise ValueError("headroom shares do not sum to one")

    by_fold = [
        summarize_fold(fold, task_rows, gap_rows, frame_rows)
        for fold in FOLDS
    ]

    clusters = build_video_clusters(
        task_rows, gap_rows, frame_rows
    )
    bootstrap = video_cluster_bootstrap(
        clusters,
        args.bootstrap_draws,
        args.seed,
    )
    for label in ALL_REPORT_BUCKETS:
        bucket_summaries[label]["video_bootstrap_ci95"] = (
            bootstrap["by_bucket"][label]
        )

    missing_event_mapping_mismatches = [
        {
            "task": row["task"],
            "reported_missing_mask_frame_events": row[
                "reported_missing_mask_frame_events"
            ],
            "zero_record_frame_count": row[
                "zero_record_frame_count"
            ],
        }
        for row in task_rows
        if not row["exact_missing_event_frame_mapping"]
        and row["reported_missing_mask_frame_events"] > 0
    ]
    audit_gap_summary = {
        "tasks_with_reported_missing_mask_frame_events": int(
            sum(
                row["reported_missing_mask_frame_events"] > 0
                for row in task_rows
            )
        ),
        "reported_missing_mask_frame_events_total": int(
            sum(
                row["reported_missing_mask_frame_events"]
                for row in task_rows
            )
        ),
        "tasks_with_exact_zero_record_frame_mapping": int(
            sum(
                row["reported_missing_mask_frame_events"] > 0
                and row["exact_missing_event_frame_mapping"]
                for row in task_rows
            )
        ),
        "tasks_with_reported_events_but_mapping_mismatch": (
            missing_event_mapping_mismatches
        ),
        "inferred_missing_event_gt_present_frames": int(
            sum(
                row["inferred_missing_event_gt_present_frames"]
                for row in task_rows
            )
        ),
        "inferred_missing_event_gt_empty_frames": int(
            sum(
                row["inferred_missing_event_gt_empty_frames"]
                for row in task_rows
            )
        ),
        "inferred_missing_event_gt_instance_frames": int(
            sum(
                row["inferred_missing_event_gt_instance_frames"]
                for row in task_rows
            )
        ),
        "inferred_missing_event_unmatched_instance_frames": int(
            sum(
                row["inferred_missing_event_unmatched_instance_frames"]
                for row in task_rows
            )
        ),
        "audit_gap_unmatched_instance_frames": int(
            audit_gap_unmatched
        ),
        "audit_gap_excluded_from_generation_quality_buckets": True,
        "frame_mapping_method": (
            "Inferred as zero-record frames only when the per-task "
            "reported missing-mask-frame event count exactly equals "
            "the number of frames with zero saved track records; "
            "otherwise no frame is promoted to audit_gap."
        ),
    }

    # Keep the detailed failure reconstruction records as JSONL.
    gap_rows_sorted = sorted(
        gap_rows,
        key=lambda row: (
            int(row["task"]),
            int(row["frame_position"]),
            (
                GENERATION_PRIORITY[row["bucket"]]
                if row["bucket"] in GENERATION_PRIORITY
                else 0
            ),
            int(row["slot"]),
        ),
    )
    bucket_rows_path = args.output_dir / "bucket_rows.jsonl"
    with bucket_rows_path.open("w") as handle:
        for row in gap_rows_sorted:
            handle.write(
                json.dumps(
                    sanitize_json(row),
                    ensure_ascii=True,
                    allow_nan=False,
                )
                + "\n"
            )

    csv_rows = []
    for label in ALL_REPORT_BUCKETS:
        summary = bucket_summaries[label]
        csv_rows.append(
            {
                key: summary.get(key)
                for key in (
                    "bucket",
                    "priority",
                    "is_generation_quality_bucket",
                    "is_audit_coverage_gap_bucket",
                    "is_matched_complete_bucket",
                    "unmatched_instance_frames",
                    "share_of_total_gt_instance_frames",
                    "share_of_unmatched_instance_frames",
                    "gt_instances_involved",
                    "tasks_involved",
                    "videos_involved",
                    "affected_task_rate",
                    "gt_area_fraction_p50",
                    "gt_area_fraction_p90",
                    "best_iou_p50",
                    "best_iou_p90",
                    "primary_frame_count",
                    "primary_positive_headroom_frame_count",
                    "primary_positive_headroom_delta_sum",
                    "share_of_total_positive_headroom",
                )
            }
        )
    bucket_summary_csv = args.output_dir / "bucket_summary.csv"
    write_csv(
        bucket_summary_csv,
        list(csv_rows[0].keys()),
        csv_rows,
    )

    fold_csv_rows = []
    for fold_summary in by_fold:
        for label in ALL_REPORT_BUCKETS:
            row = fold_summary["buckets"][label]
            fold_csv_rows.append(
                {
                    "fold": fold_summary["fold"],
                    "tasks": fold_summary["tasks"],
                    "total_gt_instance_frames": fold_summary[
                        "total_gt_instance_frames"
                    ],
                    "bucket": label,
                    **row,
                    "fold_total_positive_headroom_delta_sum": (
                        fold_summary[
                            "total_positive_headroom_delta_sum"
                        ]
                    ),
                }
            )
    bucket_by_fold_csv = args.output_dir / "bucket_by_fold.csv"
    write_csv(
        bucket_by_fold_csv,
        list(fold_csv_rows[0].keys()),
        fold_csv_rows,
    )

    npz_hashes = sorted(
        (
            int(task_index),
            str(
                audit_task_by_index[task_index]["integrity"][
                    "file_sha256"
                ]
            ),
        )
        for task_index in task_indices
        if audit_task_by_index[task_index]
        .get("integrity", {})
        .get("file_sha256")
    )
    npz_manifest_digest = (
        hashlib.sha256(
            "\n".join(
                f"{task}:{digest}"
                for task, digest in npz_hashes
            ).encode("utf-8")
        ).hexdigest()
        if npz_hashes
        else None
    )

    expression_macro_new_delta_values = []
    for task_index in task_indices:
        metrics = audit_task_by_index[task_index].get(
            "jf_metrics_gt_present", {}
        )
        if (
            metrics.get("new_pool_oracle_abs_no_empty") is not None
            and metrics.get("p1_exact96_jf") is not None
        ):
            expression_macro_new_delta_values.append(
                float(
                    metrics["new_pool_oracle_abs_no_empty"]
                    - metrics["p1_exact96_jf"]
                )
            )

    bucket_definitions = [
        {
            "priority": priority,
            "name": name,
            "definition": definition,
        }
        for (name, priority), definition in zip(
            GENERATION_BUCKETS,
            (
                (
                    "first_present_frame > 0 and "
                    "gt_area_fraction < 0.01"
                ),
                (
                    "first_present_frame > 0 and "
                    "gt_area_fraction >= 0.01"
                ),
                (
                    "first_present_frame == 0, previously one-to-one "
                    "matched == False, and gt_area_fraction < 0.01"
                ),
                (
                    "first_present_frame == 0, previously one-to-one "
                    "matched == False, and gt_area_fraction >= 0.01"
                ),
                (
                    "first_present_frame == 0, previously one-to-one "
                    "matched == True, and gt_area_fraction < 0.01"
                ),
                (
                    "first_present_frame == 0, previously one-to-one "
                    "matched == True, and gt_area_fraction >= 0.01"
                ),
            ),
        )
    ]
    matched_complete_summary = bucket_summaries[
        MATCHED_COMPLETE
    ]
    complete_coverage_headroom = {
        "matched_complete_frames": matched_complete_summary[
            "primary_frame_count"
        ],
        "matched_complete_positive_headroom_frames": (
            matched_complete_summary[
                "primary_positive_headroom_frame_count"
            ]
        ),
        "matched_complete_positive_headroom_delta_sum": (
            matched_complete_summary[
                "primary_positive_headroom_delta_sum"
            ]
        ),
        "matched_complete_share_of_total_positive_headroom": (
            matched_complete_summary[
                "share_of_total_positive_headroom"
            ]
        ),
        "matched_complete_positive_headroom_frame_share": (
            matched_complete_summary[
                "primary_positive_headroom_frame_share"
            ]
        ),
        "definition": (
            "Every GT instance in the frame is one-to-one matched at "
            "IoU>=0.5, but frame-level new_pool_oracle_abs_no_empty "
            "exceeds P1 exact96 J&F."
        ),
    }

    report = {
        "protocol": {
            "name": "diagnose_point_track_gate0_failures_v1",
            "fixed_task_manifest_count": EXPECTED_TASK_COUNT,
            "folds": list(FOLDS),
            "match_iou_threshold": MATCH_IOU_THRESHOLD,
            "small_gt_area_fraction_threshold": (
                SMALL_AREA_FRACTION
            ),
            "area_definition": (
                "nonempty GT instance pixels divided by 96*96 after "
                "nearest-neighbor resize"
            ),
            "unit": "GT instance-frame",
            "matching": (
                "maximum-cardinality one-to-one matching via "
                "scipy.optimize.linear_sum_assignment at IoU>=0.5; "
                "tiny IoU tie-break"
            ),
            "generation_bucket_priority": bucket_definitions,
            "audit_gap_is_separate_from_generation_quality": True,
            "matched_complete_is_separate": True,
            "gt_empty_is_separate": True,
            "frame_primary_headroom_aggregation": (
                "Each GT-present frame is assigned to the highest-"
                "priority unmatched instance bucket (audit gap before "
                "generation), or matched_complete when every instance "
                "is matched. Positive headroom is max(0, "
                "new_pool_oracle_abs_no_empty - p1_jf_gt_present)."
            ),
        },
        "artifacts": {
            "track_dir": str(args.track_dir),
            "audit_dir": str(args.audit_dir),
            "old_pool_csv": str(args.old_pool_csv),
            "output_dir": str(args.output_dir),
            "tasks_sha256": file_sha256(TASKS),
            "meta_sha256": file_sha256(META),
            "mask_dict_sha256": file_sha256(MASK_DICT),
            "audit_per_frame_sha256": file_sha256(
                audit_frame_path
            ),
            "audit_per_task_sha256": file_sha256(
                audit_task_path
            ),
            "old_pool_csv_sha256": file_sha256(
                args.old_pool_csv
            ),
            "npz_sorted_hash_manifest_sha256": (
                npz_manifest_digest
            ),
            "script_sha256": file_sha256(Path(__file__)),
            "bucket_rows_jsonl": str(bucket_rows_path),
            "bucket_summary_csv": str(bucket_summary_csv),
            "bucket_by_fold_csv": str(bucket_by_fold_csv),
        },
        "input_validation": {
            "tasks": total_tasks,
            "unique_videos": len(
                {row["video"] for row in task_rows}
            ),
            "frames": total_frames,
            "gt_present_frames": total_gt_present_frames,
            "gt_empty_frames": total_gt_empty_frames,
            "old_pool_rows": len(old_pool_lookup),
            "old_pool_key_missing": int(old_pool_key_missing),
            "old_pool_present_mismatch": int(
                old_pool_present_mismatch
            ),
            "old_pool_present_unknown_minus1": int(
                old_pool_present_unknown
            ),
            "old_pool_max_abs_reconstructed_oracle_delta": float(
                old_pool_max_abs_delta
            ),
            "old_pool_delta_gt_1e_4_rows": int(
                old_pool_delta_gt_tol
            ),
            "audit_v2_per_frame_rows": len(audit_frame_rows),
            "audit_v2_set_tp_reconciled_all_frames": True,
        },
        "coverage_accounting": {
            "total_gt_instance_frames": int(
                total_gt_instance_frames
            ),
            "matched_instance_frames": int(
                matched_instance_frames
            ),
            "matched_share": float(
                matched_instance_frames / total_gt_instance_frames
            ),
            "generation_unmatched_instance_frames": int(
                generation_unmatched
            ),
            "generation_unmatched_share": float(
                generation_unmatched / total_gt_instance_frames
            ),
            "audit_gap_unmatched_instance_frames": int(
                audit_gap_unmatched
            ),
            "audit_gap_unmatched_share": float(
                audit_gap_unmatched / total_gt_instance_frames
            ),
            "all_unmatched_instance_frames": int(len(gap_rows)),
            "all_unmatched_share": float(
                len(gap_rows) / total_gt_instance_frames
            ),
        },
        "bucket_summary": bucket_summaries,
        "frame_primary_headroom": {
            "total_gt_present_frames": int(
                total_gt_present_frames
            ),
            "total_positive_headroom_delta_sum_frames": float(
                total_positive_headroom
            ),
            "frame_micro_positive_headroom_jf": (
                float(
                    total_positive_headroom
                    / total_gt_present_frames
                )
                if total_gt_present_frames
                else None
            ),
            "audit_v2_expression_macro_new_pool_delta_context": (
                mean_or_none(expression_macro_new_delta_values)
            ),
            "by_bucket": {
                label: {
                    "primary_frame_count": bucket_summaries[label][
                        "primary_frame_count"
                    ],
                    "primary_frame_share": bucket_summaries[label][
                        "primary_frame_share_of_gt_present_frames"
                    ],
                    "positive_headroom_frames": bucket_summaries[
                        label
                    ]["primary_positive_headroom_frame_count"],
                    "positive_headroom_delta_sum": bucket_summaries[
                        label
                    ]["primary_positive_headroom_delta_sum"],
                    "share_of_total_positive_headroom": (
                        bucket_summaries[label][
                            "share_of_total_positive_headroom"
                        ]
                    ),
                }
                for label in ALL_REPORT_BUCKETS
            },
            "complete_coverage_but_positive_headroom": (
                complete_coverage_headroom
            ),
        },
        "by_fold": by_fold,
        "video_cluster_bootstrap": bootstrap,
        "audit_missing_mask_frame_gap": audit_gap_summary,
        "task219_missing_mask_frame_audit": task219_detail,
        "limitations": [
            (
                "The extraction audit stores only the count of "
                "missing-mask-frame events, not their frame indices. "
                "Frames are identified as inferred events only when the "
                "reported event count exactly equals the zero-record "
                "frame count; task219 satisfies this exact mapping."
            ),
            (
                "Area uses the 96x96 nearest-resampled GT mask; the "
                "1% threshold is fraction < 0.01, which includes "
                "92 pixels because 92/9216 < 0.01."
            ),
            (
                "Post-match-drift buckets apply only to frame-0-origin "
                "instances because late-birth buckets have higher "
                "pre-registered priority."
            ),
            (
                "Frame-level headroom is the sum of per-frame J&F "
                "point deltas, not the expression-macro score "
                "difference; the latter is included only as context."
            ),
            (
                "Frame headroom is assigned to the highest-priority "
                "unmatched bucket, so multi-instance attribution is "
                "descriptive and not causal. matched_complete frames "
                "contain most positive headroom; missing-candidate "
                "buckets explain the coverage gap, not total J&F gap."
            ),
            (
                "Representative failures are deterministically the "
                "lowest best-IoU row, then largest GT area, then "
                "earliest task/frame; they are not selected randomly."
            ),
            (
                "Candidate masks are full per-frame pure AMG+grid "
                "outputs, not a deployable selector; this is a "
                "diagnostic accounting of Gate 0 failure buckets."
            ),
            (
                "Overlapping or duplicate GT instance masks can create "
                "matching tie ambiguity; the maximum-cardinality "
                "assignment uses IoU only as a tiny tie-breaker."
            ),
        ],
    }
    report = sanitize_json(report)
    report_path = args.output_dir / "report.json"
    report_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "stage": "done",
                "report": str(report_path),
                "total_gt_instance_frames": total_gt_instance_frames,
                "matched_share": (
                    matched_instance_frames
                    / total_gt_instance_frames
                ),
                "generation_unmatched_share": (
                    generation_unmatched
                    / total_gt_instance_frames
                ),
                "audit_gap_unmatched_share": (
                    audit_gap_unmatched
                    / total_gt_instance_frames
                ),
                "task219_coverage_bucket_effect": task219_detail[
                    "coverage_bucket_effect_of_missing_mask_frames"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
