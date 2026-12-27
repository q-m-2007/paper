#!/usr/bin/env python3
"""Strict full-denominator Gate 0 audit for SAM3 point-track extraction."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import io
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco_mask


cv2.setNumThreads(1)
DOC = Path("/mnt/data0/qiaomai/Documents")
ROOT = DOC / "reports/upstream_candidate_recovery_v1"
DEFAULT_TRACK_DIR = (
    ROOT / "point_track_gate0_k8_folds1to4_v1"
)
DEFAULT_OUTPUT = (
    ROOT / "point_track_gate0_k8_full_audit_v1"
)
TASKS = DOC / "reports/p1_rgle_v11/out/d17_baseline/tasks.json"
FROZEN = (
    DOC
    / "reports/p2_identity_metric_v1/k8_always_train529_v1/tasks/"
    "cache249_plus_extra200_plus_v3"
)
META = DOC / "data/MeViS_v1/train/meta_expressions.json"
MASK_DICT = DOC / "data/MeViS_v1/train/mask_dict.json"
OLD_AUDIT = (
    ROOT
    / "clip_set_selector_v2/dot_cpu_audit_20261227_1921"
)
sys.path.insert(
    0, str(DOC / "reports/p2_identity_metric_v1/code")
)
from fast_patch_metrics_v1 import score_masks_fast  # noqa: E402


G: dict = {}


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


def iou(left: np.ndarray, right: np.ndarray) -> float:
    union = int(np.count_nonzero(left | right))
    if union == 0:
        return 1.0
    return float(np.count_nonzero(left & right) / union)


def decode_gt(
    mask_dict: dict,
    anno_ids: list[str],
    pos: int,
) -> list[np.ndarray]:
    masks = []
    for anno_id in anno_ids:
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
        if mask.any():
            masks.append(mask)
    return masks


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def audit_task(task_index: int) -> dict:
    tasks = G["tasks"]
    meta = G["meta"]
    mask_dict = G["mask_dict"]
    frozen_lookup = G["frozen_lookup"]
    old_pool = G["old_pool"]
    task = tasks[task_index]
    video = str(task["video"])
    exp_id = str(task["exp_id"])
    n_frames = int(task["frames"])
    anno_ids = [
        str(value)
        for value in meta[video]["expressions"][exp_id].get(
            "anno_id", []
        )
    ]
    path = G["track_dir"] / (
        f"task_{task_index:04d}_sam3_points.npz"
    )
    if not path.exists():
        return {
            "task": task_index,
            "fold": int(task["fold"]),
            "missing_file": True,
            "path": str(path),
        }

    with np.load(path, allow_pickle=False) as data:
        packed = data["packed_masks"].astype(np.uint8)
        positions_raw = data["frame_pos"].astype(np.int64)
        object_ids = data["obj_id"].astype(np.int64)
        scores = data["score"].astype(np.float32)
        pointers = data["obj_ptr"].astype(np.float32)
        memories = data["maskmem_mean"].astype(np.float32)
        object_logits = data["object_score_logit"].astype(
            np.float32
        )
        seed_points = data["seed_points"].astype(np.float32)
        point_sources = data["point_sources"].astype(str)
    source_counts = {
        str(source): int(count)
        for source, count in zip(
            *np.unique(point_sources, return_counts=True)
        )
    }
    if G["source_mode"] == "non_p1":
        keep_object_ids = {
            object_id
            for object_id, source in enumerate(point_sources.tolist())
            if not source.startswith("p1_branch_")
        }
        keep_records = np.asarray(
            [
                int(object_id) in keep_object_ids
                for object_id in object_ids.tolist()
            ],
            dtype=bool,
        )
        packed = packed[keep_records]
        positions_raw = positions_raw[keep_records]
        object_ids = object_ids[keep_records]
        scores = scores[keep_records]
        pointers = pointers[keep_records]
        memories = memories[keep_records]
        object_logits = object_logits[keep_records]
    record_count = len(positions_raw)
    integrity = {
        "record_count": record_count,
        "packed_shape": list(packed.shape),
        "shape_ok": bool(
            packed.shape == (record_count, 1152)
            and pointers.shape == (record_count, 256)
            and memories.shape == (record_count, 64)
            and len(object_ids) == record_count
            and len(scores) == record_count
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
        "duplicate_keys": int(
            record_count
            - len(
                {
                    (int(pos), int(obj))
                    for pos, obj in zip(
                        positions_raw, object_ids
                    )
                }
            )
        ),
        "ptr_finite_nonzero": int(
            np.sum(
                np.isfinite(pointers).all(axis=1)
                & (np.linalg.norm(pointers, axis=1) > 1e-6)
            )
        )
        if record_count
        else 0,
        "maskmem_finite_nonzero": int(
            np.sum(
                np.isfinite(memories).all(axis=1)
                & (np.linalg.norm(memories, axis=1) > 1e-6)
            )
        )
        if record_count
        else 0,
        "score_min": float(scores.min()) if len(scores) else None,
        "score_max": float(scores.max()) if len(scores) else None,
        "score_unique": int(len(np.unique(scores))) if len(scores) else 0,
        "object_logit_finite": bool(
            np.isfinite(object_logits).all()
        ),
        "seed_sources": source_counts,
        "file_sha256": file_sha256(path),
    }
    masks = unpack96(packed) if record_count else np.zeros(
        (0, 96, 96), dtype=bool
    )

    gt_instances: list[list[np.ndarray]] = []
    gt_unions = np.zeros((n_frames, 96, 96), dtype=bool)
    present = np.zeros(n_frames, dtype=bool)
    for pos in range(n_frames):
        instances = decode_gt(mask_dict, anno_ids, pos)
        gt_instances.append(instances)
        if instances:
            present[pos] = True
            for mask in instances:
                gt_unions[pos] |= mask
    present_positions = np.flatnonzero(present)
    empty_positions = np.flatnonzero(~present)

    by_frame: dict[int, list[int]] = {}
    by_object: dict[int, list[int]] = {}
    for record, (pos, object_id) in enumerate(
        zip(positions_raw.tolist(), object_ids.tolist())
    ):
        by_frame.setdefault(int(pos), []).append(record)
        by_object.setdefault(int(object_id), []).append(record)

    record_jf = np.zeros(record_count, dtype=np.float64)
    record_instances: list[list[float]] = [
        [] for _ in range(record_count)
    ]
    for pos in present_positions.tolist():
        records = by_frame.get(pos, [])
        if not records:
            continue
        masks_at_frame = masks[records]
        values = score_masks_fast(
            gt_unions[pos], masks_at_frame
        )[2]
        record_jf[records] = values.astype(np.float64)
        for record, mask in zip(records, masks_at_frame):
            record_instances[record] = [
                iou(mask, target)
                for target in gt_instances[pos]
            ]

    frozen_index = frozen_lookup[(video, exp_id)]
    with np.load(
        FROZEN
        / "task_masks"
        / f"{frozen_index:04d}.npz",
        allow_pickle=False,
    ) as frozen:
        p1_masks = unpack96(frozen["p1_masks"])
    p1_jf = np.zeros(n_frames, dtype=np.float64)
    for pos in range(n_frames):
        p1_jf[pos] = float(
            score_masks_fast(
                gt_unions[pos], p1_masks[pos][None]
            )[2][0]
        )

    frame_rows = []
    task_frame_weights = 1.0 / n_frames
    for pos in range(n_frames):
        records = by_frame.get(pos, [])
        masks_at_frame = (
            masks[records]
            if records
            else np.zeros((0, 96, 96), dtype=bool)
        )
        if present[pos]:
            best_track_jf = (
                float(record_jf[records].max())
                if records
                else 0.0
            )
            best_track_iou = (
                max(
                    iou(mask, gt_unions[pos])
                    for mask in masks_at_frame
                )
                if records
                else 0.0
            )
            union_mask = (
                np.logical_or.reduce(masks_at_frame, axis=0)
                if records
                else np.zeros((96, 96), dtype=bool)
            )
            union_jf = float(
                score_masks_fast(
                    gt_unions[pos], union_mask[None]
                )[2][0]
            )
            union_iou = iou(union_mask, gt_unions[pos])
            instance_hits = []
            for target in gt_instances[pos]:
                instance_hits.append(
                    bool(
                        records
                        and max(
                            iou(mask, target)
                            for mask in masks_at_frame
                        )
                        >= 0.5
                    )
                )
            instance_coverage = (
                float(np.mean(instance_hits))
                if instance_hits
                else 0.0
            )
        else:
            best_track_jf = 0.0
            best_track_iou = 0.0
            union_jf = 0.0
            union_iou = 0.0
            instance_coverage = 0.0
        empty_fp = bool(
            not present[pos]
            and any(mask.any() for mask in masks_at_frame)
        )
        p1_value = float(p1_jf[pos])
        empty_oracle = 100.0 if not present[pos] else 0.0
        # The frozen CPU audit stores Oracle gain over P1, not the
        # absolute Oracle score. Missing rows are KEEP (zero gain).
        old_gain = old_pool.get((task_index, pos), 0.0)
        old_value = p1_value + old_gain
        new_oracle = max(p1_value, best_track_jf)
        joint_oracle = max(new_oracle, old_value)
        frame_rows.append(
            {
                "task": task_index,
                "position": pos,
                "fold": int(task["fold"]),
                "present": bool(present[pos]),
                "p1_jf": p1_value,
                "best_track_jf": best_track_jf,
                "union_jf": union_jf,
                "old_pool_oracle": old_value,
                "new_pool_oracle_no_empty": new_oracle,
                "joint_pool_oracle_no_empty": joint_oracle,
                "new_pool_oracle_with_empty": max(
                    new_oracle, empty_oracle
                ),
                "joint_pool_oracle_with_empty": max(
                    joint_oracle, empty_oracle
                ),
                "best_track_iou": best_track_iou,
                "union_iou": union_iou,
                "instance_coverage": instance_coverage,
                "empty_false_positive": empty_fp,
                "track_records": len(records),
            }
        )

    first_present = (
        int(present_positions[0]) if len(present_positions) else -1
    )
    track_reports = []
    for object_id, records in by_object.items():
        records = sorted(records, key=lambda index: positions_raw[index])
        frames = positions_raw[records].astype(np.int64)
        present_in_track = [
            index
            for index in records
            if present[int(positions_raw[index])]
        ]
        jf_complete = sum(
            float(record_jf[index])
            for index in present_in_track
        ) / max(len(present_positions), 1)
        instance_coverage_complete = 0.0
        union_coverage_complete = 0.0
        matched_instances = []
        for index in present_in_track:
            pos = int(positions_raw[index])
            instance_values = record_instances[index]
            if instance_values:
                best_instance = int(np.argmax(instance_values))
                if instance_values[best_instance] >= 0.3:
                    matched_instances.append(best_instance)
                instance_coverage_complete += float(
                    max(instance_values) >= 0.5
                )
            union_coverage_complete += float(
                iou(masks[index], gt_unions[pos]) >= 0.5
            )
        if len(present_positions):
            instance_coverage_complete /= len(present_positions)
            union_coverage_complete /= len(present_positions)
        fragments = int(np.sum(np.diff(frames) > 1)) if len(frames) > 1 else 0
        switches = sum(
            left != right
            for left, right in zip(
                matched_instances, matched_instances[1:]
            )
        )
        birth_delay = (
            max(0, int(frames[0]) - first_present)
            if len(frames) and first_present >= 0
            else 0
        )
        empty_fp_frames = sum(
            bool(masks[index].any())
            for index in records
            if not present[int(positions_raw[index])]
        )
        track_reports.append(
            {
                "obj_id": int(object_id),
                "present_frames": int(len(frames)),
                "fragments": fragments,
                "birth_delay": int(birth_delay),
                "instance_switches": int(switches),
                "instance_coverage_complete": float(
                    instance_coverage_complete
                ),
                "union_coverage_complete": float(
                    union_coverage_complete
                ),
                "mean_jf_complete_present": float(jf_complete),
                "empty_fp_frames": int(empty_fp_frames),
                "empty_fp_rate": float(
                    empty_fp_frames
                    / max(len(empty_positions), 1)
                ),
                "positive_instance": bool(
                    instance_coverage_complete >= 0.5
                ),
                "negative_instance": bool(
                    instance_coverage_complete <= 0.2
                ),
            }
        )

    best_fixed = (
        max(
            track_reports,
            key=lambda row: row["mean_jf_complete_present"],
        )
        if track_reports
        else None
    )
    candidates = sorted(
        track_reports,
        key=lambda row: (
            row["mean_jf_complete_present"],
            row["instance_coverage_complete"],
        ),
        reverse=True,
    )[:8]
    selected_ids = []
    selected_union_iou = 0.0
    for _ in range(min(4, len(candidates))):
        best_addition = None
        for candidate in candidates:
            if candidate["obj_id"] in selected_ids:
                continue
            trial_ids = selected_ids + [candidate["obj_id"]]
            score = 0.0
            for pos in present_positions.tolist():
                union = np.zeros((96, 96), dtype=bool)
                for object_id in trial_ids:
                    for index in by_object[object_id]:
                        if int(positions_raw[index]) == pos:
                            union |= masks[index]
                            break
                score += iou(union, gt_unions[pos])
            score /= max(len(present_positions), 1)
            if (
                best_addition is None
                or score > best_addition[0]
            ):
                best_addition = (score, candidate["obj_id"])
        if best_addition is None or best_addition[0] <= selected_union_iou:
            break
        selected_union_iou = best_addition[0]
        selected_ids.append(best_addition[1])

    fixed_set_jf = 0.0
    for pos in range(n_frames):
        union = np.zeros((96, 96), dtype=bool)
        for object_id in selected_ids:
            for index in by_object[object_id]:
                if int(positions_raw[index]) == pos:
                    union |= masks[index]
                    break
        fixed_set_jf += float(
            score_masks_fast(
                gt_unions[pos], union[None]
            )[2][0]
        )
    fixed_set_jf /= max(n_frames, 1)

    positive_tracks = [
        row for row in track_reports if row["positive_instance"]
    ]
    negative_tracks = [
        row for row in track_reports if row["negative_instance"]
    ]
    frames_with_track = len(by_frame)
    return {
        "task": task_index,
        "video": video,
        "expression": str(task["expression"]),
        "fold": int(task["fold"]),
        "frames": n_frames,
        "gt_present_frames": int(len(present_positions)),
        "gt_empty_frames": int(len(empty_positions)),
        "missing_file": False,
        "integrity": integrity,
        "objects": len(track_reports),
        "positive_tracks": len(positive_tracks),
        "negative_tracks": len(negative_tracks),
        "competitive": bool(positive_tracks and negative_tracks),
        "best_fixed_track": best_fixed,
        "fixed_track_set_ids": selected_ids,
        "fixed_track_set_iou": float(selected_union_iou),
        "fixed_track_set_jf": float(fixed_set_jf),
        "tracks": track_reports,
        "frame_oracle_coverage": float(
            np.mean(
                [
                    row["best_track_iou"] >= 0.5
                    for row in frame_rows
                    if row["present"]
                ]
            )
        )
        if len(present_positions)
        else None,
        "instance_oracle_coverage": float(
            np.mean(
                [
                    row["instance_coverage"]
                    for row in frame_rows
                    if row["present"]
                ]
            )
        )
        if len(present_positions)
        else None,
        "track_presence_rate": float(
            present_positions.size
            and np.mean(
                [
                    row["position"] in by_frame
                    for row in frame_rows
                    if row["present"]
                ]
            )
        ),
        "frame_rows": frame_rows,
    }


def bootstrap_ci(
    task_rows: list[dict],
    key: str,
    seed: int = 0,
    draws: int = 1000,
) -> list[float]:
    values = np.asarray(
        [
            float(row[key])
            for row in task_rows
            if row.get(key) is not None
        ],
        dtype=np.float64,
    )
    if not len(values):
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    samples = rng.choice(
        values, size=(draws, len(values)), replace=True
    ).mean(axis=1)
    return [
        float(np.quantile(samples, 0.025)),
        float(np.quantile(samples, 0.975)),
    ]


def task_macro_delta_ci(
    frame_rows: list[dict],
    task_indices: list[int],
    oracle_key: str,
    seed: int = 0,
    draws: int = 1000,
) -> list[float]:
    """Video/expression bootstrap CI for Oracle minus P1."""
    by_task: dict[int, float] = {}
    for task_index in task_indices:
        rows = [
            row
            for row in frame_rows
            if row["task"] == task_index
        ]
        by_task[task_index] = float(
            np.mean(
                [
                    float(row[oracle_key])
                    - float(row["p1_jf"])
                    for row in rows
                ]
            )
        )
    values = np.asarray(
        [by_task[index] for index in task_indices],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    samples = rng.choice(
        values, size=(draws, len(values)), replace=True
    ).mean(axis=1)
    return [
        float(np.quantile(samples, 0.025)),
        float(np.quantile(samples, 0.975)),
    ]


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
        "--source-mode",
        choices=("mixed", "non_p1"),
        default="mixed",
    )
    args = parser.parse_args()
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
    old_pool_gain = {}
    with (OLD_AUDIT / "per_frame.csv").open() as handle:
        for row in csv.DictReader(handle):
            old_pool_gain[
                (int(row["task"]), int(row["position"]))
            ] = float(row["pool_oracle"])
    task_indices = [
        index
        for index, task in enumerate(tasks)
        if task.get("fold") in {1, 2, 3, 4}
    ]
    G.update(
        {
            "tasks": tasks,
            "meta": meta,
            "mask_dict": mask_dict,
            "frozen_lookup": frozen_lookup,
            "old_pool": old_pool_gain,
            "track_dir": args.track_dir,
            "source_mode": args.source_mode,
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
                            "stage": "audit",
                            "tasks_done": order,
                            "tasks_total": len(task_indices),
                        }
                    ),
                    flush=True,
                )

    all_frame_rows = []
    per_task = []
    for result in results:
        if result.get("missing_file"):
            per_task.append(result)
            continue
        frames = result.pop("frame_rows")
        all_frame_rows.extend(frames)
        per_task.append(result)

    fields = list(all_frame_rows[0])
    with (args.output_dir / "per_frame.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_frame_rows)
    with (args.output_dir / "per_task.jsonl").open("w") as handle:
        for row in per_task:
            handle.write(json.dumps(row) + "\n")

    task_macro = {}
    for key in (
        "p1_jf",
        "best_track_jf",
        "union_jf",
        "old_pool_oracle",
        "new_pool_oracle_no_empty",
        "joint_pool_oracle_no_empty",
        "new_pool_oracle_with_empty",
        "joint_pool_oracle_with_empty",
    ):
        task_macro[key] = float(
            np.mean(
                [
                    np.mean(
                        [
                            row[key]
                            for row in all_frame_rows
                            if row["task"] == task_index
                        ]
                    )
                    for task_index in task_indices
                ]
            )
        )
    task_delta = {
        key: task_macro[key] - task_macro["p1_jf"]
        for key in task_macro
        if key != "p1_jf"
    }
    by_fold = {}
    for fold in (1, 2, 3, 4):
        fold_tasks = [
            row for row in per_task
            if row.get("fold") == fold
        ]
        fold_frame_rows = [
            row for row in all_frame_rows if row["fold"] == fold
        ]
        fold_task_indices = sorted(
            {
                row["task"]
                for row in fold_frame_rows
            }
        )
        fold_macro = {}
        for key in (
            "p1_jf",
            "old_pool_oracle",
            "new_pool_oracle_no_empty",
            "joint_pool_oracle_no_empty",
            "new_pool_oracle_with_empty",
            "joint_pool_oracle_with_empty",
        ):
            fold_macro[key] = float(
                np.mean(
                    [
                        np.mean(
                            [
                                row[key]
                                for row in fold_frame_rows
                                if row["task"] == task_index
                            ]
                        )
                        for task_index in fold_task_indices
                    ]
                )
            )
        by_fold[str(fold)] = {
            "tasks": len(fold_tasks),
            "coverage": float(
                np.mean(
                    [
                        row["frame_oracle_coverage"]
                        for row in fold_tasks
                        if row.get("frame_oracle_coverage") is not None
                    ]
                )
            ),
            "instance_coverage": float(
                np.mean(
                    [
                        row["instance_oracle_coverage"]
                        for row in fold_tasks
                        if row.get("instance_oracle_coverage") is not None
                    ]
                )
            ),
            "jf_task_macro": fold_macro,
            "jf_delta_vs_p1": {
                key: value - fold_macro["p1_jf"]
                for key, value in fold_macro.items()
                if key != "p1_jf"
            },
        }
    valid_rows = [
        row for row in per_task
        if not row.get("missing_file")
    ]
    report = {
        "tracks": {
            "tasks": len(valid_rows),
            "source_mode": args.source_mode,
            "missing_files": sum(
                bool(row.get("missing_file")) for row in per_task
            ),
            "gt_present_frames": sum(
                row["gt_present_frames"] for row in valid_rows
            ),
            "gt_empty_frames": sum(
                row["gt_empty_frames"] for row in valid_rows
            ),
            "frame_oracle_coverage_micro": float(
                np.mean(
                    [
                        row["best_track_iou"] >= 0.5
                        for row in all_frame_rows
                        if row["present"]
                    ]
                )
            ),
            "frame_oracle_coverage_task_macro": float(
                np.mean(
                    [
                        row["frame_oracle_coverage"]
                        for row in valid_rows
                        if row.get("frame_oracle_coverage") is not None
                    ]
                )
            ),
            "instance_coverage_macro": float(
                np.mean(
                    [
                        row["instance_coverage"]
                        for row in all_frame_rows
                        if row["present"]
                    ]
                )
            ),
            "tasks_any_positive_track": sum(
                row["positive_tracks"] > 0 for row in valid_rows
            ),
            "competitive_tasks": sum(
                row["competitive"] for row in valid_rows
            ),
            "mean_best_fixed_track_jf_complete_present": float(
                np.mean(
                    [
                        row["best_fixed_track"][
                            "mean_jf_complete_present"
                        ]
                        for row in valid_rows
                        if row["best_fixed_track"] is not None
                    ]
                )
            ),
            "mean_fixed_track_set_jf_full": float(
                np.mean(
                    [row["fixed_track_set_jf"] for row in valid_rows]
                )
            ),
            "gt_empty_fp_frames": sum(
                row["empty_false_positive"]
                for row in all_frame_rows
            ),
            "gt_empty_fp_rate": float(
                np.mean(
                    [
                        row["empty_false_positive"]
                        for row in all_frame_rows
                        if not row["present"]
                    ]
                )
            ),
            "positive_track_fragments_mean": float(
                np.mean(
                    [
                        track["fragments"]
                        for row in valid_rows
                        for track in row["tracks"]
                        if track["positive_instance"]
                    ]
                )
            ),
            "positive_track_switches_mean": float(
                np.mean(
                    [
                        track["instance_switches"]
                        for row in valid_rows
                        for track in row["tracks"]
                        if track["positive_instance"]
                    ]
                )
            ),
            "positive_track_birth_delay_mean": float(
                np.mean(
                    [
                        track["birth_delay"]
                        for row in valid_rows
                        for track in row["tracks"]
                        if track["positive_instance"]
                    ]
                )
            ),
        },
        "integrity": {
            "shape_ok": all(
                row["integrity"]["shape_ok"]
                for row in valid_rows
            ),
            "frame_range_ok": all(
                row["integrity"]["frame_range_ok"]
                for row in valid_rows
            ),
            "frame_order_ok": all(
                row["integrity"]["frame_order_ok"]
                for row in valid_rows
            ),
            "duplicate_keys": sum(
                row["integrity"]["duplicate_keys"]
                for row in valid_rows
            ),
            "records": sum(
                row["integrity"]["record_count"]
                for row in valid_rows
            ),
            "ptr_finite_nonzero_rate": float(
                sum(
                    row["integrity"]["ptr_finite_nonzero"]
                    for row in valid_rows
                )
                / max(
                    sum(
                        row["integrity"]["record_count"]
                        for row in valid_rows
                    ),
                    1,
                )
            ),
            "maskmem_finite_nonzero_rate": float(
                sum(
                    row["integrity"][
                        "maskmem_finite_nonzero"
                    ]
                    for row in valid_rows
                )
                / max(
                    sum(
                        row["integrity"]["record_count"]
                        for row in valid_rows
                    ),
                    1,
                )
            ),
            "score_unique_values": sorted(
                {
                    round(float(value), 6)
                    for row in valid_rows
                    for value in [row["integrity"]["score_min"]]
                    if value is not None
                }
                | {
                    round(float(value), 6)
                    for row in valid_rows
                    for value in [row["integrity"]["score_max"]]
                    if value is not None
                }
            ),
            "manifest_sha256": hashlib.sha256(
                "\n".join(
                    f"{row['task']}:{row['integrity']['file_sha256']}"
                    for row in valid_rows
                ).encode()
            ).hexdigest(),
            "seed_source_totals": {
                source: int(
                    sum(
                        row["integrity"]["seed_sources"].get(
                            source, 0
                        )
                        for row in valid_rows
                    )
                )
                for source in sorted(
                    {
                        source
                        for row in valid_rows
                        for source in row["integrity"][
                            "seed_sources"
                        ]
                    }
                )
            },
        },
        "jf_task_macro": task_macro,
        "jf_delta_vs_p1": task_delta,
        "bootstrap_ci": {
            key: bootstrap_ci(per_task, key)
            for key in (
                "frame_oracle_coverage",
                "instance_oracle_coverage",
            )
        }
        | {
            key: task_macro_delta_ci(
                all_frame_rows, task_indices, key
            )
            for key in (
                "old_pool_oracle",
                "new_pool_oracle_no_empty",
                "joint_pool_oracle_no_empty",
                "new_pool_oracle_with_empty",
                "joint_pool_oracle_with_empty",
            )
        },
        "by_fold": by_fold,
        "exceptions": {
            "task137": {
                "max_objects": 32,
                "amg_seeds": 32,
                "grid_per_side": 3,
                "trim_memory": True,
            },
            "task187": {
                "max_objects": 16,
                "amg_seeds": 12,
                "grid_per_side": 3,
                "cpu_connected_components": True,
                "trim_memory": True,
            },
            "task217": {
                "max_objects": 48,
                "amg_seeds": 32,
                "grid_per_side": 3,
                "cpu_connected_components": True,
            },
            "task412": {
                "max_objects": 28,
                "amg_seeds": 28,
                "grid_per_side": 3,
                "trim_memory": True,
                "expandable_segments": True,
            },
        },
        "old_pool_reference": str(OLD_AUDIT / "per_frame.csv"),
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report["tracks"], indent=2))
    print(json.dumps(report["integrity"], indent=2))
    print(json.dumps(report["jf_delta_vs_p1"], indent=2))


if __name__ == "__main__":
    main()
