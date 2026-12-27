#!/usr/bin/env python3
"""Audit language-free SAM3 point-track coverage and purity."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco_mask


DOC = Path("/mnt/data0/qiaomai/Documents")
TASKS = DOC / "reports/p1_rgle_v11/out/d17_baseline/tasks.json"
META = DOC / "data/MeViS_v1/train/meta_expressions.json"
MASK_DICT = DOC / "data/MeViS_v1/train/mask_dict.json"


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


def gt_union(
    mask_dict: dict,
    anno_ids: list[str],
    pos: int,
) -> np.ndarray:
    gt = np.zeros((96, 96), dtype=bool)
    for anno_id in anno_ids:
        sequence = mask_dict.get(str(anno_id))
        if (
            not isinstance(sequence, list)
            or pos >= len(sequence)
            or sequence[pos] is None
        ):
            continue
        decoded = coco_mask.decode(sequence[pos])
        gt |= (
            cv2.resize(
                np.asarray(decoded, dtype=np.uint8),
                (96, 96),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
    return gt


def iou(gt: np.ndarray, pred: np.ndarray) -> float:
    union = int(np.count_nonzero(gt | pred))
    if union == 0:
        return 1.0
    return float(np.count_nonzero(gt & pred) / union)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track-dir", type=Path, required=True)
    parser.add_argument("--task-indices", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tasks = json.loads(TASKS.read_text())
    meta = json.loads(META.read_text())["videos"]
    mask_dict = json.loads(MASK_DICT.read_text())
    task_reports = []
    all_frame_rows = []
    total_ptr = total_ptr_finite = 0
    total_mem = total_mem_finite = 0
    for task_index in args.task_indices:
        task = tasks[task_index]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        anno_ids = [
            str(value)
            for value in meta[video]["expressions"][exp_id].get(
                "anno_id", []
            )
        ]
        n_frames = int(task["frames"])
        path = args.track_dir / (
            f"task_{task_index:04d}_sam3_points.npz"
        )
        with np.load(path, allow_pickle=False) as data:
            masks = unpack96(data["packed_masks"]) if len(
                data["packed_masks"]
            ) else np.zeros((0, 96, 96), dtype=bool)
            positions = data["frame_pos"].astype(np.int64)
            object_ids = data["obj_id"].astype(np.int64)
            scores = data["score"].astype(np.float32)
            pointers = data["obj_ptr"].astype(np.float32)
            memories = data["maskmem_mean"].astype(np.float32)
        total_ptr += len(pointers)
        total_ptr_finite += int(
            (
                np.isfinite(pointers).all(axis=1)
                & (np.linalg.norm(pointers, axis=1) > 1e-6)
            ).sum()
        ) if len(pointers) else 0
        total_mem += len(memories)
        total_mem_finite += int(
            (
                np.isfinite(memories).all(axis=1)
                & (np.linalg.norm(memories, axis=1) > 1e-6)
            ).sum()
        ) if len(memories) else 0
        gt_by_pos = {}
        present_positions = []
        for pos in range(n_frames):
            gt = gt_union(mask_dict, anno_ids, pos)
            if gt.any():
                gt_by_pos[pos] = gt
                present_positions.append(pos)
        by_frame = defaultdict(list)
        masks_by_frame = defaultdict(list)
        by_object = defaultdict(list)
        for record in range(len(positions)):
            pos = int(positions[record])
            if pos not in gt_by_pos:
                continue
            value = iou(gt_by_pos[pos], masks[record])
            object_id = int(object_ids[record])
            by_frame[pos].append(value)
            masks_by_frame[pos].append(masks[record])
            by_object[object_id].append(
                (pos, value, float(scores[record]))
            )
        covered = 0
        union_covered = 0
        best_values = []
        union_best_values = []
        frame_rows = []
        for pos in present_positions:
            values = by_frame.get(pos, [])
            best = max(values) if values else 0.0
            best_values.append(best)
            covered += int(best >= 0.5)
            selected = np.zeros((96, 96), dtype=bool)
            current_best = 0.0
            frame_masks = masks_by_frame.get(pos, [])
            remaining = list(range(len(frame_masks)))
            while remaining:
                candidate_best = current_best
                candidate_index = None
                for index in remaining:
                    value = iou(
                        gt_by_pos[pos],
                        selected | frame_masks[index],
                    )
                    if value > candidate_best + 1e-6:
                        candidate_best = value
                        candidate_index = index
                if candidate_index is None:
                    break
                selected |= frame_masks[candidate_index]
                remaining.remove(candidate_index)
                current_best = candidate_best
            union_best_values.append(current_best)
            union_covered += int(current_best >= 0.5)
            frame_rows.append(
                {
                    "task": task_index,
                    "position": pos,
                    "best_iou": best,
                    "covered": int(best >= 0.5),
                }
            )
        all_frame_rows.extend(frame_rows)
        tracks = []
        for object_id, rows in by_object.items():
            values = [value for _, value, _ in rows]
            frames = sorted(pos for pos, _, _ in rows)
            adjacent_gap_zero = (
                float(
                    np.mean(
                        [
                            frames[index + 1] == frames[index] + 1
                            for index in range(len(frames) - 1)
                        ]
                    )
                )
                if len(frames) > 1
                else 1.0
            )
            tracks.append(
                {
                    "obj_id": int(object_id),
                    "frames": len(frames),
                    "mean_iou": float(np.mean(values)),
                    "max_iou": float(np.max(values)),
                    "positive": int(np.mean(values) >= 0.5),
                    "negative": int(np.mean(values) <= 0.2),
                    "adjacent_gap_zero": adjacent_gap_zero,
                    "score_mean": float(
                        np.mean([score for _, _, score in rows])
                    ),
                }
            )
        task_reports.append(
            {
                "task": task_index,
                "video": video,
                "expression": str(task["expression"]),
                "frames": n_frames,
                "gt_present_frames": len(present_positions),
                "objects": len(tracks),
                "covered_frames": covered,
                "union_covered_frames": union_covered,
                "frame_oracle_coverage": (
                    covered / len(present_positions)
                    if present_positions
                    else None
                ),
                "mean_best_iou": (
                    float(np.mean(best_values))
                    if best_values
                    else None
                ),
                "mean_union_best_iou": (
                    float(np.mean(union_best_values))
                    if union_best_values
                    else None
                ),
                "union_oracle_coverage": (
                    union_covered / len(present_positions)
                    if present_positions
                    else None
                ),
                "positive_tracks": sum(
                    row["positive"] for row in tracks
                ),
                "negative_tracks": sum(
                    row["negative"] for row in tracks
                ),
                "competitive": bool(
                    any(row["positive"] for row in tracks)
                    and any(row["negative"] for row in tracks)
                ),
                "tracks": tracks,
            }
        )
        print(
            json.dumps(
                {
                    "task": task_index,
                    "coverage": task_reports[-1][
                        "frame_oracle_coverage"
                    ],
                    "mean_best_iou": task_reports[-1][
                        "mean_best_iou"
                    ],
                    "objects": len(tracks),
                    "positive_tracks": task_reports[-1][
                        "positive_tracks"
                    ],
                }
            ),
            flush=True,
        )
    gt_frames = sum(
        row["gt_present_frames"] for row in task_reports
    )
    covered_frames = sum(
        row["covered_frames"] for row in task_reports
    )
    union_covered_frames = sum(
        row["union_covered_frames"] for row in task_reports
    )
    report = {
        "tasks": len(task_reports),
        "gt_present_frames": gt_frames,
        "covered_frames": covered_frames,
        "frame_oracle_coverage": (
            covered_frames / gt_frames if gt_frames else None
        ),
        "task_macro_coverage": float(
            np.mean(
                [
                    row["frame_oracle_coverage"]
                    for row in task_reports
                    if row["frame_oracle_coverage"] is not None
                ]
            )
        ),
        "union_covered_frames": union_covered_frames,
        "union_frame_oracle_coverage": (
            union_covered_frames / gt_frames if gt_frames else None
        ),
        "union_task_macro_coverage": float(
            np.mean(
                [
                    row["union_oracle_coverage"]
                    for row in task_reports
                    if row["union_oracle_coverage"] is not None
                ]
            )
        ),
        "tasks_any_positive_track": sum(
            row["positive_tracks"] > 0 for row in task_reports
        ),
        "competitive_tasks": sum(
            row["competitive"] for row in task_reports
        ),
        "token_availability": {
            "ptr_finite_rate": (
                total_ptr_finite / total_ptr if total_ptr else None
            ),
            "maskmem_finite_rate": (
                total_mem_finite / total_mem
                if total_mem
                else None
            ),
        },
        "per_task": task_reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key != "per_task"
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
