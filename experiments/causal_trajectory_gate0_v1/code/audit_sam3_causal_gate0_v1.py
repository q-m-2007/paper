#!/usr/bin/env python3
"""Audit target coverage and competitive groups for causal SAM3 tracks."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco_mask


DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
DATA_ROOT = DOC_ROOT / "data/MeViS_v1/train"
DEFAULT_TASKS = (
    DOC_ROOT / "reports/p1_rgle_v11/out/d17_baseline/tasks.json"
)


def unpack_packed_masks(packed: np.ndarray) -> np.ndarray:
    packed = np.asarray(packed, dtype=np.uint8)
    if packed.shape[-1] != 1152:
        raise ValueError(f"unexpected packed mask shape: {packed.shape}")
    reshaped = packed.reshape(*packed.shape[:-1], 96, 12)
    return np.unpackbits(reshaped, axis=-1)[..., :96].astype(bool)


def decode_gt_mask(
    mask_dict: dict, anno_ids: list[str], pos: int
) -> np.ndarray:
    gt = np.zeros((96, 96), dtype=bool)
    present = False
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
            present = True
            gt |= mask
    return gt, present


def iou(gt: np.ndarray, pred: np.ndarray) -> float:
    inter = int(np.count_nonzero(gt & pred))
    union = int(np.count_nonzero(gt | pred))
    return 1.0 if union == 0 else inter / union


def mean_or_none(values):
    return float(np.mean(values)) if values else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument(
        "--tracks-dir",
        type=Path,
        default=Path(
            "/mnt/data0/qiaomai/Documents/reports/"
            "sam3_causal_track_gate0_v1"
        ),
    )
    parser.add_argument("--folds", type=int, nargs="*", default=[1, 2, 3, 4])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    tasks = json.loads(args.tasks.read_text())
    meta = json.loads(
        (DATA_ROOT / "meta_expressions.json").read_text()
    )["videos"]
    mask_dict = json.loads(
        (DATA_ROOT / "mask_dict.json").read_text()
    )
    selected_folds = set(int(x) for x in args.folds)
    selected = [
        (index, task)
        for index, task in enumerate(tasks)
        if task.get("fold") in selected_folds
    ]

    per_task = []
    total_gt_frames = 0
    total_covered_frames = 0
    total_records = 0
    finite_ptr_records = 0
    finite_mem_records = 0

    for task_index, task in selected:
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        anno_ids = [
            str(x)
            for x in meta[video]["expressions"][exp_id].get(
                "anno_id", []
            )
        ]
        n_frames = int(task.get("frames") or len(meta[video]["frames"]))
        path = args.tracks_dir / (
            f"task_{task_index:04d}_sam3_masks.npz"
        )
        if not path.exists():
            gt_present_frames = 0
            for pos in range(n_frames):
                _, present = decode_gt_mask(
                    mask_dict, anno_ids, pos
                )
                gt_present_frames += int(present)
            total_gt_frames += gt_present_frames
            per_task.append(
                {
                    "task": task_index,
                    "video": video,
                    "fold": task.get("fold"),
                    "frames": n_frames,
                    "gt_present_frames": gt_present_frames,
                    "records": 0,
                    "tracks": 0,
                    "has_tracks": False,
                    "positive_tracks": 0,
                    "negative_tracks": 0,
                    "competitive": False,
                    "covered_frames": 0,
                    "frame_oracle_coverage": 0.0,
                    "any_positive_track": False,
                    "top8_positive_included": False,
                    "top16_positive_included": False,
                    "top24_positive_included": False,
                    "obj_ptr_finite_rate": None,
                    "maskmem_finite_rate": None,
                }
            )
            continue

        with np.load(path, allow_pickle=False) as archive:
            masks = unpack_packed_masks(archive["packed_masks"])
            frame_pos = archive["frame_pos"].astype(int)
            object_id = archive["obj_id"].astype(int)
            native_score = archive["score"].astype(np.float32)
            obj_ptr = archive["obj_ptr"].astype(np.float32)
            maskmem = archive["maskmem_mean"].astype(np.float32)

        n_records = len(frame_pos)
        total_records += n_records
        finite_ptr = (
            np.isfinite(obj_ptr).all(axis=1)
            & (np.linalg.norm(obj_ptr, axis=1) > 1e-6)
        )
        finite_mem = (
            np.isfinite(maskmem).all(axis=1)
            & (np.linalg.norm(maskmem, axis=1) > 1e-6)
        )
        finite_ptr_records += int(finite_ptr.sum())
        finite_mem_records += int(finite_mem.sum())

        gt_by_frame = {}
        for pos in range(n_frames):
            gt, present = decode_gt_mask(
                mask_dict, anno_ids, pos
            )
            if present:
                gt_by_frame[pos] = gt
        gt_present_frames = len(gt_by_frame)
        total_gt_frames += gt_present_frames

        by_track = defaultdict(list)
        frame_covered = set()
        for record_index in range(n_records):
            pos = int(frame_pos[record_index])
            obj_id = int(object_id[record_index])
            gt = gt_by_frame.get(pos)
            if gt is None:
                continue
            value = iou(gt, masks[record_index])
            by_track[obj_id].append((pos, value))
            if value >= 0.5:
                frame_covered.add(pos)

        track_rows = []
        for obj_id, values in by_track.items():
            ious = [value for _, value in values]
            record_indices = np.flatnonzero(object_id == obj_id)
            track_rows.append(
                {
                    "obj_id": int(obj_id),
                    "active_gt_frames": len(values),
                    "mean_iou": float(np.mean(ious)),
                    "max_iou": float(np.max(ious)),
                    "frame_hits": sum(
                        value >= 0.5 for value in ious
                    ),
                    "native_score_mean": float(
                        np.nanmean(native_score[record_indices])
                    ),
                    "positive": int(np.mean(ious) >= 0.5),
                    "negative": int(np.mean(ious) <= 0.2),
                }
            )

        positive_tracks = [
            row for row in track_rows if row["positive"]
        ]
        negative_tracks = [
            row for row in track_rows if row["negative"]
        ]
        ranked = sorted(
            track_rows,
            key=lambda row: (
                -row["active_gt_frames"],
                -row["native_score_mean"],
                row["obj_id"],
            ),
        )

        def topk_has_positive(k: int) -> bool:
            return any(row["positive"] for row in ranked[:k])

        covered_frames = len(frame_covered)
        total_covered_frames += covered_frames
        per_task.append(
            {
                "task": task_index,
                "video": video,
                "fold": task.get("fold"),
                "frames": n_frames,
                "gt_present_frames": gt_present_frames,
                "records": n_records,
                "tracks": len(track_rows),
                "has_tracks": bool(track_rows),
                "positive_tracks": len(positive_tracks),
                "negative_tracks": len(negative_tracks),
                "competitive": bool(
                    positive_tracks and negative_tracks
                ),
                "covered_frames": covered_frames,
                "frame_oracle_coverage": (
                    covered_frames / gt_present_frames
                    if gt_present_frames
                    else None
                ),
                "any_positive_track": bool(positive_tracks),
                "top8_positive_included": topk_has_positive(8),
                "top16_positive_included": topk_has_positive(16),
                "top24_positive_included": topk_has_positive(24),
                "obj_ptr_finite_rate": float(finite_ptr.mean()),
                "maskmem_finite_rate": float(finite_mem.mean()),
                "track_rows": track_rows,
            }
        )

    def summarize(rows: list[dict]) -> dict:
        with_tracks = [row for row in rows if row["has_tracks"]]
        gt_frames = sum(row["gt_present_frames"] for row in rows)
        covered_frames = sum(row["covered_frames"] for row in rows)
        return {
            "tasks": len(rows),
            "videos": len({row["video"] for row in rows}),
            "gt_present_frames": gt_frames,
            "covered_frames": covered_frames,
            "frame_oracle_coverage": (
                covered_frames / gt_frames if gt_frames else None
            ),
            "tasks_with_tracks": len(with_tracks),
            "zero_track_tasks": len(rows) - len(with_tracks),
            "tasks_any_positive_track": sum(
                row["any_positive_track"] for row in rows
            ),
            "tasks_any_positive_track_rate": (
                float(
                    np.mean(
                        [row["any_positive_track"] for row in rows]
                    )
                )
                if rows
                else None
            ),
            "tasks_any_covered_frame": sum(
                row["covered_frames"] > 0 for row in rows
            ),
            "tasks_any_covered_frame_rate": (
                float(
                    np.mean(
                        [row["covered_frames"] > 0 for row in rows]
                    )
                )
                if rows
                else None
            ),
            "competitive_tasks": sum(
                row["competitive"] for row in rows
            ),
            "top8_positive_included": sum(
                row["top8_positive_included"] for row in rows
            ),
            "top16_positive_included": sum(
                row["top16_positive_included"] for row in rows
            ),
            "top24_positive_included": sum(
                row["top24_positive_included"] for row in rows
            ),
            "tracks_mean": mean_or_none(
                [row["tracks"] for row in rows]
            ),
            "positive_tracks": sum(
                row["positive_tracks"] for row in rows
            ),
            "negative_tracks": sum(
                row["negative_tracks"] for row in rows
            ),
        }

    by_fold = {}
    for fold in sorted(selected_folds):
        by_fold[str(fold)] = summarize(
            [row for row in per_task if row["fold"] == fold]
        )
    report = {
        "version": "sam3_causal_gate0_audit_v1",
        "protocol": {
            "folds": sorted(selected_folds),
            "prompt_frame": 0,
            "propagation": "forward_only",
            "mask_resolution": 96,
            "positive_track_rule": "mean_iou >= 0.5 over active GT frames",
            "negative_track_rule": "mean_iou <= 0.2 over active GT frames",
            "frame_coverage_rule": "any candidate IoU >= 0.5",
        },
        "summary": summarize(per_task),
        "by_fold": by_fold,
        "token_availability": {
            "records": total_records,
            "obj_ptr_finite_rate": (
                finite_ptr_records / total_records
                if total_records
                else None
            ),
            "maskmem_finite_rate": (
                finite_mem_records / total_records
                if total_records
                else None
            ),
        },
        "gate_decision": {
            "coverage_ge_90pct": (
                total_covered_frames / total_gt_frames >= 0.9
                if total_gt_frames
                else False
            ),
            "competitive_ge_300": (
                sum(row["competitive"] for row in per_task) >= 300
            ),
        },
        "per_task": per_task,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    print(
        json.dumps(
            {
                "summary": report["summary"],
                "by_fold": report["by_fold"],
                "token_availability": report["token_availability"],
                "gate_decision": report["gate_decision"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
