#!/usr/bin/env python3
"""Evaluate causal clip-reseed tracklets against the static pure pool."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco_mask
from scipy.optimize import linear_sum_assignment


DOC = Path("/mnt/data0/qiaomai/Documents")
ROOT = DOC / "reports/upstream_candidate_recovery_v1"
TASKS = DOC / "reports/p1_rgle_v11/out/d17_baseline/tasks.json"
META = DOC / "data/MeViS_v1/train/meta_expressions.json"
MASK_DICT = DOC / "data/MeViS_v1/train/mask_dict.json"
STATIC_DIR = ROOT / "point_track_gate0_k8_pure_amg_grid_folds1to4_v1"
BUCKETS = (
    ROOT
    / "point_track_gate0_k8_pure_failure_diagnosis_v1"
    / "bucket_rows.jsonl"
)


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


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int(np.count_nonzero(a | b))
    return (
        0.0
        if union == 0
        else float(np.count_nonzero(a & b) / union)
    )


def match_cards(
    targets: list[np.ndarray],
    candidates: list[np.ndarray],
    threshold: float = 0.5,
) -> tuple[list[int], list[float]]:
    if not targets or not candidates:
        return [], []
    matrix = np.zeros(
        (len(targets), len(candidates)), dtype=np.float64
    )
    for i, target in enumerate(targets):
        for j, candidate in enumerate(candidates):
            matrix[i, j] = iou(target, candidate)
    cost = np.where(
        matrix >= threshold,
        -100.0 - matrix,
        100.0,
    )
    rows, cols = linear_sum_assignment(cost)
    matched_rows = []
    matched_ious = []
    for row, col in zip(rows.tolist(), cols.tolist()):
        if matrix[row, col] >= threshold:
            matched_rows.append(row)
            matched_ious.append(float(matrix[row, col]))
    return matched_rows, matched_ious


def decode_gt_instances(
    mask_dict: dict,
    anno_ids: list[str],
    pos: int,
) -> tuple[list[int], list[np.ndarray]]:
    slots = []
    masks = []
    for slot, anno_id in enumerate(anno_ids):
        seq = mask_dict.get(str(anno_id))
        if not isinstance(seq, list) or pos >= len(seq):
            continue
        rle = seq[pos]
        if rle is None:
            continue
        decoded = np.asarray(
            coco_mask.decode(rle), dtype=np.uint8
        )
        if not decoded.any():
            continue
        mask = (
            cv2.resize(
                decoded,
                (96, 96),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
        if mask.any():
            slots.append(slot)
            masks.append(mask)
    return slots, masks


def static_priority_union(
    static_masks: list[np.ndarray],
    reseed_masks: list[np.ndarray],
    limit: int | None,
) -> list[np.ndarray]:
    kept = list(static_masks)
    if limit is not None:
        kept = kept[:limit]
    for mask in reseed_masks:
        if limit is not None and len(kept) >= limit:
            break
        if any(iou(mask, old) >= 0.80 for old in kept):
            continue
        kept.append(mask)
    return kept


def oracle_cap48(
    targets: list[np.ndarray],
    union_masks: list[np.ndarray],
) -> list[np.ndarray]:
    masks = union_masks
    if len(masks) <= 48:
        return masks
    compat = np.zeros(
        (len(masks), len(targets)), dtype=np.float64
    )
    for i, candidate in enumerate(masks):
        for j, target in enumerate(targets):
            compat[i, j] = iou(target, candidate)
    remaining = set(range(len(masks)))
    covered: set[int] = set()
    chosen: list[np.ndarray] = []
    while remaining and len(chosen) < 48:
        best = None
        for idx in remaining:
            hits = [
                j
                for j in range(len(targets))
                if j not in covered and compat[idx, j] >= 0.5
            ]
            score = (
                len(hits),
                float(compat[idx].max()) if len(targets) else 0.0,
            )
            if best is None or score > best[0]:
                best = (score, idx, hits)
        if best is None:
            break
        _, idx, hits = best
        if not hits and chosen:
            for fallback in sorted(remaining):
                if len(chosen) >= 48:
                    break
                chosen.append(masks[fallback])
                remaining.remove(fallback)
            break
        chosen.append(masks[idx])
        remaining.remove(idx)
        covered.update(hits)
    for fallback in sorted(remaining):
        if len(chosen) >= 48:
            break
        chosen.append(masks[fallback])
    return chosen


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.quantile(np.asarray(values), q))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tasks = json.loads(TASKS.read_text())
    meta = json.loads(META.read_text())["videos"]
    mask_dict = json.loads(MASK_DICT.read_text())
    bucket_lookup = {}
    with BUCKETS.open() as handle:
        for line in handle:
            row = json.loads(line)
            bucket_lookup[
                (
                    int(row["task"]),
                    int(row["frame_position"]),
                    int(row["slot"]),
                )
            ] = str(row["bucket"])

    task_indices = sorted(
        int(path.name.split("_")[1])
        for path in args.track_dir.glob(
            "task_*_sam3_points.npz"
        )
    )
    rows = []
    for task_index in task_indices:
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
        reseed_path = args.track_dir / (
            f"task_{task_index:04d}_sam3_points.npz"
        )
        static_path = STATIC_DIR / (
            f"task_{task_index:04d}_sam3_points.npz"
        )
        with np.load(
            reseed_path, allow_pickle=False
        ) as archive:
            reseed_masks = unpack96(archive["packed_masks"])
            reseed_pos = archive["frame_pos"].astype(np.int64)
            reseed_cfg = {
                str(key): archive[key].item()
                if archive[key].ndim == 0
                else archive[key].copy()
                for key in archive.files
                if str(key).startswith("config_")
                or str(key).startswith("audit_")
            }
        with np.load(
            static_path, allow_pickle=False
        ) as archive:
            static_masks = unpack96(archive["packed_masks"])
            static_pos = archive["frame_pos"].astype(np.int64)
        reseed_by_pos: dict[int, list[np.ndarray]] = defaultdict(list)
        static_by_pos: dict[int, list[np.ndarray]] = defaultdict(list)
        for pos, mask in zip(reseed_pos.tolist(), reseed_masks):
            if mask.any():
                reseed_by_pos[int(pos)].append(mask)
        for pos, mask in zip(static_pos.tolist(), static_masks):
            if mask.any():
                static_by_pos[int(pos)].append(mask)
        for pos in range(n_frames):
            slots, targets = decode_gt_instances(
                mask_dict, anno_ids, pos
            )
            static_frame = static_by_pos.get(pos, [])
            reseed_frame = reseed_by_pos.get(pos, [])
            naive_frame = static_priority_union(
                static_frame, reseed_frame, 48
            )
            uncapped_frame = static_priority_union(
                static_frame, reseed_frame, None
            )
            oracle_frame = oracle_cap48(
                targets, uncapped_frame
            )
            arm_masks = {
                "static": static_frame,
                "reseed": reseed_frame,
                "naive_union48": naive_frame,
                "oracle_union48": oracle_frame,
                "union_uncapped": uncapped_frame,
            }
            arms = {}
            matched_slots_by_arm = {}
            for arm, masks in arm_masks.items():
                matched_rows, matched_ious = match_cards(
                    targets, masks
                )
                matched_slots = {
                    slots[row] for row in matched_rows
                }
                matched_slots_by_arm[arm] = matched_slots
                arms[arm] = {
                    "matched": len(matched_rows),
                    "candidate_count": len(masks),
                    "recall": (
                        float(len(matched_rows) / len(targets))
                        if targets
                        else 0.0
                    ),
                    "precision": (
                        float(
                            len(matched_rows)
                            / max(len(masks), 1)
                        )
                        if targets
                        else 0.0
                    ),
                    "matched_slots": sorted(matched_slots),
                    "matched_ious": matched_ious,
                }
            recovered_by_bucket = defaultdict(int)
            static_unmatched_by_bucket = defaultdict(int)
            for slot in slots:
                if slot in matched_slots_by_arm["static"]:
                    continue
                bucket = bucket_lookup.get(
                    (task_index, pos, slot), "unclassified"
                )
                static_unmatched_by_bucket[bucket] += 1
                if slot in matched_slots_by_arm["reseed"]:
                    recovered_by_bucket[bucket] += 1
            rows.append(
                {
                    "task": task_index,
                    "video": video,
                    "fold": int(task["fold"]),
                    "position": pos,
                    "gt_present": bool(targets),
                    "gt_instance_count": len(targets),
                    "static_nonempty": bool(static_frame),
                    "reseed_nonempty": bool(reseed_frame),
                    "naive_union_nonempty": bool(naive_frame),
                    "arms": arms,
                    "static_unmatched_by_bucket": dict(
                        static_unmatched_by_bucket
                    ),
                    "reseed_recovered_by_bucket": dict(
                        recovered_by_bucket
                    ),
                    "config_seed_mode": str(
                        reseed_cfg.get("config_seed_mode")
                    ),
                    "config_clip_size": int(
                        reseed_cfg.get("config_clip_size", -1)
                    ),
                    "config_max_obj_ptrs": int(
                        reseed_cfg.get(
                            "config_max_obj_ptrs", -1
                        )
                    ),
                    "audit_future_clip_violations": int(
                        reseed_cfg.get(
                            "audit_future_clip_violations", -1
                        )
                    ),
                }
            )

    present = [row for row in rows if row["gt_present"]]
    gt_total = sum(row["gt_instance_count"] for row in present)
    arm_summary = {}
    for arm in (
        "static",
        "reseed",
        "naive_union48",
        "oracle_union48",
        "union_uncapped",
    ):
        matched = sum(
            row["arms"][arm]["matched"] for row in present
        )
        cand = sum(
            row["arms"][arm]["candidate_count"]
            for row in present
        )
        recall_values = [
            row["arms"][arm]["recall"] for row in present
        ]
        arm_summary[arm] = {
            "matched": int(matched),
            "gt_instance_frames": int(gt_total),
            "recall_micro": float(
                matched / max(gt_total, 1)
            ),
            "recall_frame_macro": float(
                np.mean(recall_values)
            )
            if recall_values
            else None,
            "precision_micro": float(
                matched / max(cand, 1)
            ),
            "avg_candidates": float(
                cand / max(len(present), 1)
            ),
            "recall_p10": quantile(recall_values, 0.10),
            "recall_p50": quantile(recall_values, 0.50),
            "recall_p90": quantile(recall_values, 0.90),
        }
    empty_rows = [row for row in rows if not row["gt_present"]]
    nonempty_keys = {
        "static": "static_nonempty",
        "reseed": "reseed_nonempty",
        "naive_union48": "naive_union_nonempty",
    }
    empty_cost = {
        arm: float(
            np.mean(
                [
                    bool(row[key])
                    for row in empty_rows
                ]
            )
        )
        if empty_rows
        else None
        for arm, key in nonempty_keys.items()
    }
    bucket_summary = {}
    for bucket in sorted(
        {
            key
            for row in present
            for key in row["static_unmatched_by_bucket"]
        }
    ):
        static_unmatched = sum(
            row["static_unmatched_by_bucket"].get(bucket, 0)
            for row in present
        )
        recovered = sum(
            row["reseed_recovered_by_bucket"].get(bucket, 0)
            for row in present
        )
        bucket_summary[bucket] = {
            "static_unmatched_instance_frames": int(
                static_unmatched
            ),
            "reseed_recovered_instance_frames": int(recovered),
            "recovery_rate": float(
                recovered / max(static_unmatched, 1)
            ),
        }
    by_task = defaultdict(list)
    for row in rows:
        by_task[row["task"]].append(row)
    paired = {}
    for arm in (
        "reseed",
        "naive_union48",
        "oracle_union48",
        "union_uncapped",
    ):
        per_video = []
        wins = losses = ties = 0
        for task_index, task_rows in by_task.items():
            present_rows = [
                row for row in task_rows if row["gt_present"]
            ]
            total = sum(
                row["gt_instance_count"]
                for row in present_rows
            )
            if total == 0:
                continue
            static_match = sum(
                row["arms"]["static"]["matched"]
                for row in present_rows
            )
            arm_match = sum(
                row["arms"][arm]["matched"]
                for row in present_rows
            )
            delta = (arm_match - static_match) / total
            per_video.append((task_index, delta))
            if delta > 1e-12:
                wins += 1
            elif delta < -1e-12:
                losses += 1
            else:
                ties += 1
        raw = np.asarray(
            [value for _, value in per_video],
            dtype=np.float64,
        )
        if len(raw):
            rng = np.random.default_rng(args.seed)
            draws = rng.choice(
                raw,
                size=(args.bootstrap_draws, len(raw)),
                replace=True,
            ).mean(axis=1)
            ci = [
                float(np.quantile(draws, 0.025)),
                float(np.quantile(draws, 0.975)),
            ]
        else:
            ci = [0.0, 0.0]
        paired[arm] = {
            "mean_task_recall_delta_vs_static": (
                float(raw.mean()) if len(raw) else None
            ),
            "video_bootstrap_ci95": ci,
            "wins": wins,
            "losses": losses,
            "ties": ties,
        }
    folds = sorted({row["fold"] for row in rows})
    by_fold = {}
    for fold in folds:
        fold_rows = [
            row for row in rows if row["fold"] == fold
        ]
        fold_present = [
            row for row in fold_rows if row["gt_present"]
        ]
        fold_gt = sum(
            row["gt_instance_count"]
            for row in fold_present
        )
        by_fold[str(fold)] = {
            "tasks": len(
                {row["task"] for row in fold_rows}
            ),
            "frames": len(fold_rows),
            "gt_instance_frames": int(fold_gt),
            "arms": {
                arm: {
                    "matched": int(
                        sum(
                            row["arms"][arm]["matched"]
                            for row in fold_present
                        )
                    ),
                    "recall_micro": float(
                        sum(
                            row["arms"][arm]["matched"]
                            for row in fold_present
                        )
                        / max(fold_gt, 1)
                    ),
                }
                for arm in arm_summary
            },
        }
    report = {
        "tasks": len(task_indices),
        "frames": len(rows),
        "gt_present_frames": len(present),
        "gt_empty_frames": len(empty_rows),
        "gt_instance_frames": int(gt_total),
        "configuration_checks": {
            "seed_mode_values": sorted(
                {row["config_seed_mode"] for row in rows}
            ),
            "clip_size_values": sorted(
                {row["config_clip_size"] for row in rows}
            ),
            "max_obj_ptrs_values": sorted(
                {row["config_max_obj_ptrs"] for row in rows}
            ),
            "future_clip_violations": int(
                sum(
                    row["audit_future_clip_violations"]
                    for row in rows
                )
            ),
        },
        "arm_summary": arm_summary,
        "empty_frame_nonempty_cost": empty_cost,
        "static_failure_bucket_recovery": bucket_summary,
        "paired_task_bootstrap": paired,
        "by_fold": by_fold,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    with (args.output_dir / "per_frame.jsonl").open(
        "w"
    ) as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    fields = [
        "task",
        "video",
        "fold",
        "position",
        "gt_present",
        "gt_instance_count",
        "static_matched",
        "reseed_matched",
        "naive_union48_matched",
        "oracle_union48_matched",
        "union_uncapped_matched",
        "static_candidates",
        "reseed_candidates",
    ]
    with (args.output_dir / "per_frame.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "task": row["task"],
                    "video": row["video"],
                    "fold": row["fold"],
                    "position": row["position"],
                    "gt_present": row["gt_present"],
                    "gt_instance_count": row[
                        "gt_instance_count"
                    ],
                    "static_matched": row["arms"]["static"][
                        "matched"
                    ],
                    "reseed_matched": row["arms"]["reseed"][
                        "matched"
                    ],
                    "naive_union48_matched": row["arms"][
                        "naive_union48"
                    ]["matched"],
                    "oracle_union48_matched": row["arms"][
                        "oracle_union48"
                    ]["matched"],
                    "union_uncapped_matched": row["arms"][
                        "union_uncapped"
                    ]["matched"],
                    "static_candidates": row["arms"]["static"][
                        "candidate_count"
                    ],
                    "reseed_candidates": row["arms"]["reseed"][
                        "candidate_count"
                    ],
                }
            )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
