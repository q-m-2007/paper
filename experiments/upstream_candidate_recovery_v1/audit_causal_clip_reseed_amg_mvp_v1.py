#!/usr/bin/env python3
"""Causal clip-start AMG reseeding coverage MVP on a fixed enriched subset."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from pycocotools import mask as coco_mask
from scipy.optimize import linear_sum_assignment


DOC = Path("/mnt/data0/qiaomai/Documents")
ROOT = DOC / "reports/upstream_candidate_recovery_v1"
TASKS = DOC / "reports/p1_rgle_v11/out/d17_baseline/tasks.json"
FROZEN = (
    DOC
    / "reports/p2_identity_metric_v1/k8_always_train529_v1/tasks/"
    "cache249_plus_extra200_plus_v3"
)
META = DOC / "data/MeViS_v1/train/meta_expressions.json"
MASK_DICT = DOC / "data/MeViS_v1/train/mask_dict.json"
IMAGES = DOC / "data/MeViS_v1/train/JPEGImages"
PURE_TRACK_DIR = (
    ROOT / "point_track_gate0_k8_pure_amg_grid_folds1to4_v1"
)
V2_DIR = ROOT / "point_track_gate0_k8_pure_full_audit_v2"
SAM2_WEIGHTS = DOC / "pretrain/sam2_hiera_base_plus.pt"
TILE_FRACS = (
    (0.0, 0.0, 0.55, 0.55),
    (0.45, 0.0, 1.0, 0.55),
    (0.0, 0.45, 0.55, 1.0),
    (0.45, 0.45, 1.0, 1.0),
)
TILE_FRACS_9 = tuple(
    (x0, y0, min(1.0, x0 + 0.42), min(1.0, y0 + 0.42))
    for y0 in (0.0, 0.29, 0.58)
    for x0 in (0.0, 0.29, 0.58)
)

cv2.setNumThreads(1)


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


def decode_gt_instance(
    mask_dict: dict,
    anno_id: str,
    pos: int,
    n_frames: int,
) -> np.ndarray | None:
    seq = mask_dict.get(str(anno_id))
    if not isinstance(seq, list) or pos >= len(seq):
        return None
    rle = seq[pos]
    if rle is None:
        return None
    decoded = np.asarray(coco_mask.decode(rle), dtype=np.uint8)
    if not decoded.any():
        return None
    return (
        cv2.resize(
            decoded,
            (96, 96),
            interpolation=cv2.INTER_NEAREST,
        )
        > 0
    )


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int(np.count_nonzero(a | b))
    if union == 0:
        return 0.0
    return float(np.count_nonzero(a & b) / union)


def match_count(
    targets: list[np.ndarray],
    candidates: list[np.ndarray],
    threshold: float = 0.5,
) -> tuple[int, list[int], list[float]]:
    if not targets or not candidates:
        return 0, [], []
    matrix = np.zeros(
        (len(targets), len(candidates)), dtype=np.float64
    )
    for i, target in enumerate(targets):
        for j, candidate in enumerate(candidates):
            matrix[i, j] = iou(target, candidate)
    # Maximize cardinality at IoU >= threshold first, then IoU.
    cost = np.where(
        matrix >= threshold,
        -100.0 - matrix,
        100.0,
    )
    rows, cols = linear_sum_assignment(cost)
    matched_gt = []
    matched_iou = []
    for row, col in zip(rows.tolist(), cols.tolist()):
        if matrix[row, col] >= threshold:
            matched_gt.append(row)
            matched_iou.append(float(matrix[row, col]))
    return len(matched_gt), matched_gt, matched_iou


def dedup_masks(
    masks: list[np.ndarray],
    scores: list[float],
    areas: list[float],
    limit: int | None,
) -> list[np.ndarray]:
    order = sorted(
        range(len(masks)),
        key=lambda i: (
            0 if areas[i] <= 0.03 else 1,
            -scores[i],
            areas[i],
        ),
    )
    kept: list[np.ndarray] = []
    kept_areas: list[float] = []
    for i in order:
        mask = masks[i]
        if not mask.any():
            continue
        duplicate = False
        for old in kept:
            if iou(mask, old) >= 0.80:
                duplicate = True
                break
        if duplicate:
            continue
        kept.append(mask)
        kept_areas.append(areas[i])
        if limit is not None and len(kept) >= limit:
            break
    return kept


def oracle_cap(
    masks: list[np.ndarray],
    targets: list[np.ndarray],
    limit: int,
) -> list[np.ndarray]:
    if len(masks) <= limit:
        return masks
    # Greedy maximum-new-target-coverage selection, diagnostic only.
    compatibility = np.zeros(
        (len(masks), len(targets)), dtype=np.float64
    )
    for candidate_idx, candidate in enumerate(masks):
        for target_idx, target in enumerate(targets):
            compatibility[candidate_idx, target_idx] = iou(
                target, candidate
            )
    covered: set[int] = set()
    selected_mask: list[np.ndarray] = []
    remaining = set(range(len(masks)))
    while remaining and len(selected_mask) < limit:
        best = None
        for idx in remaining:
            hits = [
                target_idx
                for target_idx in range(len(targets))
                if target_idx not in covered
                and compatibility[idx, target_idx] >= 0.5
            ]
            score = (
                len(hits),
                float(compatibility[idx].max())
                if len(targets)
                else 0.0,
            )
            if best is None or score > best[0]:
                best = (score, idx, hits)
        if best is None:
            break
        score, idx, hits = best
        if not hits and selected_mask:
            for fallback in sorted(remaining):
                if len(selected_mask) >= limit:
                    break
                selected_mask.append(masks[fallback])
                remaining.remove(fallback)
            break
        selected_mask.append(masks[idx])
        remaining.remove(idx)
        covered.update(hits)
    for fallback in sorted(remaining):
        if len(selected_mask) >= limit:
            break
        selected_mask.append(masks[fallback])
    return selected_mask


def make_amg_masks(
    generator,
    image: np.ndarray,
    tile_fracs: tuple[tuple[float, float, float, float], ...],
    score_threshold: float = 0.0,
) -> tuple[list[np.ndarray], list[float], list[float]]:
    height, width = image.shape[:2]
    masks: list[np.ndarray] = []
    scores: list[float] = []
    areas: list[float] = []
    for x0f, y0f, x1f, y1f in tile_fracs:
        x0 = int(round(x0f * width))
        y0 = int(round(y0f * height))
        x1 = int(round(x1f * width))
        y1 = int(round(y1f * height))
        crop = image[y0:y1, x0:x1]
        for row in generator.generate(crop):
            if float(row["predicted_iou"]) <= score_threshold:
                continue
            seg = np.asarray(
                row["segmentation"], dtype=np.uint8
            )
            if not seg.any():
                continue
            full = np.zeros((height, width), dtype=bool)
            full[y0:y1, x0:x1] = seg > 0
            mask96 = (
                cv2.resize(
                    full.astype(np.uint8),
                    (96, 96),
                    interpolation=cv2.INTER_NEAREST,
                )
                > 0
            )
            if not mask96.any():
                continue
            masks.append(mask96)
            scores.append(float(row["predicted_iou"]))
            areas.append(float(mask96.mean()))
    return masks, scores, areas


def select_pilot_tasks(
    tasks: list[dict],
    per_fold: int,
    top_fraction: float,
    seed: int,
) -> dict[int, str]:
    rows = {}
    with (V2_DIR / "per_task.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            rows[int(row["task"])] = row
    by_fold: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for idx, task in enumerate(tasks):
        if task.get("fold") not in {1, 2, 3, 4}:
            continue
        row = rows[idx]
        sm = row["set_matching_gt_present"]
        gap = int(sm["gt_instance_count"]) - int(
            sm["one_to_one_tp"]
        )
        by_fold[int(task["fold"])].append((idx, float(gap)))
    rng = random.Random(seed)
    selected: dict[int, str] = {}
    top_n = int(round(per_fold * top_fraction))
    for fold in sorted(by_fold):
        items = sorted(
            by_fold[fold], key=lambda pair: (-pair[1], pair[0])
        )
        top = items[:top_n]
        rest = [item for item in items if item[0] not in {p[0] for p in top}]
        rng.shuffle(rest)
        chosen = top + rest[: per_fold - top_n]
        for idx, _ in top:
            selected[idx] = "enriched_top_gap"
        for idx, _ in chosen[top_n:]:
            selected[idx] = "random_control"
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks-per-fold", type=int, default=20)
    parser.add_argument("--top-fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--tile-layout",
        choices=("4", "9"),
        default="4",
    )
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tasks = json.loads(TASKS.read_text())
    meta = json.loads(META.read_text())["videos"]
    mask_dict = json.loads(MASK_DICT.read_text())
    selected = select_pilot_tasks(
        tasks,
        args.tasks_per_fold,
        args.top_fraction,
        args.seed,
    )
    selected_items = sorted(selected.items())
    shard_items = [
        item
        for pos, item in enumerate(selected_items)
        if pos % args.shard_count == args.shard_index
    ]
    from sam2.automatic_mask_generator import (
        SAM2AutomaticMaskGenerator,
    )
    from sam2.build_sam import build_sam2

    sam2_model = build_sam2(
        "sam2_hiera_b+.yaml",
        str(SAM2_WEIGHTS),
        device="cuda:0",
    )
    generator = SAM2AutomaticMaskGenerator(
        sam2_model,
        points_per_side=8,
        points_per_batch=64,
        pred_iou_thresh=0.5,
        stability_score_thresh=0.7,
        box_nms_thresh=0.7,
        output_mode="binary_mask",
        multimask_output=True,
    )
    started = time.monotonic()
    tile_fracs = TILE_FRACS if args.tile_layout == "4" else TILE_FRACS_9
    frame_rows = []
    task_rows = []
    for order, (task_index, subset_kind) in enumerate(shard_items, 1):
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
        gt_by_frame: dict[int, list[np.ndarray]] = {}
        first_present: list[int | None] = [None] * len(anno_ids)
        for pos in range(n_frames):
            targets = []
            for slot, anno_id in enumerate(anno_ids):
                mask = decode_gt_instance(
                    mask_dict, anno_id, pos, n_frames
                )
                if mask is None:
                    continue
                targets.append(mask)
                if first_present[slot] is None:
                    first_present[slot] = pos
            if targets:
                gt_by_frame[pos] = targets
        static_path = PURE_TRACK_DIR / (
            f"task_{task_index:04d}_sam3_points.npz"
        )
        with np.load(static_path, allow_pickle=False) as archive:
            static_masks = unpack96(
                archive["packed_masks"].astype(np.uint8)
            )
            static_pos = archive["frame_pos"].astype(np.int64)
        static_by_pos: dict[int, list[np.ndarray]] = defaultdict(list)
        for pos, mask in zip(static_pos.tolist(), static_masks):
            if mask.any():
                static_by_pos[int(pos)].append(mask)
        video_dir = IMAGES / video
        frame_names = meta[video]["frames"]
        task_frame_rows = []
        keyframes = list(range(0, n_frames, 8))
        for pos in keyframes:
            targets = gt_by_frame.get(pos)
            if not targets:
                continue
            image = np.asarray(
                Image.open(
                    video_dir / f"{frame_names[pos]}.jpg"
                ).convert("RGB")
            )
            reseed_raw, scores, areas = make_amg_masks(
                generator, image, tile_fracs
            )
            reseed_cap = dedup_masks(
                reseed_raw, scores, areas, limit=48
            )
            static_cap = static_by_pos.get(pos, [])[:48]
            union_raw = list(static_cap)
            for mask in reseed_cap:
                if any(iou(mask, old) >= 0.80 for old in union_raw):
                    continue
                union_raw.append(mask)
            oracle48 = oracle_cap(union_raw, targets, 48)
            # naive budget-matched candidate order: static first, then reseed
            naive48 = union_raw[:48]
            arms = {
                "static": static_cap,
                "reseed48": reseed_cap,
                "naive_union48": naive48,
                "oracle_union48": oracle48,
                "union_uncapped": union_raw,
            }
            counts = {}
            for arm, masks in arms.items():
                matched, _, _ = match_count(targets, masks)
                counts[arm] = {
                    "matched": int(matched),
                    "recall": float(matched / len(targets)),
                    "precision": float(
                        matched / max(len(masks), 1)
                    ),
                    "candidate_count": int(len(masks)),
                }
            late_targets = [
                slot
                for slot, first in enumerate(first_present)
                if first is not None
                and first > 0
                and pos >= first
                and first <= pos
            ]
            late_masks = [
                decode_gt_instance(
                    mask_dict, anno_ids[slot], pos, n_frames
                )
                for slot in late_targets
            ]
            late_masks = [m for m in late_masks if m is not None]
            late_reseed, _, _ = match_count(
                late_masks, reseed_cap
            )
            late_union, _, _ = match_count(late_masks, union_raw)
            row = {
                "task": task_index,
                "video": video,
                "fold": int(task["fold"]),
                "subset_kind": subset_kind,
                "tile_layout": args.tile_layout,
                "position": pos,
                "gt_instance_count": len(targets),
                "late_birth_instance_count": len(late_targets),
                "amg_raw_count": len(reseed_raw),
                "arms": counts,
                "late_birth_reseed_matched": int(late_reseed),
                "late_birth_union_matched": int(late_union),
            }
            frame_rows.append(row)
            task_frame_rows.append(row)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        task_rows.append(
            {
                "task": task_index,
                "video": video,
                "fold": int(task["fold"]),
                "subset_kind": subset_kind,
                "keyframes_evaluated": len(task_frame_rows),
                "static_matched": sum(
                    row["arms"]["static"]["matched"]
                    for row in task_frame_rows
                ),
                "reseed_matched": sum(
                    row["arms"]["reseed48"]["matched"]
                    for row in task_frame_rows
                ),
                "oracle_union48_matched": sum(
                    row["arms"]["oracle_union48"]["matched"]
                    for row in task_frame_rows
                ),
                "gt_instances": sum(
                    row["gt_instance_count"]
                    for row in task_frame_rows
                ),
            }
        )
        print(
            json.dumps(
                {
                    "order": order,
                    "total": len(shard_items),
                    "task": task_index,
                    "keyframes": len(task_frame_rows),
                    "elapsed_s": time.monotonic() - started,
                }
            ),
            flush=True,
        )
    with (
        args.output_dir
        / f"per_frame_shard{args.shard_index}.jsonl"
    ).open("w") as handle:
        for row in frame_rows:
            handle.write(json.dumps(row) + "\n")
    with (
        args.output_dir
        / f"per_task_shard{args.shard_index}.jsonl"
    ).open("w") as handle:
        for row in task_rows:
            handle.write(json.dumps(row) + "\n")
    print(
        json.dumps(
            {
                "stage": "done",
                "shard_index": args.shard_index,
                "tasks": len(shard_items),
                "keyframes": len(frame_rows),
                "elapsed_s": time.monotonic() - started,
            }
        )
    )


if __name__ == "__main__":
    main()
