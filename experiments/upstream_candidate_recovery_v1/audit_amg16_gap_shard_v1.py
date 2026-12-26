#!/usr/bin/env python3
"""Shard audit of current-frame causal SAM2 AMG proposals on train529 gaps."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import cv2
import numpy as np
import torch
from PIL import Image
from pycocotools import mask as coco


DOC = Path("/mnt/data0/qiaomai/Documents")
REPORTS = DOC / "reports"
TASKS = REPORTS / "p1_rgle_v11/out/d17_baseline/tasks.json"
PACKED = REPORTS / "p1_rgle_v11/out/d17_baseline/packed.npz"
REPLAY = REPORTS / "p1_rgle_v11/out/d17_baseline/replay_decisions.npz"
META = DOC / "data/MeViS_v1/train/meta_expressions.json"
MASK_DICT_PATH = DOC / "data/MeViS_v1/train/mask_dict.json"
IMAGE_ROOT = DOC / "data/MeViS_v1/train/JPEGImages"
SAM2_CHECKPOINT = DOC / "pretrain/sam2_hiera_base_plus.pt"
sys.path.insert(0, str(REPORTS / "p2_identity_metric_v1/code"))
from fast_patch_metrics_v1 import score_masks_fast  # noqa: E402

CODES = (0, 1, 2, 3, 4, 6)


def unpack_branches(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(np.asarray(packed, dtype=np.uint8), axis=-1)[
        ..., :96
    ].astype(bool)


def compose(branches: np.ndarray, code: int) -> np.ndarray:
    if code in (0, 1, 2, 3):
        return branches[code]
    if code == 4:
        return branches[0] | branches[1]
    if code == 6:
        return np.logical_or.reduce(branches, axis=0)
    raise ValueError(code)


def make_gt_decoder(mask_dict: dict):
    cache: dict[tuple[str, int], np.ndarray] = {}

    def decode(aid: str, pos: int) -> np.ndarray:
        key = (str(aid), int(pos))
        value = cache.get(key)
        if value is not None:
            return value
        seq = mask_dict.get(str(aid))
        if not isinstance(seq, list) or pos >= len(seq) or seq[pos] is None:
            value = np.zeros((96, 96), dtype=bool)
        else:
            rle = seq[pos]
            if float(coco.area(rle)) <= 0:
                value = np.zeros((96, 96), dtype=bool)
            else:
                native = np.asarray(coco.decode(rle), dtype=np.uint8)
                value = (
                    cv2.resize(
                        native,
                        (96, 96),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    > 0
                )
        cache[key] = value
        return value

    return decode


def mask_iou(mask: np.ndarray, gt: np.ndarray) -> float:
    inter = int((mask & gt).sum())
    union = int((mask | gt).sum())
    return 1.0 if union == 0 else inter / union


def build_gap_frames() -> list[dict]:
    tasks = json.loads(TASKS.read_text())
    meta_expr = json.loads(META.read_text())["videos"]
    mask_dict = json.loads(MASK_DICT_PATH.read_text())
    decode_gt = make_gt_decoder(mask_dict)
    packed = dict(np.load(PACKED, allow_pickle=True))
    actions = np.load(REPLAY, allow_pickle=True)["combined"]
    packed_meta = packed["meta"]

    row_map: dict[tuple[int, int], tuple[int, int]] = {}
    for row, (task_idx, block, count) in enumerate(packed_meta):
        for h in range(int(count)):
            row_map[(int(task_idx), int(block) * 8 + h)] = (row, h)

    rows: list[dict] = []
    for tid, task in enumerate(tasks):
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        target_ids = [
            str(value)
            for value in meta_expr[video]["expressions"][exp_id].get(
                "anno_id", []
            )
        ]
        for pos in range(int(task["frames"])):
            row, h = row_map[(tid, pos)]
            branches = unpack_branches(packed["masks"][row, h])
            legal_masks = np.stack(
                [compose(branches, code) for code in CODES]
            )
            gt = np.zeros((96, 96), dtype=bool)
            for aid in target_ids:
                gt |= decode_gt(aid, pos)
            if not gt.any():
                continue
            best_iou = max(
                mask_iou(legal_masks[index], gt)
                for index in range(len(CODES))
            )
            if best_iou >= 0.5:
                continue
            action = int(actions[row, h])
            final_mask = compose(branches, action)
            p1_jf = float(
                score_masks_fast(gt, final_mask[None])[2][0]
            )
            box = packed["loc"][row, h]
            rows.append(
                {
                    "tid": tid,
                    "pos": pos,
                    "video": video,
                    "exp_id": exp_id,
                    "frame": str(
                        meta_expr[video]["frames"][pos]
                    ),
                    "gt_area": float(gt.sum()) / 9216.0,
                    "loc_valid": bool(
                        float(box[2]) > float(box[0])
                        and float(box[3]) > float(box[1])
                    ),
                    "p1_final_iou": mask_iou(final_mask, gt),
                    "p1_jf": p1_jf,
                }
            )
    return rows


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--points-per-side", type=int, default=16)
    parser.add_argument("--quality-threshold", type=float, default=0.25)
    parser.add_argument("--max-candidates", type=int, default=64)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)

    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2

    rows = build_gap_frames()
    selected = rows[args.shard :: args.num_shards]
    if args.limit > 0:
        selected = selected[: args.limit]
    partial_path = args.output.with_suffix(".partial.jsonl")
    output_rows: list[dict] = []
    if args.resume and partial_path.exists():
        output_rows = [
            json.loads(line)
            for line in partial_path.read_text().splitlines()
            if line.strip()
        ]
        done_keys = {
            (int(row["tid"]), int(row["pos"])) for row in output_rows
        }
        selected = [
            row
            for row in selected
            if (int(row["tid"]), int(row["pos"])) not in done_keys
        ]
    mask_dict = json.loads(MASK_DICT_PATH.read_text())
    meta_expr = json.loads(META.read_text())["videos"]
    decode_gt = make_gt_decoder(mask_dict)
    model = build_sam2(
        "sam2_hiera_b+.yaml",
        str(SAM2_CHECKPOINT),
        device="cuda",
    )
    generator = SAM2AutomaticMaskGenerator(
        model,
        points_per_side=args.points_per_side,
        points_per_batch=64,
        pred_iou_thresh=0.5,
        stability_score_thresh=0.7,
        box_nms_thresh=0.7,
        output_mode="binary_mask",
        multimask_output=True,
    )
    generator.predictor.reset_predictor = lambda: None

    cv2.setNumThreads(1)
    started = time.monotonic()
    for index, item in enumerate(selected):
        image = np.asarray(
            Image.open(
                IMAGE_ROOT
                / item["video"]
                / f"{item['frame']}.jpg"
            ).convert("RGB")
        )
        native_h, native_w = image.shape[:2]
        annotations = generator.generate(image)
        candidates: list[tuple[float, np.ndarray]] = []
        for ann in annotations:
            quality = float(
                ann.get("predicted_iou", 0.0)
                * ann.get("stability_score", 0.0)
            )
            if quality < args.quality_threshold:
                continue
            native_mask = np.asarray(ann["segmentation"], dtype=bool)
            if not native_mask.any():
                continue
            mask96 = cv2.resize(
                native_mask.astype(np.uint8),
                (96, 96),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            if not mask96.any():
                continue
            candidates.append((quality, mask96))
        candidates.sort(key=lambda pair: -pair[0])
        candidates = candidates[: args.max_candidates]

        target_ids = [
            str(value)
            for value in meta_expr[item["video"]]["expressions"][
                item["exp_id"]
            ].get("anno_id", [])
        ]
        gt = np.zeros((96, 96), dtype=bool)
        for aid in target_ids:
            gt |= decode_gt(aid, item["pos"])
        p1_jf = float(item["p1_jf"])
        if candidates:
            masks = np.stack([mask for _, mask in candidates])
            js, fs, jfs = score_masks_fast(gt, masks)
            ious = np.asarray(
                [mask_iou(mask, gt) for mask in masks],
                dtype=np.float32,
            )
            best_idx = int(np.argmax(jfs))
            quality_idx = 0
            output_row = {
                **item,
                "raw_annotations": len(annotations),
                "kept_candidates": len(candidates),
                "r50_any": bool(ious.max() >= 0.5),
                "best_iou": float(ious[best_idx]),
                "max_iou_any": float(ious.max()),
                "best_jf": float(jfs[best_idx]),
                "oracle_gain": float(max(0.0, jfs[best_idx] - p1_jf)),
                "quality_top1_jf": float(jfs[quality_idx]),
                "quality_top1_gain": float(
                    max(0.0, jfs[quality_idx] - p1_jf)
                ),
                "positive_gain": bool(jfs[best_idx] - p1_jf > 0.05),
            }
        else:
            output_row = {
                **item,
                "raw_annotations": len(annotations),
                "kept_candidates": 0,
                "r50_any": False,
                "best_iou": 0.0,
                "max_iou_any": 0.0,
                "best_jf": p1_jf,
                "oracle_gain": 0.0,
                "quality_top1_jf": p1_jf,
                "quality_top1_gain": 0.0,
                "positive_gain": False,
            }
        output_rows.append(output_row)
        partial_path.parent.mkdir(parents=True, exist_ok=True)
        with partial_path.open("a") as handle:
            handle.write(json.dumps(output_row) + "\n")
            handle.flush()

        if (index + 1) % 10 == 0 or index + 1 == len(selected):
            print(
                json.dumps(
                    {
                        "stage": "amg16_gap_shard",
                        "shard": args.shard,
                        "done": index + 1,
                        "total": len(selected),
                        "elapsed_s": round(
                            time.monotonic() - started, 2
                        ),
                    }
                ),
                flush=True,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "shard": args.shard,
                "num_shards": args.num_shards,
                "points_per_side": args.points_per_side,
                "quality_threshold": args.quality_threshold,
                "candidate_count_total": len(rows),
                "rows": output_rows,
                "elapsed_s": time.monotonic() - started,
            },
            indent=2,
        )
        + "\n"
    )
    partial_path.unlink(missing_ok=True)
    print(
        json.dumps(
            {
                "stage": "done",
                "shard": args.shard,
                "rows": len(output_rows),
                "elapsed_s": time.monotonic() - started,
                "output": str(args.output),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
