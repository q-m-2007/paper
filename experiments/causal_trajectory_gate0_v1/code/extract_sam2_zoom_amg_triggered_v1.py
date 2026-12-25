#!/usr/bin/env python3
"""Run causal Zoom-AMG only on frames where P1/SAM3 need support."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2.build_sam import build_sam2


DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
REPORTS = DOC_ROOT / "reports"
DEFAULT_TASKS = REPORTS / "p1_rgle_v11/out/d17_baseline/tasks.json"
DEFAULT_SAM3_DIR = REPORTS / "sam3_causal_track_gate0_v1"
DEFAULT_WEIGHTS = DOC_ROOT / "pretrain/sam2_hiera_base_plus.pt"
TILE_FRACS = (
    (0.0, 0.0, 0.55, 0.55),
    (0.45, 0.0, 1.0, 0.55),
    (0.0, 0.45, 0.55, 1.0),
    (0.45, 0.45, 1.0, 1.0),
)


def pool_token(feature: torch.Tensor, mask64: np.ndarray) -> np.ndarray:
    weight = torch.from_numpy(mask64).float().to(feature.device)
    denom = weight.sum()
    if denom <= 0:
        return np.zeros(feature.shape[0], dtype=np.float16)
    token = (feature * weight[None]).sum((1, 2)) / denom.clamp_min(1)
    token = F.normalize(token, dim=0)
    return token.cpu().numpy().astype(np.float16)


def consolidate(
    masks64: list[np.ndarray],
    tokens: list[np.ndarray],
    qualities: list[float],
    max_candidates: int,
):
    parent = list(range(len(masks64)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left = find(left)
        root_right = find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    if len(masks64) > 1:
        flat = np.stack(
            [mask.reshape(-1) for mask in masks64], axis=0
        ).astype(np.float32)
        area = flat.sum(axis=1)
        inter = flat @ flat.T
        union_area = area[:, None] + area[None, :] - inter
        iou_matrix = inter / np.maximum(union_area, 1.0)
        containment = inter / np.maximum(
            np.minimum(area[:, None], area[None, :]), 1.0
        )
        stacked_tokens = np.stack(
            [token.astype(np.float32) for token in tokens], axis=0
        )
        stacked_tokens /= np.maximum(
            np.linalg.norm(stacked_tokens, axis=1, keepdims=True),
            1e-8,
        )
        token_cosine = stacked_tokens @ stacked_tokens.T
        for left in range(len(masks64)):
            for right in range(left + 1, len(masks64)):
                if (
                    iou_matrix[left, right] >= 0.7
                    or (
                        token_cosine[left, right] >= 0.75
                        and containment[left, right] >= 0.5
                    )
                ):
                    union(left, right)

    groups = {}
    for index in range(len(masks64)):
        groups.setdefault(find(index), []).append(index)
    clusters = sorted(
        groups.values(),
        key=lambda cluster: max(
            qualities[index] for index in cluster
        ),
        reverse=True,
    )[:max_candidates]
    representatives = [
        max(cluster, key=lambda index: qualities[index])
        for cluster in clusters
    ]
    return representatives


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--sam3-dir", type=Path, default=DEFAULT_SAM3_DIR)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="*", default=[1, 2, 3, 4])
    parser.add_argument("--quality-threshold", type=float, default=0.8)
    parser.add_argument("--max-candidates", type=int, default=64)
    parser.add_argument("--max-tasks", type=int, default=0)
    args = parser.parse_args()

    if os.environ.get("CUDA_VISIBLE_DEVICES") not in {"2", "3"}:
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be physical GPU 2 or 3")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tasks = json.loads(args.tasks.read_text())
    meta_expr = json.loads(
        (
            DOC_ROOT / "data/MeViS_v1/train/meta_expressions.json"
        ).read_text()
    )["videos"]
    selected_folds = set(int(x) for x in args.folds)
    indices = [
        index
        for index, task in enumerate(tasks)
        if task.get("fold") in selected_folds
    ]
    if args.max_tasks:
        indices = indices[: args.max_tasks]

    torch.set_grad_enabled(False)
    cv2.setNumThreads(1)
    sam2 = build_sam2(
        "sam2_hiera_b+.yaml",
        str(args.weights),
        device="cuda:0",
    )
    generator = SAM2AutomaticMaskGenerator(
        sam2,
        points_per_side=8,
        points_per_batch=64,
        pred_iou_thresh=0.5,
        stability_score_thresh=0.7,
        box_nms_thresh=0.7,
        output_mode="binary_mask",
        multimask_output=True,
    )
    generator.predictor.reset_predictor = lambda: None

    progress_path = args.out_dir / "amg_progress.jsonl"
    summary_path = args.out_dir / "amg_summary.json"
    completed = 0
    trigger_frames = 0
    errors = []
    started = time.monotonic()

    for order, task_index in enumerate(indices, start=1):
        output_path = args.out_dir / (
            f"task_{task_index:04d}_zoom_amg.npz"
        )
        if output_path.exists():
            completed += 1
            continue
        task = tasks[task_index]
        video = str(task["video"])
        p1_path = Path(task["full_path"])
        p1 = np.load(p1_path, allow_pickle=True)
        n_frames = min(
            int(task.get("frames") or len(p1["quality"])),
            len(p1["quality"]),
        )
        p1_quality = p1["quality"].astype(np.float32)[:n_frames]
        sam3_present = np.zeros(n_frames, dtype=bool)
        sam3_path = args.sam3_dir / (
            f"task_{task_index:04d}_sam3_masks.npz"
        )
        if sam3_path.exists():
            sam3 = np.load(sam3_path, allow_pickle=False)
            for pos in sam3["frame_pos"].astype(int):
                if 0 <= pos < n_frames:
                    sam3_present[pos] = True
        trigger = (
            np.nanmax(p1_quality, axis=1) < args.quality_threshold
        ) | (~sam3_present)
        positions = np.flatnonzero(trigger)
        trigger_frames += len(positions)

        frame_positions = []
        packed_masks = []
        tokens = []
        qualities = []
        raw_counts = []
        cluster_counts = []
        try:
            for pos in positions.tolist():
                frame_name = meta_expr[video]["frames"][pos]
                image = np.asarray(
                    Image.open(
                        DOC_ROOT
                        / "data/MeViS_v1/train/JPEGImages"
                        / video
                        / f"{frame_name}.jpg"
                    ).convert("RGB")
                )
                height, width = image.shape[:2]
                masks64 = []
                frame_tokens = []
                frame_qualities = []
                for fx0, fy0, fx1, fy1 in TILE_FRACS:
                    ix0 = int(round(fx0 * width))
                    iy0 = int(round(fy0 * height))
                    ix1 = int(round(fx1 * width))
                    iy1 = int(round(fy1 * height))
                    crop = np.ascontiguousarray(
                        image[iy0:iy1, ix0:ix1]
                    )
                    annotations = generator.generate(crop)
                    feature = generator.predictor._features[
                        "image_embed"
                    ][0]
                    gx0 = int(round(ix0 / width * 64))
                    gy0 = int(round(iy0 / height * 64))
                    gx1 = max(
                        gx0 + 1, int(round(ix1 / width * 64))
                    )
                    gy1 = max(
                        gy0 + 1, int(round(iy1 / height * 64))
                    )
                    gx1, gy1 = min(gx1, 64), min(gy1, 64)
                    for annotation in annotations:
                        local_mask = np.asarray(
                            annotation["segmentation"], dtype=bool
                        )
                        if not local_mask.any():
                            continue
                        local64 = cv2.resize(
                            local_mask.astype(np.uint8),
                            (64, 64),
                            interpolation=cv2.INTER_NEAREST,
                        ).astype(bool)
                        global64 = np.zeros(
                            (64, 64), dtype=bool
                        )
                        global64[gy0:gy1, gx0:gx1] = (
                            cv2.resize(
                                local_mask.astype(np.uint8),
                                (gx1 - gx0, gy1 - gy0),
                                interpolation=cv2.INTER_NEAREST,
                            )
                            > 0
                        )
                        if not global64.any():
                            continue
                        masks64.append(global64)
                        frame_tokens.append(
                            pool_token(feature, local64)
                        )
                        frame_qualities.append(
                            float(
                                annotation["predicted_iou"]
                                * annotation["stability_score"]
                            )
                        )
                reps = consolidate(
                    masks64,
                    frame_tokens,
                    frame_qualities,
                    args.max_candidates,
                )
                raw_counts.append(len(masks64))
                cluster_counts.append(len(reps))
                for index in reps:
                    mask96 = cv2.resize(
                        masks64[index].astype(np.uint8),
                        (96, 96),
                        interpolation=cv2.INTER_NEAREST,
                    ).astype(bool)
                    frame_positions.append(int(pos))
                    packed_masks.append(
                        np.packbits(mask96.reshape(-1))
                    )
                    tokens.append(frame_tokens[index])
                    qualities.append(frame_qualities[index])
            if packed_masks:
                tmp_path = args.out_dir / (
                    f".task_{task_index:04d}_zoom_amg.tmp.npz"
                )
                np.savez_compressed(
                    tmp_path,
                    frame_pos=np.asarray(
                        frame_positions, dtype=np.int16
                    ),
                    packed_masks=np.stack(packed_masks, axis=0),
                    amg_token=np.stack(tokens, axis=0).astype(
                        np.float16
                    ),
                    amg_quality=np.asarray(
                        qualities, dtype=np.float32
                    ),
                    raw_candidates=np.asarray(
                        raw_counts, dtype=np.int16
                    ),
                    cluster_candidates=np.asarray(
                        cluster_counts, dtype=np.int16
                    ),
                )
                os.replace(tmp_path, output_path)
                completed += 1
        except Exception as exc:
            errors.append(
                {
                    "task": task_index,
                    "video": video,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

        row = {
            "order": order,
            "total_selected": len(indices),
            "task": task_index,
            "video": video,
            "fold": task.get("fold"),
            "trigger_frames": len(positions),
            "saved_candidates": len(packed_masks),
            "elapsed_s": time.monotonic() - started,
        }
        with progress_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        summary = {
            "version": "sam2_zoom_amg_triggered_v1",
            "selected_tasks": len(indices),
            "completed_tasks": completed,
            "trigger_frames": trigger_frames,
            "error_count": len(errors),
            "errors": errors[-50:],
            "elapsed_s": time.monotonic() - started,
            "protocol": {
                "quality_threshold": args.quality_threshold,
                "trigger": "p1_max_quality < threshold OR sam3_absent",
                "views": TILE_FRACS,
                "points_per_side_per_view": 8,
                "max_candidates_per_frame": args.max_candidates,
                "future_frames": False,
            },
        }
        summary_path.write_text(
            json.dumps(summary, indent=2) + "\n"
        )

    print(json.dumps({"stage": "done", **summary}, indent=2))


if __name__ == "__main__":
    main()
