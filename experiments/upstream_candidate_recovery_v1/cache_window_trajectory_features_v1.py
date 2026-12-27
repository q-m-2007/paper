#!/usr/bin/env python3
"""Cache causal K=8 window trajectories for P1 and 15 ReferDINO queries."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import numpy as np
import torch
import torch.nn.functional as F


REMOTE_RECOVERY = Path(
    "/mnt/data0/qiaomai/Documents/reports/upstream_candidate_recovery_v1"
)
sys.path.insert(0, str(REMOTE_RECOVERY))
sys.path.insert(
    0,
    "/mnt/data0/qiaomai/Documents/reports/"
    "p2_identity_metric_v1/code",
)

import evaluate_referdino_p1_reference_joint_v1 as ev  # noqa: E402
import pilot_referdino_gap_v1 as pilot  # noqa: E402
import train_referdino_causal_finetune_v1 as base  # noqa: E402
import train_referdino_p1_reference_joint_v1 as joint  # noqa: E402
from fast_patch_metrics_v1 import score_masks_fast  # noqa: E402


TRAJECTORY_FEATURE_NAMES = [
    "area",
    "soft_area",
    "log_area",
    "class_prob",
    "class_logit",
    "prob_std",
    "prob_entropy",
    "iou_p1",
    "query_in_p1",
    "p1_in_query",
    "log_area_ratio_p1",
    "pool_cos_p1",
    "decoder_region_cos",
    "temporal_prev_iou",
    "temporal_next_iou",
    "temporal_clip_iou",
    "temporal_area_dev",
    "temporal_area_delta",
    "perimeter_area",
    "border_contact",
    "box_area",
    "box_iou_p1",
    "box_center_dist_p1",
    "log_box_area_ratio_p1",
    "box_mask_fill",
    "bbox_cx",
    "bbox_cy",
    "bbox_w",
    "bbox_h",
    "has_prev",
    "bbox_dx",
    "bbox_dy",
    "bbox_speed",
    "direction_cos",
    "direction_sin",
    "bbox_ddx",
    "bbox_ddy",
    "bbox_log_area_velocity",
    "bbox_area_ratio",
    "mask_cx",
    "mask_cy",
    "mask_dx",
    "mask_dy",
    "same_frame_consensus",
    "is_p1",
    "mask_valid",
    "owned_frame",
    "owner_len_frac",
]


def canonical_windows(
    tasks: list[dict],
    fold_filter: set[int] | None,
) -> list[dict]:
    windows = []
    for tid, task in enumerate(tasks):
        fold = base.video_fold(str(task["video"]))
        if fold_filter is not None and fold not in fold_filter:
            continue
        n_frames = int(task["frames"])
        if n_frames < 8:
            continue
        for owner_start in range(0, n_frames, 8):
            owner_end = min(owner_start + 8, n_frames)
            context_start = (
                owner_start
                if owner_start + 8 <= n_frames
                else n_frames - 8
            )
            positions = np.arange(
                context_start, context_start + 8, dtype=np.int32
            )
            owned = (
                (positions >= owner_start)
                & (positions < owner_end)
            )
            windows.append(
                {
                    "global_tid": tid,
                    "fold": fold,
                    "owner_start": owner_start,
                    "context_start": context_start,
                    "positions": positions,
                    "owned": owned,
                    "owner_count": int(owned.sum()),
                }
            )
    return windows


def mask_stats_96(masks: np.ndarray) -> dict[str, np.ndarray]:
    masks_bool = masks.astype(bool)
    t_count = masks_bool.shape[0]
    flat = masks_bool.reshape(t_count, -1).astype(np.float32)
    areas = flat.mean(axis=1)
    ys, xs = np.meshgrid(
        (np.arange(96, dtype=np.float32) + 0.5) / 96.0,
        (np.arange(96, dtype=np.float32) + 0.5) / 96.0,
        indexing="ij",
    )
    sums = flat.sum(axis=1)
    cx = np.where(
        sums > 0,
        (flat * xs.reshape(1, -1)).sum(axis=1) / np.maximum(sums, 1),
        0.0,
    )
    cy = np.where(
        sums > 0,
        (flat * ys.reshape(1, -1)).sum(axis=1) / np.maximum(sums, 1),
        0.0,
    )
    edge = (
        np.logical_xor(
            masks_bool[:, 1:, :], masks_bool[:, :-1, :]
        ).sum((1, 2))
        + np.logical_xor(
            masks_bool[:, :, 1:], masks_bool[:, :, :-1]
        ).sum((1, 2))
    )
    perimeter_area = edge / np.maximum(
        flat.sum(axis=1), 1.0
    )
    border_pixels = (
        masks_bool[:, 0, :].sum(axis=1)
        + masks_bool[:, -1, :].sum(axis=1)
        + masks_bool[:, :, 0].sum(axis=1)
        + masks_bool[:, :, -1].sum(axis=1)
    )
    border_contact = border_pixels / np.maximum(
        flat.sum(axis=1), 1.0
    )
    boxes = np.zeros((t_count, 4), dtype=np.float32)
    for t in range(t_count):
        rows = np.flatnonzero(masks_bool[t].any(axis=1))
        cols = np.flatnonzero(masks_bool[t].any(axis=0))
        if len(rows) and len(cols):
            x0 = cols[0] / 96.0
            y0 = rows[0] / 96.0
            x1 = (cols[-1] + 1) / 96.0
            y1 = (rows[-1] + 1) / 96.0
            boxes[t] = [
                0.5 * (x0 + x1),
                0.5 * (y0 + y1),
                max(x1 - x0, 0.0),
                max(y1 - y0, 0.0),
            ]
    inter = flat @ flat.T
    union = flat.sum(1)[:, None] + flat.sum(1)[None, :] - inter
    pair_iou = inter / np.maximum(union, 1.0)
    if t_count > 1:
        adj = np.stack(
            [pair_iou[t, t + 1] for t in range(t_count - 1)]
        )
        temporal_prev = np.concatenate([adj[:1], adj])
        temporal_next = np.concatenate([adj, adj[-1:]])
        temporal_clip = (
            pair_iou.sum(1) - np.diag(pair_iou)
        ) / float(t_count - 1)
    else:
        temporal_prev = np.ones(t_count, dtype=np.float32)
        temporal_next = np.ones(t_count, dtype=np.float32)
        temporal_clip = np.ones(t_count, dtype=np.float32)
    area_mean = areas.mean()
    temporal_area_dev = (
        np.abs(areas - area_mean) / max(float(area_mean), 1e-4)
    )
    delta = np.concatenate(
        [np.zeros(1), np.abs(np.diff(areas))]
    )
    temporal_area_delta = delta / max(float(area_mean), 1e-4)
    return {
        "area": areas,
        "log_area": np.log(areas + 1e-4),
        "cx": cx,
        "cy": cy,
        "boxes": boxes,
        "perimeter_area": perimeter_area,
        "border_contact": border_contact,
        "temporal_prev": temporal_prev.astype(np.float32),
        "temporal_next": temporal_next.astype(np.float32),
        "temporal_clip": temporal_clip.astype(np.float32),
        "temporal_area_dev": temporal_area_dev.astype(np.float32),
        "temporal_area_delta": temporal_area_delta.astype(np.float32),
    }


def motion_features(
    boxes: np.ndarray,
    mask_centroids: np.ndarray,
) -> np.ndarray:
    """Return [T, 18] normalized box motion and mask-centroid features."""
    t_count = boxes.shape[0]
    boxes = boxes.astype(np.float32)
    cx, cy, bw, bh = (
        boxes[:, 0],
        boxes[:, 1],
        boxes[:, 2],
        boxes[:, 3],
    )
    has_prev = np.zeros(t_count, dtype=np.float32)
    has_prev[1:] = 1.0
    dx = np.zeros(t_count, dtype=np.float32)
    dy = np.zeros(t_count, dtype=np.float32)
    dx[1:] = cx[1:] - cx[:-1]
    dy[1:] = cy[1:] - cy[:-1]
    speed = np.sqrt(dx * dx + dy * dy)
    direction_cos = np.where(
        speed > 1e-6, dx / np.maximum(speed, 1e-6), 0.0
    )
    direction_sin = np.where(
        speed > 1e-6, dy / np.maximum(speed, 1e-6), 0.0
    )
    ddx = np.zeros(t_count, dtype=np.float32)
    ddy = np.zeros(t_count, dtype=np.float32)
    if t_count > 2:
        ddx[2:] = dx[2:] - dx[1:-1]
        ddy[2:] = dy[2:] - dy[1:-1]
    log_area = np.log(
        np.maximum(bw * bh, 1e-6)
    )
    log_area_velocity = np.zeros(t_count, dtype=np.float32)
    log_area_velocity[1:] = log_area[1:] - log_area[:-1]
    area_ratio = np.ones(t_count, dtype=np.float32)
    area_ratio[1:] = np.exp(
        np.clip(log_area_velocity[1:], -5.0, 5.0)
    )
    mask_dx = np.zeros(t_count, dtype=np.float32)
    mask_dy = np.zeros(t_count, dtype=np.float32)
    mask_dx[1:] = (
        mask_centroids[1:, 0] - mask_centroids[:-1, 0]
    )
    mask_dy[1:] = (
        mask_centroids[1:, 1] - mask_centroids[:-1, 1]
    )
    return np.stack(
        [
            cx,
            cy,
            bw,
            bh,
            has_prev,
            dx,
            dy,
            speed,
            direction_cos,
            direction_sin,
            ddx,
            ddy,
            log_area_velocity,
            area_ratio,
            mask_centroids[:, 0],
            mask_centroids[:, 1],
            mask_dx,
            mask_dy,
        ],
        axis=1,
    )


def soft_mask_centroids(
    probs: np.ndarray,
) -> np.ndarray:
    """Return [T, Q, 2] centroids from [T, Q, 96, 96] probabilities."""
    t_count, q_count = probs.shape[:2]
    flat = probs.reshape(t_count * q_count, -1).astype(np.float32)
    flat = flat / flat.sum(axis=1, keepdims=True).clip(1e-6)
    ys, xs = np.meshgrid(
        (np.arange(96, dtype=np.float32) + 0.5) / 96.0,
        (np.arange(96, dtype=np.float32) + 0.5) / 96.0,
        indexing="ij",
    )
    cx = (flat * xs.reshape(1, -1)).sum(axis=1)
    cy = (flat * ys.reshape(1, -1)).sum(axis=1)
    return np.stack([cx, cy], axis=1).reshape(
        t_count, q_count, 2
    )


def same_frame_consensus(
    masks: np.ndarray,
) -> np.ndarray:
    """Mean IoU to other trajectories at the same frame."""
    t_count, q_count = masks.shape[:2]
    flat = masks.reshape(t_count, q_count, -1).astype(np.float32)
    inter = np.einsum("tqk,trk->tqr", flat, flat)
    area = flat.sum(axis=2)
    union = area[:, :, None] + area[:, None, :] - inter
    iou = inter / np.maximum(union, 1.0)
    eye = np.eye(q_count, dtype=np.float32)[None]
    iou = iou * (1.0 - eye)
    return iou.sum(axis=2) / float(q_count - 1)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=288)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--only-folds", type=int, nargs="*", default=None)
    parser.add_argument("--limit-windows", type=int, default=0)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)
    device = torch.device("cuda")

    tasks = json.loads(base.TASKS.read_text())
    meta = json.loads(base.META.read_text())["videos"]
    mask_dict = json.loads(base.MASK_DICT_PATH.read_text())
    p1_lookup = joint.build_p1_lookup()
    clip_set = joint.P1CausalClipDataset(
        tasks, meta, mask_dict, args.resolution, p1_lookup
    )
    sample_index = {
        (int(tid), int(start)): index
        for index, (tid, start) in enumerate(clip_set.samples)
    }
    all_windows = canonical_windows(
        tasks,
        None if args.only_folds is None else set(args.only_folds),
    )
    selected = [
        window
        for window in all_windows
        if int(window["global_tid"]) % args.shard_count
        == args.shard_index
    ]
    if args.limit_windows > 0:
        selected = selected[: args.limit_windows]
    runner = ev.build_model_and_runner(
        args.checkpoint, device, load_utility=False
    )
    gt_decoder = pilot.make_gt_decoder(mask_dict)

    rows = {
        "traj_features": [],
        "query_jf": [],
        "p1_jf": [],
        "positions": [],
        "owned": [],
        "global_tid": [],
        "fold": [],
        "owner_start": [],
        "context_start": [],
        "owner_count": [],
    }
    started = time.monotonic()
    for order, window in enumerate(selected, 1):
        tid = int(window["global_tid"])
        context_start = int(window["context_start"])
        index = sample_index[(tid, context_start)]
        images, target = clip_set[index]
        task = tasks[tid]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        samples = base.nested_tensor_from_videos_list(
            images[None], size_divisibility=32
        ).to(device)
        height, width = samples.tensors.shape[-2:]
        runner.captured.clear()
        outputs = runner.model.infer(
            samples,
            [target["caption"]],
            [{"size": torch.as_tensor([height, width], device=device)}],
        )
        p1_mask = target["p1_masks"].to(device)
        p1_valid = target["p1_valid"].to(device)
        pred_masks = outputs["pred_masks"][0]
        pred_logits = outputs["pred_logits"][0]
        pred_boxes = outputs["pred_boxes"][0].float()
        inputs = runner.utility.build_inputs(
            runner.captured["mask_embeds"],
            runner.captured["mask_features"],
            pred_masks,
            pred_logits,
            pred_boxes,
            p1_mask,
            p1_valid,
        )
        qgeom = inputs["query_geom"].float().cpu().numpy()
        qpool = inputs["query_pool"].float().cpu().numpy()
        p1_pool = inputs["p1_pool"].float().cpu().numpy()
        class_prob = (
            pred_logits.reshape(
                pred_masks.shape[0], pred_masks.shape[1], -1
            ).sigmoid().mean(dim=-1).cpu().numpy()
        )
        class_logit = (
            pred_logits.reshape(
                pred_masks.shape[0], pred_masks.shape[1], -1
            ).mean(dim=-1).cpu().numpy()
        )
        pred_96 = F.interpolate(
            pred_masks.reshape(
                -1,
                1,
                pred_masks.shape[-2],
                pred_masks.shape[-1],
            ).float(),
            size=(96, 96),
            mode="bilinear",
            align_corners=False,
        ).reshape(
            pred_masks.shape[0],
            pred_masks.shape[1],
            96,
            96,
        )
        query_prob_96 = torch.sigmoid(pred_96).cpu().numpy()
        query_masks_96 = query_prob_96 > 0.5
        p1_masks_96 = np.stack(
            [
                p1_lookup[
                    (
                        video,
                        exp_id,
                        int(context_start + offset),
                    )
                ]
                > 0.5
                for offset in range(8)
            ],
            axis=0,
        )
        p1_stats = mask_stats_96(p1_masks_96)
        q_centroids = soft_mask_centroids(query_prob_96)
        p1_centroids = np.stack(
            [p1_stats["cx"], p1_stats["cy"]], axis=1
        )
        q_boxes = pred_boxes.cpu().numpy()
        p1_boxes = p1_stats["boxes"]
        q_consensus = same_frame_consensus(query_masks_96)
        p1_flat = p1_masks_96.reshape(8, -1).astype(np.float32)
        q_flat = query_masks_96.reshape(8, 15, -1).astype(np.float32)
        inter_p1 = np.einsum(
            "tk,tqk->tq", p1_flat, q_flat
        )
        area_p1 = p1_flat.sum(1)[:, None]
        area_q = q_flat.sum(2)
        union_p1 = area_p1 + area_q - inter_p1
        iou_q_p1 = inter_p1 / np.maximum(union_p1, 1.0)
        p1_consensus = iou_q_p1.mean(axis=1)

        qcos = np.sum(
            qpool
            * p1_pool[:, None, :]
            / np.maximum(
                np.linalg.norm(qpool, axis=-1, keepdims=True)
                * np.linalg.norm(
                    p1_pool, axis=-1, keepdims=True
                )[:, None, :],
                1e-6,
            ),
            axis=-1,
        )
        p1_support_prob = (qcos * class_prob).max(axis=1)
        p1_support_logit = (qcos * class_logit).max(axis=1)

        feats = np.zeros((8, 16, len(
            TRAJECTORY_FEATURE_NAMES
        )), dtype=np.float32)
        # Query trajectories.
        q_motion = np.zeros((8, 15, 18), dtype=np.float32)
        for q in range(15):
            q_motion[:, q] = motion_features(
                q_boxes[:, q], q_centroids[:, q]
            )
        feats[:, 1:, 0] = qgeom[:, :, 0]
        feats[:, 1:, 1] = qgeom[:, :, 1]
        feats[:, 1:, 2] = qgeom[:, :, 2]
        feats[:, 1:, 3] = class_prob
        feats[:, 1:, 4] = class_logit
        feats[:, 1:, 5] = qgeom[:, :, 18]
        feats[:, 1:, 6] = qgeom[:, :, 17]
        feats[:, 1:, 7] = qgeom[:, :, 3]
        feats[:, 1:, 8] = qgeom[:, :, 4]
        feats[:, 1:, 9] = qgeom[:, :, 5]
        feats[:, 1:, 10] = qgeom[:, :, 6]
        feats[:, 1:, 11] = qgeom[:, :, 7]
        feats[:, 1:, 12] = qgeom[:, :, 8]
        feats[:, 1:, 13] = qgeom[:, :, 10]
        feats[:, 1:, 14] = qgeom[:, :, 11]
        feats[:, 1:, 15] = qgeom[:, :, 12]
        feats[:, 1:, 16] = qgeom[:, :, 13]
        feats[:, 1:, 17] = qgeom[:, :, 14]
        feats[:, 1:, 18] = qgeom[:, :, 21]
        feats[:, 1:, 19] = qgeom[:, :, 22]
        feats[:, 1:, 20] = qgeom[:, :, 23]
        feats[:, 1:, 21] = qgeom[:, :, 24]
        feats[:, 1:, 22] = qgeom[:, :, 25]
        feats[:, 1:, 23] = qgeom[:, :, 26]
        feats[:, 1:, 24] = qgeom[:, :, 27]
        feats[:, 1:, 25:43] = q_motion
        feats[:, 1:, 43] = q_consensus
        feats[:, 1:, 44] = 0.0
        feats[:, 1:, 45] = (
            query_masks_96.reshape(8, 15, -1).any(axis=2)
        ).astype(np.float32)

        # P1 trajectory in the same shared feature space.
        p1_motion = motion_features(
            p1_boxes, p1_centroids
        )
        feats[:, 0, 0] = p1_stats["area"]
        feats[:, 0, 1] = p1_stats["area"]
        feats[:, 0, 2] = p1_stats["log_area"]
        feats[:, 0, 3] = p1_support_prob
        feats[:, 0, 4] = p1_support_logit
        feats[:, 0, 5] = class_prob.std(axis=1)
        probs = np.clip(class_prob, 1e-5, 1.0 - 1e-5)
        feats[:, 0, 6] = -(
            probs * np.log(probs)
            + (1.0 - probs) * np.log(1.0 - probs)
        ).mean(axis=1)
        feats[:, 0, 7] = 1.0
        feats[:, 0, 8] = 1.0
        feats[:, 0, 9] = 1.0
        feats[:, 0, 10] = 0.0
        feats[:, 0, 11] = 1.0
        feats[:, 0, 12] = qcos.max(axis=1)
        feats[:, 0, 13] = p1_stats["temporal_prev"]
        feats[:, 0, 14] = p1_stats["temporal_next"]
        feats[:, 0, 15] = p1_stats["temporal_clip"]
        feats[:, 0, 16] = p1_stats["temporal_area_dev"]
        feats[:, 0, 17] = p1_stats["temporal_area_delta"]
        feats[:, 0, 18] = p1_stats["perimeter_area"]
        feats[:, 0, 19] = p1_stats["border_contact"]
        p1_box_area = (
            p1_boxes[:, 2] * p1_boxes[:, 3]
        ).clip(1e-6)
        feats[:, 0, 20] = p1_box_area
        feats[:, 0, 21] = 1.0
        feats[:, 0, 22] = 0.0
        feats[:, 0, 23] = 0.0
        feats[:, 0, 24] = (
            np.where(
                p1_box_area > 1e-5,
                p1_stats["area"] / p1_box_area,
                0.0,
            )
        ).clip(0.0, 2.0)
        feats[:, 0, 25:43] = p1_motion
        feats[:, 0, 43] = p1_consensus
        feats[:, 0, 44] = 1.0
        feats[:, 0, 45] = (
            p1_stats["area"] > 0
        ).astype(np.float32)
        owned = np.asarray(window["owned"], dtype=np.float32)
        feats[:, :, 46] = owned[:, None]
        feats[:, :, 47] = float(
            window["owner_count"]
        ) / 8.0

        ids = [
            str(value)
            for value in meta[video]["expressions"][exp_id].get(
                "anno_id", []
            )
        ]
        query_jfs = np.zeros((8, 15), dtype=np.float32)
        p1_jfs = np.zeros(8, dtype=np.float32)
        for offset in range(8):
            pos = int(context_start + offset)
            gtmask = np.zeros((96, 96), dtype=bool)
            for aid in ids:
                gtmask |= gt_decoder(aid, pos)
            query_jfs[offset] = score_masks_fast(
                gtmask, query_masks_96[offset]
            )[2]
            p1_jfs[offset] = float(
                score_masks_fast(
                    gtmask, p1_masks_96[offset][None]
                )[2][0]
            )

        rows["traj_features"].append(
            feats.astype(np.float16)
        )
        rows["query_jf"].append(query_jfs.astype(np.float16))
        rows["p1_jf"].append(p1_jfs.astype(np.float16))
        rows["positions"].append(
            np.asarray(window["positions"], dtype=np.int32)
        )
        rows["owned"].append(np.asarray(window["owned"], dtype=bool))
        rows["global_tid"].append(tid)
        rows["fold"].append(int(window["fold"]))
        rows["owner_start"].append(int(window["owner_start"]))
        rows["context_start"].append(context_start)
        rows["owner_count"].append(int(window["owner_count"]))

        if order == 1 or order % 20 == 0 or order == len(selected):
            print(
                json.dumps(
                    {
                        "stage": "window_cache",
                        "windows_done": order,
                        "windows_total": len(selected),
                        "elapsed_s": round(
                            time.monotonic() - started, 1
                        ),
                    }
                ),
                flush=True,
            )
        del outputs, pred_masks, pred_logits, pred_96

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / (
        f"windows_{args.shard_index:02d}.npz"
    )
    np.savez(
        output,
        **{
            key: np.asarray(value)
            for key, value in rows.items()
        },
    )
    print(
        json.dumps(
            {
                "stage": "window_cache_done",
                "windows": len(selected),
                "output": str(output),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
