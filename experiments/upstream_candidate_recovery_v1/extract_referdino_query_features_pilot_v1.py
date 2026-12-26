#!/usr/bin/env python3
"""Extract causal per-query ReferDINO features on the train529 gap pilot."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pycocotools import mask as coco


DOC = Path("/mnt/data0/qiaomai/Documents")
REPORTS = DOC / "reports"
TASKS = REPORTS / "p1_rgle_v11/out/d17_baseline/tasks.json"
PACKED = REPORTS / "p1_rgle_v11/out/d17_baseline/packed.npz"
REPLAY = REPORTS / "p1_rgle_v11/out/d17_baseline/replay_decisions.npz"
META = DOC / "data/MeViS_v1/train/meta_expressions.json"
MASK_DICT_PATH = DOC / "data/MeViS_v1/train/mask_dict.json"
DATA_ROOT = DOC / "data/MeViS_v1/train"
REF_CODE = REPORTS / "p1_generalization_v2/code"
REFERDINO_ROOT = REPORTS / "p3_ctvc_v1/third_party/referdino"

sys.path.insert(0, str(REFERDINO_ROOT / "vendor"))
sys.path.insert(0, str(REFERDINO_ROOT / "source"))
sys.path.insert(0, str(REF_CODE))
sys.path.insert(0, str(REPORTS / "p2_identity_metric_v1/code"))

import probe_referdino_external_v1 as ref  # noqa: E402
from fast_patch_metrics_v1 import score_masks_fast  # noqa: E402


def load_pilot_windows() -> dict[tuple[int, int], list[int]]:
    root = REPORTS / "upstream_candidate_recovery_v1/pilot_features"
    by_window: dict[tuple[int, int], list[int]] = defaultdict(list)
    for path in sorted(root.glob("pilot_*.json")):
        for record in json.loads(path.read_text())["records"]:
            tid = int(record["tid"])
            pos = int(record["pos"])
            by_window[(tid, (pos // 8) * 8)].append(pos)
    for key in by_window:
        by_window[key] = sorted(set(by_window[key]))
    return dict(by_window)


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


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return 1.0 if union == 0 else float(inter) / union


def mask_bbox(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return np.zeros(4, dtype=np.float32)
    return np.asarray(
        [
            xs.min() / 96.0,
            ys.min() / 96.0,
            (xs.max() + 1) / 96.0,
            (ys.max() + 1) / 96.0,
        ],
        dtype=np.float32,
    )


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    if not (
        a[2] > a[0] and a[3] > a[1] and b[2] > b[0] and b[3] > b[1]
    ):
        return 0.0
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )
    ua = (
        (a[2] - a[0]) * (a[3] - a[1])
        + (b[2] - b[0]) * (b[3] - b[1])
        - inter
    )
    return float(inter / max(float(ua), 1e-8))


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


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)

    from misc import nested_tensor_from_videos_list

    sys.path.insert(0, str(REFERDINO_ROOT / "vendor"))
    sys.path.insert(0, str(REFERDINO_ROOT / "source"))

    tasks = json.loads(TASKS.read_text())
    meta = json.loads(META.read_text())["videos"]
    mask_dict = json.loads(MASK_DICT_PATH.read_text())
    decode_gt = make_gt_decoder(mask_dict)
    packed_data = dict(np.load(PACKED, allow_pickle=True))
    actions = np.load(REPLAY, allow_pickle=True)["combined"]
    packed_meta = packed_data["meta"]
    row_map: dict[tuple[int, int], tuple[int, int]] = {}
    for row, (task_idx, block, count) in enumerate(packed_meta):
        for h in range(int(count)):
            row_map[(int(task_idx), int(block) * 8 + h)] = (row, h)

    windows = load_pilot_windows()
    selected = sorted(windows.items())[args.shard :: args.num_shards]
    if args.limit > 0:
        selected = selected[: args.limit]
    partial_path = args.output.with_suffix(".partial.jsonl")
    done = set()
    if args.resume and partial_path.exists():
        for line in partial_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done.add((int(rec["tid"]), int(rec["window_start"])))
    selected = [
        item
        for item in selected
        if (int(item[0][0]), int(item[0][1])) not in done
    ]

    cfg = ref._load_cfg()
    model = ref._build_model(cfg)
    started = time.monotonic()
    groups = []
    for index, ((tid, window_start), target_positions) in enumerate(
        selected
    ):
        task = tasks[tid]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        caption = str(task["expression"])
        frames = meta[video]["frames"]
        window_end = min(len(frames), window_start + 8)
        clip, _ = ref._load_clip(
            DATA_ROOT, video, frames[window_start:window_end]
        )
        height, width = clip.shape[-2:]
        samples = nested_tensor_from_videos_list(
            clip[None], size_divisibility=1
        )
        target = {
            "size": torch.as_tensor(
                [height, width], device=clip.device
            )
        }
        outputs = model.infer(samples, [caption], [target])
        logits = outputs["pred_logits"][0].detach()
        mask_logits = outputs["pred_masks"][0].detach()
        boxes_raw = (
            outputs["pred_boxes"][0]
            .detach()
            .float()
            .cpu()
            .numpy()
        )
        frame_scores = (
            logits.sigmoid().squeeze(-1).detach().float().cpu().numpy()
        )
        clip_scores = frame_scores.mean(axis=0)
        boxes = np.empty_like(boxes_raw)
        boxes[:, :, 0] = boxes_raw[:, :, 0] - boxes_raw[:, :, 2] / 2
        boxes[:, :, 1] = boxes_raw[:, :, 1] - boxes_raw[:, :, 3] / 2
        boxes[:, :, 2] = boxes_raw[:, :, 0] + boxes_raw[:, :, 2] / 2
        boxes[:, :, 3] = boxes_raw[:, :, 1] + boxes_raw[:, :, 3] / 2
        boxes = np.clip(boxes, 0.0, 1.0)
        mask_flat = mask_logits.reshape(
            -1, 1, mask_logits.shape[-2], mask_logits.shape[-1]
        )
        masks = (
            F.interpolate(
                mask_flat,
                size=(96, 96),
                mode="bilinear",
                align_corners=False,
            )[:, 0]
            .sigmoid()
            > 0.5
        ).reshape(
            mask_logits.shape[0],
            mask_logits.shape[1],
            96,
            96,
        ).cpu().numpy()
        target_ids = [
            str(value)
            for value in meta[video]["expressions"][exp_id].get(
                "anno_id", []
            )
        ]

        rows = []
        query_order = np.argsort(-clip_scores)
        rank_of = np.empty(len(query_order), dtype=np.int32)
        rank_of[query_order] = np.arange(len(query_order))
        query_stability = {}
        for q in range(masks.shape[1]):
            vals = [
                mask_iou(masks[a, q], masks[b, q])
                for a in range(masks.shape[0])
                for b in range(a + 1, masks.shape[0])
            ]
            query_stability[q] = float(np.mean(vals)) if vals else 1.0

        for pos in target_positions:
            local = pos - window_start
            if not 0 <= local < masks.shape[0]:
                continue
            gt = np.zeros((96, 96), dtype=bool)
            for aid in target_ids:
                gt |= decode_gt(aid, pos)
            row, h = row_map[(tid, pos)]
            final_action = int(actions[row, h])
            branches = unpack_branches(packed_data["masks"][row, h])
            p1_mask = compose(branches, final_action)
            p1_jf = float(score_masks_fast(gt, p1_mask[None])[2][0])
            query_js, query_fs, query_jfs = score_masks_fast(
                gt, masks[local]
            )
            p1_bbox = mask_bbox(p1_mask)
            p1_area = max(int(p1_mask.sum()), 1)
            loc = np.asarray(
                packed_data["loc"][row, h], dtype=np.float32
            )
            loc_valid = bool(
                loc[2] > loc[0] and loc[3] > loc[1]
            )
            det_boxes = []
            for branch in (2, 3):
                box = np.asarray(
                    packed_data["boxes"][row, h, branch, :4],
                    dtype=np.float32,
                )
                score = float(
                    packed_data["boxes"][row, h, branch, 4]
                )
                if (
                    score > 0
                    and box[2] > box[0]
                    and box[3] > box[1]
                ):
                    det_boxes.append(box)

            candidates = []
            for q in range(masks.shape[1]):
                q_mask = masks[local, q]
                q_bbox = boxes[local, q]
                box_vals = []
                for other in range(masks.shape[0]):
                    if other != local:
                        box_vals.append(
                            box_iou(q_bbox, boxes[other, q])
                        )
                box_stability = (
                    float(np.mean(box_vals)) if box_vals else 1.0
                )
                q_area = int(q_mask.sum())
                candidates.append(
                    {
                        "query_idx": q,
                        "clip_score": float(clip_scores[q]),
                        "frame_score": float(frame_scores[local, q]),
                        "clip_rank": int(rank_of[q]),
                        "score_margin_to_top": float(
                            clip_scores[q] - clip_scores[query_order[0]]
                        ),
                        "bbox_x0": float(q_bbox[0]),
                        "bbox_y0": float(q_bbox[1]),
                        "bbox_x1": float(q_bbox[2]),
                        "bbox_y1": float(q_bbox[3]),
                        "bbox_w": float(q_bbox[2] - q_bbox[0]),
                        "bbox_h": float(q_bbox[3] - q_bbox[1]),
                        "bbox_area": float(
                            (q_bbox[2] - q_bbox[0])
                            * (q_bbox[3] - q_bbox[1])
                        ),
                        "mask_area_frac": q_area / 9216.0,
                        "log_mask_area": float(np.log(q_area + 1)),
                        "mask_fill": q_area
                        / max(
                            (q_bbox[2] - q_bbox[0])
                            * (q_bbox[3] - q_bbox[1])
                            * 9216.0,
                            1e-8,
                        ),
                        "mask_clip_stability": query_stability[q],
                        "box_clip_stability": box_stability,
                        "iou_with_p1": mask_iou(q_mask, p1_mask),
                        "box_iou_with_p1": box_iou(q_bbox, p1_bbox),
                        "area_ratio_p1": q_area / float(p1_area),
                        "log_area_ratio_p1": float(
                            np.log(max(q_area, 1) / float(p1_area))
                        ),
                        "loc_valid": float(loc_valid),
                        "boxfit_loc": (
                            box_iou(q_bbox, loc) if loc_valid else 0.0
                        ),
                        "p1_boxfit_loc": (
                            box_iou(p1_bbox, loc) if loc_valid else 0.0
                        ),
                        "boxfit_diff_loc": (
                            box_iou(q_bbox, loc)
                            - box_iou(p1_bbox, loc)
                            if loc_valid
                            else 0.0
                        ),
                        "box_iou_detector_max": (
                            max(box_iou(q_bbox, box) for box in det_boxes)
                            if det_boxes
                            else 0.0
                        ),
                        "p1_box_iou_detector_max": (
                            max(
                                box_iou(p1_bbox, box)
                                for box in det_boxes
                            )
                            if det_boxes
                            else 0.0
                        ),
                        "jf": float(query_jfs[q]),
                        "j": float(query_js[q]),
                        "f": float(query_fs[q]),
                        "gain": float(query_jfs[q] - p1_jf),
                        "iou_gt": float(query_js[q]),
                    }
                )
            rows.append(
                {
                    "tid": tid,
                    "video": video,
                    "exp_id": exp_id,
                    "window_start": window_start,
                    "pos": pos,
                    "p1_jf": p1_jf,
                    "p1_action": final_action,
                    "p1_quality_mean": float(
                        np.mean(packed_data["quality"][row, h])
                    ),
                    "p1_quality_max": float(
                        np.max(packed_data["quality"][row, h])
                    ),
                    "candidates": candidates,
                }
            )
        group = {
            "tid": tid,
            "window_start": window_start,
            "rows": rows,
        }
        groups.append(group)
        partial_path.parent.mkdir(parents=True, exist_ok=True)
        with partial_path.open("a") as handle:
            handle.write(json.dumps(group) + "\n")
            handle.flush()
        del outputs, logits, mask_logits, masks
        torch.cuda.empty_cache()
        if (index + 1) % 10 == 0 or index + 1 == len(selected):
            print(
                json.dumps(
                    {
                        "stage": "query_features",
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

    rows = [row for group in groups for row in group["rows"]]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "shard": args.shard,
                "num_shards": args.num_shards,
                "windows": len(groups),
                "rows": rows,
                "elapsed_s": time.monotonic() - started,
            }
        )
        + "\n"
    )
    partial_path.unlink(missing_ok=True)
    print(
        json.dumps(
            {
                "stage": "done",
                "shard": args.shard,
                "windows": len(groups),
                "rows": len(rows),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
