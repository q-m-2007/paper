#!/usr/bin/env python3
"""Extract causal candidate-level features for a train529 AMG pilot."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import cv2
import numpy as np
import torch
import torch.nn.functional as F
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
DINO_WEIGHTS = DOC / "weights/dinov2_vits14_pretrain.pth"

sys.path.insert(0, str(REPORTS / "p2_identity_metric_v1/code"))
from fast_patch_metrics_v1 import score_masks_fast  # noqa: E402

CODES = (0, 1, 2, 3, 4, 6)
FEATURE_NAMES = [
    "quality",
    "predicted_iou",
    "stability",
    "log_area",
    "area_frac",
    "bbox_x0",
    "bbox_y0",
    "bbox_x1",
    "bbox_y1",
    "bbox_w",
    "bbox_h",
    "bbox_fill",
    "centroid_x",
    "centroid_y",
    "border_ratio",
    "iou_p1",
    "iou_gain_over_base",
    "area_ratio_p1",
    "log_area_ratio_p1",
    "box_iou_p1",
    "center_dist_p1",
    "dino_cos_p1",
    "dino_dissim_p1",
    "iou_base",
    "iou_fresh",
    "iou_box_max",
    "iou_nonbase_max",
    "loc_valid",
    "boxfit_loc",
    "p1_boxfit_loc",
    "boxfit_diff_loc",
    "box_iou_loc",
    "p1_box_iou_loc",
    "box_iou_loc_diff",
    "box_iou_branch_max",
    "p1_box_iou_branch_max",
    "box_iou_branch_diff",
    "prev_iou",
    "prev8_iou_max",
    "prev8_iou_mean",
    "prev8_dino_cos",
    "prev8_dino_dissim",
    "prev8_center_dist",
    "prev8_area_ratio",
    "p1_hist_iou_mean",
    "p1_hist_area_stability",
    "p1_hist_empty_rate",
    "history_length",
]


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


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    if not (
        float(a[2]) > float(a[0])
        and float(a[3]) > float(a[1])
        and float(b[2]) > float(b[0])
        and float(b[3]) > float(b[1])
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


def mask_center(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return np.zeros(2, dtype=np.float32)
    return np.asarray(
        [xs.mean() / 96.0, ys.mean() / 96.0], dtype=np.float32
    )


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


def dino_pool(
    patch_tokens: torch.Tensor,
    mask: np.ndarray,
) -> torch.Tensor:
    coverage = torch.from_numpy(
        cv2.resize(
            mask.astype(np.float32),
            (16, 16),
            interpolation=cv2.INTER_AREA,
        )
    ).to(patch_tokens.device)
    weight = coverage.sum().clamp_min(1e-6)
    pooled = (
        coverage[..., None] * patch_tokens
    ).sum(dim=(0, 1)) / weight
    return F.normalize(pooled, dim=-1)


def load_dino(device: str):
    import timm

    model = timm.create_model(
        "vit_small_patch14_dinov2.lvd142m",
        pretrained=False,
        num_classes=0,
        img_size=224,
    )
    state = torch.load(
        DINO_WEIGHTS, map_location="cpu", weights_only=False
    )
    if isinstance(state, dict) and "teacher" in state:
        state = state["teacher"]
    pos = state["pos_embed"]
    n = pos.shape[1] - 1
    grid = int(round(n ** 0.5))
    grid_pos = (
        pos[:, 1:]
        .reshape(1, grid, grid, 384)
        .permute(0, 3, 1, 2)
    )
    grid_pos = F.interpolate(
        grid_pos, size=(16, 16), mode="bicubic", align_corners=False
    ).permute(0, 2, 3, 1).reshape(1, 256, 384)
    state["pos_embed"] = torch.cat([pos[:, :1], grid_pos], dim=1)
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys:
        raise RuntimeError(result.missing_keys[:8])
    return model.to(device).eval()


def dino_image_tokens(
    image: np.ndarray,
    model,
    device: str,
) -> torch.Tensor:
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    resized = cv2.resize(
        image, (224, 224), interpolation=cv2.INTER_CUBIC
    ).astype(np.float32) / 255.0
    resized = (resized - mean) / std
    tensor = torch.from_numpy(
        np.transpose(resized, (2, 0, 1))
    ).unsqueeze(0).to(device)
    with torch.inference_mode():
        tokens = model.forward_features(tensor)[0, 1:]
    tokens = tokens.reshape(16, 16, 384)
    return F.normalize(tokens.float(), dim=-1).half()


def build_pilot_gap_rows() -> list[dict]:
    shard_root = (
        REPORTS / "upstream_candidate_recovery_v1/shards"
    )
    rows = []
    for path in sorted(shard_root.glob("shard_*.json")):
        rows.extend(json.loads(path.read_text())["rows"])
    rows.sort(key=lambda row: (int(row["tid"]), int(row["pos"])))
    if len(rows) != 6339:
        raise RuntimeError(("unexpected gap rows", len(rows)))
    return rows


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--stride", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)

    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2

    base_rows = build_pilot_gap_rows()[:: args.stride]
    selected = base_rows[args.shard :: args.num_shards]
    partial_path = args.output.with_suffix(".partial.jsonl")
    done_keys = set()
    if args.resume and partial_path.exists():
        for line in partial_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done_keys.add((int(rec["tid"]), int(rec["pos"])))
    selected = [
        row
        for row in selected
        if (int(row["tid"]), int(row["pos"])) not in done_keys
    ]
    if args.limit > 0:
        selected = selected[: args.limit]

    tasks = json.loads(TASKS.read_text())
    meta_expr = json.loads(META.read_text())["videos"]
    mask_dict = json.loads(MASK_DICT_PATH.read_text())
    decode_gt = make_gt_decoder(mask_dict)
    packed_data = dict(np.load(PACKED, allow_pickle=True))
    packed_masks = packed_data["masks"]
    packed_boxes = packed_data["boxes"]
    packed_loc = packed_data["loc"]
    packed_meta = packed_data["meta"]
    actions = np.load(REPLAY, allow_pickle=True)["combined"]
    row_map: dict[tuple[int, int], tuple[int, int]] = {}
    for row, (task_idx, block, count) in enumerate(packed_meta):
        for h in range(int(count)):
            row_map[(int(task_idx), int(block) * 8 + h)] = (row, h)

    model = build_sam2(
        "sam2_hiera_b+.yaml", str(SAM2_CHECKPOINT), device="cuda"
    )
    generator = SAM2AutomaticMaskGenerator(
        model,
        points_per_side=16,
        points_per_batch=64,
        pred_iou_thresh=0.5,
        stability_score_thresh=0.7,
        box_nms_thresh=0.7,
        output_mode="binary_mask",
        multimask_output=True,
    )
    generator.predictor.reset_predictor = lambda: None
    dino = load_dino("cuda")
    cv2.setNumThreads(1)

    by_video: dict[str, list[dict]] = defaultdict(list)
    for row in selected:
        by_video[str(row["video"])].append(row)

    started = time.monotonic()
    processed = 0
    total = len(selected)
    for video, video_rows in sorted(by_video.items()):
        frames = meta_expr[video]["frames"]
        image_cache: dict[int, tuple[np.ndarray, torch.Tensor]] = {}
        p1_cache: dict[
            tuple[int, int],
            tuple[np.ndarray, torch.Tensor, np.ndarray],
        ] = {}

        def load_frame(pos: int) -> tuple[np.ndarray, torch.Tensor]:
            cached = image_cache.get(pos)
            if cached is not None:
                return cached
            image = np.asarray(
                Image.open(
                    IMAGE_ROOT / video / f"{frames[pos]}.jpg"
                ).convert("RGB")
            )
            tokens = dino_image_tokens(image, dino, "cuda")
            value = (image, tokens)
            image_cache[pos] = value
            return value

        def p1_state(tid: int, pos: int):
            cached = p1_cache.get((tid, pos))
            if cached is not None:
                return cached
            row, h = row_map[(tid, pos)]
            branches = unpack_branches(packed_masks[row, h])
            action = int(actions[row, h])
            final = compose(branches, action)
            image, tokens = load_frame(pos)
            del image
            emb = dino_pool(tokens, final)
            value = (final, emb, mask_bbox(final))
            p1_cache[(tid, pos)] = value
            return value

        for item in sorted(video_rows, key=lambda row: int(row["pos"])):
            pos = int(item["pos"])
            tid = int(item["tid"])
            exp_id = str(item["exp_id"])
            image, tokens = load_frame(pos)
            annotations = generator.generate(image)
            candidates = []
            for ann in annotations:
                quality = float(
                    ann.get("predicted_iou", 0.0)
                    * ann.get("stability_score", 0.0)
                )
                if quality < 0.25:
                    continue
                native_mask = np.asarray(ann["segmentation"], dtype=bool)
                if not native_mask.any():
                    continue
                mask96 = (
                    cv2.resize(
                        native_mask.astype(np.uint8),
                        (96, 96),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    > 0
                )
                if not mask96.any():
                    continue
                candidates.append(
                    (
                        quality,
                        float(ann.get("predicted_iou", 0.0)),
                        float(ann.get("stability_score", 0.0)),
                        mask96,
                    )
                )
            candidates.sort(key=lambda value: -value[0])
            candidates = candidates[:64]

            target_ids = [
                str(value)
                for value in meta_expr[video]["expressions"][
                    exp_id
                ].get("anno_id", [])
            ]
            gt = np.zeros((96, 96), dtype=bool)
            for aid in target_ids:
                gt |= decode_gt(aid, pos)
            row, h = row_map[(tid, pos)]
            branches = unpack_branches(packed_masks[row, h])
            action = int(actions[row, h])
            p1_mask = compose(branches, action)
            p1_jf = float(score_masks_fast(gt, p1_mask[None])[2][0])
            p1_bbox = mask_bbox(p1_mask)
            p1_center = mask_center(p1_mask)
            p1_emb = dino_pool(tokens, p1_mask)
            loc = np.asarray(packed_loc[row, h], dtype=np.float32)
            loc_valid = bool(
                loc[2] > loc[0] and loc[3] > loc[1]
            )
            det_boxes = []
            for branch in (2, 3):
                box = np.asarray(
                    packed_boxes[row, h, branch, :4],
                    dtype=np.float32,
                )
                score = float(
                    packed_boxes[row, h, branch, 4]
                )
                if (
                    score > 0
                    and box[2] > box[0]
                    and box[3] > box[1]
                ):
                    det_boxes.append(box)
            p1_boxfit = box_iou(p1_bbox, loc) if loc_valid else 0.0
            p1_branch_boxfit = (
                max(box_iou(p1_bbox, box) for box in det_boxes)
                if det_boxes
                else 0.0
            )
            p1_boxiou_loc = p1_boxfit

            history_positions = [
                value for value in range(max(0, pos - 8), pos)
            ]
            p1_base_iou = mask_iou(p1_mask, branches[0])
            history = [
                p1_state(tid, value) for value in history_positions
            ]
            if history:
                hist_iou = []
                hist_area = []
                for index in range(len(history)):
                    hist_iou.append(
                        mask_iou(
                            history[index][0],
                            history[index - 1][0],
                        )
                        if index > 0
                        else 0.0
                    )
                    hist_area.append(
                        float(history[index][0].sum())
                    )
                p1_hist_iou_mean = float(
                    np.mean(hist_iou[1:]) if len(hist_iou) > 1 else 0.0
                )
                nonzero = [x for x in hist_area if x > 0]
                p1_hist_area_stability = (
                    float(
                        np.std(nonzero)
                        / max(np.mean(nonzero), 1.0)
                    )
                    if len(nonzero) >= 2
                    else 1.0
                )
                p1_hist_empty = float(
                    np.mean([area <= 0 for area in hist_area])
                )
            else:
                p1_hist_iou_mean = 0.0
                p1_hist_area_stability = 1.0
                p1_hist_empty = 1.0

            if candidates:
                masks = np.stack([value[3] for value in candidates])
                js, fs, jfs = score_masks_fast(gt, masks)
                gains = jfs - p1_jf
                frame_rows = []
                for index, (
                    quality,
                    predicted_iou,
                    stability,
                    mask,
                ) in enumerate(candidates):
                    area = int(mask.sum())
                    area_frac = area / 9216.0
                    bbox = mask_bbox(mask)
                    center = mask_center(mask)
                    cand_emb = dino_pool(tokens, mask)
                    dino_cos_p1 = float(cand_emb @ p1_emb)
                    iou_p1 = mask_iou(mask, p1_mask)
                    iou_base = mask_iou(mask, branches[0])
                    iou_fresh = mask_iou(mask, branches[1])
                    iou_box_max = max(
                        mask_iou(mask, branches[2]),
                        mask_iou(mask, branches[3]),
                    )
                    iou_nonbase = max(
                        iou_fresh, iou_box_max
                    )
                    boxfit = box_iou(bbox, loc) if loc_valid else 0.0
                    boxfit_diff = boxfit - p1_boxfit
                    boxiou_loc = boxfit
                    boxiou_loc_diff = boxiou_loc - p1_boxiou_loc
                    branch_boxiou = (
                        max(box_iou(bbox, box) for box in det_boxes)
                        if det_boxes
                        else 0.0
                    )
                    branch_boxiou_diff = (
                        branch_boxiou - p1_branch_boxfit
                    )
                    prev_iou = (
                        mask_iou(mask, history[-1][0])
                        if history
                        else 0.0
                    )
                    prev8_iou_values = [
                        mask_iou(mask, value[0]) for value in history
                    ]
                    prev8_cos_values = [
                        float(cand_emb @ value[1]) for value in history
                    ]
                    prev8_center = [
                        float(
                            np.linalg.norm(center - mask_center(value[0]))
                        )
                        for value in history
                    ]
                    prev8_area_ratio = [
                        float(
                            math.log(
                                max(area, 1)
                                / max(int(value[0].sum()), 1)
                            )
                        )
                        for value in history
                    ]
                    p1_area = max(int(p1_mask.sum()), 1)
                    center_p1 = float(
                        np.linalg.norm(center - p1_center)
                    )
                    boxiou_p1 = box_iou(bbox, p1_bbox)
                    border = float(
                        (mask[0].sum() + mask[-1].sum()
                         + mask[:, 0].sum() + mask[:, -1].sum())
                        / max(2.0 * area, 1.0)
                    )
                    features = [
                        quality,
                        predicted_iou,
                        stability,
                        math.log(area + 1.0),
                        area_frac,
                        bbox[0],
                        bbox[1],
                        bbox[2],
                        bbox[3],
                        bbox[2] - bbox[0],
                        bbox[3] - bbox[1],
                        area_frac
                        / max(
                            (bbox[2] - bbox[0])
                            * (bbox[3] - bbox[1]),
                            1e-5,
                        ),
                        center[0],
                        center[1],
                        border,
                        iou_p1,
                        iou_p1 - p1_base_iou,
                        area / float(p1_area),
                        math.log(area / float(p1_area)),
                        boxiou_p1,
                        center_p1,
                        dino_cos_p1,
                        1.0 - dino_cos_p1,
                        iou_base,
                        iou_fresh,
                        iou_box_max,
                        iou_nonbase,
                        float(loc_valid),
                        boxfit,
                        p1_boxfit,
                        boxfit_diff,
                        boxiou_loc,
                        p1_boxiou_loc,
                        boxiou_loc_diff,
                        branch_boxiou,
                        p1_branch_boxfit,
                        branch_boxiou_diff,
                        prev_iou,
                        max(prev8_iou_values, default=0.0),
                        float(np.mean(prev8_iou_values))
                        if prev8_iou_values
                        else 0.0,
                        max(prev8_cos_values, default=0.0),
                        1.0
                        - max(prev8_cos_values, default=0.0),
                        float(np.mean(prev8_center))
                        if prev8_center
                        else 0.0,
                        float(
                            np.median(prev8_area_ratio)
                        )
                        if prev8_area_ratio
                        else 0.0,
                        p1_hist_iou_mean,
                        p1_hist_area_stability,
                        p1_hist_empty,
                        float(len(history)),
                    ]
                    if len(features) != len(FEATURE_NAMES):
                        raise RuntimeError(
                            (len(features), len(FEATURE_NAMES))
                        )
                    frame_rows.append(
                        {
                            "features": [
                                float(value) for value in features
                            ],
                            "j": float(js[index]),
                            "f": float(fs[index]),
                            "jf": float(jfs[index]),
                            "gain": float(gains[index]),
                        }
                    )
                record = {
                    "tid": tid,
                    "video": video,
                    "exp_id": exp_id,
                    "pos": pos,
                    "p1_jf": p1_jf,
                    "max_gain": float(np.max(gains)),
                    "rows": frame_rows,
                }
                partial_path.parent.mkdir(
                    parents=True, exist_ok=True
                )
                with partial_path.open("a") as handle:
                    handle.write(json.dumps(record) + "\n")
                    handle.flush()
            processed += 1
            if processed % 5 == 0 or processed == total:
                print(
                    json.dumps(
                        {
                            "stage": "candidate_features",
                            "shard": args.shard,
                            "done": processed,
                            "total": total,
                            "elapsed_s": round(
                                time.monotonic() - started, 2
                            ),
                        }
                    ),
                    flush=True,
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    records = [
        json.loads(line)
        for line in partial_path.read_text().splitlines()
        if line.strip()
    ] if partial_path.exists() else []
    args.output.write_text(
        json.dumps(
            {
                "shard": args.shard,
                "num_shards": args.num_shards,
                "stride": args.stride,
                "feature_names": FEATURE_NAMES,
                "records": records,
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
                "frames": len(records),
                "elapsed_s": time.monotonic() - started,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
