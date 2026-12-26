#!/usr/bin/env python3
"""Extract sparse 224x224 DINOv2 ROI features for <1% candidate masks."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


DOC = Path("/mnt/data0/qiaomai/Documents")
DINO_WEIGHTS = DOC / "weights/dinov2_vits14_pretrain.pth"
IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
EXTERNAL_VIEWS = (
    DOC
    / "reports/p1_candidate_selector_v1/external_train_views_v1"
)
METAS = {
    "mevis_train529": DOC / "data/MeViS_v1/train/meta_expressions.json",
    "ref_davis17_train": EXTERNAL_VIEWS / "davis_train_view/meta_expressions.json",
    "youtube_vos_train": EXTERNAL_VIEWS / "ytvos_train_view/meta_expressions.json",
    "mevis_valid793": DOC / "data/MeViS_v1/valid_u/meta_expressions.json",
    "official_valid": DOC / "data/MeViS_v1/valid/meta_expressions.json",
}
JPEG_ROOTS = {
    "mevis_train529": DOC / "data/MeViS_v1/train/JPEGImages",
    "ref_davis17_train": DOC / "data/ref-davis/train/JPEGImages",
    "youtube_vos_train": DOC / "data/youtube-vos-2019/train/JPEGImages",
    "mevis_valid793": DOC / "data/MeViS_v1/valid_u/JPEGImages",
    "official_valid": DOC / "data/MeViS_v1/valid/JPEGImages",
}


def _load_dino(device: torch.device):
    import timm

    model = timm.create_model(
        "vit_small_patch14_dinov2.lvd142m",
        pretrained=False,
        num_classes=0,
        img_size=224,
        dynamic_img_size=True,
    )
    state = torch.load(DINO_WEIGHTS, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "teacher" in state:
        state = state["teacher"]
    pos = state["pos_embed"]
    n_tokens = pos.shape[1] - 1
    old_grid = int(round(math.sqrt(n_tokens)))
    new_grid = 224 // 14
    grid_pos = (
        pos[:, 1:]
        .reshape(1, old_grid, old_grid, 384)
        .permute(0, 3, 1, 2)
    )
    grid_pos = F.interpolate(
        grid_pos,
        size=(new_grid, new_grid),
        mode="bicubic",
        align_corners=False,
    ).permute(0, 2, 3, 1).reshape(1, new_grid * new_grid, 384)
    state["pos_embed"] = torch.cat([pos[:, :1], grid_pos], dim=1)
    missing = model.load_state_dict(state, strict=False).missing_keys
    if missing:
        raise RuntimeError(("missing DINO keys", missing[:8]))
    model.to(device).eval()
    return model


def _unpack(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed.astype(np.uint8), axis=-1)[
        ..., :96
    ].reshape(-1, 4, 96, 96).astype(bool)


def _bbox(mask: np.ndarray) -> tuple[float, float, float, float] | None:
    if not mask.any():
        return None
    rows = np.flatnonzero(mask.any(1))
    cols = np.flatnonzero(mask.any(0))
    h, w = mask.shape
    x0 = max(0.0, (cols[0] - 2.0) / w)
    y0 = max(0.0, (rows[0] - 2.0) / h)
    x1 = min(1.0, (cols[-1] + 3.0) / w)
    y1 = min(1.0, (rows[-1] + 3.0) / h)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _crop(image: Image.Image, box: tuple[float, float, float, float]) -> np.ndarray:
    width, height = image.size
    x0, y0, x1, y1 = box
    px0 = max(0, min(width - 1, int(math.floor(x0 * width))))
    py0 = max(0, min(height - 1, int(math.floor(y0 * height))))
    px1 = max(px0 + 1, min(width, int(math.ceil(x1 * width))))
    py1 = max(py0 + 1, min(height, int(math.ceil(y1 * height))))
    crop = image.crop((px0, py0, px1, py1)).resize(
        (224, 224), Image.Resampling.BICUBIC
    )
    array = np.asarray(crop).astype(np.float32) / 255.0
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(array, (2, 0, 1))


@torch.inference_mode()
def _embed_crops(
    crops: list[np.ndarray],
    mask_weights: list[np.ndarray],
    model,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    cls_rows = []
    masked_rows = []
    for start in range(0, len(crops), batch_size):
        batch_crops = torch.from_numpy(
            np.stack(crops[start : start + batch_size]).astype(np.float32)
        ).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            tokens = model.forward_features(batch_crops).float()
        cls = F.normalize(tokens[:, 0], dim=-1)
        patches = tokens[:, 1:].reshape(-1, 16, 16, 384)
        batch_weights = torch.from_numpy(
            np.stack(mask_weights[start : start + batch_size]).astype(np.float32)
        ).to(device)
        pooled = (
            patches * batch_weights[..., None]
        ).sum(dim=(1, 2))
        pooled = F.normalize(pooled, dim=-1)
        cls_rows.append(cls.cpu().numpy())
        masked_rows.append(pooled.cpu().numpy())
    return (
        np.concatenate(cls_rows, axis=0).astype(np.float16),
        np.concatenate(masked_rows, axis=0).astype(np.float16),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--domain", action="append", default=[])
    parser.add_argument("--area-threshold", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit-tasks", type=int, default=0)
    args = parser.parse_args()
    device = torch.device("cuda")
    model = _load_dino(device)

    with np.load(args.dataset, allow_pickle=True) as z:
        data = {key: z[key] for key in z.files}
    frame_task = data["frame_task"].astype(np.int64)
    frame_pos = data["frame_pos"].astype(np.int64)
    task_video = data["task_video"].astype(str)
    task_exp_id = data["task_exp_id"].astype(str)
    task_domain = data["task_domain"].astype(str)
    task_frames = data["task_frames"].astype(np.int64)
    task_full_path = data["task_full_path"].astype(str)
    static = data["static"].astype(np.float32)
    area_frac = static[:, :, 2]
    nonempty = static[:, :, 0] > 0.5
    domains = set(args.domain) if args.domain else set(task_domain.tolist())
    metas = {
        domain: json.loads(METAS[domain].read_text())["videos"]
        for domain in domains
    }

    rows = []
    candidates = []
    crop_images = []
    mask_weights = []
    task_indices = [
        index
        for index, domain in enumerate(task_domain.tolist())
        if domain in domains
    ]
    if args.limit_tasks:
        task_indices = task_indices[: args.limit_tasks]
    started = time.monotonic()
    for order, task_index in enumerate(task_indices, start=1):
        domain = task_domain[task_index]
        video = task_video[task_index]
        exp_id = task_exp_id[task_index]
        frames = metas[domain][video]["frames"]
        with np.load(task_full_path[task_index], allow_pickle=True) as z:
            masks = _unpack(z["masks"])
        task_rows = np.flatnonzero(frame_task == task_index)
        if len(task_rows) != len(masks):
            raise RuntimeError(("frame alignment", task_index))
        row_by_pos = {
            int(frame_pos[row]): int(row) for row in task_rows.tolist()
        }
        for pos in range(len(masks)):
            frame = frames[pos]
            selected = [
                candidate
                for candidate in range(4)
                if nonempty[task_rows[pos], candidate]
                and area_frac[task_rows[pos], candidate] < args.area_threshold
            ]
            if not selected:
                continue
            path = JPEG_ROOTS[domain] / video / f"{frame}.jpg"
            with Image.open(path) as image:
                image = image.convert("RGB")
                for candidate in selected:
                    box = _bbox(masks[pos, candidate])
                    if box is None:
                        continue
                    weights = F.interpolate(
                        torch.from_numpy(
                            masks[pos, candidate].astype(np.float32)
                        )[None, None],
                        size=(16, 16),
                        mode="area",
                    )[0, 0].numpy()
                    total = float(weights.sum())
                    if total <= 0:
                        continue
                    crop_images.append(_crop(image, box))
                    mask_weights.append(weights / total)
                    rows.append(row_by_pos[pos])
                    candidates.append(candidate)
        if order % 25 == 0 or order == len(task_indices):
            print(
                json.dumps(
                    {
                        "tasks_done": order,
                        "tasks_total": len(task_indices),
                        "roi_crops": len(rows),
                        "elapsed_s": round(time.monotonic() - started, 1),
                    }
                ),
                flush=True,
            )
    if rows:
        cls_values, masked_values = _embed_crops(
            crop_images, mask_weights, model, device, args.batch_size
        )
    else:
        cls_values = np.zeros((0, 384), dtype=np.float16)
        masked_values = np.zeros((0, 384), dtype=np.float16)
    payload = {
        "row": np.asarray(rows, dtype=np.int32),
        "candidate": np.asarray(candidates, dtype=np.int8),
        "area_frac": area_frac[
            np.asarray(rows, dtype=np.int64),
            np.asarray(candidates, dtype=np.int64),
        ].astype(np.float16)
        if rows
        else np.zeros(0, dtype=np.float16),
        "cls": cls_values,
        "masked": masked_values,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **payload)
    summary = {
        "dataset": str(args.dataset),
        "domains": sorted(domains),
        "area_threshold": float(args.area_threshold),
        "tasks": len(task_indices),
        "roi_crops": len(rows),
        "unique_frames": len(set(rows)),
        "cls_dim": 384,
        "elapsed_s": round(time.monotonic() - started, 1),
    }
    (args.out.parent / "roi_manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
