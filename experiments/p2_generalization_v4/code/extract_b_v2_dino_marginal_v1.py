#!/usr/bin/env python3
"""Extract causal DINO evidence for the marginal P2-B region E."""

from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
REPORT_ROOT = DOC_ROOT / "reports/P2_GENERALIZATION_V4"
TABLE = REPORT_ROOT / "out/b_v2_feature_tables_v2.npz"
DINO_WEIGHTS = DOC_ROOT / "weights/dinov2_vits14_pretrain.pth"
OUT = REPORT_ROOT / "out/b_v2_dino_features.npz"

IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)

DINO_FEATURE_NAMES = [
    "dino_extra_p1_cos",
    "dino_extra_union_cos",
    "dino_extra_hist_p1_margin",
    "dino_union_hist_p1_margin",
    "dino_extra_hist_union_cos",
    "dino_extra_hist_union_margin",
    "dino_hist_available",
]
DOMAINS = ("train529", "fresh70", "davis", "ytvos")


def load_dino(device: torch.device):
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
    n_tokens = pos.shape[1] - 1
    grid = int(round(n_tokens ** 0.5))
    grid_pos = pos[:, 1:].reshape(
        1, grid, grid, 384
    ).permute(0, 3, 1, 2)
    grid_pos = F.interpolate(
        grid_pos,
        size=(16, 16),
        mode="bicubic",
        align_corners=False,
    ).permute(0, 2, 3, 1).reshape(1, 256, 384)
    state["pos_embed"] = torch.cat(
        [pos[:, :1], grid_pos], dim=1
    )
    model.load_state_dict(state, strict=False)
    return model.to(device).eval()


def unpack_masks(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed, axis=-1).reshape(
        len(packed), 96, 96
    ).astype(bool)


def prepare_union_crop(
    image: np.ndarray,
    p1: np.ndarray,
    always: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    extra = always & ~p1
    if not p1.any() or not extra.any():
        return None
    union = p1 | always
    height, width = image.shape[:2]
    ys, xs = np.nonzero(union)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    margin_x = max(4, int(0.08 * (x1 - x0)))
    margin_y = max(4, int(0.08 * (y1 - y0)))
    x0, x1 = max(0, x0 - margin_x), min(96, x1 + margin_x)
    y0, y1 = max(0, y0 - margin_y), min(96, y1 + margin_y)
    ix0 = max(0, int(math.floor(x0 * width / 96.0)))
    ix1 = min(
        width, max(ix0 + 1, int(math.ceil(x1 * width / 96.0)))
    )
    iy0 = max(0, int(math.floor(y0 * height / 96.0)))
    iy1 = min(
        height, max(iy0 + 1, int(math.ceil(y1 * height / 96.0)))
    )
    p1_crop = p1[y0:y1, x0:x1].astype(np.float32)
    extra_crop = extra[y0:y1, x0:x1].astype(np.float32)
    wp = cv2.resize(p1_crop, (16, 16), interpolation=cv2.INTER_AREA)
    we = cv2.resize(
        extra_crop, (16, 16), interpolation=cv2.INTER_AREA
    )
    wu = wp + we
    crop = cv2.resize(
        image[iy0:iy1, ix0:ix1],
        (224, 224),
        interpolation=cv2.INTER_CUBIC,
    ).astype(np.float32) / 255.0
    crop = (crop - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(crop, (2, 0, 1)), wp, we, wu


def prepare_task(
    task_idx: int,
    task: dict,
    mask_path: Path,
    frame_names: list[str],
    image_dir: Path,
    target_rows: dict[int, int],
) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    with np.load(mask_path, allow_pickle=True) as z:
        p1 = unpack_masks(z["p1_masks"])
        always = unpack_masks(z["always_masks"])
        frame_pos = z["frame_pos"].astype(np.int64)
    mask_index = {
        int(pos): i for i, pos in enumerate(frame_pos)
    }
    entries = []
    for pos, local_row in target_rows.items():
        if pos not in mask_index:
            continue
        image_path = image_dir / f"{frame_names[pos]}.jpg"
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask_i = mask_index[pos]
        prepared = prepare_union_crop(
            image, p1[mask_i], always[mask_i]
        )
        if prepared is None:
            continue
        crop, wp, we, wu = prepared
        entries.append((local_row, crop, wp, we, wu))
    return entries


@torch.inference_mode()
def extract_domain(
    domain: str,
    table: np.lib.npyio.NpzFile,
    model,
    device: torch.device,
) -> np.ndarray:
    configs = {
        "train529": {
            "tasks": (
                DOC_ROOT
                / "reports/p2_identity_metric_v1/"
                "k8_always_train529_v1/tasks/"
                "cache249_plus_extra200_plus_v3/tasks.json"
            ),
            "masks": (
                DOC_ROOT
                / "reports/p2_identity_metric_v1/"
                "k8_always_train529_v1/tasks/"
                "cache249_plus_extra200_plus_v3/task_masks"
            ),
            "data_root": DOC_ROOT / "data/MeViS_v1/train",
        },
        "fresh70": {
            "tasks": (
                DOC_ROOT
                / "reports/mevis_generalization_v1/"
                "work70x1/main/p1/tasks.json"
            ),
            "masks": (
                DOC_ROOT
                / "reports/mevis_generalization_v1/"
                "work70x1/main/p2/k8_always/task_masks"
            ),
            "data_root": DOC_ROOT / "data/MeViS_v1/train",
        },
        "davis": {
            "tasks": (
                DOC_ROOT
                / "reports/p1p2_zero_empty_cross_dataset_v1/"
                "davis/main/p1/tasks.json"
            ),
            "masks": (
                DOC_ROOT
                / "reports/p1p2_zero_empty_cross_dataset_v1/"
                "davis/main/p2/k8_always/task_masks"
            ),
            "data_root": DOC_ROOT / "data/MeViS_v1/cross_davis17_valid",
        },
        "ytvos": {
            "tasks": (
                DOC_ROOT
                / "reports/p1p2_zero_empty_cross_dataset_v1/"
                "ytvos/main/p1/tasks.json"
            ),
            "masks": (
                DOC_ROOT
                / "reports/p1p2_zero_empty_cross_dataset_v1/"
                "ytvos/main/p2/k8_always/task_masks"
            ),
            "data_root": DOC_ROOT / "data/MeViS_v1/cross_ytvos_1fps_valid",
        },
    }
    cfg = configs[domain]
    tasks = json.loads(cfg["tasks"].read_text())
    meta = json.loads(
        (cfg["data_root"] / "meta_expressions.json").read_text()
    )["videos"]
    task_ids = table[f"{domain}__task"].astype(np.int64)
    frame_pos = table[f"{domain}__frame_pos"].astype(np.int64)
    e_area = table[f"{domain}__e_area"].astype(np.int64)
    rows_by_task: dict[int, dict[int, int]] = {}
    for local_row, (ti, pos, area) in enumerate(
        zip(task_ids, frame_pos, e_area)
    ):
        if area <= 0:
            continue
        rows_by_task.setdefault(int(ti), {})[int(pos)] = local_row

    n = len(task_ids)
    p1_vec = np.zeros((n, 384), dtype=np.float16)
    extra_vec = np.zeros((n, 384), dtype=np.float16)
    union_vec = np.zeros((n, 384), dtype=np.float16)
    batch_images = []
    batch_p = []
    batch_e = []
    batch_u = []
    batch_dest = []

    def flush() -> None:
        if not batch_dest:
            return
        x = torch.from_numpy(np.stack(batch_images)).to(device)
        wp = torch.from_numpy(np.stack(batch_p)).to(device)
        we = torch.from_numpy(np.stack(batch_e)).to(device)
        wu = torch.from_numpy(np.stack(batch_u)).to(device)
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16
        ):
            tokens = model.forward_features(x)
        patches = tokens.float()[:, 1:].reshape(-1, 16, 16, 384)
        vectors = []
        for weight in (wp, we, wu):
            denom = weight.sum((1, 2)).clamp_min(1e-6)
            vector = (
                (patches * weight[..., None]).sum((1, 2))
                / denom[:, None]
            )
            vectors.append(
                F.normalize(vector, dim=-1).cpu().numpy().astype(np.float16)
            )
        for i, row in enumerate(batch_dest):
            p1_vec[row] = vectors[0][i]
            extra_vec[row] = vectors[1][i]
            union_vec[row] = vectors[2][i]
        batch_images.clear()
        batch_p.clear()
        batch_e.clear()
        batch_u.clear()
        batch_dest.clear()

    started = time.monotonic()
    chunk = 16
    with ThreadPoolExecutor(max_workers=16) as pool:
        for start in range(0, len(tasks), chunk):
            end = min(len(tasks), start + chunk)
            futures = []
            for ti in range(start, end):
                if ti not in rows_by_task:
                    futures.append(None)
                    continue
                task = tasks[ti]
                video = str(task["video"])
                futures.append(
                    pool.submit(
                        prepare_task,
                        ti,
                        task,
                        cfg["masks"] / f"{ti:04d}.npz",
                        list(meta[video]["frames"]),
                        cfg["data_root"] / "JPEGImages" / video,
                        rows_by_task[ti],
                    )
                )
            for future in futures:
                if future is None:
                    continue
                for row, crop, wp, we, wu in future.result():
                    batch_images.append(crop)
                    batch_p.append(wp)
                    batch_e.append(we)
                    batch_u.append(wu)
                    batch_dest.append(row)
                    if len(batch_dest) >= 128:
                        flush()
            if (start // chunk + 1) % 20 == 0 or end == len(tasks):
                print(
                    f"[b-v2-dino] {domain} tasks={end}/{len(tasks)} "
                    f"elapsed={time.monotonic() - started:.1f}s",
                    flush=True,
                )
    flush()

    features = np.zeros((n, len(DINO_FEATURE_NAMES)), dtype=np.float32)
    order_by_task: dict[int, list[tuple[int, int]]] = {}
    for row, (ti, pos) in enumerate(zip(task_ids, frame_pos)):
        if e_area[row] <= 0:
            continue
        order_by_task.setdefault(int(ti), []).append((int(pos), row))

    for items in order_by_task.values():
        items.sort()
        history_p = []
        history_u = []
        for pos, row in items:
            p = p1_vec[row].astype(np.float32)
            e = extra_vec[row].astype(np.float32)
            u = union_vec[row].astype(np.float32)
            features[row, 0] = float(e @ p)
            features[row, 1] = float(e @ u)
            if history_p:
                proto_p = np.mean(history_p, axis=0)
                proto_p /= max(float(np.linalg.norm(proto_p)), 1e-8)
                proto_u = np.mean(history_u, axis=0)
                proto_u /= max(float(np.linalg.norm(proto_u)), 1e-8)
                e_p = float(e @ proto_p)
                p_p = float(p @ proto_p)
                u_p = float(u @ proto_p)
                e_u = float(e @ proto_u)
                p_u = float(p @ proto_u)
                features[row, 2] = e_p - p_p
                features[row, 3] = u_p - p_p
                features[row, 4] = e_u
                features[row, 5] = e_u - p_u
                features[row, 6] = 1.0
            history_p.append(p)
            history_u.append(u)
            if len(history_p) > 8:
                history_p = history_p[-8:]
                history_u = history_u[-8:]
    return np.nan_to_num(
        features, nan=0.0, posinf=1e6, neginf=-1e6
    ).astype(np.float32)


@torch.inference_mode()
def main() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in {"2", "3"}:
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be physical GPU 2 or 3")
    torch.cuda.set_device(0)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    device = torch.device("cuda")
    model = load_dino(device)
    table = np.load(TABLE, allow_pickle=True)
    payload = {}
    for domain in DOMAINS:
        features = extract_domain(domain, table, model, device)
        payload[f"{domain}__x_dino"] = features
        print(
            domain,
            features.shape,
            "finite",
            bool(np.isfinite(features).all()),
            flush=True,
        )
    payload["feature_names_dino"] = np.asarray(DINO_FEATURE_NAMES)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **payload)
    print(OUT, flush=True)


if __name__ == "__main__":
    main()
