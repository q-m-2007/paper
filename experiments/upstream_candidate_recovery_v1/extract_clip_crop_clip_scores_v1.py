#!/usr/bin/env python3
"""Extract frozen CLIP crop alignment scores for causal clip tracklets.

For each current-clip tracklet, a representative frame is selected only from
frames where the frozen P1 mask is nonempty. Candidate and P1 mask crops are
encoded by the frozen CLIP image encoder and compared with the expression
embedding. No future clip, GT, or online LLM is used.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import spacy
import torch


os.environ.setdefault("HF_HOME", "/mnt/data0/qiaomai/Documents/cache/hf")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from transformers import (  # noqa: E402
    CLIPModel,
    CLIPTokenizerFast,
)


cv2.setNumThreads(1)

DOC = Path("/mnt/data0/qiaomai/Documents")
ROOT = DOC / "reports/upstream_candidate_recovery_v1"
TASKS = DOC / "reports/p1_rgle_v11/out/d17_baseline/tasks.json"
META = DOC / "data/MeViS_v1/train/meta_expressions.json"
DATA_ROOT = DOC / "data/MeViS_v1/train"
FROZEN = (
    DOC
    / "reports/p2_identity_metric_v1/k8_always_train529_v1/tasks/"
    "cache249_plus_extra200_plus_v3"
)
DEFAULT_TRACK_DIR = (
    ROOT / "clip_reseed_full409_linked_union_static_v1"
)
CLIP_SIZE = 8
IMAGE_MEAN = np.asarray(
    [0.48145466, 0.4578275, 0.40821073], dtype=np.float32
)
IMAGE_STD = np.asarray(
    [0.26862954, 0.26130258, 0.27577711], dtype=np.float32
)


def unpack96(packed: np.ndarray) -> np.ndarray:
    packed = np.asarray(packed, dtype=np.uint8)
    if packed.shape[-1] == 1152:
        reshaped = packed.reshape(*packed.shape[:-1], 96, 12)
    elif packed.shape[-2:] == (96, 12):
        reshaped = packed
    else:
        raise ValueError(f"unexpected packed shape: {packed.shape}")
    return np.unpackbits(
        reshaped, axis=-1, bitorder="big"
    )[..., :96].astype(bool)


def square_bbox(
    mask: np.ndarray,
    width: int,
    height: int,
    context: float = 0.08,
) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    x0 = float(xs.min()) / 96.0 * width
    x1 = (float(xs.max()) + 1.0) / 96.0 * width
    y0 = float(ys.min()) / 96.0 * height
    y1 = (float(ys.max()) + 1.0) / 96.0 * height
    bw = max(x1 - x0, 1.0)
    bh = max(y1 - y0, 1.0)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    side = max(bw, bh) * (1.0 + 2.0 * context)
    side = max(side, 8.0)
    xa = int(math.floor(max(cx - side / 2.0, 0.0)))
    ya = int(math.floor(max(cy - side / 2.0, 0.0)))
    xb = int(math.ceil(min(cx + side / 2.0, float(width))))
    yb = int(math.ceil(min(cy + side / 2.0, float(height))))
    if xb <= xa or yb <= ya:
        return None
    return xa, ya, xb, yb


def crop_to_clip_tensor(
    image: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> np.ndarray:
    x0, y0, x1, y1 = bbox
    crop = image[y0:y1, x0:x1]
    if crop.size == 0:
        crop = np.zeros((224, 224, 3), dtype=np.uint8)
    else:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crop = cv2.resize(
            crop, (224, 224), interpolation=cv2.INTER_CUBIC
        ).astype(np.float32)
        crop = (crop / 255.0 - IMAGE_MEAN) / IMAGE_STD
        crop = np.transpose(crop, (2, 0, 1))
    return crop.astype(np.float32)


def normalize_rows(values: torch.Tensor) -> torch.Tensor:
    return values / values.norm(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)


def encode_text(
    model: CLIPModel,
    tokenizer: CLIPTokenizerFast,
    text: str,
    device: torch.device,
) -> torch.Tensor:
    encoded = tokenizer(
        [text],
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.inference_mode():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            features = model.get_text_features(**encoded)
    return normalize_rows(features.float()).cpu()


@torch.inference_mode()
def encode_images(
    model: CLIPModel,
    tensors: list[np.ndarray],
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    if not tensors:
        return np.zeros((0, 512), dtype=np.float32)
    outputs = []
    for start in range(0, len(tensors), batch_size):
        values = torch.from_numpy(
            np.stack(tensors[start : start + batch_size], axis=0)
        ).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            feats = model.get_image_features(pixel_values=values)
        outputs.append(
            normalize_rows(feats.float()).cpu().numpy()
        )
    return np.concatenate(outputs, axis=0)


def select_tasks(
    tasks: list[dict],
    task_indices: list[int] | None,
    shard_index: int,
    shard_count: int,
) -> list[int]:
    if task_indices:
        selected = list(task_indices)
    else:
        selected = [
            index
            for index, task in enumerate(tasks)
            if int(task.get("fold", -1)) in {1, 2, 3, 4}
        ]
    return [
        index
        for position, index in enumerate(selected)
        if position % shard_count == shard_index
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track-dir", type=Path, default=DEFAULT_TRACK_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, default=TASKS)
    parser.add_argument("--meta", type=Path, default=META)
    parser.add_argument("--video-root", type=Path, default=DATA_ROOT / "JPEGImages")
    parser.add_argument("--frozen-dir", type=Path, default=FROZEN)
    parser.add_argument("--task-indices", type=int, nargs="*")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.shard_count <= 0 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("invalid shard configuration")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible not in {None, "1", "2", "3"}:
        raise RuntimeError(
            f"CLIP extraction is restricted to GPU1-3, got {visible!r}"
        )
    device = torch.device("cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tasks = json.loads(args.tasks.read_text())
    meta = json.loads(args.meta.read_text())["videos"]
    frozen_tasks = json.loads(
        (args.frozen_dir / "tasks.json").read_text()
    )
    frozen_lookup = {
        (str(task["video"]), str(task["exp_id"])): index
        for index, task in enumerate(frozen_tasks)
    }
    selected = select_tasks(
        tasks,
        args.task_indices,
        args.shard_index,
        args.shard_count,
    )

    torch.set_num_threads(4)
    model = CLIPModel.from_pretrained(
        "openai/clip-vit-base-patch32",
        local_files_only=True,
    ).to(device).eval()
    tokenizer = CLIPTokenizerFast.from_pretrained(
        "openai/clip-vit-base-patch32",
        local_files_only=True,
    )
    nlp = spacy.load("en_core_web_sm")

    for order, task_index in enumerate(selected, 1):
        task_path = args.track_dir / (
            f"task_{task_index:04d}_sam3_points.npz"
        )
        output_path = args.output_dir / (
            f"task_{task_index:04d}_clip_scores.npz"
        )
        if output_path.exists():
            print(
                json.dumps(
                    {
                        "order": order,
                        "total": len(selected),
                        "task": task_index,
                        "skipped_existing": True,
                    }
                ),
                flush=True,
            )
            continue

        task = tasks[task_index]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        n_frames = int(task["frames"])
        frame_names = [
            str(value) for value in meta[video]["frames"]
        ]
        caption = str(
            meta[video]["expressions"][exp_id]["exp"]
        )
        doc = nlp(caption)
        motion_words = [
            token.text
            for token in doc
            if token.pos_ in {"VERB", "ADV"}
        ]
        full_text = encode_text(model, tokenizer, caption, device)[0]
        if motion_words:
            motion_text = encode_text(
                model, tokenizer, " ".join(motion_words), device
            )[0]
        else:
            motion_text = full_text

        frozen_index = frozen_lookup[(video, exp_id)]
        with np.load(
            args.frozen_dir
            / "task_masks"
            / f"{frozen_index:04d}.npz",
            allow_pickle=False,
        ) as frozen:
            p1_masks = unpack96(frozen["p1_masks"])[:n_frames]

        with np.load(task_path, allow_pickle=False) as archive:
            positions = archive["frame_pos"].astype(np.int64)
            object_ids = archive["obj_id"].astype(np.int64)
            clip_ids = archive["clip_id"].astype(np.int64)
            packed_masks = archive["packed_masks"]
        masks = unpack96(packed_masks)
        nonempty = masks.reshape(len(masks), -1).any(axis=1)

        p1_nonempty = p1_masks.reshape(len(p1_masks), -1).any(axis=1)
        tracklets: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        clip_id_by_key: dict[tuple[int, int, int], int] = {}
        for record_index, pos in enumerate(positions.tolist()):
            pos = int(pos)
            if not bool(nonempty[record_index]):
                continue
            if not bool(p1_nonempty[pos]):
                continue
            raw_clip = int(clip_ids[record_index])
            if raw_clip >= 100000:
                online_clip = raw_clip - 100000
            else:
                online_clip = pos // CLIP_SIZE
            key = (
                online_clip,
                int(object_ids[record_index]),
                raw_clip,
            )
            tracklets[key].append(record_index)
            clip_id_by_key[key] = raw_clip

        # Group representative work by current clip.
        clips: dict[int, list[tuple[tuple[int, int, int], int]]] = defaultdict(list)
        for key, record_indices in tracklets.items():
            online_clip = key[0]
            rep_record = max(
                record_indices,
                key=lambda index: (
                    int(masks[index].sum()),
                    -int(positions[index]),
                ),
            )
            clips[online_clip].append((key, rep_record))

        output_rows = []
        for online_clip, entries in sorted(clips.items()):
            candidate_tensors = []
            candidate_meta = []
            frame_cache: dict[int, np.ndarray] = {}
            for key, record_index in entries:
                pos = int(positions[record_index])
                if pos not in frame_cache:
                    image_path = (
                        args.video_root
                        / video
                        / f"{frame_names[pos]}.jpg"
                    )
                    image = cv2.imread(str(image_path))
                    if image is None:
                        raise FileNotFoundError(image_path)
                    frame_cache[pos] = image
                image = frame_cache[pos]
                height, width = image.shape[:2]
                bbox = square_bbox(
                    masks[record_index], width, height
                )
                if bbox is None:
                    continue
                candidate_tensors.append(
                    crop_to_clip_tensor(image, bbox)
                )
                candidate_meta.append(
                    {
                        "key": key,
                        "pos": pos,
                        "area": float(
                            masks[record_index].mean()
                        ),
                        "bbox": bbox,
                    }
                )
            if not candidate_meta:
                continue

            unique_positions = sorted(
                {row["pos"] for row in candidate_meta}
            )
            p1_index = {}
            p1_tensors = []
            for pos in unique_positions:
                image = frame_cache[pos]
                height, width = image.shape[:2]
                bbox = square_bbox(
                    p1_masks[pos], width, height
                )
                if bbox is None:
                    p1_index[pos] = None
                    continue
                p1_index[pos] = len(p1_tensors)
                p1_tensors.append(crop_to_clip_tensor(image, bbox))

            candidate_emb = encode_images(
                model,
                candidate_tensors,
                device,
                batch_size=args.batch_size,
            )
            p1_emb = encode_images(
                model,
                p1_tensors,
                device,
                batch_size=args.batch_size,
            )
            full_text_np = full_text.numpy()
            motion_text_np = motion_text.numpy()
            for row, embedding in zip(candidate_meta, candidate_emb):
                pos = int(row["pos"])
                p1_pos = p1_index.get(pos)
                if p1_pos is None:
                    continue
                base = p1_emb[p1_pos]
                full_c = float(np.dot(embedding, full_text_np))
                full_p = float(np.dot(base, full_text_np))
                motion_c = float(
                    np.dot(embedding, motion_text_np)
                )
                motion_p = float(
                    np.dot(base, motion_text_np)
                )
                online_clip, object_id, raw_clip = row["key"]
                output_rows.append(
                    {
                        "online_clip": int(online_clip),
                        "object_id": int(object_id),
                        "raw_clip_id": int(raw_clip),
                        "rep_pos": int(pos),
                        "rep_area": float(row["area"]),
                        "full_cos": full_c,
                        "full_p1_cos": full_p,
                        "full_diff": full_c - full_p,
                        "motion_cos": motion_c,
                        "motion_p1_cos": motion_p,
                        "motion_diff": motion_c - motion_p,
                        "has_motion_words": int(bool(motion_words)),
                    }
                )

        if not output_rows:
            output_rows = [
                {
                    "online_clip": -1,
                    "object_id": -1,
                    "raw_clip_id": -1,
                    "rep_pos": -1,
                    "rep_area": 0.0,
                    "full_cos": 0.0,
                    "full_p1_cos": 0.0,
                    "full_diff": 0.0,
                    "motion_cos": 0.0,
                    "motion_p1_cos": 0.0,
                    "motion_diff": 0.0,
                    "has_motion_words": 0,
                }
            ]
        arrays = {
            key: np.asarray(
                [row[key] for row in output_rows]
            )
            for key in output_rows[0]
        }
        np.savez_compressed(
            output_path,
            task=np.asarray(task_index, dtype=np.int64),
            **arrays,
        )
        print(
            json.dumps(
                {
                    "order": order,
                    "total": len(selected),
                    "task": task_index,
                    "clips": len(clips),
                    "tracklets": len(output_rows),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
