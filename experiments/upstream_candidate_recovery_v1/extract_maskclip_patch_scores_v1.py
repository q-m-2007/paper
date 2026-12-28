#!/usr/bin/env python3
"""MaskCLIP-style frozen patch pooling for causal clip candidates.

Each current frame is encoded once by the frozen CLIP vision encoder.
Candidate and P1 masks are both pooled on the same 7x7 patch grid, removing
crop-scale bias. No future clip, GT, or online LLM is used.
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
import torch.nn.functional as F


os.environ.setdefault("HF_HOME", "/mnt/data0/qiaomai/Documents/cache/hf")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from transformers import CLIPModel, CLIPTokenizerFast  # noqa: E402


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
        [text], padding=True, truncation=True, return_tensors="pt"
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.inference_mode():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            features = model.get_text_features(**encoded)
    return normalize_rows(features.float()).cpu()


def load_image_tensor(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(
        image, (224, 224), interpolation=cv2.INTER_CUBIC
    ).astype(np.float32)
    image = (image / 255.0 - IMAGE_MEAN) / IMAGE_STD
    return np.transpose(image, (2, 0, 1)).astype(np.float32)


def fallback_bbox_weights(
    masks: torch.Tensor,
    grid: torch.Tensor,
) -> torch.Tensor:
    """Use bbox patch cells when a small mask disappears in 7x7 pooling."""
    empty = grid.flatten(1).sum(dim=1) <= 1e-6
    if not bool(empty.any()):
        return grid
    output = grid.clone()
    indices = torch.nonzero(empty, as_tuple=False).flatten().tolist()
    for index in indices:
        ys, xs = torch.nonzero(masks[index] > 0.5, as_tuple=False).T
        if ys.numel() == 0:
            output[index].fill_(1.0 / 49.0)
            continue
        y0 = int(torch.floor(ys.min().float() * 7 / 96).item())
        y1 = int(torch.floor(ys.max().float() * 7 / 96).item())
        x0 = int(torch.floor(xs.min().float() * 7 / 96).item())
        x1 = int(torch.floor(xs.max().float() * 7 / 96).item())
        weights = torch.zeros((7, 7), dtype=torch.float32)
        weights[
            max(y0, 0) : min(y1 + 1, 7),
            max(x0, 0) : min(x1 + 1, 7),
        ] = 1.0
        if weights.sum() <= 0:
            weights.fill_(1.0 / 49.0)
        output[index] = weights.flatten()
    return output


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


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track-dir", type=Path, default=DEFAULT_TRACK_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, default=TASKS)
    parser.add_argument("--meta", type=Path, default=META)
    parser.add_argument(
        "--video-root", type=Path, default=DATA_ROOT / "JPEGImages"
    )
    parser.add_argument("--frozen-dir", type=Path, default=FROZEN)
    parser.add_argument("--task-indices", type=int, nargs="*")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.shard_count <= 0 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("invalid shard configuration")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible not in {None, "1", "2", "3"}:
        raise RuntimeError(
            f"MaskCLIP extraction is restricted to GPU1-3, got {visible!r}"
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
        track_path = args.track_dir / (
            f"task_{task_index:04d}_sam3_points.npz"
        )
        output_path = args.output_dir / (
            f"task_{task_index:04d}_maskclip_scores.npz"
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
        caption = str(meta[video]["expressions"][exp_id]["exp"])
        doc = nlp(caption)
        motion_words = [
            token.text
            for token in doc
            if token.pos_ in {"VERB", "ADV"}
        ]
        full_text = encode_text(
            model, tokenizer, caption, device
        )[0].numpy()
        motion_text = (
            encode_text(
                model, tokenizer, " ".join(motion_words), device
            )[0].numpy()
            if motion_words
            else full_text
        )

        frozen_index = frozen_lookup[(video, exp_id)]
        with np.load(
            args.frozen_dir
            / "task_masks"
            / f"{frozen_index:04d}.npz",
            allow_pickle=False,
        ) as frozen:
            p1_masks = unpack96(frozen["p1_masks"])[:n_frames]
        with np.load(track_path, allow_pickle=False) as archive:
            positions = archive["frame_pos"].astype(np.int64)
            object_ids = archive["obj_id"].astype(np.int64)
            clip_ids = archive["clip_id"].astype(np.int64)
            packed_masks = archive["packed_masks"]
        masks = unpack96(packed_masks)
        nonempty = masks.reshape(len(masks), -1).any(axis=1)
        by_frame: dict[int, list[int]] = defaultdict(list)
        for record_index, pos in enumerate(positions.tolist()):
            if bool(nonempty[record_index]):
                by_frame[int(pos)].append(record_index)

        # Encode only frames that actually have a nonempty candidate.
        unique_positions = sorted(by_frame)
        frame_tokens: dict[int, torch.Tensor] = {}
        for start in range(0, len(unique_positions), args.batch_size):
            chunk_positions = unique_positions[
                start : start + args.batch_size
            ]
            tensors = []
            for pos in chunk_positions:
                tensors.append(
                    load_image_tensor(
                        args.video_root
                        / video
                        / f"{frame_names[pos]}.jpg"
                    )
                )
            pixel_values = torch.from_numpy(
                np.stack(tensors, axis=0)
            ).to(device)
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16
            ):
                hidden = model.vision_model(
                    pixel_values=pixel_values
                ).last_hidden_state
                patches = hidden[:, 1:, :]
                projected = model.visual_projection(patches)
            projected = normalize_rows(
                projected.float()
            ).cpu()
            for local_index, pos in enumerate(chunk_positions):
                frame_tokens[int(pos)] = projected[local_index]

        rows = []
        for pos in unique_positions:
            record_indices = by_frame[pos]
            patch_matrix = frame_tokens[pos]  # (49, 512)
            candidate_masks = torch.from_numpy(
                masks[record_indices].astype(np.float32)
            )
            candidate_grid = F.adaptive_avg_pool2d(
                candidate_masks[:, None, :, :], (7, 7)
            )[:, 0]
            candidate_weights = fallback_bbox_weights(
                candidate_masks, candidate_grid
            )
            candidate_embed = candidate_weights.flatten(1) @ (
                patch_matrix
            )
            candidate_embed = normalize_rows(
                candidate_embed / candidate_weights.flatten(1).sum(
                    dim=1, keepdim=True
                ).clamp_min(1e-6)
            )

            p1_mask_2d = torch.from_numpy(
                p1_masks[pos].astype(np.float32)
            )
            p1_grid = F.adaptive_avg_pool2d(
                p1_mask_2d[None, None, :, :], (7, 7)
            )[0, 0]
            p1_weights = fallback_bbox_weights(
                p1_mask_2d[None], p1_grid[None]
            )[0].flatten()
            p1_embed = p1_weights @ patch_matrix
            p1_embed = normalize_rows(
                (p1_embed / p1_weights.sum().clamp_min(1e-6))[None]
            )[0]
            p1_ring_grid = F.max_pool2d(
                p1_grid[None, None], kernel_size=3, stride=1, padding=1
            )[0, 0]
            p1_ring_weights = fallback_bbox_weights(
                p1_mask_2d[None], p1_ring_grid[None]
            )[0].flatten()
            p1_ring_embed = normalize_rows(
                (
                    p1_ring_weights @ patch_matrix
                    / p1_ring_weights.sum().clamp_min(1e-6)
                )[None]
            )[0]

            full_text_t = torch.from_numpy(
                full_text.astype(np.float32)
            )
            motion_text_t = torch.from_numpy(
                motion_text.astype(np.float32)
            )
            mask_full_cos = candidate_embed @ full_text_t
            mask_motion_cos = candidate_embed @ motion_text_t
            p1_mask_full_cos = float(p1_embed @ full_text_t)
            p1_mask_motion_cos = float(
                p1_embed @ motion_text_t
            )

            ring_grid = F.max_pool2d(
                candidate_grid[:, None, :, :],
                kernel_size=3,
                stride=1,
                padding=1,
            )[:, 0]
            ring_weights = fallback_bbox_weights(
                candidate_masks, ring_grid
            )
            ring_embed = ring_weights.flatten(1) @ patch_matrix
            ring_embed = normalize_rows(
                ring_embed / ring_weights.flatten(1).sum(
                    dim=1, keepdim=True
                ).clamp_min(1e-6)
            )
            ring_full_cos = ring_embed @ full_text_t
            ring_motion_cos = ring_embed @ motion_text_t
            p1_ring_full_cos = float(p1_ring_embed @ full_text_t)
            p1_ring_motion_cos = float(
                p1_ring_embed @ motion_text_t
            )

            for local_index, record_index in enumerate(record_indices):
                raw_clip = int(clip_ids[record_index])
                rows.append(
                    {
                        "frame_pos": int(pos),
                        "obj_id": int(object_ids[record_index]),
                        "clip_id": int(raw_clip),
                        "source": int(raw_clip >= 100000),
                        "mask_full_cos": float(
                            mask_full_cos[local_index]
                        ),
                        "mask_full_p1_cos": p1_mask_full_cos,
                        "mask_full_diff": float(
                            mask_full_cos[local_index]
                        )
                        - p1_mask_full_cos,
                        "mask_motion_cos": float(
                            mask_motion_cos[local_index]
                        ),
                        "mask_motion_p1_cos": p1_mask_motion_cos,
                        "mask_motion_diff": float(
                            mask_motion_cos[local_index]
                        )
                        - p1_mask_motion_cos,
                        "ring_full_cos": float(
                            ring_full_cos[local_index]
                        ),
                        "ring_full_p1_cos": p1_ring_full_cos,
                        "ring_full_diff": float(
                            ring_full_cos[local_index]
                        )
                        - p1_ring_full_cos,
                        "ring_motion_cos": float(
                            ring_motion_cos[local_index]
                        ),
                        "ring_motion_p1_cos": p1_ring_motion_cos,
                        "ring_motion_diff": float(
                            ring_motion_cos[local_index]
                        )
                        - p1_ring_motion_cos,
                        "has_motion_words": int(bool(motion_words)),
                    }
                )

        output_arrays = {
            key: np.asarray([row[key] for row in rows])
            for key in rows[0]
        }
        np.savez_compressed(
            output_path,
            task=np.asarray(task_index, dtype=np.int64),
            **output_arrays,
        )
        print(
            json.dumps(
                {
                    "order": order,
                    "total": len(selected),
                    "task": task_index,
                    "frames": len(unique_positions),
                    "records": len(rows),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
