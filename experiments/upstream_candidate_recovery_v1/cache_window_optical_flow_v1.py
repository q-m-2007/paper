#!/usr/bin/env python3
"""Cache causal DIS optical-flow features for P1 and 15 query trajectories."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import cv2
import numpy as np
import torch
import torch.nn.functional as F


REMOTE_RECOVERY = Path(
    "/mnt/data0/qiaomai/Documents/reports/upstream_candidate_recovery_v1"
)
sys.path.insert(0, str(REMOTE_RECOVERY))

import evaluate_referdino_p1_reference_joint_v1 as ev  # noqa: E402
import train_referdino_causal_finetune_v1 as base  # noqa: E402
import train_referdino_p1_reference_joint_v1 as joint  # noqa: E402
from cache_window_trajectory_features_v1 import (  # noqa: E402
    canonical_windows,
)


cv2.setNumThreads(1)

FLOW_FEATURE_NAMES = [
    "flow_vx",
    "flow_vy",
    "flow_mag",
    "flow_resid",
    "flow_radial",
    "area_log_change",
    "q_still_mag",
    "q_dir_dot",
    "q_dir_absdot",
    "q_toward_radial",
    "q_move_mag",
    "relative_mag",
    "speed_rank",
    "bg_vx",
    "bg_vy",
    "bg_mag",
]

QPAT = (
    ("still", r"\b(still|stationary|parked|motionless|unmoving|"
              r"without moving|not moving|stays?|standing|lying|"
              r"sitting|crouched|remained|remaining)\b"),
    ("left", r"\b(left|leftward|leftwards|leftmost)\b"),
    ("right", r"\b(right|rightward|rightwards|rightmost)\b"),
    ("up", r"\b(up|upward|upwards)\b"),
    ("down", r"\b(down|downward|downwards|below|bottom)\b"),
    ("toward", r"\b(towards?|approaching|advancing|coming|closer)\b"),
    ("away", r"\b(away|receding|leaving|distant|far-off|far away)\b"),
    ("move", r"\b(moving|move|moves|walking|walk|runs?|running|"
             r"swimming|swim|flying|fly|going|goes|turning|turn|"
             r"jumping|jumps|climbing|climbs|drinking|eating|fighting)\b"),
)


def text_flags(caption: str) -> dict[str, float]:
    text = caption.lower()
    return {
        name: float(bool(re.search(pattern, text)))
        for name, pattern in QPAT
    }


def grayscale_clip(images: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(
        [0.485, 0.456, 0.406],
        device=images.device,
    )[None, :, None, None]
    std = torch.tensor(
        [0.229, 0.224, 0.225],
        device=images.device,
    )[None, :, None, None]
    rgb = (images.float() * std + mean).clamp(0, 1)
    gray = (
        0.299 * rgb[:, 0]
        + 0.587 * rgb[:, 1]
        + 0.114 * rgb[:, 2]
    )
    gray = F.interpolate(
        gray[:, None],
        size=(192, 192),
        mode="bilinear",
        align_corners=False,
    )[:, 0]
    return (
        gray.detach().cpu().numpy() * 255.0
    ).round().astype(np.uint8)


def optical_flow_features(
    images: torch.Tensor,
    query_masks_96: np.ndarray,
    p1_masks_96: np.ndarray,
    caption: str,
) -> np.ndarray:
    gray = grayscale_clip(images)
    t_count = gray.shape[0]
    flow_fields = np.zeros(
        (t_count, 192, 192, 2), dtype=np.float32
    )
    engine = cv2.DISOpticalFlow_create(
        cv2.DISOPTICAL_FLOW_PRESET_FAST
    )
    for t in range(1, t_count):
        flow_fields[t] = engine.calc(
            gray[t], gray[t - 1], None
        )
    ring = np.zeros((192, 192), dtype=bool)
    ring[:24] = True
    ring[-24:] = True
    ring[:, :24] = True
    ring[:, -24:] = True
    background = np.zeros(
        (t_count, 2), dtype=np.float32
    )
    for t in range(1, t_count):
        background[t] = (
            np.median(flow_fields[t][ring], axis=0)
            / 192.0
        )
    trajectory_masks = np.concatenate(
        [
            p1_masks_96[:, None],
            query_masks_96,
        ],
        axis=1,
    )
    masks_192 = F.interpolate(
        torch.from_numpy(
            trajectory_masks.astype(np.float32)
        ).reshape(-1, 1, 96, 96),
        size=(192, 192),
        mode="nearest",
    ).reshape(t_count, 16, 192, 192).numpy() > 0.5
    flags = text_flags(caption)
    direction_x = flags["right"] - flags["left"]
    direction_y = flags["down"] - flags["up"]
    toward_sign = flags["toward"] - flags["away"]
    yy, xx = np.mgrid[:192, :192]
    xx = (xx + 0.5) / 192.0
    yy = (yy + 0.5) / 192.0
    output = np.zeros(
        (t_count, 16, len(FLOW_FEATURE_NAMES)),
        dtype=np.float32,
    )
    for t in range(t_count):
        output[t, :, 13:16] = [
            background[t, 0],
            background[t, 1],
            float(np.linalg.norm(background[t])),
        ]
        if t == 0:
            continue
        flow = flow_fields[t] / 192.0
        for trajectory in range(16):
            mask = masks_192[t, trajectory]
            area = float(mask.mean())
            if not mask.any():
                output[t, trajectory, 5] = 0.0
                continue
            world = -(flow[mask] - background[t])
            median = np.median(
                world, axis=0
            ).astype(np.float32)
            vx, vy = float(median[0]), float(median[1])
            magnitude = float(np.hypot(vx, vy))
            residual = float(
                np.linalg.norm(world - median, axis=1).mean()
            )
            cx = float(xx[mask].mean())
            cy = float(yy[mask].mean())
            radial = float(
                (
                    (xx[mask] - cx) * world[:, 0]
                    + (yy[mask] - cy) * world[:, 1]
                ).mean()
            )
            previous_area = float(
                masks_192[t - 1, trajectory].mean()
            )
            area_log_change = float(
                np.log((area + 1e-4) / (previous_area + 1e-4))
            )
            dir_dot = direction_x * vx + direction_y * vy
            output[t, trajectory] = [
                vx,
                vy,
                magnitude,
                residual,
                radial,
                area_log_change,
                flags["still"] * magnitude,
                dir_dot,
                abs(dir_dot),
                toward_sign * radial,
                flags["move"] * magnitude,
                0.0,
                0.0,
                background[t, 0],
                background[t, 1],
                float(np.linalg.norm(background[t])),
            ]
        magnitudes = output[t, :, 2]
        output[t, :, 11] = magnitudes - (
            magnitudes.sum() - magnitudes
        ) / 15.0
        order = np.argsort(np.argsort(magnitudes))
        output[t, :, 12] = order / 15.0
    return output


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
    windows = canonical_windows(
        tasks,
        None if args.only_folds is None else set(args.only_folds),
    )
    selected = [
        window
        for window in windows
        if int(window["global_tid"]) % args.shard_count
        == args.shard_index
    ]
    if args.limit_windows > 0:
        selected = selected[: args.limit_windows]
    runner = ev.build_model_and_runner(
        args.checkpoint, device, load_utility=False
    )
    rows = {
        "flow_features": [],
        "global_tid": [],
        "fold": [],
        "owner_start": [],
        "context_start": [],
        "positions": [],
        "owned": [],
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
        pred_masks = outputs["pred_masks"][0]
        pred_96 = F.interpolate(
            pred_masks.reshape(
                -1, 1,
                pred_masks.shape[-2], pred_masks.shape[-1]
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
        query_masks_96 = (
            torch.sigmoid(pred_96).cpu().numpy() > 0.5
        )
        p1_masks_96 = np.stack(
            [
                p1_lookup[
                    (video, exp_id, context_start + offset)
                ] > 0.5
                for offset in range(8)
            ],
            axis=0,
        )
        flow = optical_flow_features(
            images,
            query_masks_96,
            p1_masks_96,
            target["caption"],
        )
        rows["flow_features"].append(
            flow.astype(np.float16)
        )
        rows["global_tid"].append(tid)
        rows["fold"].append(int(window["fold"]))
        rows["owner_start"].append(int(window["owner_start"]))
        rows["context_start"].append(context_start)
        rows["positions"].append(
            np.asarray(window["positions"], dtype=np.int32)
        )
        rows["owned"].append(
            np.asarray(window["owned"], dtype=bool)
        )
        if order == 1 or order % 20 == 0 or order == len(selected):
            print(
                json.dumps(
                    {
                        "stage": "flow_cache",
                        "windows_done": order,
                        "windows_total": len(selected),
                        "elapsed_s": round(
                            time.monotonic() - started, 1
                        ),
                    }
                ),
                flush=True,
            )
        del outputs, pred_masks, pred_96

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / (
        f"flow_{args.shard_index:02d}.npz"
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
                "stage": "flow_cache_done",
                "windows": len(selected),
                "output": str(output),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
