#!/usr/bin/env python3
"""Cache camera-compensated DIS motion features for clip selector nodes."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import re
from pathlib import Path

import cv2
import numpy as np


cv2.setNumThreads(1)
DOC = Path("/mnt/data0/qiaomai/Documents")
ROOT = DOC / "reports/upstream_candidate_recovery_v1"
DATA = ROOT / "clip_set_selector_v2/data_folds1to4_v2"
TASKS = DOC / "reports/p1_rgle_v11/out/d17_baseline/tasks.json"
FROZEN = (
    DOC
    / "reports/p2_identity_metric_v1/k8_always_train529_v1/tasks/"
    "cache249_plus_extra200_plus_v3"
)
SAM3 = DOC / "reports/sam3_causal_track_gate0_v1"
AMG = DOC / "reports/sam2_zoom_amg_triggered_v1"
DATA_ROOT = DOC / "data/MeViS_v1/train"
DEFAULT_OUTPUT = DATA / "node_motion_features_v1.npz"

FEATURE_NAMES = [
    "inst_vx",
    "inst_vy",
    "inst_mag",
    "inst_raw_mag",
    "inst_residual",
    "inst_radial",
    "inst_direction_consistency",
    "text_direction_dot",
    "text_direction_absdot",
    "text_toward_radial",
    "text_still_mag",
    "text_move_mag",
    "track_vx_mean",
    "track_vy_mean",
    "track_mag_mean",
    "track_radial_mean",
    "track_direction_consistency",
    "track_moving_fraction",
]

PATTERNS = {
    "still": r"\b(still|stationary|parked|motionless|unmoving|"
    r"without moving|not moving|stays?|standing|lying|sitting|"
    r"crouched|remained|remaining)\b",
    "left": r"\b(left|leftward|leftwards|leftmost)\b",
    "right": r"\b(right|rightward|rightwards|rightmost)\b",
    "up": r"\b(up|upward|upwards)\b",
    "down": r"\b(down|downward|downwards|below|bottom)\b",
    "toward": r"\b(towards?|approaching|advancing|coming|closer)\b",
    "away": r"\b(away|receding|leaving|distant|far-off|far away)\b",
    "move": r"\b(moving|move|moves|walking|walk|runs?|running|"
    r"swimming|swim|flying|fly|going|goes|turning|turn|"
    r"jumping|jumps|climbing|climbs|drinking|eating|fighting)\b",
}

STATE: dict = {}


def unpack96(packed: np.ndarray) -> np.ndarray:
    packed = np.asarray(packed, dtype=np.uint8)
    if packed.shape[-2:] == (96, 12):
        reshaped = packed
    elif packed.shape[-1] == 1152:
        reshaped = packed.reshape(*packed.shape[:-1], 96, 12)
    else:
        raise ValueError(("unexpected packed shape", packed.shape))
    return np.unpackbits(
        reshaped, axis=-1, bitorder="big"
    )[..., :96].astype(bool)


def init_worker(
    rows_by_video: dict,
    task_key_to_frozen: dict,
) -> None:
    STATE["rows_by_video"] = rows_by_video
    STATE["task_key_to_frozen"] = task_key_to_frozen
    STATE["tasks"] = json.loads(TASKS.read_text())
    STATE["meta"] = json.loads(
        (DATA_ROOT / "meta_expressions.json").read_text()
    )["videos"]


def flow_for_video(video: str, task_indices: set[int]) -> dict:
    task_map = STATE["tasks"]
    tasks = [
        (task_index, task_map[task_index])
        for task_index in sorted(task_indices)
    ]
    resources = {}
    for task_index, task in tasks:
        video_name = str(task["video"])
        exp_id = str(task["exp_id"])
        with np.load(task["full_path"], allow_pickle=False) as full:
            p1_masks = unpack96(full["masks"])
        frozen_index = STATE["task_key_to_frozen"][
            (video_name, exp_id)
        ]
        with np.load(
            FROZEN
            / "task_masks"
            / f"{frozen_index:04d}.npz",
            allow_pickle=False,
        ) as frozen:
            frozen_masks = unpack96(frozen["p1_masks"])
        sam_path = SAM3 / f"task_{task_index:04d}_sam3_masks.npz"
        sam_masks = (
            unpack96(
                np.load(sam_path, allow_pickle=False)[
                    "packed_masks"
                ]
            )
            if sam_path.exists()
            else None
        )
        amg_path = AMG / f"task_{task_index:04d}_zoom_amg.npz"
        amg_masks = (
            unpack96(
                np.load(amg_path, allow_pickle=False)[
                    "packed_masks"
                ]
            )
            if amg_path.exists()
            else None
        )
        resources[task_index] = {
            "p1": p1_masks,
            "keep": frozen_masks,
            "sam": sam_masks,
            "amg": amg_masks,
        }

    frames = STATE["meta"][video]["frames"]
    root = DATA_ROOT / "JPEGImages" / video
    grayscale = []
    for name in frames:
        image = cv2.imread(
            str(root / f"{name}.jpg"), cv2.IMREAD_GRAYSCALE
        )
        if image is None:
            raise RuntimeError((video, name))
        grayscale.append(
            cv2.resize(
                image,
                (192, 192),
                interpolation=cv2.INTER_AREA,
            )
        )
    flow = np.zeros(
        (len(grayscale), 192, 192, 2), dtype=np.float32
    )
    engine = cv2.DISOpticalFlow_create(
        cv2.DISOPTICAL_FLOW_PRESET_FAST
    )
    for time in range(1, len(grayscale)):
        flow[time] = engine.calc(
            grayscale[time], grayscale[time - 1], None
        )
    flow32 = np.zeros(
        (len(grayscale), 32, 32, 2), dtype=np.float32
    )
    background = np.zeros(
        (len(grayscale), 2), dtype=np.float32
    )
    ring = np.zeros((192, 192), dtype=bool)
    ring[:24] = True
    ring[-24:] = True
    ring[:, :24] = True
    ring[:, -24:] = True
    for time in range(len(grayscale)):
        background[time] = (
            np.median(flow[time][ring], axis=0) / 192.0
        ) if time > 0 else 0.0
        flow32[time] = cv2.resize(
            flow[time] / 192.0,
            (32, 32),
            interpolation=cv2.INTER_AREA,
        )
    yy, xx = np.mgrid[:32, :32]
    xx = (xx + 0.5) / 32.0
    yy = (yy + 0.5) / 32.0
    output = {}
    for row_index, row in STATE["rows_by_video"][video]:
        task_index = int(row["task"])
        task = STATE["tasks"][task_index]
        expression = str(task["expression"]).lower()
        flags = {
            key: float(bool(re.search(pattern, expression)))
            for key, pattern in PATTERNS.items()
        }
        resource = resources[task_index]
        with np.load(
            ROOT / row["clip_path"], allow_pickle=False
        ) as clip:
            frame = clip["node_frame"].astype(np.int64)
            source = clip["node_source"].astype(np.int64)
            node_id = clip["node_id"].astype(np.int64)
            record_idx = clip["node_record_idx"].astype(np.int64)
        positions = row["positions"]
        instantaneous = np.zeros(
            (len(frame), 12), dtype=np.float32
        )
        for node in range(len(frame)):
            pos = int(positions[int(frame[node])])
            if source[node] == 0:
                mask96 = resource["p1"][pos, int(node_id[node])]
            elif source[node] == 1:
                if resource["sam"] is None:
                    continue
                mask96 = resource["sam"][int(record_idx[node])]
            elif source[node] == 2:
                if resource["amg"] is None:
                    continue
                mask96 = resource["amg"][int(record_idx[node])]
            else:
                mask96 = resource["keep"][pos]
            if not mask96.any():
                continue
            mask32 = (
                cv2.resize(
                    mask96.astype(np.uint8),
                    (32, 32),
                    interpolation=cv2.INTER_AREA,
                )
                > 0
            )
            if not mask32.any():
                continue
            local_flow = (
                flow32[pos] - background[pos][None, None, :]
            )
            world = -local_flow[mask32]
            median = np.median(world, axis=0).astype(np.float32)
            vx, vy = float(median[0]), float(median[1])
            magnitude = float(np.hypot(vx, vy))
            residual = float(
                np.linalg.norm(world - median, axis=1).mean()
            )
            raw_mag = float(
                np.linalg.norm(flow32[pos][mask32], axis=1).mean()
            )
            center_x = float(xx[mask32].mean())
            center_y = float(yy[mask32].mean())
            radial = float(
                (
                    (xx[mask32] - center_x) * world[:, 0]
                    + (yy[mask32] - center_y) * world[:, 1]
                ).mean()
            )
            world_norm = np.linalg.norm(world, axis=1)
            consistency = magnitude / max(
                float(world_norm.mean()), 1e-8
            )
            direction_x = flags["right"] - flags["left"]
            direction_y = flags["down"] - flags["up"]
            dot = direction_x * vx + direction_y * vy
            toward = (flags["toward"] - flags["away"]) * radial
            instantaneous[node] = [
                vx,
                vy,
                magnitude,
                raw_mag,
                residual,
                radial,
                consistency,
                dot,
                abs(dot),
                toward,
                flags["still"] * magnitude,
                flags["move"] * magnitude,
            ]

        track = np.zeros((len(frame), 6), dtype=np.float32)
        groups: dict[tuple[int, int], list[int]] = {}
        for node in range(len(frame)):
            if source[node] == 2:
                key = (2, int(record_idx[node]))
            elif source[node] == 3:
                key = (3, -1)
            else:
                key = (int(source[node]), int(node_id[node]))
            groups.setdefault(key, []).append(node)
        for indices in groups.values():
            values = instantaneous[indices]
            mean_vx = float(values[:, 0].mean())
            mean_vy = float(values[:, 1].mean())
            mean_mag = float(values[:, 2].mean())
            track[indices, 0] = mean_vx
            track[indices, 1] = mean_vy
            track[indices, 2] = mean_mag
            track[indices, 3] = float(values[:, 5].mean())
            track[indices, 4] = float(
                np.hypot(mean_vx, mean_vy)
                / max(mean_mag, 1e-8)
            )
            track[indices, 5] = float(
                (values[:, 2] > 0.005).mean()
            )
        output[row_index] = np.concatenate(
            [instantaneous, track], axis=1
        ).astype(np.float16)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--task-indices", type=int, nargs="*", default=None
    )
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in (DATA / "clip_index.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if args.task_indices:
        allowed_tasks = set(args.task_indices)
        rows = [
            row for row in rows if int(row["task"]) in allowed_tasks
        ]
    tasks = json.loads(TASKS.read_text())
    frozen_tasks = json.loads(
        (FROZEN / "tasks.json").read_text()
    )
    task_key_to_frozen = {
        (str(task["video"]), str(task["exp_id"])): index
        for index, task in enumerate(frozen_tasks)
    }
    rows_by_video: dict[str, list[tuple[int, dict]]] = {}
    tasks_by_video: dict[str, set[int]] = {}
    for row_index, row in enumerate(rows):
        video = str(row["video"])
        rows_by_video.setdefault(video, []).append(
            (row_index, row)
        )
        tasks_by_video.setdefault(video, set()).add(
            int(row["task"])
        )
    outputs = [None] * len(rows)
    ordered_videos = sorted(rows_by_video)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=init_worker,
        initargs=(rows_by_video, task_key_to_frozen),
    ) as pool:
        futures = [
            (
                video,
                pool.submit(
                    flow_for_video, video, tasks_by_video[video]
                ),
            )
            for video in ordered_videos
        ]
        for order, (video, future) in enumerate(futures, 1):
            result = future.result()
            for row_index, features in result.items():
                outputs[row_index] = features
            if order % 20 == 0 or order == len(futures):
                print(
                    json.dumps(
                        {
                            "stage": "motion",
                            "videos_done": order,
                            "videos_total": len(futures),
                        }
                    ),
                    flush=True,
                )
    if any(value is None for value in outputs):
        missing = sum(value is None for value in outputs)
        raise RuntimeError(("missing motion rows", missing))
    lengths = np.asarray(
        [len(value) for value in outputs], dtype=np.int64
    )
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        offsets=offsets,
        node_motion=np.concatenate(outputs, axis=0).astype(np.float16),
        feature_names=np.asarray(FEATURE_NAMES),
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "clips": len(rows),
                "nodes": int(offsets[-1]),
            }
        )
    )


if __name__ == "__main__":
    main()
