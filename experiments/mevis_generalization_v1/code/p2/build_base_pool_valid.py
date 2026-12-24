#!/usr/bin/env python3
"""Build the causal P2 counterfactual branch pool without GT labels."""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from common.gpu2 import assert_not_valid_u_or_train
from common.paths import DATA_ROOT, add_frozen_paths
from common.provenance import load_tasks, write_json


def _raw_codes_from_decisions(
    decisions_path: Path,
    tasks: list[dict],
) -> tuple[np.ndarray, list[int]]:
    dec = np.load(decisions_path, allow_pickle=True)
    expected_keys = [
        [str(task["video"]), str(task["exp_id"])]
        for task in tasks
    ]
    if dec["keys"].tolist() != expected_keys:
        raise ValueError("P1 decision task order mismatch")
    lengths = [int(task["frames"]) for task in tasks]
    offsets = np.r_[0, np.cumsum(lengths)]
    raw = np.full(int(offsets[-1]), -1, dtype=np.int16)
    for (task_idx, block, count), values in zip(
        dec["meta"], dec["raw"]
    ):
        task_idx = int(task_idx)
        start = int(block) * 8
        count = int(count)
        lo = int(offsets[task_idx]) + start
        if not 0 < count <= 8:
            raise ValueError((task_idx, block, count))
        raw[lo : lo + count] = values[:count].astype(np.int16)
    if (raw < 0).any():
        raise ValueError("unfilled P1 raw actions")
    return raw, lengths


def _selected_mask(
    branches: np.ndarray, raw_code: np.ndarray
) -> np.ndarray:
    out = np.zeros(
        (
            len(raw_code),
            branches.shape[2],
            branches.shape[3],
        ),
        dtype=bool,
    )
    for i, code in enumerate(raw_code.tolist()):
        if code == 0:
            out[i] = branches[i, 0]
        elif 1 <= code <= 3:
            out[i] = branches[i, code]
        elif code == 4:
            out[i] = branches[i, 0] | branches[i, 1]
        elif code == 6:
            out[i] = branches[i].any(axis=0)
        else:
            raise ValueError(("unsupported raw_code", code))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--full-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    assert_not_valid_u_or_train(args.data_root)
    add_frozen_paths()
    from build_counterfactual_branch_pool import (
        _branch_static_features,
        _temporal_features,
    )
    from tlm_common import unit_rows, unpack_branch_masks

    tasks = load_tasks(args.tasks)[: args.limit or None]
    raw_code, lengths = _raw_codes_from_decisions(
        args.decisions, tasks
    )
    meta = json.loads(
        (args.data_root / "meta_expressions.json").read_text()
    )["videos"]

    branch_x_parts = []
    branch_id_parts = []
    branch_shape_parts = []
    frame_task_parts = []
    frame_pos_parts = []
    p1_nonempty_parts = []
    static_names = None
    temporal_names = None
    offset = 0
    started = time.monotonic()
    normalized_tasks = []

    for task_idx, task in enumerate(tasks):
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        frames = list(meta[video]["frames"])
        if len(frames) != int(task["frames"]):
            raise ValueError(("task frame mismatch", video, exp_id))
        full_path = args.full_dir / f"{video}_{exp_id}.npz"
        if not full_path.is_file():
            raise FileNotFoundError(full_path)
        normalized = dict(task)
        normalized["frames"] = len(frames)
        normalized["full_path"] = str(full_path)
        normalized["task_id"] = f"{video}_{exp_id}"
        normalized_tasks.append(normalized)

        with np.load(full_path, allow_pickle=True) as z:
            masks = unpack_branch_masks(z["masks"])
            identity = np.nan_to_num(
                z["identity"].astype(np.float32),
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            )
            quality = np.nan_to_num(
                z["quality"].astype(np.float32),
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            )
            clip = np.nan_to_num(
                z["clip"].astype(np.float32),
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            )
            boxes = np.nan_to_num(
                z["boxes"].astype(np.float32),
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            )
        t_count = len(masks)
        if t_count != len(frames):
            raise ValueError((video, exp_id, t_count, len(frames)))
        ids = unit_rows(identity)
        static = []
        for pos in range(t_count):
            values, names = _branch_static_features(
                masks[pos],
                ids[pos],
                quality[pos],
                clip[pos],
                boxes[pos],
                -1,
            )
            static.append(values.astype(np.float32))
            if static_names is None:
                static_names = names
        static_all = np.stack(static, axis=0)
        temporal, temporal_names = _temporal_features(
            masks, ids, quality, boxes
        )
        branch_x = np.concatenate(
            [static_all, temporal], axis=2
        ).astype(np.float16)
        task_raw = raw_code[offset : offset + t_count]
        p1_masks = _selected_mask(masks, task_raw)
        branch_x_parts.append(branch_x)
        branch_id_parts.append(ids.astype(np.float16))
        branch_shape_parts.append(
            masks.reshape(t_count, 4, 24, 4, 24, 4)
            .mean(axis=(2, 4))
            .reshape(t_count, 4, 16)
            .astype(np.float16)
        )
        frame_task_parts.append(
            np.full(t_count, task_idx, dtype=np.int32)
        )
        frame_pos_parts.append(
            np.arange(t_count, dtype=np.int32)
        )
        p1_nonempty_parts.append(p1_masks.any(axis=(1, 2)))
        offset += t_count
        if (task_idx + 1) % 25 == 0 or task_idx + 1 == len(tasks):
            print(
                f"[official-p2-pool] {task_idx + 1}/{len(tasks)} "
                f"frames={offset} elapsed={time.monotonic() - started:.1f}s",
                flush=True,
            )

    if offset != len(raw_code):
        raise ValueError(("frame coverage mismatch", offset, len(raw_code)))
    if static_names is None or temporal_names is None:
        raise ValueError("empty task list")
    names = list(static_names) + list(temporal_names)
    pool = {
        "branch_x": np.concatenate(branch_x_parts, axis=0),
        "branch_id": np.concatenate(branch_id_parts, axis=0),
        "branch_shape": np.concatenate(branch_shape_parts, axis=0),
        "frame_task": np.concatenate(frame_task_parts),
        "frame_pos": np.concatenate(frame_pos_parts),
        "feature_names": np.asarray(names),
        "task_video": np.asarray(
            [str(task["video"]) for task in normalized_tasks]
        ),
        "task_exp_id": np.asarray(
            [str(task["exp_id"]) for task in normalized_tasks]
        ),
        "task_frames": np.asarray(
            [int(task["frames"]) for task in normalized_tasks],
            dtype=np.int32,
        ),
        "task_source": np.asarray(
            ["official_valid"] * len(normalized_tasks)
        ),
        "raw_code": raw_code.astype(np.int16),
        "p1_nonempty": np.concatenate(p1_nonempty_parts).astype(bool),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_dir / "pool.npz", **pool)
    write_json(args.out_dir / "tasks.json", normalized_tasks)
    manifest = {
        "tasks": len(normalized_tasks),
        "videos": len({t["video"] for t in normalized_tasks}),
        "frames": int(len(pool["frame_task"])),
        "features": len(names),
        "raw_code_hist": {
            str(k): int(v)
            for k, v in sorted(
                Counter(pool["raw_code"].tolist()).items()
            )
        },
        "gt_used": False,
    }
    write_json(args.out_dir / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2, default=int))


if __name__ == "__main__":
    main()
