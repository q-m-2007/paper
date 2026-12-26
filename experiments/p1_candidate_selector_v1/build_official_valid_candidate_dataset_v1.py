#!/usr/bin/env python3
"""Build candidate-ranker inputs for the official MeViS valid split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from build_multidomain_candidate_dataset_v1 import (
    _shape,
    _static_features,
    _temporal_features,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    tasks = json.loads(args.tasks.read_text())
    arrays = {
        "identity": [],
        "clip": [],
        "shape": [],
        "static": [],
        "temporal": [],
        "branch_jf": [],
        "gt_present": [],
        "frame_task": [],
        "frame_pos": [],
    }
    task_video = []
    task_exp_id = []
    task_domain = []
    task_split = []
    task_fold = []
    task_frames = []
    task_full_path = []
    task_labels_path = []
    offset = 0
    for task_index, task in enumerate(tasks):
        full = Path(str(task["full_path"]))
        with np.load(full, allow_pickle=True) as z:
            masks = np.unpackbits(
                z["masks"].astype(np.uint8), axis=-1
            )[..., :96].reshape(-1, 4, 96, 96).astype(bool)
            identity = np.nan_to_num(
                z["identity"].astype(np.float32),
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
            quality = np.nan_to_num(
                z["quality"].astype(np.float32),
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
        if len(masks) != int(task["frames"]):
            raise RuntimeError(
                ("frame mismatch", task["video"], task["exp_id"])
            )
        static = _static_features(
            masks, identity, quality, clip, boxes
        )
        temporal = _temporal_features(
            masks, identity, quality, boxes
        )
        count = len(masks)
        arrays["identity"].append(identity.astype(np.float16))
        arrays["clip"].append(clip.astype(np.float16))
        arrays["shape"].append(_shape(masks))
        arrays["static"].append(static.astype(np.float16))
        arrays["temporal"].append(temporal.astype(np.float16))
        arrays["branch_jf"].append(
            np.zeros((count, 4), dtype=np.float16)
        )
        arrays["gt_present"].append(
            np.zeros(count, dtype=bool)
        )
        arrays["frame_task"].append(
            np.full(count, task_index, dtype=np.int32)
        )
        arrays["frame_pos"].append(
            np.arange(count, dtype=np.int32)
        )
        task_video.append(str(task["video"]))
        task_exp_id.append(str(task["exp_id"]))
        task_domain.append("official_valid")
        task_split.append("valid")
        task_fold.append(-1)
        task_frames.append(count)
        task_full_path.append(str(full))
        task_labels_path.append(str(full))
        offset += count
        if (task_index + 1) % 50 == 0 or task_index + 1 == len(tasks):
            print(
                json.dumps(
                    {
                        "tasks_done": task_index + 1,
                        "tasks_total": len(tasks),
                        "frames": offset,
                    }
                ),
                flush=True,
            )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_dir / "candidates.npz",
        **{
            key: np.concatenate(value, axis=0)
            for key, value in arrays.items()
        },
        task_video=np.asarray(task_video),
        task_exp_id=np.asarray(task_exp_id),
        task_domain=np.asarray(task_domain),
        task_split=np.asarray(task_split),
        task_fold=np.asarray(task_fold, dtype=np.int16),
        task_frames=np.asarray(task_frames, dtype=np.int32),
        task_full_path=np.asarray(task_full_path),
        task_labels_path=np.asarray(task_labels_path),
    )
    manifest = {
        "tasks": len(tasks),
        "videos": len(set(task_video)),
        "frames": offset,
        "identity_dim": 256,
        "clip_dim": 6,
        "shape_dim": 16,
        "static_features": 25,
        "temporal_features": 14,
        "gt_used": False,
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
