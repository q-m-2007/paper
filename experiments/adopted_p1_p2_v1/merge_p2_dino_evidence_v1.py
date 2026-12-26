#!/usr/bin/env python3
"""Merge existing DINO identity evidence into P2 feature tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


TRAIN_TASKS = (
    Path("/mnt/data0/qiaomai/Documents/reports/p2_identity_metric_v1")
    / "k8_always_train529_v1/tasks/cache249_plus_extra200_plus_v3/tasks.json"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--dino", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.features, allow_pickle=True) as z:
        data = {k: z[k] for k in z.files}
    with np.load(args.dino, allow_pickle=True) as z:
        dino = {k: z[k] for k in z.files}
    dino_names = [str(x) for x in dino["feature_names"].astype(str)]
    if args.dataset == "train529":
        tasks = json.loads(TRAIN_TASKS.read_text())
        key_map = {
            (str(t["video"]), str(t["exp_id"])): i
            for i, t in enumerate(tasks)
        }
        lookup = {
            (int(t), int(p)): i
            for i, (t, p) in enumerate(
                zip(dino["frame_task"], dino["frame_pos"])
            )
        }
        indices = []
        missing = 0
        for video, exp, pos in zip(
            data["task_video"].astype(str),
            data["task_exp_id"].astype(str),
            data["frame_pos"].astype(int),
        ):
            task_index = key_map.get((str(video), str(exp)))
            row_index = (
                lookup.get((task_index, int(pos)))
                if task_index is not None
                else None
            )
            if row_index is None:
                missing += 1
                indices.append(-1)
            else:
                indices.append(int(row_index))
        if missing:
            raise RuntimeError(("missing DINO rows", missing))
        dino_features = dino["features"][np.asarray(indices)]
    else:
        if not np.array_equal(
            data["task_id"].astype(int),
            dino["frame_task"].astype(int),
        ) or not np.array_equal(
            data["frame_pos"].astype(int),
            dino["frame_pos"].astype(int),
        ):
            raise RuntimeError("DINO frame alignment mismatch")
        dino_features = dino["features"]
    base_names = [str(x) for x in data["feature_names"].astype(str)]
    if any(name in base_names for name in dino_names):
        raise RuntimeError("DINO feature names collide with base names")
    payload = {
        **data,
        "features": np.concatenate(
            [data["features"].astype(np.float32), dino_features.astype(np.float32)],
            axis=1,
        ),
        "feature_names": np.asarray(base_names + dino_names),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **payload)
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "frames": int(len(payload["features"])),
                "base_features": len(base_names),
                "dino_features": len(dino_names),
                "total_features": int(payload["features"].shape[1]),
                "out": str(args.out),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
