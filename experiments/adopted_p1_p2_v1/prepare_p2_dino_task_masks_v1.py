#!/usr/bin/env python3
"""Prepare aligned adopted-P1/K8 task masks and records for external DINO."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from build_p2_cross_domain_train_features_v3 import (
    _selected,
    _unpack,
)


DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
REPORTS = DOC_ROOT / "reports"
SELECTOR_ROOT = REPORTS / "p1_candidate_selector_v1"
VIEW_ROOT = SELECTOR_ROOT / "external_train_views_v1"
POOL_ROOT = SELECTOR_ROOT / "external_branch_pool_v1"
P1_ROOT = SELECTOR_ROOT / "results/external_train_p1_v1"
K8_ROOT = SELECTOR_ROOT / "results/external_train_k8_always_v1"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("davis", "ytvos"), required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.features, allow_pickle=True) as z:
        data = {k: z[k] for k in z.files}
    feature_names = [str(x) for x in data["feature_names"].astype(str)]
    iou_index = feature_names.index("p1_always_iou")
    task_id = data["task_id"].astype(np.int64)
    frame_pos = data["frame_pos"].astype(np.int64)
    new_raw = data["new_raw"].astype(np.int64)
    task_video = data["task_video"].astype(str)
    task_exp = data["task_exp_id"].astype(str)
    view = VIEW_ROOT / f"{args.dataset}_train_view"
    all_tasks = json.loads((view / "tasks.json").read_text())
    meta = json.loads((view / "meta_expressions.json").read_text())["videos"]
    filtered = [
        (orig, task)
        for orig, task in enumerate(all_tasks)
        if str(task.get("split", "")) == "train"
    ]
    by_key = {
        (str(task["video"]), str(task["exp_id"])): (orig, task)
        for orig, task in filtered
    }
    if len(by_key) != len(filtered):
        raise RuntimeError("duplicate filtered task keys")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = args.out_dir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)
    tasks_out = []
    frame_task_parts = []
    frame_pos_parts = []
    records = []
    for tid in np.unique(task_id).tolist():
        rows = np.flatnonzero(task_id == tid)
        rows = rows[np.argsort(frame_pos[rows])]
        video = str(task_video[rows[0]])
        exp_id = str(task_exp[rows[0]])
        orig_index, task = by_key[(video, exp_id)]
        n = len(rows)
        if n != int(task["frames"]):
            raise RuntimeError(("frame count", tid, n, task["frames"]))
        full_path = (
            POOL_ROOT
            / args.dataset
            / "shared/full"
            / f"{video}_{exp_id}.npz"
        )
        k8_path = (
            K8_ROOT
            / args.dataset
            / "task_masks"
            / f"{orig_index:04d}.npz"
        )
        with np.load(full_path, allow_pickle=True) as z:
            branches = _unpack(z["masks"])
        with np.load(k8_path, allow_pickle=True) as z:
            always = _unpack(z["always_masks"])
        if len(branches) != n or len(always) != n:
            raise RuntimeError(("mask frame count", tid, len(branches), len(always), n))
        p1 = np.stack(
            [
                _selected(branches[pos], int(new_raw[rows[pos]]))
                for pos in range(n)
            ]
        )
        np.savez_compressed(
            masks_dir / f"{tid:04d}.npz",
            p1_masks=np.packbits(p1, axis=-1).reshape(n, 96, 12),
            always_masks=np.packbits(always, axis=-1).reshape(n, 96, 12),
            frame_pos=np.arange(n, dtype=np.int16),
        )
        tasks_out.append(task)
        frame_task_parts.append(np.full(n, tid, dtype=np.int32))
        frame_pos_parts.append(np.arange(n, dtype=np.int32))
        iou_values = data["features"][rows, iou_index]
        for pos in range(n):
            records.append(
                {
                    "task": int(tid),
                    "frame_pos": int(pos),
                    "p1_always_iou": float(iou_values[pos]),
                }
            )
    frame_task = np.concatenate(frame_task_parts)
    frame_pos = np.concatenate(frame_pos_parts)
    np.savez_compressed(
        args.out_dir / "pool.npz",
        frame_task=frame_task,
        frame_pos=frame_pos,
    )
    (args.out_dir / "tasks.json").write_text(
        json.dumps(tasks_out, indent=2, ensure_ascii=False) + "\n"
    )
    (args.out_dir / "records.json").write_text(
        json.dumps(records) + "\n"
    )
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "tasks": len(tasks_out),
                "frames": int(len(frame_task)),
                "out": str(args.out_dir),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
