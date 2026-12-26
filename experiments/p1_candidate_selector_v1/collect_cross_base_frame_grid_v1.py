#!/usr/bin/env python3
"""Collect frozen 123-feature selector scores and J&F on cross-domain Base frames."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np


ROOT = Path("/mnt/data0/qiaomai/Documents")
REPORTS = ROOT / "reports"
SUPPORT = REPORTS / "p2_tlm_mvp_v1"
if str(SUPPORT) not in sys.path:
    sys.path.insert(0, str(SUPPORT))

from eval_cross_dataset_static_selector_v1 import (  # noqa: E402
    META_PATHS,
    _fast_jf,
    _gt96,
    _unpack_masks,
)


MODEL = (
    REPORTS
    / "p1_candidate_selector_v1/results/"
    "base_switch_train529_v1/base_switch_ranker.joblib"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("davis", "ytvos"), required=True)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    bundle = joblib.load(args.model)
    names = [str(x) for x in bundle["features"]]
    pool_path = (
        REPORTS
        / "p1p2_zero_empty_cross_dataset_v1"
        / args.dataset
        / "main/p2/features_v1/pool.npz"
    )
    pool = np.load(pool_path, allow_pickle=True)
    all_names = [str(x) for x in pool["feature_names"]]
    selected = []
    used = set()
    for name in names:
        match = next(
            i
            for i, value in enumerate(all_names)
            if value == name and i not in used
        )
        selected.append(match)
        used.add(match)
    x = pool["branch_x"].astype(np.float32)[..., selected]
    raw_code = pool["raw_code"].astype(np.int16)
    frame_task = pool["frame_task"].astype(np.int32)
    frame_pos = pool["frame_pos"].astype(np.int32)
    task_frames = pool["task_frames"].astype(np.int32)
    task_video = pool["task_video"].astype(str)
    task_exp = pool["task_exp_id"].astype(str)
    tasks = json.loads(
        (
            REPORTS
            / "p1p2_zero_empty_cross_dataset_v1"
            / args.dataset
            / "main/p1/tasks.json"
        ).read_text()
    )
    key_to_task = {
        (str(task["video"]), str(task["exp_id"])): task
        for task in tasks
    }
    meta = json.loads(META_PATHS[args.dataset].read_text())["videos"]

    diff = (x[:, 1:, :] - x[:, 0:1, :]).reshape(len(x) * 3, -1)
    z = bundle["scaler"].transform(diff)
    clip_z = float(bundle.get("clip_z", 0.0))
    if clip_z > 0:
        z = np.clip(z, -clip_z, clip_z)
    scores = bundle["model"].decision_function(z).reshape(
        len(x), 3
    ).astype(np.float32)
    eligible = raw_code == 0
    if args.dataset == "ytvos":
        eligible &= frame_pos != 0
    rows = np.flatnonzero(eligible)
    by_task = defaultdict(list)
    for row in rows:
        by_task[int(frame_task[row])].append(int(row))

    out_task = []
    out_pos = []
    out_scores = []
    out_jf = []
    for task_index, task_rows in by_task.items():
        task = key_to_task.get(
            (str(task_video[task_index]), str(task_exp[task_index]))
        )
        if task is None:
            continue
        with np.load(task["full_path"], allow_pickle=True) as z:
            masks = _unpack_masks(z["masks"])
        video = str(task["video"])
        exp_id = str(task.get("source_exp_id", task["exp_id"]))
        for row in task_rows:
            pos = int(frame_pos[row])
            gt = _gt96(
                args.dataset,
                meta,
                {},
                video,
                exp_id,
                meta[video]["frames"][pos],
                pos,
            )
            jf = np.asarray(
                [_fast_jf(gt, masks[pos, b]) for b in range(4)],
                dtype=np.float32,
            )
            out_task.append(task_index)
            out_pos.append(pos)
            out_scores.append(scores[row])
            out_jf.append(jf)
    payload = {
        "dataset": args.dataset,
        "task": np.asarray(out_task, dtype=np.int32),
        "pos": np.asarray(out_pos, dtype=np.int32),
        "scores": np.asarray(out_scores, dtype=np.float32).reshape(-1, 3),
        "branch_jf": np.asarray(out_jf, dtype=np.float32).reshape(-1, 4),
        "task_frames": task_frames,
        "task_video": task_video,
        "task_exp_id": task_exp,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **payload)
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "base_frames": len(out_task),
                "tasks": len(np.unique(out_task)),
                "out": str(args.out),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
