#!/usr/bin/env python3
"""Replay the strict-train529 123-feature switch model on DAVIS/YTVOS."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np


ROOT = Path("/mnt/data0/qiaomai/Documents")
REPORTS = ROOT / "reports"
SUPPORT = REPORTS / "p2_tlm_mvp_v1"
if str(SUPPORT) not in sys.path:
    sys.path.insert(0, str(SUPPORT))

from eval_cross_dataset_static_selector_v1 import (  # noqa: E402
    ANNOTATION_ROOTS,
    DATA_ROOTS,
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
    report_path = args.model.parent / "report.json"
    report = json.loads(report_path.read_text())
    threshold = float(report["selected_threshold"])
    bundle = joblib.load(args.model)
    names = [str(x) for x in bundle["features"]]
    scaler = bundle["scaler"]
    model = bundle["model"]

    base = (
        REPORTS
        / "p1p2_zero_empty_cross_dataset_v1"
        / args.dataset
        / "main/p2/features_v1"
    )
    pool = np.load(base / "pool.npz", allow_pickle=True)
    feature_names = [str(x) for x in pool["feature_names"]]
    selected_indices = []
    used = set()
    for name in names:
        match = next(
            (
                i
                for i, candidate in enumerate(feature_names)
                if candidate == name and i not in used
            ),
            None,
        )
        if match is None:
            raise RuntimeError(("missing cross features", name))
        selected_indices.append(match)
        used.add(match)
    x = pool["branch_x"].astype(np.float32)[..., selected_indices]
    raw_code = pool["raw_code"].astype(np.int16)
    frame_task = pool["frame_task"].astype(np.int32)
    frame_pos = pool["frame_pos"].astype(np.int32)
    task_frames = pool["task_frames"].astype(np.int32)
    task_video = pool["task_video"].astype(str)
    task_exp = pool["task_exp_id"].astype(str)
    meta = json.loads(META_PATHS[args.dataset].read_text())["videos"]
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

    diff = (x[:, 1:, :] - x[:, 0:1, :]).reshape(len(x) * 3, -1)
    z = scaler.transform(diff)
    clip_z = float(bundle.get("clip_z", 0.0))
    if clip_z > 0:
        z = np.clip(z, -clip_z, clip_z)
    scores = model.decision_function(z).reshape(
        len(x), 3
    )
    best_local = scores.argmax(axis=1)
    best_score = scores[np.arange(len(scores)), best_local]
    trigger = (raw_code == 0) & (best_score >= threshold)
    if args.dataset == "ytvos":
        trigger &= frame_pos != 0

    grouped = {}
    for row in np.flatnonzero(trigger):
        key = (int(frame_task[row]), int(frame_pos[row]))
        grouped.setdefault(key, []).append(int(row))

    per_task_delta = np.zeros(len(task_video), dtype=np.float64)
    records = []
    for (task_index, pos), rows in grouped.items():
        task = key_to_task.get(
            (str(task_video[task_index]), str(task_exp[task_index]))
        )
        if task is None:
            continue
        full_path = Path(task["full_path"])
        with np.load(full_path, allow_pickle=True) as z:
            masks = _unpack_masks(z["masks"])
        video = task_video[task_index]
        source_exp = str(task.get("source_exp_id", task["exp_id"]))
        gt = _gt96(
            args.dataset,
            meta,
            {},
            video,
            source_exp,
            meta[video]["frames"][pos],
            pos,
        )
        base_jf = _fast_jf(gt, masks[pos, 0])
        for row in rows:
            select = int(best_local[row]) + 1
            selected_jf = _fast_jf(gt, masks[pos, select])
            delta = float(selected_jf - base_jf)
            per_task_delta[task_index] += delta / max(
                int(task_frames[task_index])
                - (1 if args.dataset == "ytvos" else 0),
                1,
            )
            records.append(
                {
                    "task_index": int(task_index),
                    "video": video,
                    "pos": pos,
                    "selected": select,
                    "base_jf": float(base_jf),
                    "selected_jf": float(selected_jf),
                    "delta": delta,
                    "score": float(best_score[row]),
                }
            )
    payload = {
        "dataset": args.dataset,
        "threshold": threshold,
        "tasks": len(task_video),
        "base_frames": int((raw_code == 0).sum()),
        "triggered_frames": len(records),
        "triggered_tasks": int(np.count_nonzero(per_task_delta)),
        "mean_delta_task_macro": float(per_task_delta.mean()),
        "triggered_mean_delta": float(
            np.mean([x["delta"] for x in records])
        )
        if records
        else 0.0,
        "wins_gt_0_5": int(
            sum(x["delta"] > 0.5 for x in records)
        ),
        "losses_lt_minus_0_5": int(
            sum(x["delta"] < -0.5 for x in records)
        ),
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    compact = {k: v for k, v in payload.items() if k != "records"}
    print(json.dumps(compact, indent=2), flush=True)


if __name__ == "__main__":
    main()
