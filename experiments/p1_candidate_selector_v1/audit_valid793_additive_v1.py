#!/usr/bin/env python3
"""Audit video-cluster stability of the valid793 additive policy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--old-p1", type=Path, required=True)
    parser.add_argument("--eval-json", type=Path, required=True)
    parser.add_argument("--eval-npz", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--threshold-nonempty", type=float, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--require-base-nonempty", action="store_true")
    parser.add_argument("--require-base-empty", action="store_true")
    args = parser.parse_args()
    with np.load(args.dataset, allow_pickle=True) as z:
        data = {key: z[key] for key in z.files}
    with np.load(args.old_p1, allow_pickle=True) as z:
        old_rows = z["rows"].astype(np.int64)
        old_jf_all = z["p1_jf"].astype(np.float32)
        raw_all = z["raw_code"].astype(np.int16)
    with np.load(args.eval_npz, allow_pickle=True) as z:
        rows = z["rows"].astype(np.int64)
        scores = z["scores"].astype(np.float32)
    lookup = {int(row): index for index, row in enumerate(old_rows.tolist())}
    old_idx = np.asarray([lookup[int(row)] for row in rows])
    old_jf = old_jf_all[old_idx]
    raw = raw_all[old_idx]
    jf = data["branch_jf"].astype(np.float32)[rows]
    base_nonempty = data["static"].astype(np.float32)[rows, 0, 0] > 0.5
    frame_task = data["frame_task"].astype(np.int64)[rows]
    task_video = data["task_video"].astype(str)

    relative = scores[:, 1:] - scores[:, 0:1]
    best = relative.argmax(1)
    best_score = relative[np.arange(len(relative)), best]
    threshold = np.full(
        len(rows), float(args.threshold), dtype=np.float32
    )
    if args.threshold_nonempty is not None:
        threshold = np.where(
            base_nonempty,
            args.threshold_nonempty,
            args.threshold,
        )
    choice = np.where(best_score > threshold, best + 1, 0)
    if args.require_base_nonempty:
        choice = np.where(base_nonempty, choice, 0)
    if args.require_base_empty:
        choice = np.where(~base_nonempty, choice, 0)
    direct = jf[np.arange(len(jf)), choice]
    additive = np.where(raw != 0, old_jf, direct)

    tasks = np.unique(frame_task)
    task_old = []
    task_new = []
    for task in tasks:
        mask = frame_task == task
        task_old.append(float(old_jf[mask].mean()))
        task_new.append(float(additive[mask].mean()))
    task_old = np.asarray(task_old)
    task_new = np.asarray(task_new)
    task_delta = task_new - task_old
    videos = sorted(set(task_video[tasks].tolist()))
    video_delta = {}
    video_sum = {}
    video_count = {}
    for video in videos:
        indices = np.asarray(
            [
                i
                for i, task in enumerate(tasks.tolist())
                if str(task_video[task]) == video
            ],
            dtype=np.int64,
        )
        video_sum[video] = float(task_delta[indices].sum())
        video_count[video] = int(len(indices))
        video_delta[video] = video_sum[video] / video_count[video]
    overall = float(task_delta.mean())
    worst_video = min(video_delta, key=video_delta.get)
    without_worst = float(
        sum(value for video, value in video_sum.items() if video != worst_video)
        / sum(count for video, count in video_count.items() if video != worst_video)
    )
    rng = np.random.default_rng(20261226)
    video_values = np.asarray([video_delta[v] for v in videos], dtype=np.float64)
    video_sums = np.asarray([video_sum[v] for v in videos], dtype=np.float64)
    video_counts = np.asarray(
        [video_count[v] for v in videos], dtype=np.float64
    )
    boot = []
    for _ in range(5000):
        indices = rng.integers(0, len(videos), size=len(videos))
        boot.append(
            float(video_sums[indices].sum() / video_counts[indices].sum())
        )
    base_frame = raw == 0
    changed = base_frame & (choice != 0)
    frame_delta = direct[changed] - old_jf[changed]
    result = {
        "old_p1_macro_jf": float(task_old.mean()),
        "additive_macro_jf": float(task_new.mean()),
        "delta_task_macro_jf": overall,
        "videos": len(videos),
        "tasks": len(tasks),
        "task_wins_gt_0p1": int(np.sum(task_delta > 0.1)),
        "task_losses_lt_minus_0p1": int(np.sum(task_delta < -0.1)),
        "video_wins": int(np.sum(video_values > 0)),
        "video_losses": int(np.sum(video_values < 0)),
        "worst_video": worst_video,
        "worst_video_delta": video_delta[worst_video],
        "without_worst_video_delta": without_worst,
        "video_bootstrap_ci95": [
            float(np.quantile(boot, 0.025)),
            float(np.quantile(boot, 0.975)),
        ],
        "new_actions_on_old_base": int(changed.sum()),
        "new_action_rate_on_old_base": float(changed.sum() / base_frame.sum()),
        "new_action_wins_gt_0p5": int(np.sum(frame_delta > 0.5)),
        "new_action_losses_lt_minus_0p5": int(np.sum(frame_delta < -0.5)),
        "new_action_mean_delta": float(frame_delta.mean())
        if len(frame_delta)
        else 0.0,
        "new_action_choice_counts": {
            str(code): int(np.sum(choice[changed] == code))
            for code in (1, 2, 3)
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
