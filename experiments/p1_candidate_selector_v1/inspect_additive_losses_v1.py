#!/usr/bin/env python3
"""Inspect the worst additive policy losses on valid793."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--old-p1", type=Path, required=True)
    parser.add_argument("--eval-npz", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--require-base-empty", action="store_true")
    args = parser.parse_args()
    with np.load(args.dataset, allow_pickle=True) as z:
        data = {key: z[key] for key in z.files}
    with np.load(args.old_p1, allow_pickle=True) as z:
        old_rows = z["rows"].astype(np.int64)
        old_lookup = {int(row): i for i, row in enumerate(old_rows.tolist())}
        old_jf_all = z["p1_jf"].astype(np.float32)
        raw_all = z["raw_code"].astype(np.int16)
    with np.load(args.eval_npz, allow_pickle=True) as z:
        rows = z["rows"].astype(np.int64)
        scores = z["scores"].astype(np.float32)
    old_idx = np.asarray([old_lookup[int(row)] for row in rows])
    old_jf = old_jf_all[old_idx]
    raw = raw_all[old_idx]
    jf = data["branch_jf"].astype(np.float32)[rows]
    gt = data["gt_present"].astype(bool)[rows]
    static = data["static"].astype(np.float32)[rows]
    frame_task = data["frame_task"].astype(np.int64)[rows]
    frame_pos = data["frame_pos"].astype(np.int64)[rows]
    task_video = data["task_video"].astype(str)
    relative = scores[:, 1:] - scores[:, 0:1]
    best = relative.argmax(1)
    best_score = relative[np.arange(len(relative)), best]
    choice = np.where(best_score > args.threshold, best + 1, 0)
    base_nonempty = static[:, 0, 0]
    if args.require_base_empty:
        choice = np.where(base_nonempty < 0.5, choice, 0)
    changed = (raw == 0) & (choice != 0)
    new_jf = jf[np.arange(len(jf)), choice]
    delta = new_jf - old_jf
    candidate_nonempty = static[
        np.arange(len(static)), np.maximum(choice, 0), 0
    ]
    records = []
    for index in np.flatnonzero(changed):
        task = int(frame_task[index])
        records.append(
            {
                "row": int(rows[index]),
                "video": str(task_video[task]),
                "task": task,
                "pos": int(frame_pos[index]),
                "choice": int(choice[index]),
                "score": float(best_score[index]),
                "gt_present": bool(gt[index]),
                "base_nonempty": bool(base_nonempty[index] > 0.5),
                "candidate_nonempty": bool(
                    candidate_nonempty[index] > 0.5
                ),
                "old_p1_jf": float(old_jf[index]),
                "new_jf": float(new_jf[index]),
                "delta": float(delta[index]),
            }
        )
    by_video = defaultdict(list)
    for record in records:
        by_video[record["video"]].append(record)
    video_rows = []
    for video, items in by_video.items():
        video_rows.append(
            {
                "video": video,
                "changed_frames": len(items),
                "gt_absent_frames": sum(
                    not item["gt_present"] for item in items
                ),
                "base_empty_frames": sum(
                    not item["base_nonempty"] for item in items
                ),
                "gt_absent_base_empty": sum(
                    (not item["gt_present"])
                    and (not item["base_nonempty"])
                    for item in items
                ),
                "mean_delta": float(
                    np.mean([item["delta"] for item in items])
                ),
                "loss_sum": float(
                    sum(min(0.0, item["delta"]) for item in items)
                ),
            }
        )
    video_rows.sort(key=lambda item: item["mean_delta"])
    worst_frames = sorted(records, key=lambda item: item["delta"])[:20]
    result = {
        "changed_frames": len(records),
        "changed_gt_present": int(
            sum(item["gt_present"] for item in records)
        ),
        "gt_absent_changed": int(
            sum(not item["gt_present"] for item in records)
        ),
        "gt_absent_base_empty_changed": int(
            sum(
                (not item["gt_present"])
                and (not item["base_nonempty"])
                for item in records
            )
        ),
        "gt_present_base_empty_changed": int(
            sum(
                item["gt_present"] and (not item["base_nonempty"])
                for item in records
            )
        ),
        "worst_videos": video_rows[:12],
        "worst_frames": worst_frames,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
