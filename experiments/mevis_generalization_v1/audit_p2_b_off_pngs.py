"""Verify that B-off rewrote exactly the retained P2-B frames."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-pngs", type=Path, required=True)
    parser.add_argument("--new-pngs", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--actions", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()

    tasks = json.loads(args.tasks.read_text())
    meta = json.loads(
        (args.data_root / "meta_expressions.json").read_text()
    )["videos"]
    with np.load(args.actions, allow_pickle=True) as actions:
        removed = actions["removed_b_frames_mask"].astype(bool)
        task_id = actions["task_id"].astype(np.int64)
        frame_pos = actions["frame_pos"].astype(np.int64)

    expected_changed = set()
    for row in np.flatnonzero(removed):
        task = tasks[int(task_id[row])]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        frame = meta[video]["frames"][int(frame_pos[row])]
        expected_changed.add(f"{video}/{exp_id}/{frame}.png")

    missing = 0
    changed = 0
    same_inode = 0
    expected_total = 0
    for video, value in meta.items():
        for exp_id in sorted(value["expressions"], key=int):
            for frame in value["frames"]:
                expected_total += 1
                rel = f"{video}/{exp_id}/{frame}.png"
                old_path = args.old_pngs / rel
                new_path = args.new_pngs / rel
                if not old_path.is_file() or not new_path.is_file():
                    missing += 1
                    continue
                if os.stat(old_path).st_ino == os.stat(new_path).st_ino:
                    same_inode += 1
                else:
                    changed += 1

    report = {
        "expected_total_frames": expected_total,
        "expected_changed_b_frames": len(expected_changed),
        "observed_inode_changed_frames": changed,
        "unchanged_hardlinked_frames": same_inode,
        "missing_frames": missing,
        "exact_b_only_rewrite": (
            missing == 0
            and changed == len(expected_changed)
            and same_inode + changed == expected_total
        ),
    }
    print(json.dumps(report, indent=2))
    if not report["exact_b_only_rewrite"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
