#!/usr/bin/env python3
"""Build P1 tasks for MeViS v1 official valid.

This writes only the task manifest. It never reads mask annotations.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from common.gpu2 import assert_not_valid_u_or_train
from common.paths import (
    DATA_ROOT,
    EXPECTED_BY_DATASET,
    VALID_U_ROOT,
    add_frozen_paths,
)
from common.provenance import write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--full-dir",
        type=Path,
        default=None,
        help="Shared raw P1 full directory; defaults to <official_root>/shared/raw/full.",
    )
    parser.add_argument("--allow-limit", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    assert_not_valid_u_or_train(args.data_root)
    if not (args.data_root / "meta_expressions.json").is_file():
        raise FileNotFoundError(args.data_root / "meta_expressions.json")
    if (args.data_root / "mask_dict.json").exists():
        raise RuntimeError(
            "official valid must not contain or use mask_dict.json"
        )

    add_frozen_paths()
    from freeze_p1_joint import make_task

    meta = json.loads(
        (args.data_root / "meta_expressions.json").read_text()
    )["videos"]
    full_dir = (
        args.full_dir
        if args.full_dir is not None
        else Path(
            os.environ.get(
                "OFFICIAL_VALID_ROOT",
                str(args.out.parents[2]),
            )
        )
        / "shared/raw/full"
    )
    tasks = []
    for video in sorted(meta):
        frames = meta[video]["frames"]
        for exp_id, item in sorted(meta[video]["expressions"].items()):
            task = dict(make_task(video, exp_id, item["exp"]))
            task["frames"] = len(frames)
            task["full_path"] = str(
                (full_dir / f"{video}_{exp_id}.npz").resolve()
            )
            task["task_id"] = f"{video}_{exp_id}"
            tasks.append(task)

    n_frames = sum(int(t["frames"]) for t in tasks)
    n_windows = sum((int(t["frames"]) + 7) // 8 for t in tasks)
    n_jobs = 0
    for task in tasks:
        n = int(task["frames"])
        for start in range(0, n, 8):
            count = min(8, n - start)
            n_jobs += len(
                {start, start + count - 1, start + count // 2}
            )

    counts = {
        "videos": len(meta),
        "expressions": len(tasks),
        "frames": n_frames,
        "windows": n_windows,
        "anchor_jobs": n_jobs,
    }
    profile = os.environ.get("SAMWISE_DATASET", "official_valid")
    expected = EXPECTED_BY_DATASET[profile]
    if counts != expected:
        raise ValueError((profile, counts, expected))
    if not args.allow_limit and args.limit:
        raise ValueError("--limit requires --allow-limit")
    if args.limit:
        tasks = tasks[: args.limit]

    valid_u_meta = (
        json.loads(
            (VALID_U_ROOT / "meta_expressions.json").read_text()
        )["videos"]
        if (VALID_U_ROOT / "meta_expressions.json").exists()
        else {}
    )
    overlap = sorted(set(meta).intersection(valid_u_meta))
    if overlap:
        raise RuntimeError(
            f"official valid overlaps valid_u videos: {overlap[:5]}"
        )

    write_json(args.out, tasks)
    print(
        json.dumps(
            {
                **counts,
                "limited_to": len(tasks),
                "out": str(args.out),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
