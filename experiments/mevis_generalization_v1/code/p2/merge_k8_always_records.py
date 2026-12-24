#!/usr/bin/env python3
"""Merge per-task causal K8 records in task order."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common.provenance import write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks-dir", type=Path, required=True)
    parser.add_argument("--k8-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    tasks = json.loads(
        (args.tasks_dir / "tasks.json").read_text()
    )
    records = []
    missing = []
    for task_idx, task in enumerate(tasks):
        path = (
            args.k8_dir
            / "records_by_task"
            / f"{task_idx:04d}.json"
        )
        mask_path = (
            args.k8_dir / "task_masks" / f"{task_idx:04d}.npz"
        )
        if not path.is_file() or not mask_path.is_file():
            missing.append(task_idx)
            continue
        rows = json.loads(path.read_text())
        if len(rows) != int(task["frames"]):
            raise ValueError(
                ("record frame mismatch", task_idx, len(rows))
            )
        records.extend(rows)
    if missing:
        raise RuntimeError(
            f"missing {len(missing)} tasks; first={missing[:10]}"
        )
    write_json(args.out, records)
    write_json(
        args.out.with_suffix(".summary.json"),
        {
            "tasks": len(tasks),
            "frames": len(records),
            "gt_used": False,
        },
    )
    print(
        json.dumps(
            {"tasks": len(tasks), "frames": len(records)},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
