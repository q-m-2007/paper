#!/usr/bin/env python3
"""Audit export route records, including output-only zero-empty rescue."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--done-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expect-rescue", action="store_true")
    args = parser.parse_args()

    tasks = json.loads(args.tasks.read_text())
    expected_frames = sum(int(task["frames"]) for task in tasks)
    done_files = sorted(args.done_dir.glob("*.json"))
    if len(done_files) != len(tasks):
        raise ValueError(("done task count", len(done_files), len(tasks)))

    routes: Counter[str] = Counter()
    rescue: Counter[str] = Counter()
    seen = set()
    for path in done_files:
        record = json.loads(path.read_text())
        task_idx = int(record["task"])
        if task_idx in seen:
            raise ValueError(("duplicate task", task_idx))
        seen.add(task_idx)
        if bool(record.get("rescue_enabled", False)) != args.expect_rescue:
            raise ValueError(("rescue flag mismatch", task_idx, record))
        if sum(record["routes"].values()) != int(record["frames"]):
            raise ValueError(("route frame mismatch", task_idx, record))
        routes.update(
            {str(k): int(v) for k, v in record["routes"].items()}
        )
        rescue.update(
            {str(k): int(v) for k, v in record.get("rescue", {}).items()}
        )

    allowed = {"p1", "p2"}
    if args.expect_rescue:
        allowed |= {"p3_rescue_box_pair", "p3_rescue_fresh"}
    unexpected = set(routes) - allowed
    if unexpected:
        raise ValueError(("unexpected routes", sorted(unexpected)))
    total = sum(routes.values())
    if total != expected_frames:
        raise ValueError(("total frame mismatch", total, expected_frames))

    payload = {
        "tasks": len(tasks),
        "expression_frames": total,
        "rescue_enabled": args.expect_rescue,
        "method": (
            "SAMWISE-P1P2-Zero-Empty-Rescue-v1"
            if args.expect_rescue
            else "SAMWISE-P1P2-only"
        ),
        "routes": dict(sorted(routes.items())),
        "rescue": dict(sorted(rescue.items())),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
