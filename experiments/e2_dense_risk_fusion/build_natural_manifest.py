"""Select 100 natural action-bearing train529 tasks for E2 dense extraction."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def rank(seed: int, text: str) -> str:
    return hashlib.sha256(f"{seed}:{text}".encode()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root", type=Path, default=Path("/mnt/data0/qiaomai/Documents")
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tasks", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()

    root = args.root
    tasks_path = (
        root
        / "reports/p2_identity_metric_v1/k8_always_train529_v1/tasks/"
        "cache249_plus_extra200_plus_v3/tasks.json"
    )
    r4_path = (
        root / "reports/p3_r4_audit_v1/out/r4_train529_action_dataset.npz"
    )
    tasks = json.loads(tasks_path.read_text())
    r4 = np.load(r4_path, allow_pickle=True)
    task_id = r4["task"].astype(np.int64)
    category = r4["category"].astype(np.int64)
    present = sorted(set(int(x) for x in task_id.tolist()))
    chosen = sorted(
        present,
        key=lambda i: rank(
            args.seed,
            f"{tasks[i]['video']}:{tasks[i]['exp_id']}",
        ),
    )[: args.tasks]
    chosen_set = set(chosen)
    rows_mask = np.isin(task_id, chosen)
    rows = r4["video"][rows_mask].astype(str).tolist()
    expected_video = [str(tasks[i]["video"]) for i in task_id[rows_mask]]
    if rows != expected_video:
        raise RuntimeError("R4 task/video alignment mismatch")

    selected = []
    for i in chosen:
        mask = task_id == i
        selected.append(
            {
                "task_index": i,
                "video": str(tasks[i]["video"]),
                "exp_id": str(tasks[i]["exp_id"]),
                "expression": str(tasks[i]["expression"]),
                "actions": int(mask.sum()),
                "p2a": int((mask & (category == 0)).sum()),
                "p2b": int((mask & (category == 1)).sum()),
            }
        )
    payload = {
        "version": "e2-natural-action100-v1",
        "seed": args.seed,
        "selection": (
            "hash-random action-bearing train529 tasks; independent of "
            "action count, gain, severity, domain, and target scores"
        ),
        "tasks": selected,
        "counts": {
            "tasks": len(selected),
            "actions": int(rows_mask.sum()),
            "p2a": int((rows_mask & (category == 0)).sum()),
            "p2b": int((rows_mask & (category == 1)).sum()),
            "videos": len(set(x["video"] for x in selected)),
        },
        "source_tasks_sha256": hashlib.sha256(
            tasks_path.read_bytes()
        ).hexdigest(),
        "source_r4_sha256": hashlib.sha256(r4_path.read_bytes()).hexdigest(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload["counts"], indent=2))


if __name__ == "__main__":
    main()
