#!/usr/bin/env python3
"""Freeze a 64-expression train529 sample for the dev32 proof gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path("/mnt/data0/qiaomai/Documents")
TASKS = (
    ROOT
    / "reports/p2_identity_metric_v1/k8_always_train529_v1"
    / "tasks/cache249_plus_extra200_plus_v3/tasks.json"
)
META = ROOT / "data/MeViS_v1/train/meta_expressions.json"


def rank(seed: int, row: dict) -> str:
    return hashlib.sha256(
        f"{seed}|{row['video']}|{row['exp_id']}".encode()
    ).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--only-list", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--total", type=int, default=64)
    args = ap.parse_args()
    meta = json.loads(META.read_text())["videos"]
    tasks = json.loads(TASKS.read_text())
    by_fold = defaultdict(list)
    for task in tasks:
        video = str(task["video"])
        eid = str(task["exp_id"])
        if video not in meta or eid not in meta[video]["expressions"]:
            continue
        row = {
            "video": video,
            "exp_id": eid,
            "fold": int(task.get("fold", 0)),
            "expression": str(meta[video]["expressions"][eid]["exp"]),
            "anno_id": [
                int(x)
                for x in meta[video]["expressions"][eid]["anno_id"]
            ],
            "n_frames": len(meta[video]["frames"]),
        }
        by_fold[row["fold"]].append(row)
    quotas = {
        f: args.total // 5 + int(f < args.total % 5)
        for f in range(5)
    }
    selected = []
    for fold in range(5):
        rows = sorted(
            by_fold[fold],
            key=lambda row: rank(args.seed, row),
        )
        selected.extend(rows[: quotas[fold]])
    selected.sort(key=lambda row: (row["fold"], row["video"], row["exp_id"]))
    out = {
        "protocol": {
            "name": "samwise_native_p1_train64_v1",
            "split": "MeViS train529 only",
            "seed": args.seed,
            "fold_quotas": quotas,
            "selection": (
                "deterministic SHA256 within each existing fold; "
                "no model output or GT metric used"
            ),
        },
        "selected": len(selected),
        "expressions": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    args.only_list.write_text(
        "".join(f"{r['video']} {r['exp_id']}\n" for r in selected)
    )
    print(
        json.dumps(
            {
                "selected": len(selected),
                "fold_quotas": quotas,
                "expression_frames": sum(r["n_frames"] for r in selected),
                "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
