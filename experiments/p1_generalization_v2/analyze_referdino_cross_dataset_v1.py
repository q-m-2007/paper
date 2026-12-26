#!/usr/bin/env python3
"""Analyze the frozen per-frame ReferDINO Base->Fresh rule on DAVIS/YTVOS."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def _score(
    records: list[dict],
    dataset: str,
    threshold: float,
    margin_mode: str,
    n_tasks: int,
) -> dict:
    task_delta = defaultdict(float)
    task_frames = {}
    triggered = 0
    frame_deltas = []
    for record in records:
        task_id = int(record["task_id"])
        task_frames[task_id] = int(record["task_frames"])
        similarities = np.asarray(
            record["branch_similarity_per_frame"], dtype=np.float64
        )
        base_jf = np.asarray(record["base_jf_per_frame"], dtype=np.float64)
        fresh_jf = np.asarray(record["fresh_jf_per_frame"], dtype=np.float64)
        overlaps = np.asarray(record["base_fresh_iou"], dtype=np.float64)
        query_margin = float(record["query_margin"])
        for frame_index, position in enumerate(record["positions"]):
            if dataset == "ytvos" and int(position) == 0:
                continue
            if int(record["old_codes"][frame_index]) != 0:
                continue
            if float(overlaps[frame_index]) >= 0.1:
                continue
            order = np.argsort(-similarities[frame_index])
            if int(order[0]) != 1:
                continue
            branch_margin = float(
                similarities[frame_index, order[0]]
                - similarities[frame_index, order[1]]
            )
            if margin_mode == "branch":
                accepted = branch_margin >= threshold
            elif margin_mode == "query":
                accepted = query_margin >= threshold
            elif margin_mode == "min":
                accepted = min(branch_margin, query_margin) >= threshold
            else:
                raise ValueError(margin_mode)
            if not accepted:
                continue
            delta = float(fresh_jf[frame_index] - base_jf[frame_index])
            triggered += 1
            frame_deltas.append(delta)
            task_delta[task_id] += delta
    values = np.asarray(frame_deltas, dtype=np.float64)
    return {
        "threshold": float(threshold),
        "margin_mode": margin_mode,
        "triggered_frames": triggered,
        "triggered_tasks": len(task_delta),
        "wins_gt_0_5": int(np.sum(values > 0.5)),
        "losses_lt_minus_0_5": int(np.sum(values < -0.5)),
        "frame_mean_delta": float(values.mean()) if len(values) else 0.0,
        "task_mean_delta": float(
            sum(
                delta
                / max(
                    task_frames[task_id]
                    - (1 if dataset == "ytvos" else 0),
                    1,
                )
                for task_id, delta in task_delta.items()
            )
            / max(n_tasks, 1)
        ),
        "delta_gain_sum": float(np.maximum(values, 0).sum()),
        "delta_loss_sum": float(np.minimum(values, 0).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("davis", "ytvos"), required=True)
    parser.add_argument("--shards", type=Path, nargs="+", required=True)
    parser.add_argument("--task-count", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records = []
    for path in args.shards:
        records.extend(json.loads(path.read_text())["records"])
    report = {
        "dataset": args.dataset,
        "records": len(records),
        "threshold_grid": [],
    }
    for mode in ("branch", "query", "min"):
        for threshold in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
            report["threshold_grid"].append(
                _score(
                    records,
                    args.dataset,
                    threshold,
                    mode,
                    args.task_count,
                )
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
