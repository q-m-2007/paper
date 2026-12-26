#!/usr/bin/env python3
"""Aggregate AMG16 upstream-gap audits with complete train529 denominator."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


DOC = Path("/mnt/data0/qiaomai/Documents")
REPORTS = DOC / "reports"
TASKS = REPORTS / "p1_rgle_v11/out/d17_baseline/tasks.json"
ORACLE = (
    REPORTS
    / "p2_identity_metric_v1/k8_always_train529_v1"
    / "expanded_oracle_exact96_v2.npz"
)


def summarize(values: list[float]) -> dict | None:
    if not values:
        return None
    x = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(x)),
        "mean": float(x.mean()),
        "p10": float(np.percentile(x, 10)),
        "p50": float(np.percentile(x, 50)),
        "p90": float(np.percentile(x, 90)),
        "max": float(x.max()),
    }


def bucket(area: float) -> str:
    if area < 0.01:
        return "lt_1pct"
    if area < 0.05:
        return "1_to_5pct"
    return "ge_5pct"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    tasks = json.loads(TASKS.read_text())
    task_frames = np.asarray(
        [int(task["frames"]) for task in tasks], dtype=np.int64
    )
    oracle = np.load(ORACLE, allow_pickle=True)
    p1_task = np.zeros(len(tasks), dtype=np.float64)
    for task, score in zip(
        oracle["task_id"], oracle["scores"][:, 0]
    ):
        p1_task[int(task)] += float(score)
    p1_macro = float(np.mean(p1_task / task_frames))

    rows = []
    for path in sorted(args.shards.glob("shard_*.json")):
        payload = json.loads(path.read_text())
        rows.extend(payload["rows"])
    keys = [(int(row["tid"]), int(row["pos"])) for row in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate (task, frame) rows")
    if len(rows) != 6339:
        raise RuntimeError(("unexpected total rows", len(rows)))

    oracle_gain_task = np.zeros(len(tasks), dtype=np.float64)
    top1_signed_task = np.zeros(len(tasks), dtype=np.float64)
    top1_oracle_gate_task = np.zeros(len(tasks), dtype=np.float64)
    chosen_oracle_by_task: dict[int, list[float]] = {}
    chosen_top1_by_task: dict[int, list[float]] = {}
    for row in rows:
        tid = int(row["tid"])
        oracle_gain_task[tid] += float(row["oracle_gain"])
        signed = float(row["quality_top1_jf"]) - float(row["p1_jf"])
        top1_signed_task[tid] += signed
        top1_oracle_gate_task[tid] += float(
            row["quality_top1_gain"]
        )
        chosen_oracle_by_task.setdefault(tid, []).append(
            float(row["oracle_gain"])
        )
        chosen_top1_by_task.setdefault(tid, []).append(signed)

    oracle_macro = float(
        np.mean((p1_task + oracle_gain_task) / task_frames)
    )
    top1_signed_macro = float(
        np.mean((p1_task + top1_signed_task) / task_frames)
    )
    top1_gate_macro = float(
        np.mean((p1_task + top1_oracle_gate_task) / task_frames)
    )

    def split_summary(name: str, subset: list[dict]) -> dict:
        if not subset:
            return {"name": name, "frames": 0}
        return {
            "name": name,
            "frames": len(subset),
            "r50_frames": int(sum(bool(r["r50_any"]) for r in subset)),
            "r50_rate": float(
                np.mean([bool(r["r50_any"]) for r in subset])
            ),
            "positive_gain_frames": int(
                sum(bool(r["positive_gain"]) for r in subset)
            ),
            "oracle_gain_mean_on_subset": float(
                np.mean([float(r["oracle_gain"]) for r in subset])
            ),
            "quality_top1_signed_mean": float(
                np.mean(
                    [
                        float(r["quality_top1_jf"])
                        - float(r["p1_jf"])
                        for r in subset
                    ]
                )
            ),
            "kept_candidates": summarize(
                [float(r["kept_candidates"]) for r in subset]
            ),
        }

    area_splits = {
        name: split_summary(
            name,
            [row for row in rows if bucket(float(row["gt_area"])) == name],
        )
        for name in ("lt_1pct", "1_to_5pct", "ge_5pct")
    }
    loc_splits = {
        "loc_valid": split_summary(
            "loc_valid", [row for row in rows if bool(row["loc_valid"])]
        ),
        "loc_invalid": split_summary(
            "loc_invalid",
            [row for row in rows if not bool(row["loc_valid"])],
        ),
    }

    report = {
        "scope": {
            "dataset": "MeViS train529",
            "tasks": len(tasks),
            "frames": int(task_frames.sum()),
            "gap_frames": len(rows),
            "metric": (
                "exact96 J&F, expression macro, complete 529-task denominator"
            ),
            "candidate_source": (
                "current-frame frozen SAM2 AMG, points_per_side=16"
            ),
            "strictly_causal_k8": True,
            "future_frames": False,
            "p1_modified": False,
            "blind_splits_touched": False,
        },
        "coverage": {
            "any_candidate_frames": int(
                sum(int(row["kept_candidates"]) > 0 for row in rows)
            ),
            "r50_frames": int(sum(bool(row["r50_any"]) for row in rows)),
            "r50_rate_all_gap_frames": float(
                np.mean([bool(row["r50_any"]) for row in rows])
            ),
            "positive_gain_frames": int(
                sum(bool(row["positive_gain"]) for row in rows)
            ),
            "best_iou_when_r50": summarize(
                [
                    float(row["best_iou"])
                    for row in rows
                    if bool(row["r50_any"])
                ]
            ),
            "max_iou_any": summarize(
                [float(row["max_iou_any"]) for row in rows]
            ),
            "kept_candidates_per_frame": summarize(
                [float(row["kept_candidates"]) for row in rows]
            ),
        },
        "metrics_exact96": {
            "p1_baseline_jf": p1_macro,
            "oracle_replace_jf": oracle_macro,
            "oracle_delta_jf": oracle_macro - p1_macro,
            "quality_top1_always_replace_jf": top1_signed_macro,
            "quality_top1_always_replace_delta_jf": (
                top1_signed_macro - p1_macro
            ),
            "quality_top1_oracle_gate_jf": top1_gate_macro,
            "quality_top1_oracle_gate_delta_jf": (
                top1_gate_macro - p1_macro
            ),
        },
        "splits": {
            "by_gt_area": area_splits,
            "by_loc_validity": loc_splits,
        },
        "frame_gain": {
            "oracle_positive": summarize(
                [
                    float(row["oracle_gain"])
                    for row in rows
                    if float(row["oracle_gain"]) > 0
                ]
            ),
            "quality_top1_signed_all": summarize(
                [
                    float(row["quality_top1_jf"]) - float(row["p1_jf"])
                    for row in rows
                ]
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
