#!/usr/bin/env python3
"""Audit candidate coverage and oracle headroom of the clip node table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


DEFAULT_DATA = (
    Path("/mnt/data0/qiaomai/Documents/reports")
    / "upstream_candidate_recovery_v1/clip_set_selector_v2/"
    "data_folds1to4"
)
DEFAULT_OUTPUT = (
    Path("/mnt/data0/qiaomai/Documents/reports")
    / "upstream_candidate_recovery_v1/clip_set_selector_v2/"
    "coverage_audit.json"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in (args.data / "clip_index.jsonl").read_text().splitlines()
        if line.strip()
    ]
    frame_records = []
    nodes_by_source = np.zeros(3, dtype=np.int64)
    clips_by_source = np.zeros(3, dtype=np.int64)
    clip_count = 0
    task_n_frames = {}
    for order, row in enumerate(rows, 1):
        with np.load(row["clip_path"], allow_pickle=False) as data:
            frame = data["node_frame"].astype(np.int64)
            source = data["node_source"].astype(np.int64)
            iou = data["node_iou"].astype(np.float64)
            present = data["frame_present"].astype(bool)
            n_frames = len(data["positions"])
            nodes_by_source += np.bincount(
                source, minlength=3
            )[:3]
            for value in range(3):
                clips_by_source[value] += int(
                    np.any(source == value)
                )
            for relative in range(n_frames):
                take = frame == relative
                values = iou[take]
                sources = source[take]
                p1 = values[sources == 0]
                p1_sam3_mask = sources <= 1
                p1_sam3 = values[p1_sam3_mask]
                all_values = values

                def best(array: np.ndarray) -> float:
                    return float(array.max()) if len(array) else 0.0

                frame_records.append(
                    {
                        "task": int(row["task"]),
                        "fold": row.get("fold"),
                        "present": int(present[relative]),
                        "p1": best(p1),
                        "p1_sam3": best(p1_sam3),
                        "all": best(all_values),
                        "best_source": (
                            int(sources[np.argmax(values)])
                            if len(values)
                            else -1
                        ),
                    }
                )
                task_n_frames[int(row["task"])] = (
                    task_n_frames.get(int(row["task"]), 0) + 1
                )
        clip_count += 1
        if order % 250 == 0 or order == len(rows):
            print(
                json.dumps(
                    {
                        "stage": "audit",
                        "clips_done": order,
                        "clips_total": len(rows),
                    }
                ),
                flush=True,
            )

    def summarize(records: list[dict]) -> dict:
        present = [record for record in records if record["present"]]

        def coverage(key: str, threshold: float = 0.5) -> float:
            return float(
                np.mean(
                    [record[key] >= threshold for record in present]
                )
            )

        def mean_iou(key: str) -> float:
            return float(
                np.mean([record[key] for record in present])
            )

        source_wins = {
            str(source): int(
                sum(
                    record["best_source"] == source
                    and record["all"] >= 0.5
                    for record in present
                )
            )
            for source in range(3)
        }
        return {
            "frames": len(records),
            "gt_present_frames": len(present),
            "p1_coverage_0.5": coverage("p1"),
            "p1_sam3_coverage_0.5": coverage("p1_sam3"),
            "all_coverage_0.5": coverage("all"),
            "p1_mean_best_iou": mean_iou("p1"),
            "p1_sam3_mean_best_iou": mean_iou("p1_sam3"),
            "all_mean_best_iou": mean_iou("all"),
            "best_source_wins": source_wins,
        }

    by_task = {}
    for record in frame_records:
        by_task.setdefault(record["task"], []).append(record)
    task_summaries = [
        summarize(records) for records in by_task.values()
    ]
    report = {
        "clips": clip_count,
        "tasks": len(by_task),
        "nodes_by_source": {
            "p1": int(nodes_by_source[0]),
            "sam3": int(nodes_by_source[1]),
            "amg": int(nodes_by_source[2]),
        },
        "clips_with_source": {
            "p1": int(clips_by_source[0]),
            "sam3": int(clips_by_source[1]),
            "amg": int(clips_by_source[2]),
        },
        "frame_micro": summarize(frame_records),
        "task_macro": {
            "p1_coverage_0.5": float(
                np.mean(
                    [
                        row["p1_coverage_0.5"]
                        for row in task_summaries
                        if row["gt_present_frames"]
                    ]
                )
            ),
            "p1_sam3_coverage_0.5": float(
                np.mean(
                    [
                        row["p1_sam3_coverage_0.5"]
                        for row in task_summaries
                        if row["gt_present_frames"]
                    ]
                )
            ),
            "all_coverage_0.5": float(
                np.mean(
                    [
                        row["all_coverage_0.5"]
                        for row in task_summaries
                        if row["gt_present_frames"]
                    ]
                )
            ),
            "all_mean_best_iou": float(
                np.mean(
                    [
                        row["all_mean_best_iou"]
                        for row in task_summaries
                        if row["gt_present_frames"]
                    ]
                )
            ),
        },
        "by_fold": {
            str(fold): summarize(
                [
                    record
                    for record in frame_records
                    if record["fold"] == fold
                ]
            )
            for fold in sorted(
                {
                    record["fold"]
                    for record in frame_records
                    if record["fold"] is not None
                }
            )
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
