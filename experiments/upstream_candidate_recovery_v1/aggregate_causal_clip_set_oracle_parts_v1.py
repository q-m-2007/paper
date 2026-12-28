#!/usr/bin/env python3
"""Aggregate sharded causal clip set-oracle reports."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts-dir", type=Path, required=True)
    parser.add_argument(
        "--tasks",
        type=Path,
        default=Path(
            "/mnt/data0/qiaomai/Documents/reports/"
            "upstream_candidate_recovery_v1/"
            "tasks_train529_fold0_completed_v1.json"
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=Path(
            "/mnt/data0/qiaomai/Documents/reports/"
            "upstream_candidate_recovery_v1/"
            "clip_reseed_full529_sorted_union_v2_audit_v1"
        ),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tasks = json.loads(args.tasks.read_text())
    n_tasks = len(tasks)
    task_folds = np.asarray(
        [
            int(task.get("fold") if task.get("fold") is not None else 0)
            for task in tasks
        ],
        dtype=np.int64,
    )
    ks = [1, 2, 3, 4]
    modes = ("replace", "union_p1")
    arrays = None
    seen = np.zeros(n_tasks, dtype=bool)
    part_reports = []
    for part in sorted(
        path for path in args.parts_dir.glob("part_*")
        if path.is_dir()
    ):
        score_path = part / "task_oracle_scores.npz"
        report_path = part / "report.json"
        if not score_path.exists() or not report_path.exists():
            raise FileNotFoundError(part)
        with np.load(score_path, allow_pickle=False) as data:
            indices = data["task_indices"].astype(np.int64)
            if np.any(seen[indices]):
                raise RuntimeError(
                    f"duplicate task indices in {part}"
                )
            seen[indices] = True
            if arrays is None:
                arrays = {
                    key: np.zeros_like(data[key])
                    for key in data.files
                    if key != "task_indices"
                }
            for key in arrays:
                arrays[key][indices] = data[key][indices]
        part_reports.append(
            json.loads(report_path.read_text())
        )
    if arrays is None or not bool(seen.all()):
        raise RuntimeError(
            f"missing tasks: {np.flatnonzero(~seen).tolist()}"
        )
    p1_all = arrays["task_p1_all"]
    p1_present = arrays["task_p1_present"]
    present_frames = np.zeros(n_tasks, dtype=np.int64)
    with (args.audit_dir / "per_frame.csv").open() as handle:
        for row in csv.DictReader(handle):
            if row["gt_present"] == "True":
                present_frames[int(row["task"])] += 1
    present_tasks = present_frames > 0
    results = {}
    for mode in modes:
        for k in ks:
            ora_all = arrays[f"{mode}_k{k}_all"]
            ora_present = arrays[f"{mode}_k{k}_present"]
            delta_all = ora_all - p1_all
            delta_present = ora_present - p1_present
            fold_all = {}
            fold_present = {}
            for fold in sorted(np.unique(task_folds).tolist()):
                m = task_folds == fold
                fold_all[str(fold)] = float(
                    np.mean(delta_all[m])
                )
                fold_present[str(fold)] = float(
                    np.mean(delta_present[m & present_tasks])
                )
            set_clips = 0
            keep_clips = 0
            weighted_size_sum = 0.0
            for report in part_reports:
                row = report["results"][f"{mode}_k{k}"]
                set_clips += int(row["set_clips"])
                keep_clips += int(row["keep_clips"])
                weighted_size_sum += (
                    float(row["mean_selected_set_size"])
                    * int(row["set_clips"])
                )
            results[f"{mode}_k{k}"] = {
                "mode": mode,
                "k": k,
                "delta_jf_all_frames_task_macro": float(
                    np.mean(delta_all)
                ),
                "delta_jf_gt_present_task_macro": float(
                    np.mean(delta_present[present_tasks])
                ),
                "by_fold_all_frames": fold_all,
                "by_fold_gt_present": fold_present,
                "worst_fold_all_frames": float(
                    min(fold_all.values())
                ),
                "wins": int(np.sum(delta_all > 1e-9)),
                "losses": int(np.sum(delta_all < -1e-9)),
                "ties": int(
                    np.sum(np.abs(delta_all) <= 1e-9)
                ),
                "oracle_task_macro_all_frames": float(
                    np.mean(ora_all)
                ),
                "oracle_task_macro_gt_present": float(
                    np.mean(ora_present[present_tasks])
                ),
                "set_clips": int(set_clips),
                "keep_clips": int(keep_clips),
                "mean_selected_set_size": float(
                    weighted_size_sum / max(set_clips, 1)
                ),
            }
    empty_delta_all = arrays["task_empty_oracle_all"] - p1_all
    empty_delta_present = (
        arrays["task_empty_oracle_present"] - p1_present
    )
    part_clip_count = sum(
        int(r["clip_stats"]["clips"]) for r in part_reports
    )
    part_empty_clips = sum(
        int(r["clip_stats"]["empty_gt_clips"])
        for r in part_reports
    )
    weighted_candidates = sum(
        float(r["clip_stats"]["mean_candidates"])
        * int(r["clip_stats"]["clips"])
        for r in part_reports
    )
    report = {
        "protocol": {
            "name": "causal_clip_set_oracle_v1",
            "strictly_causal_k8": True,
            "clip_level_bidirectional": True,
            "oracle": (
                "GT-selected current-clip set oracle; diagnostic only, "
                "not a deployable selector"
            ),
            "candidate_visibility": (
                "current-clip masks plus persistent IDs already linked "
                "from past/current clips; no future clip"
            ),
            "set_search": (
                "greedy current-clip IoU proxy, exact96 J&F keep-vs-set "
                "comparison per clip"
            ),
            "modes": {
                "replace": "selected set replaces P1 mask",
                "union_p1": "selected set unioned with P1 mask",
            },
        },
        "tasks": n_tasks,
        "task_indices": list(range(n_tasks)),
        "tasks_with_gt_present": int(present_tasks.sum()),
        "p1_exact96_all_frames_task_macro": float(
            np.mean(p1_all)
        ),
        "p1_exact96_gt_present_task_macro": float(
            np.mean(p1_present[present_tasks])
        ),
        "ks": ks,
        "results": results,
        "empty_oracle_diagnostic": {
            "delta_jf_all_frames_task_macro": float(
                np.mean(empty_delta_all)
            ),
            "delta_jf_gt_present_task_macro": float(
                np.mean(empty_delta_present[present_tasks])
            ),
            "by_fold_all_frames": {
                str(fold): float(
                    np.mean(
                        empty_delta_all[
                            task_folds == fold
                        ]
                    )
                )
                for fold in sorted(
                    np.unique(task_folds).tolist()
                )
            },
            "not_deployable": True,
        },
        "clip_stats": {
            "clips": int(part_clip_count),
            "empty_gt_clips": int(part_empty_clips),
            "mean_candidates": float(
                weighted_candidates / max(part_clip_count, 1)
            ),
        },
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    np.savez_compressed(
        args.output_dir / "task_oracle_scores.npz",
        task_indices=np.arange(n_tasks, dtype=np.int64),
        **arrays,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
