#!/usr/bin/env python3
"""Clip-level, strictly causal tracklet selection diagnostic.

Each candidate row is mapped back to its source tracklet and current 8-frame
clip.  Decisions are aggregated per tracklet inside the current clip only.
The script reports both an oracle per-clip top-1 diagnostic and fixed
score-threshold policies using the stored OOF candidate score.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


DOC = Path("/mnt/data0/qiaomai/Documents")
ROOT = DOC / "reports/upstream_candidate_recovery_v1"
CLIP_SIZE = 8


def load_frames(per_frame_path: Path) -> dict[int, dict]:
    frames = {}
    with per_frame_path.open() as handle:
        for row in csv.DictReader(handle):
            fid = int(row["task"]) * 100000 + int(row["position"])
            present = row["gt_present"] == "True"
            p1_nonempty = row["p1_mask_nonempty"] == "True"
            p1_full = (
                float(row["p1_jf_gt_present"])
                if present
                else (0.0 if p1_nonempty else 100.0)
            )
            frames[fid] = {
                "task": int(row["task"]),
                "position": int(row["position"]),
                "fold": int(row["fold"]),
                "gt_present": present,
                "p1_nonempty": p1_nonempty,
                "p1_full": p1_full,
            }
    return frames


def task_row_ranges(
    task_ids: np.ndarray,
) -> dict[int, tuple[int, int]]:
    order = np.argsort(task_ids, kind="stable")
    sorted_tasks = task_ids[order]
    unique, starts, counts = np.unique(
        sorted_tasks, return_index=True, return_counts=True
    )
    ranges = {}
    for task, start, count in zip(
        unique.tolist(), starts.tolist(), counts.tolist()
    ):
        ranges[int(task)] = (
            int(order[start]),
            int(order[start + count - 1] + 1),
        )
    return ranges


def evaluate_deltas(
    frames: dict[int, dict],
    deltas_by_frame: dict[int, float],
) -> dict:
    by_task: dict[int, list[int]] = defaultdict(list)
    for fid, row in frames.items():
        by_task[int(row["task"])].append(fid)
    fold_values: dict[int, list[float]] = defaultdict(list)
    task_deltas = []
    wins = losses = ties = 0
    for task, fids in sorted(by_task.items()):
        values = [deltas_by_frame.get(fid, 0.0) for fid in fids]
        delta = float(np.mean(values))
        task_deltas.append(delta)
        fold_values[int(frames[fids[0]]["fold"])].append(delta)
        wins += int(delta > 1e-9)
        losses += int(delta < -1e-9)
        ties += int(abs(delta) <= 1e-9)
    return {
        "delta_jf": float(np.mean(task_deltas)),
        "by_fold": {
            str(fold): float(np.mean(values))
            for fold, values in sorted(fold_values.items())
        },
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--candidate-features", type=Path, required=True
    )
    parser.add_argument("--track-dir", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frames = load_frames(args.audit_dir / "per_frame.csv")
    with np.load(
        args.candidate_features, allow_pickle=False
    ) as data:
        feature_names = data["feature_names"].astype(str).tolist()
        feature_index = {
            name: index for index, name in enumerate(feature_names)
        }
        p1_iou_index = feature_index["p1_iou"]
        X = data["features"].astype(np.float32)
        task_ids = data["task_ids"].astype(np.int64)
        frame_ids = data["frame_ids"].astype(np.int64)
        folds = data["folds"].astype(np.int64)
        gains = data["gains"].astype(np.float32)
        candidate_jfs = data["candidate_jfs"].astype(np.float32)
        candidate_scores = data[
            "oof_candidate_scores"
        ].astype(np.float64)
        gt_present = data["gt_present"].astype(bool)

    ranges = task_row_ranges(task_ids)
    task_indices = sorted(ranges)
    thresholds = (
        0.0,
        0.90,
        0.95,
        0.97,
        0.975,
        0.98,
        0.985,
        0.99,
        0.992,
        0.995,
    )
    min_lengths = (1, 2, 3)
    policy_deltas = {
        (threshold, min_length): {}
        for threshold in thresholds
        for min_length in min_lengths
    }
    oracle_deltas: dict[int, float] = {}
    selected_counts = {
        (threshold, min_length): 0
        for threshold in thresholds
        for min_length in min_lengths
    }
    selected_track_rows = {
        (threshold, min_length): 0
        for threshold in thresholds
        for min_length in min_lengths
    }
    oracle_track_rows = 0
    alignment_failures = 0
    task_diagnostics = []

    for task_index in task_indices:
        start_row, end_row = ranges[task_index]
        task_path = args.track_dir / (
            f"task_{task_index:04d}_sam3_points.npz"
        )
        with np.load(task_path, allow_pickle=False) as archive:
            positions = archive["frame_pos"].astype(np.int64)
            object_ids = archive["obj_id"].astype(np.int64)
            clip_ids = archive["clip_id"].astype(np.int64)
            packed = archive["packed_masks"]
            nonempty = np.any(
                packed.reshape(len(packed), -1) != 0, axis=1
            )

        by_frame: dict[int, list[int]] = defaultdict(list)
        for record_index, position in enumerate(positions.tolist()):
            if bool(nonempty[record_index]):
                by_frame[int(position)].append(record_index)

        rows_by_frame: dict[int, list[int]] = defaultdict(list)
        for row_index in range(start_row, end_row):
            fid = int(frame_ids[row_index])
            pos = fid - task_index * 100000
            rows_by_frame[pos].append(row_index)

        task_frames = [
            fid
            for fid, row in frames.items()
            if int(row["task"]) == task_index
        ]
        # Tracklet -> rows in current 8-frame clip. A static track (clip_id 0)
        # is split into the same causal clip decisions as reseeded tracklets.
        tracklets: dict[
            tuple[int, int],
            list[tuple[int, int, float, float, float]],
        ] = defaultdict(list)
        for pos in sorted(rows_by_frame):
            row_indices = rows_by_frame[pos]
            record_indices = by_frame.get(pos, [])
            if len(row_indices) != len(record_indices):
                alignment_failures += max(
                    abs(len(row_indices) - len(record_indices)), 1
                )
                continue
            for row_index, record_index in zip(
                row_indices, record_indices
            ):
                fid = int(frame_ids[row_index])
                if not bool(gt_present[row_index]):
                    continue
                raw_clip = int(clip_ids[record_index])
                if raw_clip >= 100000:
                    online_clip = raw_clip - 100000
                else:
                    online_clip = pos // CLIP_SIZE
                track_key = (
                    online_clip,
                    int(object_ids[record_index]),
                )
                tracklets[track_key].append(
                    (
                        fid,
                        row_index,
                        float(candidate_scores[row_index]),
                        float(gains[row_index]),
                        float(X[row_index, p1_iou_index]),
                    )
                )

        # Fixed policy: choose the highest mean OOF candidate score per clip.
        clip_candidates: dict[int, list[tuple[float, int, list]]] = defaultdict(list)
        for (online_clip, object_id), entries in tracklets.items():
            if not entries:
                continue
            mean_score = float(
                np.mean([entry[2] for entry in entries])
            )
            clip_candidates[online_clip].append(
                (mean_score, object_id, entries)
            )

        best_by_clip = {}
        for online_clip, choices in clip_candidates.items():
            choices.sort(
                key=lambda item: (item[0], len(item[2]), -item[1]),
                reverse=True,
            )
            best_by_clip[online_clip] = choices[0]

        for threshold in thresholds:
            for min_length in min_lengths:
                deltas = {}
                for fid in task_frames:
                    row = frames[fid]
                    if not row["gt_present"] or not row["p1_nonempty"]:
                        continue
                    pos = int(row["position"])
                    online_clip = pos // CLIP_SIZE
                    choice = best_by_clip.get(online_clip)
                    if choice is None:
                        continue
                    mean_score, _, entries = choice
                    if mean_score < threshold:
                        continue
                    if len(entries) < min_length:
                        continue
                    delta = sum(
                        entry[3]
                        for entry in entries
                        if entry[0] == fid
                    )
                    if delta != 0.0:
                        deltas[fid] = delta
                        selected_counts[
                            (threshold, min_length)
                        ] += 1
                        selected_track_rows[
                            (threshold, min_length)
                        ] += len(entries)
                policy_deltas[(threshold, min_length)].update(
                    deltas
                )

        # Per-clip Oracle top-1 tracklet (diagnostic only).
        for online_clip, choices in clip_candidates.items():
            best_choice = None
            best_delta = 0.0
            for _, _, entries in choices:
                total_gain = sum(
                    entry[3]
                    for entry in entries
                    if frames[entry[0]]["p1_nonempty"]
                )
                if total_gain > best_delta:
                    best_delta = total_gain
                    best_choice = entries
            if best_choice is None:
                continue
            for fid, _, _, gain, _ in best_choice:
                if not frames[fid]["p1_nonempty"]:
                    continue
                if gain > 0.0:
                    oracle_deltas[fid] = oracle_deltas.get(fid, 0.0) + gain
            oracle_track_rows += len(best_choice)

        task_diagnostics.append(
            {
                "task": task_index,
                "fold": int(
                    folds[start_row]
                    if start_row < end_row
                    else -1
                ),
                "clip_tracklets": len(tracklets),
                "clip_decisions": len(best_by_clip),
            }
        )

    policy_reports = {}
    for (threshold, min_length), deltas in policy_deltas.items():
        key = f"t{threshold:.3f}_len{min_length}"
        report = evaluate_deltas(frames, deltas)
        report["threshold"] = threshold
        report["min_length"] = min_length
        report["replacement_frames"] = selected_counts[
            (threshold, min_length)
        ]
        report["replacement_track_rows"] = selected_track_rows[
            (threshold, min_length)
        ]
        policy_reports[key] = report
    oracle_report = evaluate_deltas(frames, oracle_deltas)
    oracle_report["replacement_track_rows"] = oracle_track_rows

    report = {
        "protocol": {
            "strictly_causal_k8": True,
            "clip_level_bidirectional": True,
            "decision_unit": (
                "one tracklet per current 8-frame clip; static tracks are "
                "evaluated independently in each current clip"
            ),
            "score": (
                "mean stored OOF candidate score within the selected "
                "tracklet in the current clip"
            ),
            "oracle_diagnostic": (
                "chooses one tracklet per clip with GT gain; never "
                "deployable and reported only as an upper bound"
            ),
            "no_threshold_selection_claim": True,
        },
        "tasks": len(task_indices),
        "alignment_failures": int(alignment_failures),
        "policy_by_threshold": policy_reports,
        "clip_top1_oracle": oracle_report,
        "task_diagnostics_sample": task_diagnostics[:20],
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
