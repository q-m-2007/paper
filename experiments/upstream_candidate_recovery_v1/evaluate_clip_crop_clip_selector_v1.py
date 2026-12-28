#!/usr/bin/env python3
"""Evaluate frozen CLIP crop alignment scores on the causal clip pool."""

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


def task_row_ranges(task_ids: np.ndarray) -> dict[int, tuple[int, int]]:
    order = np.argsort(task_ids, kind="stable")
    sorted_tasks = task_ids[order]
    unique, starts, counts = np.unique(
        sorted_tasks, return_index=True, return_counts=True
    )
    return {
        int(task): (
            int(order[start]),
            int(order[start + count - 1] + 1),
        )
        for task, start, count in zip(
            unique.tolist(), starts.tolist(), counts.tolist()
        )
    }


def load_clip_scores(score_dir: Path) -> dict[int, dict[tuple[int, int, int], dict]]:
    results = {}
    for path in sorted(score_dir.glob("task_*_clip_scores.npz")):
        with np.load(path, allow_pickle=False) as data:
            task = int(data["task"].item())
            rows = {}
            for index in range(len(data["object_id"])):
                key = (
                    int(data["online_clip"][index]),
                    int(data["object_id"][index]),
                    int(data["raw_clip_id"][index]),
                )
                rows[key] = {
                    "rep_pos": int(data["rep_pos"][index]),
                    "rep_area": float(data["rep_area"][index]),
                    "full_diff": float(data["full_diff"][index]),
                    "motion_diff": float(data["motion_diff"][index]),
                    "has_motion_words": int(
                        data["has_motion_words"][index]
                    )
                    if "has_motion_words" in data.files
                    else 1,
                    "full_cos": float(data["full_cos"][index]),
                    "motion_cos": float(
                        data["motion_cos"][index]
                    ),
                }
            results[task] = rows
    return results


def load_maskclip_scores(
    score_dir: Path,
) -> dict[int, dict[str, np.ndarray]]:
    results = {}
    for path in sorted(score_dir.glob("task_*_maskclip_scores.npz")):
        with np.load(path, allow_pickle=False) as data:
            task = int(data["task"].item())
            results[task] = {
                key: data[key].copy() for key in data.files
            }
    return results


def evaluate_policy(
    frames: dict[int, dict],
    selected_actions: dict[int, float],
    folds: tuple[int, ...],
) -> dict:
    by_task: dict[int, list[int]] = defaultdict(list)
    for fid, row in frames.items():
        by_task[int(row["task"])].append(fid)
    task_deltas = []
    fold_values = {fold: [] for fold in folds}
    wins = losses = ties = 0
    gt_empty_replacements = 0
    gt_empty_harm = 0.0
    high_quality_replacements = 0
    high_quality_harm = 0.0
    replacement_gains = []
    p1_nonempty_frames = 0
    for task, fids in sorted(by_task.items()):
        deltas = []
        for fid in fids:
            row = frames[fid]
            p1_nonempty_frames += int(bool(row["p1_nonempty"]))
            delta = selected_actions.get(fid, 0.0)
            if fid in selected_actions and abs(delta) > 1e-12:
                replacement_gains.append(delta)
                if not row["gt_present"]:
                    gt_empty_replacements += 1
                    gt_empty_harm += min(delta, 0.0)
                if row["p1_full"] >= 80.0:
                    high_quality_replacements += 1
                    high_quality_harm += min(delta, 0.0)
            deltas.append(delta)
        delta = float(np.mean(deltas))
        task_deltas.append(delta)
        fold_values[int(frames[fids[0]]["fold"])].append(delta)
        wins += int(delta > 1e-9)
        losses += int(delta < -1e-9)
        ties += int(abs(delta) <= 1e-9)
    gains = np.asarray(replacement_gains, dtype=np.float64)
    return {
        "delta_jf": float(np.mean(task_deltas)),
        "by_fold": {
            str(fold): float(np.mean(values))
            for fold, values in sorted(fold_values.items())
            if values
        },
        "worst_fold": float(
            min(
                np.mean(values)
                for values in fold_values.values()
                if values
            )
        ),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "replacement_frames": int(gains.size),
        "replacement_rate_all_frames": float(
            gains.size / max(len(frames), 1)
        ),
        "replacement_rate_p1_nonempty": float(
            gains.size / max(p1_nonempty_frames, 1)
        ),
        "replacement_mean_gain": (
            float(gains.mean()) if gains.size else 0.0
        ),
        "replacement_positive_rate": (
            float(np.mean(gains > 1e-6))
            if gains.size
            else 0.0
        ),
        "gt_empty_replacements": gt_empty_replacements,
        "gt_empty_harm": float(gt_empty_harm),
        "high_quality_replacements": high_quality_replacements,
        "high_quality_harm": float(high_quality_harm),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--candidate-features", type=Path, required=True
    )
    parser.add_argument("--track-dir", type=Path, required=True)
    parser.add_argument("--score-dir", type=Path, required=True)
    parser.add_argument("--maskclip-score-dir", type=Path, default=None)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frames = load_frames(args.audit_dir / "per_frame.csv")
    clip_scores = load_clip_scores(args.score_dir)
    maskclip_scores = (
        load_maskclip_scores(args.maskclip_score_dir)
        if args.maskclip_score_dir is not None
        else {}
    )
    with np.load(
        args.candidate_features, allow_pickle=False
    ) as data:
        task_ids = data["task_ids"].astype(np.int64)
        frame_ids = data["frame_ids"].astype(np.int64)
        folds = data["folds"].astype(np.int64)
        candidate_jfs = data["candidate_jfs"].astype(np.float32)
        candidate_gains = data["gains"].astype(np.float32)
    ranges = task_row_ranges(task_ids)
    fold_values = tuple(
        int(value) for value in np.unique(folds).tolist()
    )

    action_variants: dict[str, dict[str, dict[int, float]]] = {
        "full": defaultdict(dict),
        "motion": defaultdict(dict),
        "combined": defaultdict(dict),
        "motion_gated": defaultdict(dict),
        "motion_skip_static": defaultdict(dict),
    }
    maskclip_variants = (
        "mask_full",
        "mask_motion",
        "ring_full",
        "ring_motion",
    )
    threshold_values = (-0.05, -0.02, 0.0, 0.02, 0.05, 0.10)
    maskclip_actions = {
        variant: {
            threshold: defaultdict(dict)
            for threshold in threshold_values
        }
        for variant in maskclip_variants
    }
    threshold_actions = {
        variant: {
            threshold: defaultdict(dict)
            for threshold in threshold_values
        }
        for variant in action_variants
    }
    alignment_failures = 0

    for task_index in sorted(ranges):
        start_row, end_row = ranges[task_index]
        track_path = args.track_dir / (
            f"task_{task_index:04d}_sam3_points.npz"
        )
        with np.load(track_path, allow_pickle=False) as archive:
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

        track_entries: dict[
            tuple[int, int, int], list[tuple[int, int]]
        ] = defaultdict(list)
        for pos, row_indices in rows_by_frame.items():
            record_indices = by_frame.get(pos, [])
            if len(row_indices) != len(record_indices):
                alignment_failures += max(
                    abs(len(row_indices) - len(record_indices)), 1
                )
                continue
            for row_index, record_index in zip(
                row_indices, record_indices
            ):
                raw_clip = int(clip_ids[record_index])
                online_clip = (
                    raw_clip - 100000
                    if raw_clip >= 100000
                    else pos // CLIP_SIZE
                )
                key = (
                    online_clip,
                    int(object_ids[record_index]),
                    raw_clip,
                )
                fid = int(frame_ids[row_index])
                if frames[fid]["p1_nonempty"]:
                    track_entries[key].append(
                        (fid, row_index)
                    )

        task_scores = clip_scores.get(task_index, {})
        task_maskclip = maskclip_scores.get(task_index)
        clip_choices: dict[str, dict[int, list]] = {
            variant: defaultdict(list)
            for variant in action_variants
        }
        maskclip_choices: dict[int, list] = defaultdict(list)
        for key, entries in track_entries.items():
            score_row = task_scores.get(key)
            if score_row is None:
                continue
            full = float(score_row["full_diff"])
            motion = float(score_row["motion_diff"])
            combined = 0.5 * (full + motion)
            has_motion = bool(score_row["has_motion_words"])
            motion_gated = motion if has_motion else full
            motion_skip_static = motion if has_motion else -1e9
            for variant, score in (
                ("full", full),
                ("motion", motion),
                ("combined", combined),
                ("motion_gated", motion_gated),
                ("motion_skip_static", motion_skip_static),
            ):
                clip_choices[variant][key[0]].append(
                    (score, key, entries)
                )
            if task_maskclip is not None:
                mask_values = {}
                for name, source_name in (
                    ("mask_full", "mask_full_diff"),
                    ("mask_motion", "mask_motion_diff"),
                    ("ring_full", "ring_full_diff"),
                    ("ring_motion", "ring_motion_diff"),
                ):
                    values = [
                        float(
                            task_maskclip[source_name][
                                row_index - start_row
                            ]
                        )
                        for _, row_index in entries
                    ]
                    mask_values[name] = (
                        float(np.mean(values))
                        if values
                        else float("-inf")
                    )
                if float(mask_values["mask_full"]) > float("-inf"):
                    maskclip_choices[key[0]].append(
                        (mask_values, key, entries)
                    )

        for variant in action_variants:
            for online_clip, choices in clip_choices[variant].items():
                choices.sort(
                    key=lambda item: (
                        item[0],
                        len(item[2]),
                        -item[1][1],
                    ),
                    reverse=True,
                )
                best_score, _, best_entries = choices[0]
                for threshold in threshold_values:
                    if best_score < threshold:
                        continue
                    target = threshold_actions[variant][
                        threshold
                    ]
                    for fid, row_index in best_entries:
                        row = frames[fid]
                        if not row["p1_nonempty"]:
                            continue
                        candidate_jf = float(
                            candidate_jfs[row_index]
                        )
                        delta = (
                            candidate_jf - float(row["p1_full"])
                            if row["gt_present"]
                            else 0.0
                        )
                        target[fid] = delta
            if task_maskclip is not None:
                for online_clip, choices in maskclip_choices.items():
                    ranked = {
                        variant: sorted(
                            choices,
                            key=lambda item: (
                                item[0][variant],
                                len(item[2]),
                                -item[1][1],
                            ),
                            reverse=True,
                        )
                        for variant in maskclip_variants
                    }
                    for variant in maskclip_variants:
                        best_values, _, best_entries = ranked[
                            variant
                        ][0]
                        best_score = float(best_values[variant])
                        for threshold in threshold_values:
                            if best_score < threshold:
                                continue
                            target = maskclip_actions[variant][
                                threshold
                            ]
                            for fid, row_index in best_entries:
                                row = frames[fid]
                                if not row["p1_nonempty"]:
                                    continue
                                delta = (
                                    float(candidate_jfs[row_index])
                                    - float(row["p1_full"])
                                    if row["gt_present"]
                                    else 0.0
                                )
                                target[fid] = delta

    variant_reports = {}
    for variant in action_variants:
        variant_reports[variant] = {
            "thresholds": {
                str(threshold): evaluate_policy(
                    frames,
                    threshold_actions[variant][threshold],
                    fold_values,
                )
                for threshold in threshold_values
            },
            "zero_threshold": evaluate_policy(
                frames,
                threshold_actions[variant][0.0],
                fold_values,
            ),
        }
    for variant in maskclip_variants:
        variant_reports[variant] = {
            "thresholds": {
                str(threshold): evaluate_policy(
                    frames,
                    maskclip_actions[variant][threshold],
                    fold_values,
                )
                for threshold in threshold_values
            },
            "zero_threshold": evaluate_policy(
                frames,
                maskclip_actions[variant][0.0],
                fold_values,
            ),
        }

    baseline = evaluate_policy(frames, {}, fold_values)
    baseline_jf_all = float(
        np.mean(
            [
                np.mean(
                    [
                        frames[fid]["p1_full"]
                        for fid in fids
                    ]
                )
                for fids in defaultdict(
                    list,
                    {
                        task: [
                            fid
                            for fid, row in frames.items()
                            if row["task"] == task
                        ]
                        for task in sorted(
                            {row["task"] for row in frames.values()}
                        )
                    },
                ).values()
            ]
        )
    )
    baseline_jf_gt_present = float(
        np.mean(
            [
                np.mean(
                    [
                        frames[fid]["p1_full"]
                        for fid in [
                            fid
                            for fid, row in frames.items()
                            if row["task"] == task
                            and row["gt_present"]
                        ]
                    ]
                )
                for task in sorted(
                    {row["task"] for row in frames.values()}
                )
            ]
        )
    )
    report = {
        "protocol": {
            "strictly_causal_k8": True,
            "clip_level_bidirectional": True,
            "selection": (
                "one tracklet per current clip ranked by frozen CLIP crop "
                "alignment difference versus the P1 mask crop; zero "
                "threshold is the predeclared boundary"
            ),
            "gt_empty_policy": (
                "GT is never used to filter tracklets or select actions; "
                "clips with empty P1 remain P1"
            ),
            "threshold_sweep": "diagnostic only",
            "diagnostic_only": True,
        },
        "tasks": len(ranges),
        "alignment_failures": int(alignment_failures),
        "p1_full_task_macro": baseline_jf_all,
        "p1_gt_present_task_macro": baseline_jf_gt_present,
        "baseline_zero_delta": baseline,
        "variants": variant_reports,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
