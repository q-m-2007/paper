#!/usr/bin/env python3
"""Evaluate causal clip-level Top-k tracklet union against frozen P1."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import audit_point_track_gate0_full_v2 as audit


DOC = Path("/mnt/data0/qiaomai/Documents")
ROOT = DOC / "reports/upstream_candidate_recovery_v1"
FROZEN = audit.FROZEN
TASKS = audit.TASKS
META = audit.META
MASK_DICT = audit.MASK_DICT
CLIP_SIZE = 8


def task_ranges(task_ids: np.ndarray) -> dict[int, tuple[int, int]]:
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track-dir", type=Path, required=True)
    parser.add_argument("--candidate-features", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, default=TASKS)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ks", type=int, nargs="*", default=[1, 2, 3, 4, 6, 8])
    parser.add_argument(
        "--task-indices",
        type=int,
        nargs="*",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tasks = json.loads(args.tasks.read_text())
    meta = json.loads(META.read_text())["videos"]
    mask_dict = json.loads(MASK_DICT.read_text())
    frozen_tasks = json.loads(
        (FROZEN / "tasks.json").read_text()
    )
    frozen_lookup = {
        (str(task["video"]), str(task["exp_id"])): index
        for index, task in enumerate(frozen_tasks)
    }
    with np.load(args.candidate_features, allow_pickle=False) as data:
        task_ids = data["task_ids"].astype(np.int64)
        frame_ids = data["frame_ids"].astype(np.int64)
        oof_scores = data["oof_candidate_scores"].astype(np.float64)
    ranges = task_ranges(task_ids)
    if args.task_indices:
        task_indices = sorted(args.task_indices)
    else:
        task_indices = sorted(ranges)

    ks = sorted(set(int(value) for value in args.ks))
    frame_deltas = {
        k: {} for k in ks
    }
    frame_gt_present = {}
    frame_p1 = {}
    frame_folds = {}
    alignment_failures = 0

    for task_index in task_indices:
        start_row, end_row = ranges[task_index]
        task = tasks[task_index]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        n_frames = int(task["frames"])
        anno_ids = [
            str(value)
            for value in meta[video]["expressions"][exp_id].get(
                "anno_id", []
            )
        ]
        _, _, gt_unions, present = audit.decode_gt(
            mask_dict, anno_ids, n_frames
        )
        frozen_index = frozen_lookup[(video, exp_id)]
        with np.load(
            FROZEN / "task_masks" / f"{frozen_index:04d}.npz",
            allow_pickle=False,
        ) as frozen:
            p1_masks = audit.unpack96(frozen["p1_masks"])[:n_frames]

        track_path = args.track_dir / (
            f"task_{task_index:04d}_sam3_points.npz"
        )
        with np.load(track_path, allow_pickle=False) as archive:
            positions = archive["frame_pos"].astype(np.int64)
            object_ids = archive["obj_id"].astype(np.int64)
            clip_ids = archive["clip_id"].astype(np.int64)
            packed = archive["packed_masks"]
        masks = audit.unpack96(packed)
        nonempty = masks.reshape(len(masks), -1).any(axis=1)
        by_frame: dict[int, list[int]] = defaultdict(list)
        for record_index, pos in enumerate(positions.tolist()):
            if bool(nonempty[record_index]):
                by_frame[int(pos)].append(record_index)
        rows_by_frame: dict[int, list[int]] = defaultdict(list)
        for row_index in range(start_row, end_row):
            fid = int(frame_ids[row_index])
            pos = fid - task_index * 100000
            rows_by_frame[pos].append(row_index)

        track_scores: dict[
            tuple[int, int, int], list[float]
        ] = defaultdict(list)
        track_masks: dict[
            tuple[int, int, int], dict[int, np.ndarray]
        ] = defaultdict(dict)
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
                if not bool(p1_masks[pos].any()):
                    continue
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
                track_scores[key].append(float(oof_scores[row_index]))
                track_masks[key][pos] = masks[record_index]

        by_clip: dict[int, list[tuple[float, tuple[int, int, int]]]] = (
            defaultdict(list)
        )
        for key, values in track_scores.items():
            by_clip[key[0]].append(
                (float(np.mean(values)), key)
            )
        ranked: dict[int, list[tuple[int, int, int]]] = {}
        for online_clip, values in by_clip.items():
            values.sort(
                key=lambda item: (item[0], -item[1][1]),
                reverse=True,
            )
            ranked[online_clip] = [key for _, key in values]

        # Use task fold for grouping; completed manifest has fold 0..4.
        task_fold = int(
            task.get("fold")
            if task.get("fold") is not None
            else 0
        )
        for pos in range(n_frames):
            fid = task_index * 100000 + pos
            present_flag = bool(present[pos])
            p1 = p1_masks[pos]
            p1_nonempty = bool(p1.any())
            p1_jf = (
                float(
                    audit.score_masks_fast(
                        gt_unions[pos], p1[None]
                    )[2][0]
                )
                if present_flag
                else (0.0 if p1_nonempty else 100.0)
            )
            frame_p1[fid] = p1_jf
            frame_gt_present[fid] = present_flag
            frame_folds[fid] = task_fold
            online_clip = pos // CLIP_SIZE
            ordered = ranked.get(online_clip, [])
            # Evaluate each requested k at the same frame. A static track
            # repeats in every current clip and is re-ranked causally there.
            for k in ks:
                chosen = ordered[:k]
                union_mask = np.zeros((96, 96), dtype=bool)
                for key in chosen:
                    value = track_masks.get(key, {}).get(pos)
                    if value is not None:
                        union_mask |= value
                if p1_nonempty and union_mask.any():
                    if present_flag:
                        jf = float(
                            audit.score_masks_fast(
                                gt_unions[pos], union_mask[None]
                            )[2][0]
                        )
                    else:
                        jf = 0.0
                else:
                    jf = p1_jf
                frame_deltas[k][fid] = jf - p1_jf

    task_indices_all = sorted(
        {fid // 100000 for fid in frame_p1}
    )
    by_task = defaultdict(list)
    for fid in frame_p1:
        by_task[fid // 100000].append(fid)
    fold_values: dict[int, list[float]] = defaultdict(list)
    reports = {}
    for k in ks:
        task_deltas = []
        per_fold: dict[int, list[float]] = defaultdict(list)
        wins = losses = ties = 0
        for task in sorted(by_task):
            fids = by_task[task]
            delta = float(
                np.mean([frame_deltas[k].get(fid, 0.0) for fid in fids])
            )
            task_deltas.append(delta)
            per_fold[int(frame_folds[fids[0]])].append(delta)
            wins += int(delta > 1e-9)
            losses += int(delta < -1e-9)
            ties += int(abs(delta) <= 1e-9)
        reports[str(k)] = {
            "k": k,
            "delta_jf": float(np.mean(task_deltas)),
            "by_fold": {
                str(fold): float(np.mean(values))
                for fold, values in sorted(per_fold.items())
            },
            "worst_fold": float(
                min(np.mean(values) for values in per_fold.values())
            ),
            "wins": wins,
            "losses": losses,
            "ties": ties,
        }
    report = {
        "protocol": {
            "strictly_causal_k8": True,
            "clip_level_bidirectional": True,
            "score": "mean stored 5-fold/4-fold OOF candidate score per current-clip tracklet",
            "action": "Top-k tracklet mask union per current clip; P1 retained outside union",
            "gt_empty_policy": "No GT filter in selection; empty P1 retained",
        },
        "tasks": len(by_task),
        "alignment_failures": int(alignment_failures),
        "results": reports,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
