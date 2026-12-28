#!/usr/bin/env python3
"""Audit causal clip-level set-selection headroom on full529.

This is a diagnostic GT-oracle audit, not a deployable selector. For every
current 8-frame clip, candidate tracks are restricted to records available
in that clip (plus already-arrived persistent identities). The greedy set
search uses only current-clip masks and GT only as the diagnostic objective.
No future clip, no future mask, and no committed-mask rewrite is used.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import audit_point_track_gate0_full_v2 as audit


DOC = Path("/mnt/data0/qiaomai/Documents")
ROOT = DOC / "reports/upstream_candidate_recovery_v1"
TASKS = ROOT / "tasks_train529_fold0_completed_v1.json"
FROZEN = audit.FROZEN
META = audit.META
MASK_DICT = audit.MASK_DICT
CLIP_SIZE = 8


def unpack96(packed: np.ndarray) -> np.ndarray:
    return audit.unpack96(packed)


def frame_jf(gt_present: bool, gt: np.ndarray, mask: np.ndarray) -> float:
    if not bool(mask.any()):
        return 100.0 if not gt_present else 0.0
    if not gt_present:
        return 0.0
    return float(
        audit.score_masks_fast(gt, mask[None])[2][0]
    )


def greedy_set_for_clip(
    candidate_masks: np.ndarray,
    gt_unions: np.ndarray,
    present: np.ndarray,
    start: int,
    max_k: int,
    p1_masks: np.ndarray,
    union_with_p1: bool,
) -> tuple[list[int], np.ndarray]:
    """Greedy current-clip set using J proxy; returns selected indices and
    the output mask sequence for the selected set."""
    n_clip_frames = len(gt_unions)
    n_candidates = len(candidate_masks)
    if n_candidates == 0 or max_k <= 0:
        current = (
            p1_masks.copy()
            if union_with_p1
            else np.zeros(
                (n_clip_frames, 96, 96), dtype=bool
            )
        )
        return [], current

    selected: list[int] = []
    remaining = list(range(n_candidates))
    current_track_union = np.zeros(
        (n_clip_frames, 96, 96), dtype=bool
    )

    # Optimize sum of per-frame IoU over all clip frames. This is a fast
    # diagnostic proxy; final values are recomputed with exact96 J&F below.
    def score_trial(
        trial_track_union: np.ndarray,
    ) -> float:
        values = []
        for frame in range(n_clip_frames):
            if union_with_p1:
                trial = p1_masks[frame] | trial_track_union[frame]
            else:
                trial = trial_track_union[frame]
            if not bool(present[frame]):
                values.append(100.0 if not trial.any() else 0.0)
                continue
            gt_flat = gt_unions[frame].reshape(-1)
            pred_flat = trial.reshape(-1)
            inter = int(np.count_nonzero(gt_flat & pred_flat))
            union = int(np.count_nonzero(gt_flat | pred_flat))
            values.append(
                1.0 if union == 0 else inter / union
            )
        return float(np.sum(values))

    current_score = score_trial(current_track_union)
    while remaining and len(selected) < max_k:
        remaining_array = np.asarray(remaining, dtype=np.int64)
        trial_scores = []
        for candidate_index in remaining_array.tolist():
            trial_union = (
                current_track_union | candidate_masks[candidate_index]
            )
            trial_scores.append(score_trial(trial_union))
        trial_scores_array = np.asarray(
            trial_scores, dtype=np.float64
        )
        best_local = int(np.argmax(trial_scores_array))
        if (
            trial_scores_array[best_local]
            <= current_score + 1e-12
        ):
            break
        best_index = int(remaining_array[best_local])
        selected.append(best_index)
        remaining.remove(best_index)
        current_track_union |= candidate_masks[best_index]
        current_score = float(trial_scores_array[best_local])

    if union_with_p1:
        output = p1_masks | current_track_union
    else:
        output = current_track_union
    return selected, output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, default=TASKS)
    parser.add_argument("--ks", type=int, nargs="*", default=[1, 2, 3, 4])
    parser.add_argument("--task-indices", type=int, nargs="*")
    parser.add_argument(
        "--p1-nonempty-only",
        action="store_true",
        help=(
            "Keep P1 on p1-empty frames and remove candidates there; "
            "isolates replace/set headroom from P1-empty recovery."
        ),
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
    ks = sorted(set(int(value) for value in args.ks))
    task_indices = (
        sorted(set(int(value) for value in args.task_indices))
        if args.task_indices
        else list(range(len(tasks)))
    )

    modes = ("replace", "union_p1")
    task_p1_all = np.zeros(len(tasks), dtype=np.float64)
    task_p1_present = np.zeros(len(tasks), dtype=np.float64)
    task_oracle_all = {
        mode: {k: np.zeros(len(tasks), dtype=np.float64) for k in ks}
        for mode in modes
    }
    task_oracle_present = {
        mode: {k: np.zeros(len(tasks), dtype=np.float64) for k in ks}
        for mode in modes
    }
    selected_stats = {
        mode: {
            k: {"set_clips": 0, "keep_clips": 0, "set_sizes": []}
            for k in ks
        }
        for mode in modes
    }
    task_empty_oracle_all = np.zeros(len(tasks), dtype=np.float64)
    task_empty_oracle_present = np.zeros(
        len(tasks), dtype=np.float64
    )
    clip_rows = []
    n_frames_by_task = {}
    n_present_by_task = {}

    for task_index in task_indices:
        task = tasks[task_index]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        n_frames = int(task["frames"])
        n_frames_by_task[task_index] = n_frames
        anno_ids = [
            str(value)
            for value in meta[video]["expressions"][exp_id].get(
                "anno_id", []
            )
        ]
        _, _, gt_unions, present = audit.decode_gt(
            mask_dict, anno_ids, n_frames
        )
        n_present_by_task[task_index] = int(
            present.sum()
        )
        frozen_index = frozen_lookup[(video, exp_id)]
        with np.load(
            FROZEN / "task_masks" / f"{frozen_index:04d}.npz",
            allow_pickle=False,
        ) as frozen:
            p1_masks = unpack96(frozen["p1_masks"])[:n_frames]
        track_path = args.track_dir / (
            f"task_{task_index:04d}_sam3_points.npz"
        )
        with np.load(track_path, allow_pickle=False) as archive:
            positions = archive["frame_pos"].astype(np.int64)
            object_ids = archive["obj_id"].astype(np.int64)
            clip_ids = archive["clip_id"].astype(np.int64)
            source = (
                archive["source"].astype(np.int64)
                if "source" in archive.files
                else (clip_ids >= 100000).astype(np.int64)
            )
            track_persistent = (
                archive["track_persistent_id"].astype(np.int64)
                if "track_persistent_id" in archive.files
                else object_ids
            )
            packed = archive["packed_masks"]
        masks = unpack96(packed)
        nonempty = masks.reshape(len(masks), -1).any(axis=1)

        p1_frame_jf = np.zeros(n_frames, dtype=np.float64)
        for pos in range(n_frames):
            p1_frame_jf[pos] = frame_jf(
                bool(present[pos]),
                gt_unions[pos],
                p1_masks[pos],
            )
        task_p1_all[task_index] = float(p1_frame_jf.mean())
        task_p1_present[task_index] = (
            float(
                np.mean(
                    p1_frame_jf[present]
                )
            )
            if present.any()
            else 0.0
        )
        empty_frame_jf = np.zeros(n_frames, dtype=np.float64)
        for pos in range(n_frames):
            empty_frame_jf[pos] = frame_jf(
                bool(present[pos]),
                gt_unions[pos],
                np.zeros((96, 96), dtype=bool),
            )
        oracle_empty = np.maximum(
            p1_frame_jf, empty_frame_jf
        )
        task_empty_oracle_all[task_index] = float(
            oracle_empty.mean()
        )
        task_empty_oracle_present[task_index] = (
            float(np.mean(oracle_empty[present]))
            if present.any()
            else 0.0
        )

        # Split into current causal clips.
        records_by_clip: dict[int, list[int]] = defaultdict(list)
        for record_index, pos in enumerate(positions.tolist()):
            if not bool(nonempty[record_index]):
                continue
            pos = int(pos)
            raw_clip = int(clip_ids[record_index])
            online_clip = (
                raw_clip - 100000
                if raw_clip >= 100000
                else pos // CLIP_SIZE
            )
            records_by_clip[online_clip].append(record_index)

        oracle_outputs = {
            mode: {
                k: p1_frame_jf.copy()
                for k in ks
            }
            for mode in modes
        }
        # Store per-clip oracle masks only transiently.
        for online_clip in sorted(records_by_clip):
            start = online_clip * CLIP_SIZE
            end = min(start + CLIP_SIZE, n_frames)
            clip_indices = records_by_clip[online_clip]
            # Only current-clip records are used; no future masks.
            track_groups: dict[tuple[int, int], list[int]] = defaultdict(list)
            for record_index in clip_indices:
                key = (
                    int(source[record_index]),
                    int(track_persistent[record_index]),
                )
                track_groups[key].append(record_index)
            keys = sorted(track_groups)
            if not keys:
                continue
            candidate_masks = np.zeros(
                (len(keys), end - start, 96, 96),
                dtype=bool,
            )
            for candidate_index, key in enumerate(keys):
                for record_index in track_groups[key]:
                    pos = int(positions[record_index])
                    if start <= pos < end:
                        if args.p1_nonempty_only and not bool(
                            p1_masks[pos].any()
                        ):
                            continue
                        candidate_masks[
                            candidate_index, pos - start
                        ] |= masks[record_index]
            clip_gt = gt_unions[start:end]
            clip_present = present[start:end]
            clip_p1 = p1_masks[start:end]
            clip_rows.append(
                {
                    "task": task_index,
                    "clip": online_clip,
                    "candidates": len(keys),
                    "frames": end - start,
                    "gt_present_frames": int(
                        clip_present.sum()
                    ),
                }
            )
            for mode in modes:
                union_with_p1 = mode == "union_p1"
                for k in ks:
                    selected, output_masks = greedy_set_for_clip(
                        candidate_masks,
                        clip_gt,
                        clip_present,
                        start,
                        k,
                        clip_p1,
                        union_with_p1,
                    )
                    # Clip-level KEEP-vs-SET oracle: compare exact96
                    # J&F for P1 and the selected set over this clip.
                    p1_clip_scores = np.asarray(
                        [
                            frame_jf(
                                bool(clip_present[i]),
                                clip_gt[i],
                                clip_p1[i],
                            )
                            for i in range(end - start)
                        ],
                        dtype=np.float64,
                    )
                    set_clip_scores = np.asarray(
                        [
                            frame_jf(
                                bool(clip_present[i]),
                                clip_gt[i],
                                output_masks[i],
                            )
                            for i in range(end - start)
                        ],
                        dtype=np.float64,
                    )
                    use_set = (
                        len(selected) > 0
                        and float(set_clip_scores.sum())
                        > float(p1_clip_scores.sum())
                    )
                    if use_set:
                        selected_stats[mode][k][
                            "set_clips"
                        ] += 1
                        selected_stats[mode][k]["set_sizes"].append(
                            len(selected)
                        )
                    else:
                        selected_stats[mode][k][
                            "keep_clips"
                        ] += 1
                    chosen = (
                        set_clip_scores
                        if use_set
                        else p1_clip_scores
                    )
                    oracle_outputs[mode][k][
                        start:end
                    ] = chosen
            # The clip row above is appended once per clip, not per k.

        for mode in modes:
            for k in ks:
                values = oracle_outputs[mode][k]
                task_oracle_all[mode][k][task_index] = float(
                    values.mean()
                )
                task_oracle_present[mode][k][task_index] = (
                    float(np.mean(values[present]))
                    if present.any()
                    else 0.0
                )

    task_folds = np.asarray(
        [
            int(task.get("fold") if task.get("fold") is not None else 0)
            for task in tasks
        ],
        dtype=np.int64,
    )
    eval_mask = np.zeros(len(tasks), dtype=bool)
    eval_mask[task_indices] = True
    p1_all_macro = float(
        np.mean(task_p1_all[eval_mask])
    )
    p1_present_tasks = eval_mask & (
        np.asarray(
            [
                n_present_by_task.get(index, 0) > 0
                for index in range(len(tasks))
            ]
        )
    )
    p1_present_macro = float(
        np.mean(task_p1_present[p1_present_tasks])
    )
    report_results = {}
    for mode in modes:
        for k in ks:
            delta_all = task_oracle_all[mode][k] - task_p1_all
            delta_present = (
                task_oracle_present[mode][k] - task_p1_present
            )
            fold_all = {}
            fold_present = {}
            for fold in sorted(np.unique(task_folds[eval_mask]).tolist()):
                fold_mask = eval_mask & (task_folds == fold)
                fold_all[str(fold)] = float(
                    np.mean(delta_all[fold_mask])
                )
                fold_present[str(fold)] = float(
                    np.mean(delta_present[fold_mask])
                )
            report_results[
                f"{mode}_k{k}"
            ] = {
                "mode": mode,
                "k": k,
                "delta_jf_all_frames_task_macro": float(
                    np.mean(delta_all[eval_mask])
                ),
                "delta_jf_gt_present_task_macro": float(
                    np.mean(delta_present[p1_present_tasks])
                ),
                "by_fold_all_frames": fold_all,
                "by_fold_gt_present": fold_present,
                "worst_fold_all_frames": float(
                    min(fold_all.values())
                ),
                "wins": int(
                    np.sum(delta_all[eval_mask] > 1e-9)
                ),
                "losses": int(
                    np.sum(delta_all[eval_mask] < -1e-9)
                ),
                "ties": int(
                    np.sum(
                        np.abs(delta_all[eval_mask]) <= 1e-9
                    )
                ),
                "oracle_task_macro_all_frames": float(
                    np.mean(
                        task_oracle_all[mode][k][eval_mask]
                    )
                ),
                "oracle_task_macro_gt_present": float(
                    np.mean(
                        task_oracle_present[mode][k][
                            p1_present_tasks
                        ]
                    )
                ),
                "set_clips": int(
                    selected_stats[mode][k]["set_clips"]
                ),
                "keep_clips": int(
                    selected_stats[mode][k]["keep_clips"]
                ),
                "mean_selected_set_size": (
                    float(
                        np.mean(
                            selected_stats[mode][k]["set_sizes"]
                        )
                    )
                    if selected_stats[mode][k]["set_sizes"]
                    else 0.0
                ),
            }

    empty_delta_all = task_empty_oracle_all - task_p1_all
    empty_delta_present = (
        task_empty_oracle_present - task_p1_present
    )
    report = {
        "protocol": {
            "name": "causal_clip_set_oracle_v1",
            "strictly_causal_k8": True,
            "clip_level_bidirectional": True,
            "candidate_visibility": (
                "only current-clip records plus persistent IDs already "
                "linked from past/current clips; no future clip masks"
            ),
            "oracle": (
                "GT is used only to choose the best current-clip track "
                "set for diagnostic headroom; not deployable"
            ),
            "set_search": (
                "greedy current-clip IoU proxy followed by exact96 J&F "
                "keep-vs-set comparison"
            ),
            "modes": {
                "replace": "selected set replaces P1 mask",
                "union_p1": "selected set unioned with P1 mask",
            },
            "no_future_clip": True,
            "no_gt_in_features": True,
        },
        "tasks": int(eval_mask.sum()),
        "p1_exact96_all_frames_task_macro": p1_all_macro,
        "p1_exact96_gt_present_task_macro": p1_present_macro,
        "ks": ks,
        "results": report_results,
        "empty_oracle_diagnostic": {
            "delta_jf_all_frames_task_macro": float(
                np.mean(empty_delta_all[eval_mask])
            ),
            "delta_jf_gt_present_task_macro": float(
                np.mean(empty_delta_present[p1_present_tasks])
            ),
            "by_fold_all_frames": {
                str(fold): float(
                    np.mean(
                        empty_delta_all[
                            eval_mask & (task_folds == fold)
                        ]
                    )
                )
                for fold in sorted(
                    np.unique(task_folds[eval_mask]).tolist()
                )
            },
            "not_deployable": True,
        },
        "clip_stats": {
            "clips": len(clip_rows),
            "mean_candidates": float(
                np.mean([row["candidates"] for row in clip_rows])
            )
            if clip_rows
            else 0.0,
            "median_candidates": float(
                np.median([row["candidates"] for row in clip_rows])
            )
            if clip_rows
            else 0.0,
            "empty_gt_clips": int(
                sum(
                    row["gt_present_frames"] == 0
                    for row in clip_rows
                )
            ),
        },
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    np.savez_compressed(
        args.output_dir / "task_oracle_scores.npz",
        task_indices=np.asarray(task_indices, dtype=np.int64),
        task_p1_all=task_p1_all,
        task_p1_present=task_p1_present,
        task_present_frames=np.asarray(
            [
                n_present_by_task.get(index, 0)
                for index in range(len(tasks))
            ],
            dtype=np.int64,
        ),
        task_empty_oracle_all=task_empty_oracle_all,
        task_empty_oracle_present=task_empty_oracle_present,
        **{
            f"{mode}_k{k}_all": task_oracle_all[mode][k]
            for mode in modes
            for k in ks
        },
        **{
            f"{mode}_k{k}_present": task_oracle_present[mode][k]
            for mode in modes
            for k in ks
        },
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
