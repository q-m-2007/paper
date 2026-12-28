#!/usr/bin/env python3
"""Evaluate Top-16 VLM tournament choices on complete train529 exact96.

Reports matched-P1 actual J&F, Oracle-gated J&F, five-fold/worst-slice
breakdowns, Win/Lose/Tie and video-level bootstrap uncertainty.  GT is
used only for evaluation and the explicitly-labelled Oracle gate.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import audit_causal_clip_set_oracle_v1 as oracle


CLIP_SIZE = 8
CONTROLS = ("no_text", "real_text", "swapped_text")
RISK_SLICES = (
    "gt_empty",
    "p1_high_quality_clip",
    "small_target_area_lt_1pct",
    "p1_empty",
)


def bootstrap_ci(
    values: np.ndarray,
    draws: int,
    seed: int,
) -> list[float]:
    rng = np.random.default_rng(seed)
    sampled = values[
        rng.integers(0, len(values), size=(draws, len(values)))
    ].mean(axis=1)
    return [
        float(np.quantile(sampled, 0.025)),
        float(np.quantile(sampled, 0.975)),
    ]


def video_cluster_bootstrap(
    metric_vectors: dict[str, np.ndarray],
    videos: list[str],
    draws: int,
    seed: int,
) -> dict:
    video_indices: dict[str, list[int]] = defaultdict(list)
    for task_index, video in enumerate(videos):
        video_indices[str(video)].append(task_index)
    video_names = sorted(video_indices)
    rng = np.random.default_rng(seed)
    sampled_videos = rng.integers(
        0,
        len(video_names),
        size=(draws, len(video_names)),
    )
    samples = {}
    ci95 = {}
    for name, values in metric_vectors.items():
        video_values = np.asarray(
            [
                float(
                    values[video_indices[video]].mean()
                )
                for video in video_names
            ],
            dtype=np.float64,
        )
        sample = video_values[sampled_videos].mean(axis=1)
        samples[name] = sample
        ci95[name] = [
            float(np.quantile(sample, 0.025)),
            float(np.quantile(sample, 0.975)),
        ]
    paired = {}
    pairs = (
        (
            "real_text_minus_no_text_actual",
            "real_text_actual",
            "no_text_actual",
        ),
        (
            "real_text_minus_no_text_oracle_gate",
            "real_text_oracle_gate",
            "no_text_oracle_gate",
        ),
        (
            "real_text_minus_swapped_text_actual",
            "real_text_actual",
            "swapped_text_actual",
        ),
        (
            "real_text_minus_swapped_text_oracle_gate",
            "real_text_oracle_gate",
            "swapped_text_oracle_gate",
        ),
    )
    for name, left, right in pairs:
        diff = samples[left] - samples[right]
        paired[name] = [
            float(np.quantile(diff, 0.025)),
            float(np.quantile(diff, 0.975)),
        ]
    return {
        "draws": int(draws),
        "seed": int(seed),
        "videos": len(video_names),
        "ci95": ci95,
        "paired_ci95": paired,
    }


def load_track_archive(track_dir: Path, task_index: int) -> dict:
    path = track_dir / f"task_{task_index:04d}_sam3_points.npz"
    with np.load(path, allow_pickle=False) as archive:
        return {
            "positions": archive["frame_pos"].astype(np.int64),
            "object_ids": archive["obj_id"].astype(np.int64),
            "clip_ids": archive["clip_id"].astype(np.int64),
            "packed_masks": archive["packed_masks"].copy(),
        }


def build_selected_sequence(
    masks: np.ndarray,
    positions: np.ndarray,
    object_ids: np.ndarray,
    online_clips: np.ndarray,
    object_id: int,
    online_clip: int,
    start: int,
    end: int,
) -> np.ndarray:
    sequence = np.zeros((end - start, 96, 96), dtype=bool)
    selected = (
        (object_ids == int(object_id))
        & (online_clips == int(online_clip))
    )
    for record_index in np.flatnonzero(selected).tolist():
        pos = int(positions[record_index])
        if start <= pos < end:
            sequence[pos - start] |= masks[record_index]
    return sequence


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shortlist-manifest", type=Path, required=True)
    parser.add_argument("--choice-dir", type=Path, required=True)
    parser.add_argument("--track-dir", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, default=oracle.TASKS)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(args.shortlist_manifest.read_text())
    clips = manifest["clips"]
    clip_by_index = {
        int(clip["clip_index"]): clip for clip in clips
    }
    tasks_manifest = json.loads(args.tasks.read_text())
    if len(tasks_manifest) != 529:
        raise RuntimeError("expected 529 train529 tasks")
    if sum(int(task["frames"]) for task in tasks_manifest) != 28247:
        raise RuntimeError("unexpected full529 frame denominator")
    if len(clips) != 3278:
        raise RuntimeError("expected 3278 shortlist clips")
    if int(manifest["candidate_records"]) != 52441:
        raise RuntimeError("expected 52441 Top16 records")
    video_to_folds = defaultdict(set)
    for task in tasks_manifest:
        video_to_folds[str(task["video"])].add(
            int(
                task.get("fold")
                if task.get("fold") is not None
                else 0
            )
        )
    if any(len(values) != 1 for values in video_to_folds.values()):
        raise RuntimeError("video-grouped fold violation")
    meta = json.loads(oracle.META.read_text())["videos"]
    mask_dict = json.loads(oracle.MASK_DICT.read_text())
    frozen_tasks = json.loads(
        (oracle.FROZEN / "tasks.json").read_text()
    )
    frozen_lookup = {
        (str(task["video"]), str(task["exp_id"])): index
        for index, task in enumerate(frozen_tasks)
    }
    task_folds = np.asarray(
        [
            int(
                task.get("fold")
                if task.get("fold") is not None
                else 0
            )
            for task in tasks_manifest
        ],
        dtype=np.int64,
    )

    choice_files = sorted(args.choice_dir.glob("choices_shard*.jsonl"))
    if not choice_files:
        raise FileNotFoundError("no full529 shard choice files")
    choices = {}
    for path in choice_files:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (int(row["clip_index"]), str(row["control"]))
            if key in choices:
                raise RuntimeError(f"duplicate choice key: {key}")
            choices[key] = row
    expected_keys = {
        (int(clip["clip_index"]), control)
        for clip in clips
        for control in CONTROLS
    }
    if set(choices) != expected_keys:
        missing = sorted(expected_keys - set(choices))[:20]
        extra = sorted(set(choices) - expected_keys)[:20]
        raise RuntimeError(
            f"choice coverage mismatch missing={missing} extra={extra}"
        )
    for (clip_index, control), row in choices.items():
        clip = clip_by_index[clip_index]
        task_row = tasks_manifest[int(clip["task"])]
        if str(task_row["video"]) != str(clip["video"]):
            raise RuntimeError("clip/video manifest mismatch")
        if int(task_folds[int(clip["task"])]) != int(clip["fold"]):
            raise RuntimeError("clip/task fold mismatch")
        if (
            int(row["task"]) != int(clip["task"])
            or int(row["fold"]) != int(clip["fold"])
            or int(row["online_clip"]) != int(clip["online_clip"])
        ):
            raise RuntimeError(
                f"choice/manifest mismatch {clip_index} {control}"
            )
        selected_id = int(row["selected_object_id"])
        if selected_id >= 0 and selected_id not in [
            int(value) for value in clip["candidate_object_ids"]
        ]:
            raise RuntimeError(
                f"selected id outside shortlist {clip_index} "
                f"{selected_id}"
            )

    # Per-control per-task frame-delta accumulators for actual and gate.
    task_count = len(tasks_manifest)
    delta_actual = {
        control: np.zeros(task_count, dtype=np.float64)
        for control in CONTROLS
    }
    delta_gate = {
        control: np.zeros(task_count, dtype=np.float64)
        for control in CONTROLS
    }
    slice_sum_actual = {
        control: {
            name: np.zeros(task_count, dtype=np.float64)
            for name in RISK_SLICES
        }
        for control in CONTROLS
    }
    slice_sum_gate = {
        control: {
            name: np.zeros(task_count, dtype=np.float64)
            for name in RISK_SLICES
        }
        for control in CONTROLS
    }
    slice_count = {
        name: np.zeros(task_count, dtype=np.int64)
        for name in RISK_SLICES
    }
    swapped_available = np.zeros(len(clips), dtype=bool)
    swapped_available_by_task = np.zeros(
        len(tasks_manifest), dtype=bool
    )
    swapped_selection_changed = []

    clips_by_task: dict[int, list[dict]] = defaultdict(list)
    for clip in clips:
        clips_by_task[int(clip["task"])].append(clip)

    p1_task_all = np.zeros(task_count, dtype=np.float64)
    task_frames_by_task = np.zeros(task_count, dtype=np.int64)
    for task_index in range(len(tasks_manifest)):
        task = tasks_manifest[task_index]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        n_frames = int(task["frames"])
        task_frames_by_task[task_index] = n_frames
        primary_annos = [
            str(value)
            for value in meta[video]["expressions"][exp_id].get(
                "anno_id", []
            )
        ]
        _, _, gt_primary, present_primary = oracle.audit.decode_gt(
            mask_dict,
            primary_annos,
            n_frames,
        )
        frozen_index = frozen_lookup[(video, exp_id)]
        with np.load(
            oracle.FROZEN
            / "task_masks"
            / f"{frozen_index:04d}.npz",
            allow_pickle=False,
        ) as frozen:
            p1_masks = oracle.unpack96(
                frozen["p1_masks"]
            )[:n_frames]
        p1_jf = np.asarray(
            [
                oracle.frame_jf(
                    bool(present_primary[pos]),
                    gt_primary[pos],
                    p1_masks[pos],
                )
                for pos in range(n_frames)
            ],
            dtype=np.float64,
        )
        p1_task_all[task_index] = float(p1_jf.mean())
        task_clips = sorted(
            clips_by_task.get(task_index, []),
            key=lambda clip: int(clip["online_clip"]),
        )
        if not task_clips:
            continue
        p1_nonempty = np.any(
            p1_masks.reshape(n_frames, -1), axis=1
        )
        gt_area_fraction = (
            gt_primary.reshape(n_frames, -1).sum(axis=1)
            / float(96 * 96)
        )

        archive = load_track_archive(args.track_dir, task_index)
        masks = oracle.unpack96(archive["packed_masks"])
        positions = archive["positions"]
        object_ids = archive["object_ids"]
        raw_clips = archive["clip_ids"]
        online_clips = np.where(
            raw_clips >= 100000,
            raw_clips - 100000,
            positions // CLIP_SIZE,
        ).astype(np.int64)
        sequence_cache = {}

        for clip in task_clips:
            clip_index = int(clip["clip_index"])
            online_clip = int(clip["online_clip"])
            start = online_clip * CLIP_SIZE
            end = min(start + CLIP_SIZE, n_frames)
            clip_len = end - start
            p1_clip_jf = p1_jf[start:end]
            clip_present = present_primary[start:end]
            if clip["swapped"].get("available", False):
                swapped_available[clip_index] = True
                swapped_available_by_task[task_index] = True
            high_quality = False
            if bool(clip_present.any()):
                high_quality = bool(
                    p1_clip_jf[clip_present].mean() >= 75.0
                )
            slice_masks = {
                "gt_empty": ~clip_present,
                "p1_high_quality_clip": np.full(
                    clip_len, high_quality, dtype=bool
                ),
                "small_target_area_lt_1pct": (
                    clip_present
                    & (
                        gt_area_fraction[start:end]
                        < 0.01
                    )
                ),
                "p1_empty": ~p1_nonempty[start:end],
            }
            for slice_name, mask in slice_masks.items():
                slice_count[slice_name][task_index] += int(
                    mask.sum()
                )

            selected_by_control = {}
            for control in CONTROLS:
                selected_id = int(
                    choices[
                        (clip_index, control)
                    ]["selected_object_id"]
                )
                selected_by_control[control] = selected_id
                if selected_id < 0:
                    new_clip_masks = p1_masks[start:end]
                else:
                    key = (online_clip, selected_id)
                    if key not in sequence_cache:
                        sequence_cache[
                            key
                        ] = build_selected_sequence(
                            masks,
                            positions,
                            object_ids,
                            online_clips,
                            selected_id,
                            online_clip,
                            start,
                            end,
                        )
                    candidate = sequence_cache[key]
                    new_clip_masks = p1_masks[
                        start:end
                    ].copy()
                    for offset in range(clip_len):
                        pos = start + offset
                        if (
                            p1_nonempty[pos]
                            and bool(candidate[offset].any())
                        ):
                            new_clip_masks[offset] = candidate[
                                offset
                            ]
                new_jf = np.asarray(
                    [
                        oracle.frame_jf(
                            bool(clip_present[offset]),
                            gt_primary[start + offset],
                            new_clip_masks[offset],
                        )
                        for offset in range(clip_len)
                    ],
                    dtype=np.float64,
                )
                delta_frames = new_jf - p1_clip_jf
                actual_task_sum = float(delta_frames.sum())
                gate_task_sum = (
                    actual_task_sum
                    if actual_task_sum > 1e-12
                    else 0.0
                )
                delta_actual[control][task_index] += (
                    actual_task_sum
                )
                delta_gate[control][task_index] += gate_task_sum
                for slice_name, mask in slice_masks.items():
                    slice_sum_actual[control][slice_name][
                        task_index
                    ] += float(delta_frames[mask].sum())
                    slice_sum_gate[control][slice_name][
                        task_index
                    ] += (
                        float(delta_frames[mask].sum())
                        if actual_task_sum > 1e-12
                        else 0.0
                    )
            if swapped_available[clip_index]:
                swapped_selection_changed.append(
                    float(
                        selected_by_control["swapped_text"]
                        != selected_by_control["real_text"]
                    )
                )

    # Convert clip-frame sums into task-macro task means.
    for control in CONTROLS:
        nonempty = task_frames_by_task > 0
        delta_actual[control][nonempty] /= task_frames_by_task[
            nonempty
        ]
        delta_gate[control][nonempty] /= task_frames_by_task[
            nonempty
        ]

    evaluated_tasks = task_frames_by_task > 0
    p1_baseline = float(p1_task_all[evaluated_tasks].mean())
    bootstrap_result = video_cluster_bootstrap(
        {
            **{
                f"{control}_actual": values
                for control, values in delta_actual.items()
            },
            **{
                f"{control}_oracle_gate": values
                for control, values in delta_gate.items()
            },
        },
        [
            str(task["video"])
            for task in tasks_manifest
        ],
        args.bootstrap_draws,
        args.seed,
    )
    reports = {}
    for control in CONTROLS:
        actual = delta_actual[control]
        gate = delta_gate[control]
        by_fold_actual = {}
        by_fold_gate = {}
        for fold in sorted(np.unique(task_folds).tolist()):
            mask = (task_folds == fold) & evaluated_tasks
            if not bool(mask.any()):
                continue
            by_fold_actual[str(fold)] = float(
                actual[mask].mean()
            )
            by_fold_gate[str(fold)] = float(
                gate[mask].mean()
            )
        slices = {}
        for slice_name in RISK_SLICES:
            count = slice_count[slice_name]
            valid = (count > 0) & evaluated_tasks
            actual_frame_mean = (
                slice_sum_actual[control][slice_name][valid]
                / count[valid]
            )
            gate_frame_mean = (
                slice_sum_gate[control][slice_name][valid]
                / count[valid]
            )
            slices[slice_name] = {
                "delta_jf_task_macro_actual": (
                    float(actual_frame_mean.mean())
                    if valid.any()
                    else 0.0
                ),
                "delta_jf_task_macro_gate": (
                    float(gate_frame_mean.mean())
                    if valid.any()
                    else 0.0
                ),
                "tasks": int(valid.sum()),
                "frames": int(count[valid].sum()),
            }
        reports[control] = {
            "actual": {
                "absolute_jf_all_frames_task_macro": (
                    p1_baseline
                    + float(actual[evaluated_tasks].mean())
                ),
                "delta_jf_all_frames_task_macro": float(
                    actual[evaluated_tasks].mean()
                ),
                "by_fold": by_fold_actual,
                "worst_fold": float(
                    min(by_fold_actual.values())
                ),
                "wins": int(
                    (actual[evaluated_tasks] > 1e-9).sum()
                ),
                "losses": int(
                    (actual[evaluated_tasks] < -1e-9).sum()
                ),
                "ties": int(
                    (
                        np.abs(actual[evaluated_tasks])
                        <= 1e-9
                    ).sum()
                ),
                "video_bootstrap_ci95": bootstrap_result[
                    "ci95"
                ][f"{control}_actual"],
            },
            "oracle_gate": {
                "absolute_jf_all_frames_task_macro": (
                    p1_baseline
                    + float(gate[evaluated_tasks].mean())
                ),
                "delta_jf_all_frames_task_macro": float(
                    gate[evaluated_tasks].mean()
                ),
                "by_fold": by_fold_gate,
                "worst_fold": float(
                    min(by_fold_gate.values())
                ),
                "wins": int(
                    (gate[evaluated_tasks] > 1e-9).sum()
                ),
                "losses": int(
                    (gate[evaluated_tasks] < -1e-9).sum()
                ),
                "ties": int(
                    (
                        np.abs(gate[evaluated_tasks])
                        <= 1e-9
                    ).sum()
                ),
                "video_bootstrap_ci95": bootstrap_result[
                    "ci95"
                ][f"{control}_oracle_gate"],
            },
            "risk_slices": slices,
        }

    report = {
        "protocol": {
            "name": "evaluate_hgb_top16_vlm_full529_v1",
            "strictly_causal_k8": True,
            "split": "full train529 exact96, video-grouped five folds",
            "shortlist": str(args.shortlist_manifest),
            "shortlist_candidate_records": int(
                manifest["candidate_records"]
            ),
            "control_order": list(CONTROLS),
            "action_semantics": (
                "selected track replaces P1 only on its nonempty "
                "eligible frames inside the current clip; P1 retained "
                "elsewhere; selected P1 option is exact KEEP"
            ),
            "oracle_gate": (
                "apply selected candidate only when exact96 current-clip "
                "J&F exceeds P1; diagnostic only, not deployable"
            ),
            "p1_baseline_exact96_all_frames_task_macro": p1_baseline,
            "swapped_selection_change_rate": (
                float(np.mean(swapped_selection_changed))
                if swapped_selection_changed
                else 0.0
            ),
            "swapped_available_clips": int(
                swapped_available.sum()
            ),
            "n_clips": int(len(clips)),
        },
        "controls": reports,
        "bootstrap": bootstrap_result,
        "swapped_available_task_subset": {
            "tasks": int(
                (
                    swapped_available_by_task
                    & evaluated_tasks
                ).sum()
            ),
            "actual_delta_jf": float(
                delta_actual["swapped_text"][
                    swapped_available_by_task
                    & evaluated_tasks
                ].mean()
            )
            if bool(
                (
                    swapped_available_by_task
                    & evaluated_tasks
                ).any()
            )
            else 0.0,
            "oracle_gate_delta_jf": float(
                delta_gate["swapped_text"][
                    swapped_available_by_task
                    & evaluated_tasks
                ].mean()
            )
            if bool(
                (
                    swapped_available_by_task
                    & evaluated_tasks
                ).any()
            )
            else 0.0,
        },
    }
    if abs(
        report["protocol"][
            "p1_baseline_exact96_all_frames_task_macro"
        ]
        - 61.26771081327012
    ) > 2e-3:
        raise RuntimeError(
            "P1 full529 baseline mismatch"
        )
    for control in CONTROLS:
        for policy_name, slice_key in (
            ("actual", "delta_jf_task_macro_actual"),
            (
                "oracle_gate",
                "delta_jf_task_macro_gate",
            ),
        ):
            value = report["controls"][control][
                "risk_slices"
            ]["p1_empty"][
                slice_key
            ]
            if abs(value) > 1e-9:
                raise RuntimeError(
                    f"P1-empty slice changed: "
                    f"{control}/{policy_name}/{value}"
                )
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    np.savez_compressed(
        args.output_dir / "task_scores.npz",
        task_folds=task_folds,
        p1_task_all=p1_task_all,
        **{
            f"{control}_actual": values
            for control, values in delta_actual.items()
        },
        **{
            f"{control}_oracle_gate": values
            for control, values in delta_gate.items()
        },
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
