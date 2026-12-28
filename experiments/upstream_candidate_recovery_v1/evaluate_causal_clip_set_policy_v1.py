#!/usr/bin/env python3
"""Evaluate fixed causal current-clip tracklet-set policies.

This is a deployment-style diagnostic on top of already computed
video-grouped OOF tracklet scores.  It never tunes a threshold on an
outer fold.  The only score cutoff is the natural zero of the HGB-L1
gain predictor; the fixed arms vary only the set size and whether the
selected set replaces P1 or is unioned with P1.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import audit_causal_clip_set_oracle_v1 as oracle
import train_clip_tracklet_selector_oof_v1 as base


DOC = Path("/mnt/data0/qiaomai/Documents")
ROOT = DOC / "reports/upstream_candidate_recovery_v1"
CLIP_SIZE = 8

POLICIES = (
    {"name": "top1_replace_gt0", "k": 1, "mode": "replace"},
    {"name": "top2_replace_gt0", "k": 2, "mode": "replace"},
    {"name": "top4_replace_gt0", "k": 4, "mode": "replace"},
    {
        "name": "top4_replace_fallback_gt0",
        "k": 4,
        "mode": "replace_fallback",
    },
    {"name": "top4_union_p1_gt0", "k": 4, "mode": "union_p1"},
)

ARM_POLICY = {
    "a1_replace_k1": "top1_replace_gt0",
    "a2_replace_k4": "top4_replace_gt0",
    "a2b_replace_fallback_k4": "top4_replace_fallback_gt0",
    "a3_union_p1_k4": "top4_union_p1_gt0",
}

RISK_SLICE_NAMES = (
    "gt_empty",
    "p1_high_quality_clip",
    "small_target_area_lt_1pct",
    "p1_empty",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clip_key(task: int, online_clip: int) -> str:
    return f"{task}:{online_clip}"


def select_clip_rows(
    indices: list[int],
    scores: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return selected row indices and their scores for one current clip."""
    order = sorted(
        indices,
        key=lambda index: (
            -float(scores[index]),
            -len(metadata_global[index]["entries"]),
            tuple(
                int(frame)
                for frame, _ in metadata_global[index]["entries"]
            ),
        ),
    )
    positive = [index for index in order if float(scores[index]) > 0.0]
    selected = np.asarray(positive[:k], dtype=np.int64)
    return selected, np.asarray(
        [float(scores[index]) for index in selected], dtype=np.float64
    )


metadata_global: list[dict] = []


def main() -> None:
    global metadata_global

    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-features", type=Path, required=True)
    parser.add_argument("--track-dir", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument(
        "--ref-dir",
        type=Path,
        default=ROOT / "referdino_train529_v1",
    )
    parser.add_argument("--scores-npz", type=Path, required=True)
    parser.add_argument("--score-key", default="pred_model")
    parser.add_argument(
        "--arm",
        choices=tuple(ARM_POLICY),
        default=None,
        help=(
            "Bind one predeclared model arm to exactly one policy. "
            "Required for formal pred_model evaluation."
        ),
    )
    parser.add_argument("--tasks", type=Path, default=oracle.TASKS)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    parser.add_argument("--task-indices", type=int, nargs="*")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.score_key == "pred_model" and args.arm is None:
        raise RuntimeError(
            "formal pred_model evaluation requires --arm"
        )
    if args.arm is not None:
        active_policies = tuple(
            policy
            for policy in POLICIES
            if policy["name"] == ARM_POLICY[args.arm]
        )
    else:
        active_policies = POLICIES

    (
        X,
        y,
        folds,
        tasks,
        feature_names,
        metadata,
    ) = base.build_tracklet_table(
        args.candidate_features,
        args.track_dir,
        args.audit_dir,
        args.ref_dir,
        None,
    )
    metadata_global = metadata
    frames = base.load_frames(args.audit_dir / "per_frame.csv")

    with np.load(args.scores_npz, allow_pickle=False) as score_data:
        if args.score_key not in score_data.files:
            raise KeyError(
                f"{args.score_key} not in {score_data.files}"
            )
        scores = score_data[args.score_key].astype(np.float64)
        score_tasks = score_data["task"].astype(np.int64)
        score_folds = score_data["fold"].astype(np.int64)
        score_target = score_data["target"].astype(np.float32)
    if not (
        len(scores)
        == len(y)
        == len(tasks)
        == len(folds)
        == len(metadata)
    ):
        raise RuntimeError(
            "score/table row mismatch: "
            f"{len(scores)} vs {len(y)}"
        )
    if not np.array_equal(score_tasks, tasks):
        raise RuntimeError("score task order mismatch")
    if not np.array_equal(score_folds, folds):
        raise RuntimeError("score fold order mismatch")
    if not np.allclose(score_target, y, atol=1e-5, rtol=1e-5):
        raise RuntimeError("score target mismatch")

    manifest = json.loads(args.tasks.read_text())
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
            int(task.get("fold") if task.get("fold") is not None else 0)
            for task in manifest
        ],
        dtype=np.int64,
    )
    expected_score_folds = task_folds[tasks]
    if not np.array_equal(score_folds, expected_score_folds):
        raise RuntimeError(
            "score fold vector does not match task manifest folds"
        )

    rows_by_clip: dict[tuple[int, int], list[int]] = defaultdict(list)
    for row_index, row in enumerate(metadata):
        rows_by_clip[
            (int(row["task"]), int(row["online_clip"]))
        ].append(row_index)

    if args.task_indices:
        clauses = sorted(
            set(int(value) for value in args.task_indices)
        )
    else:
        clauses = list(range(len(manifest)))

    policy_state = {
        policy["name"]: {
            "delta_all": np.zeros(len(manifest), dtype=np.float64),
            "delta_present": np.zeros(len(manifest), dtype=np.float64),
            "p1_all": np.zeros(len(manifest), dtype=np.float64),
            "p1_present": np.zeros(len(manifest), dtype=np.float64),
            "new_all": np.zeros(len(manifest), dtype=np.float64),
            "new_present": np.zeros(len(manifest), dtype=np.float64),
            "present_frames": np.zeros(len(manifest), dtype=np.int64),
            "selected_clips": 0,
            "changed_clips": 0,
            "changed_frames": 0,
            "eligible_frames": 0,
            "actionable_frames": 0,
            "actionable_clips": 0,
            "set_sizes": [],
            "selected_scores": [],
        }
        for policy in active_policies
    }
    slice_state = {
        policy["name"]: {
            slice_name: {
                "sum": np.zeros(len(manifest), dtype=np.float64),
                "count": np.zeros(len(manifest), dtype=np.int64),
            }
            for slice_name in RISK_SLICE_NAMES
        }
        for policy in active_policies
    }
    present_by_task = np.zeros(len(manifest), dtype=np.int64)
    eval_mask = np.zeros(len(manifest), dtype=bool)
    frame_rows: list[dict] = []

    # Build selection decisions once per OOF fold/config and reuse them
    # for all four predeclared policy arms.
    for task_index in clauses:
        eval_mask[task_index] = True
        task = manifest[task_index]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        n_frames = int(task["frames"])
        anno_ids = [
            str(value)
            for value in meta[video]["expressions"][exp_id].get(
                "anno_id", []
            )
        ]
        _, _, gt_unions, present = oracle.audit.decode_gt(
            mask_dict, anno_ids, n_frames
        )
        present_by_task[task_index] = int(present.sum())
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
        track_path = args.track_dir / (
            f"task_{task_index:04d}_sam3_points.npz"
        )
        with np.load(track_path, allow_pickle=False) as archive:
            positions = archive["frame_pos"].astype(np.int64)
            object_ids = archive["obj_id"].astype(np.int64)
            clip_ids = archive["clip_id"].astype(np.int64)
            packed_masks = archive["packed_masks"]
        candidate_masks = oracle.unpack96(packed_masks)
        online_clips = np.where(
            clip_ids >= 100000,
            clip_ids - 100000,
            positions // CLIP_SIZE,
        ).astype(np.int64)

        p1_frame_jf = np.zeros(n_frames, dtype=np.float64)
        for pos in range(n_frames):
            p1_frame_jf[pos] = oracle.frame_jf(
                bool(present[pos]),
                gt_unions[pos],
                p1_masks[pos],
            )
        task_masks = {
            policy["name"]: p1_masks.copy()
            for policy in active_policies
        }
        task_changed = {
            policy["name"]: np.zeros(n_frames, dtype=bool)
            for policy in active_policies
        }
        p1_nonempty_frames = np.any(
            p1_masks.reshape(n_frames, -1), axis=1
        )
        gt_area_fraction = (
            gt_unions.reshape(n_frames, -1).sum(axis=1)
            / float(96 * 96)
        )
        p1_high_quality_clip_frames = np.zeros(
            n_frames, dtype=bool
        )
        for online_clip in sorted(
            {
                int(value) // CLIP_SIZE
                for value in range(n_frames)
            }
        ):
            start = online_clip * CLIP_SIZE
            end = min(start + CLIP_SIZE, n_frames)
            clip_present = present[start:end]
            if not bool(clip_present.any()):
                continue
            clip_p1_present_mean = float(
                p1_frame_jf[start:end][clip_present].mean()
            )
            if clip_p1_present_mean >= 75.0:
                p1_high_quality_clip_frames[start:end] = True
        slice_masks = {
            "gt_empty": ~present,
            "p1_high_quality_clip": p1_high_quality_clip_frames,
            "small_target_area_lt_1pct": (
                present & (gt_area_fraction < 0.01)
            ),
            "p1_empty": ~p1_nonempty_frames,
        }

        task_clips = sorted(
            online_clip
            for (row_task, online_clip) in rows_by_clip
            if row_task == task_index
        )
        for online_clip in task_clips:
            start = online_clip * CLIP_SIZE
            end = min(start + CLIP_SIZE, n_frames)
            if start >= n_frames:
                continue
            row_indices = rows_by_clip[(task_index, online_clip)]
            for policy in active_policies:
                name = policy["name"]
                state = policy_state[name]
                selected, selected_scores = select_clip_rows(
                    row_indices,
                    scores,
                    int(policy["k"]),
                )
                state["eligible_frames"] += end - start
                actionable = int(
                    p1_nonempty_frames[start:end].sum()
                )
                state["actionable_frames"] += actionable
                state["actionable_clips"] += int(actionable > 0)
                if len(selected) == 0:
                    continue
                state["selected_clips"] += 1
                state["set_sizes"].append(int(len(selected)))
                state["selected_scores"].extend(
                    selected_scores.tolist()
                )
                selected_object_ids = {
                    int(metadata[int(row_index)]["object_id"])
                    for row_index in selected
                }
                record_mask = (
                    (online_clips == online_clip)
                    & np.isin(object_ids, list(selected_object_ids))
                )
                for pos in range(start, end):
                    if not bool(p1_masks[pos].any()):
                        continue
                    frame_records = record_mask & (positions == pos)
                    if not bool(frame_records.any()):
                        candidate = np.zeros(
                            (96, 96), dtype=bool
                        )
                    else:
                        candidate = np.any(
                            candidate_masks[frame_records], axis=0
                        )
                    if policy["mode"] == "replace":
                        new_mask = candidate
                    elif policy["mode"] == "replace_fallback":
                        new_mask = (
                            candidate
                            if bool(candidate.any())
                            else p1_masks[pos]
                        )
                    elif policy["mode"] == "union_p1":
                        new_mask = p1_masks[pos] | candidate
                    else:
                        raise ValueError(policy["mode"])
                    task_masks[name][pos] = new_mask
                    task_changed[name][pos] |= bool(
                        np.any(new_mask != p1_masks[pos])
                    )
            # Record selected count/score for the clip for traceability.
            for policy in active_policies:
                name = policy["name"]
                selected, selected_scores = select_clip_rows(
                    row_indices,
                    scores,
                    int(policy["k"]),
                )
                state = policy_state[name]
                state["changed_clips"] += int(
                    bool(task_changed[name][start:end].any())
                )
                state["changed_frames"] += int(
                    task_changed[name][start:end].sum()
                )
                frame_rows.append(
                    {
                        "task": task_index,
                        "fold": int(task_folds[task_index]),
                        "clip": online_clip,
                        "policy": name,
                        "eligible_rows": len(row_indices),
                        "selected_count": int(len(selected)),
                        "selected_mean_score": (
                            float(selected_scores.mean())
                            if len(selected_scores)
                            else 0.0
                        ),
                    }
                )

        for policy in active_policies:
            name = policy["name"]
            state = policy_state[name]
            new_jf = np.zeros(n_frames, dtype=np.float64)
            for pos in range(n_frames):
                new_jf[pos] = oracle.frame_jf(
                    bool(present[pos]),
                    gt_unions[pos],
                    task_masks[name][pos],
                )
            state["p1_all"][task_index] = float(
                p1_frame_jf.mean()
            )
            state["new_all"][task_index] = float(new_jf.mean())
            state["delta_all"][task_index] = float(
                (new_jf - p1_frame_jf).mean()
            )
            if present.any():
                state["p1_present"][task_index] = float(
                    p1_frame_jf[present].mean()
                )
                state["new_present"][task_index] = float(
                    new_jf[present].mean()
                )
                state["delta_present"][task_index] = float(
                    (new_jf[present] - p1_frame_jf[present]).mean()
                )
            delta_frames = new_jf - p1_frame_jf
            for slice_name, slice_mask in slice_masks.items():
                if not bool(slice_mask.any()):
                    continue
                slice_state[name][slice_name]["sum"][
                    task_index
                ] = float(delta_frames[slice_mask].sum())
                slice_state[name][slice_name]["count"][
                    task_index
                ] = int(slice_mask.sum())

    present_tasks = (present_by_task > 0) & eval_mask
    evaluated_clip_count = sum(
        1
        for (task_index, _) in rows_by_clip
        if eval_mask[task_index]
    )
    reports = {}
    for policy in active_policies:
        name = policy["name"]
        state = policy_state[name]
        delta_all = state["delta_all"]
        delta_present = state["delta_present"]
        by_fold_all = {}
        by_fold_present = {}
        for fold in sorted(np.unique(task_folds).tolist()):
            mask = (task_folds == fold) & eval_mask
            if not bool(mask.any()):
                continue
            by_fold_all[str(fold)] = float(
                np.mean(delta_all[mask])
            )
            present_mask = mask & present_tasks
            if bool(present_mask.any()):
                by_fold_present[str(fold)] = float(
                    np.mean(delta_present[present_mask])
                )
        risk_slices = {}
        for slice_name in RISK_SLICE_NAMES:
            slice_sum = slice_state[name][slice_name]["sum"]
            slice_count = slice_state[name][slice_name]["count"]
            valid_tasks = (slice_count > 0) & eval_mask
            task_values = (
                slice_sum[valid_tasks]
                / slice_count[valid_tasks]
            )
            risk_slices[slice_name] = {
                "delta_jf_task_macro": (
                    float(np.mean(task_values))
                    if len(task_values)
                    else 0.0
                ),
                "frames": int(slice_count[eval_mask].sum()),
                "tasks": int(valid_tasks.sum()),
            }
        reports[name] = {
            "k": int(policy["k"]),
            "mode": policy["mode"],
            "delta_jf_all_frames_task_macro": float(
                np.mean(delta_all[eval_mask])
            ),
            "delta_jf_gt_present_task_macro": float(
                np.mean(delta_present[present_tasks])
            ),
            "by_fold_all_frames": by_fold_all,
            "by_fold_gt_present": by_fold_present,
            "worst_fold_all_frames": float(
                min(by_fold_all.values())
            ),
            "worst_fold_gt_present": float(
                min(by_fold_present.values())
            ),
            "wins": int(np.sum(delta_all[eval_mask] > 1e-9)),
            "losses": int(np.sum(delta_all[eval_mask] < -1e-9)),
            "ties": int(
                np.sum(np.abs(delta_all[eval_mask]) <= 1e-9)
            ),
            "selected_clips": int(state["selected_clips"]),
            "changed_clips": int(state["changed_clips"]),
            "changed_frames": int(state["changed_frames"]),
            "eligible_frames": int(state["eligible_frames"]),
            "actionable_frames": int(state["actionable_frames"]),
            "actionable_clips": int(state["actionable_clips"]),
            "flip_rate_clips": float(
                state["changed_clips"]
                / max(int(state["actionable_clips"]), 1)
            ),
            "flip_rate_frames": float(
                state["changed_frames"]
                / max(int(state["actionable_frames"]), 1)
            ),
            "mean_selected_set_size": (
                float(np.mean(state["set_sizes"]))
                if state["set_sizes"]
                else 0.0
            ),
            "selected_mean_score": (
                float(np.mean(state["selected_scores"]))
                if state["selected_scores"]
                else 0.0
            ),
            "risk_slices": risk_slices,
        }

    report = {
        "protocol": {
            "name": "evaluate_causal_clip_set_policy_v1",
            "strictly_causal_k8": True,
            "clip_level_bidirectional": True,
            "unit": "current-clip tracklet set or P1",
            "score_source": str(args.scores_npz),
            "score_key": args.score_key,
            "arm": args.arm,
            "arm_policy_binding": (
                ARM_POLICY[args.arm]
                if args.arm is not None
                else "diagnostic_only_all_policies"
            ),
            "score_cutoff": 0.0,
            "score_cutoff_policy": (
                "fixed zero logit/SET threshold declared before "
                "outer-fold evaluation; not tuned"
            ),
            "policies": list(active_policies),
            "training_leakage_control": (
                "scores are existing video-grouped OOF predictions; "
                "targets are asserted equal to rebuilt causal tracklet table"
            ),
            "gt_policy": (
                "GT only used for exact96 evaluation and oracle diagnostics"
            ),
            "candidate_visibility": (
                "current clip masks plus already-arrived persistent IDs; "
                "no future clip"
            ),
        },
        "code": {
            "script": str(Path(__file__).resolve()),
            "sha256": sha256(Path(__file__).resolve()),
            "candidate_features_sha256": sha256(
                args.candidate_features
            ),
            "scores_npz_sha256": sha256(args.scores_npz),
        },
        "tasks": int(len(clauses)),
        "tasks_with_gt_present": int(present_tasks.sum()),
        "tracklet_rows": int(len(metadata)),
        "clip_groups": int(evaluated_clip_count),
        "feature_count": int(len(feature_names)),
        "results": reports,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    with (args.output_dir / "clip_policy_rows.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(frame_rows[0])
        )
        writer.writeheader()
        writer.writerows(frame_rows)
    np.savez_compressed(
        args.output_dir / "task_policy_scores.npz",
        task_folds=task_folds,
        present_by_task=present_by_task,
        **{
            f"{name}_{key}": values
            for name, state in policy_state.items()
            for key, values in state.items()
            if isinstance(values, np.ndarray)
        },
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
