#!/usr/bin/env python3
"""Build a small pure-SAM3 direct-identity dataset for mechanism probing.

This is intentionally a small, fold-held mechanism probe, not full529
evaluation.  It uses language-agnostic pure AMG+grid tracks, GT instance
IoU identity labels, and raw SAM3 obj_ptr/maskmem tokens only.  No P1
gain, P1 geometry, or P1 score is used as an identity feature.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import audit_causal_clip_set_oracle_v1 as oracle


CLIP_SIZE = 8
TARGET_TASKS = (224, 464, 245, 130)


def deterministic_rank(seed: int, value: str) -> str:
    return hashlib.sha256(
        f"{seed}:{value}".encode("utf-8")
    ).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track-dir", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, default=oracle.TASKS)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--train-per-fold", type=int, default=20)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tasks = json.loads(args.tasks.read_text())
    meta = json.loads(oracle.META.read_text())["videos"]
    mask_dict = json.loads(oracle.MASK_DICT.read_text())

    single_target_tasks = []
    for task_index, task in enumerate(tasks):
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        annos = meta[video]["expressions"][exp_id].get(
            "anno_id", []
        )
        if len(annos) == 1:
            single_target_tasks.append(task_index)
    single_set = set(single_target_tasks)
    if not set(TARGET_TASKS).issubset(single_set):
        raise RuntimeError("target probe tasks must be single-target")

    target_set = set(TARGET_TASKS)
    by_fold: dict[int, list[int]] = defaultdict(list)
    for task_index in single_target_tasks:
        if task_index in target_set:
            continue
        fold = int(
            tasks[task_index].get("fold")
            if tasks[task_index].get("fold") is not None
            else 0
        )
        by_fold[fold].append(task_index)
    for fold in by_fold:
        by_fold[fold].sort(
            key=lambda index: deterministic_rank(
                args.seed, f"{fold}:{tasks[index]['video']}"
            )
        )

    random_eval_tasks = []
    for fold in sorted(by_fold):
        candidate = next(
            (
                index
                for index in by_fold[fold]
                if index not in target_set
            ),
            None,
        )
        if candidate is not None:
            random_eval_tasks.append(int(candidate))
    eval_set = target_set | set(random_eval_tasks)
    train_tasks = []
    for fold in sorted(by_fold):
        available = [
            index
            for index in by_fold[fold]
            if index not in eval_set
        ]
        train_tasks.extend(available[: args.train_per_fold])
    selected_tasks = sorted(
        set(train_tasks) | eval_set | target_set
    )

    arrays = {
        "task": [],
        "fold": [],
        "online_clip": [],
        "frame_pos": [],
        "object_id": [],
        "label": [],
        "iou": [],
        "frame_any_match": [],
        "ptr": [],
        "mem": [],
    }
    clip_stats = []
    for task_index in selected_tasks:
        task = tasks[task_index]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        fold = int(
            task.get("fold")
            if task.get("fold") is not None
            else 0
        )
        n_frames = int(task["frames"])
        annos = [
            str(value)
            for value in meta[video]["expressions"][exp_id].get(
                "anno_id", []
            )
        ]
        _, _, gt, present = oracle.audit.decode_gt(
            mask_dict, annos, n_frames
        )
        track_path = args.track_dir / (
            f"task_{task_index:04d}_sam3_points.npz"
        )
        if not track_path.exists():
            continue
        with np.load(track_path, allow_pickle=False) as archive:
            positions = archive["frame_pos"].astype(np.int64)
            object_ids = archive["obj_id"].astype(np.int64)
            packed_masks = archive["packed_masks"]
            ptr = archive["obj_ptr"].astype(np.float32)
            mem = archive["maskmem_mean"].astype(np.float32)
        ptr = ptr / np.maximum(
            np.linalg.norm(ptr, axis=1, keepdims=True), 1e-8
        )
        mem = mem / np.maximum(
            np.linalg.norm(mem, axis=1, keepdims=True), 1e-8
        )
        masks = oracle.unpack96(packed_masks)
        nonempty = masks.reshape(len(masks), -1).any(axis=1)
        by_pos: dict[int, list[int]] = defaultdict(list)
        for record_index, pos in enumerate(positions.tolist()):
            if bool(nonempty[record_index]):
                by_pos[int(pos)].append(record_index)
        for pos in range(n_frames):
            if not bool(present[pos]):
                continue
            record_indices = by_pos.get(pos, [])
            if not record_indices:
                continue
            record_array = np.asarray(record_indices, np.int64)
            candidate_masks = masks[record_array]
            intersection = (
                candidate_masks & gt[pos][None]
            ).sum(axis=(1, 2))
            union = (
                candidate_masks | gt[pos][None]
            ).sum(axis=(1, 2))
            ious = intersection / np.maximum(union, 1)
            labels = (ious >= 0.5).astype(np.uint8)
            frame_any = int(bool(labels.any()))
            arrays["task"].extend(
                [int(task_index)] * len(record_array)
            )
            arrays["fold"].extend(
                [int(fold)] * len(record_array)
            )
            arrays["online_clip"].extend(
                [pos // CLIP_SIZE] * len(record_array)
            )
            arrays["frame_pos"].extend(
                [int(pos)] * len(record_array)
            )
            arrays["object_id"].extend(
                object_ids[record_array].tolist()
            )
            arrays["label"].extend(labels.tolist())
            arrays["iou"].extend(ious.astype(np.float32).tolist())
            arrays["frame_any_match"].extend(
                [frame_any] * len(record_array)
            )
            arrays["ptr"].append(
                ptr[record_array].astype(np.float16)
            )
            arrays["mem"].append(
                mem[record_array].astype(np.float16)
            )

    output_arrays = {}
    for key in (
        "task",
        "fold",
        "online_clip",
        "frame_pos",
        "object_id",
        "label",
        "frame_any_match",
    ):
        output_arrays[key] = np.asarray(arrays[key], dtype=np.int64)
    output_arrays["iou"] = np.asarray(
        arrays["iou"], dtype=np.float32
    )
    output_arrays["ptr"] = np.concatenate(arrays["ptr"], axis=0)
    output_arrays["mem"] = np.concatenate(arrays["mem"], axis=0)
    np.savez_compressed(
        args.output_dir / "identity_probe_dataset.npz",
        **output_arrays,
    )
    meta_out = {
        "seed": int(args.seed),
        "target_tasks": list(TARGET_TASKS),
        "random_eval_tasks": random_eval_tasks,
        "train_tasks": train_tasks,
        "selected_task_count": len(selected_tasks),
        "rows": int(len(output_arrays["task"])),
        "positive_rows": int(output_arrays["label"].sum()),
        "frame_groups": int(
            len(
                set(
                    zip(
                        output_arrays["task"].tolist(),
                        output_arrays["frame_pos"].tolist(),
                    )
                )
            )
        ),
        "frame_groups_with_positive": int(
            np.unique(
                output_arrays["task"][
                    output_arrays["frame_any_match"] > 0
                ]
                * 100000
                + output_arrays["frame_pos"][
                    output_arrays["frame_any_match"] > 0
                ]
            ).size
        ),
        "target_rows": int(
            np.isin(
                output_arrays["task"], TARGET_TASKS
            ).sum()
        ),
    }
    (args.output_dir / "identity_probe_manifest.json").write_text(
        json.dumps(meta_out, indent=2) + "\n"
    )
    print(json.dumps(meta_out, indent=2))


if __name__ == "__main__":
    main()
