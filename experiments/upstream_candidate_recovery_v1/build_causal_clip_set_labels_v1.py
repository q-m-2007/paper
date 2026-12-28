#!/usr/bin/env python3
"""Build clip-level causal set-selection labels for the full529 pool.

GT is used only as an offline training label for the current clip's
greedy non-empty tracklet set.  Candidate construction uses only the
current clip and already-arrived persistent identities.  P1-empty
frames are frozen to P1.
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
KS = (1, 4)
MODES = ("replace", "union_p1")
SET_MARGIN_JF = 0.5


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, default=oracle.TASKS)
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--task-indices", type=int, nargs="*")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tasks = json.loads(args.tasks.read_text())
    if args.task_indices:
        task_indices = sorted(
            set(int(value) for value in args.task_indices)
        )
    elif args.fold is not None:
        task_indices = [
            index
            for index, task in enumerate(tasks)
            if int(
                task.get("fold")
                if task.get("fold") is not None
                else 0
            )
            == args.fold
        ]
    else:
        task_indices = list(range(len(tasks)))

    meta = json.loads(oracle.META.read_text())["videos"]
    mask_dict = json.loads(oracle.MASK_DICT.read_text())
    frozen_tasks = json.loads(
        (oracle.FROZEN / "tasks.json").read_text()
    )
    frozen_lookup = {
        (str(task["video"]), str(task["exp_id"])): index
        for index, task in enumerate(frozen_tasks)
    }

    output_path = (
        args.output_dir
        / (
            f"labels_fold{args.fold}.jsonl"
            if args.fold is not None
            else "labels_all.jsonl"
        )
    )
    summary: dict[str, dict[str, int]] = {
        f"{mode}_k{k}": {
            "clips": 0,
            "set_clips": 0,
            "keep_clips": 0,
            "empty_clips": 0,
        }
        for mode in MODES
        for k in KS
    }
    completed_tasks = 0
    with output_path.open("w") as handle:
        for task_index in task_indices:
            task = tasks[task_index]
            video = str(task["video"])
            exp_id = str(task["exp_id"])
            n_frames = int(task["frames"])
            fold = int(
                task.get("fold")
                if task.get("fold") is not None
                else 0
            )
            anno_ids = [
                str(value)
                for value in meta[video]["expressions"][exp_id].get(
                    "anno_id", []
                )
            ]
            _, _, gt_unions, present = oracle.audit.decode_gt(
                mask_dict, anno_ids, n_frames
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
            track_path = args.track_dir / (
                f"task_{task_index:04d}_sam3_points.npz"
            )
            if not track_path.exists():
                continue
            completed_tasks += 1
            with np.load(track_path, allow_pickle=False) as archive:
                positions = archive["frame_pos"].astype(np.int64)
                object_ids = archive["obj_id"].astype(np.int64)
                persistent_ids = (
                    archive["track_persistent_id"].astype(np.int64)
                    if "track_persistent_id" in archive.files
                    else object_ids
                )
                clip_ids = archive["clip_id"].astype(np.int64)
                packed_masks = archive["packed_masks"]
            masks = oracle.unpack96(packed_masks)
            nonempty = masks.reshape(len(masks), -1).any(axis=1)

            records_by_clip: dict[int, list[int]] = defaultdict(list)
            for record_index, pos in enumerate(positions.tolist()):
                if not bool(nonempty[record_index]):
                    continue
                raw_clip = int(clip_ids[record_index])
                online_clip = (
                    raw_clip - 100000
                    if raw_clip >= 100000
                    else int(pos) // CLIP_SIZE
                )
                records_by_clip[online_clip].append(record_index)

            for online_clip in sorted(records_by_clip):
                start = online_clip * CLIP_SIZE
                end = min(start + CLIP_SIZE, n_frames)
                track_groups: dict[int, list[int]] = defaultdict(list)
                for record_index in records_by_clip[online_clip]:
                    # The sorted-union archive stores persistent identity
                    # in both obj_id and track_persistent_id.  Assert the
                    # invariant so a future relabeling cannot silently
                    # misalign labels and feature-table rows.
                    if (
                        int(persistent_ids[record_index])
                        != int(object_ids[record_index])
                    ):
                        raise RuntimeError(
                            "object_id/track_persistent_id mismatch at "
                            f"task={task_index} record={record_index}"
                        )
                    track_groups[
                        int(persistent_ids[record_index])
                    ].append(record_index)
                if not track_groups:
                    continue
                candidate_records = []
                for persistent_id, record_indices in track_groups.items():
                    current_masks = np.zeros(
                        (end - start, 96, 96), dtype=bool
                    )
                    for record_index in track_groups[persistent_id]:
                        pos = int(positions[record_index])
                        if start <= pos < end and bool(
                            p1_masks[pos].any()
                        ):
                            current_masks[pos - start] |= masks[
                                record_index
                            ]
                    # Tie order uses only current-clip mask content,
                    # never the potentially future-influenced numeric
                    # persistent ID.
                    packed_bits = np.packbits(
                        current_masks.reshape(-1)
                    ).tobytes()
                    content_hash = hashlib.blake2b(
                        packed_bits, digest_size=8
                    ).digest()
                    signature = (
                        int(
                            np.any(
                                current_masks.reshape(
                                    end - start, -1
                                ),
                                axis=1,
                            ).sum()
                        ),
                        int(current_masks.sum()),
                        content_hash,
                    )
                    candidate_records.append(
                        (
                            signature,
                            int(persistent_id),
                            current_masks,
                        )
                    )
                candidate_records.sort(
                    key=lambda item: item[0]
                )
                keys = [
                    item[1] for item in candidate_records
                ]
                candidate_masks = np.stack(
                    [item[2] for item in candidate_records],
                    axis=0,
                )

                clip_gt = gt_unions[start:end]
                clip_present = present[start:end]
                clip_p1 = p1_masks[start:end]
                p1_clip_scores = np.asarray(
                    [
                        oracle.frame_jf(
                            bool(clip_present[frame]),
                            clip_gt[frame],
                            clip_p1[frame],
                        )
                        for frame in range(end - start)
                    ],
                    dtype=np.float64,
                )
                p1_clip_score = float(p1_clip_scores.mean())

                for mode in MODES:
                    union_with_p1 = mode == "union_p1"
                    for k in KS:
                        selected, output_masks = (
                            oracle.greedy_set_for_clip(
                                candidate_masks,
                                clip_gt,
                                clip_present,
                                start,
                                k,
                                clip_p1,
                                union_with_p1,
                            )
                        )
                        set_clip_scores = np.asarray(
                            [
                                oracle.frame_jf(
                                    bool(clip_present[frame]),
                                    clip_gt[frame],
                                    output_masks[frame],
                                )
                                for frame in range(end - start)
                            ],
                            dtype=np.float64,
                        )
                        set_clip_score = float(
                            set_clip_scores.mean()
                        )
                        margin = set_clip_score - p1_clip_score
                        use_set = bool(
                            len(selected) > 0
                            and margin >= SET_MARGIN_JF
                        )
                        selected_ids = (
                            [int(keys[int(index)]) for index in selected]
                            if use_set
                            else []
                        )
                        row = {
                            "task": int(task_index),
                            "fold": int(fold),
                            "online_clip": int(online_clip),
                            "mode": mode,
                            "k": int(k),
                            "clip_frames": int(end - start),
                            "gt_present_frames": int(
                                clip_present.sum()
                            ),
                            "p1_clip_jf": p1_clip_score,
                            "oracle_set_clip_jf": set_clip_score,
                            "oracle_margin_jf": float(margin),
                            "use_set": int(use_set),
                            "selected_ids": selected_ids,
                            "selected_count": int(
                                len(selected_ids)
                            ),
                            "candidate_count": int(len(keys)),
                        }
                        handle.write(json.dumps(row) + "\n")
                        key = f"{mode}_k{k}"
                        summary[key]["clips"] += 1
                        if len(keys) == 0:
                            summary[key]["empty_clips"] += 1
                        if use_set:
                            summary[key]["set_clips"] += 1
                        else:
                            summary[key]["keep_clips"] += 1

    report = {
        "protocol": {
            "name": "build_causal_clip_set_labels_v1",
            "strictly_causal_k8": True,
            "clip_level_bidirectional": True,
            "p1_empty_policy": (
                "P1-empty frames are forced to retain P1; candidate "
                "masks on those frames are not used"
            ),
            "set_margin_jf": SET_MARGIN_JF,
            "modes": list(MODES),
            "ks": list(KS),
            "oracle": True,
            "gt_policy": (
                "GT is used only for offline training labels; runtime "
                "features and candidate grouping exclude GT"
            ),
        },
        "tasks": int(completed_tasks),
        "requested_tasks": int(len(task_indices)),
        "summary": summary,
    }
    (args.output_dir / "label_summary.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
