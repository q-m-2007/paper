#!/usr/bin/env python3
"""Inspect a few typical candidate-selection errors without new VLM calls."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import audit_causal_clip_set_oracle_v1 as oracle


CLIP_SIZE = 8


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shortlist-manifest", type=Path, required=True)
    parser.add_argument("--shortlist-rows", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--track-dir", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, default=oracle.TASKS)
    parser.add_argument("--clip-indices", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.shortlist_manifest.read_text())
    clips = {
        int(clip["clip_index"]): clip
        for clip in manifest["clips"]
    }
    rows = load_jsonl(args.shortlist_rows)
    gain = {}
    for row in rows:
        gain[
            (
                int(row["task"]),
                int(row["online_clip"]),
                int(row["object_id"]),
            )
        ] = float(row["target_total_gain"])
    calls = {}
    for path in sorted(args.run_dir.glob("calls_shard*.jsonl")):
        for row in load_jsonl(path):
            calls[
                (
                    int(row["clip_index"]),
                    str(row["control"]),
                    str(row["stage"]),
                )
            ] = row
    choices = {}
    for path in sorted(args.run_dir.glob("choices_shard*.jsonl")):
        for row in load_jsonl(path):
            choices[
                (int(row["clip_index"]), str(row["control"]))
            ] = row
    tasks = json.loads(args.tasks.read_text())
    meta = json.loads(oracle.META.read_text())["videos"]
    mask_dict = json.loads(oracle.MASK_DICT.read_text())
    frozen_tasks = json.loads(
        (oracle.FROZEN / "tasks.json").read_text()
    )
    frozen_lookup = {
        (str(task["video"]), str(task["exp_id"])): index
        for index, task in enumerate(frozen_tasks)
    }

    output = []
    for clip_index in args.clip_indices:
        clip = clips[clip_index]
        task_index = int(clip["task"])
        online_clip = int(clip["online_clip"])
        task = tasks[task_index]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        n_frames = int(task["frames"])
        start = online_clip * CLIP_SIZE
        end = min(start + CLIP_SIZE, n_frames)
        annos = [
            str(value)
            for value in meta[video]["expressions"][exp_id].get(
                "anno_id", []
            )
        ]
        _, _, gt, present = oracle.audit.decode_gt(
            mask_dict, annos, n_frames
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
        with np.load(track_path, allow_pickle=False) as archive:
            positions = archive["frame_pos"].astype(np.int64)
            object_ids = archive["obj_id"].astype(np.int64)
            clip_ids = archive["clip_id"].astype(np.int64)
            masks = oracle.unpack96(archive["packed_masks"])
        online_clips = np.where(
            clip_ids >= 100000,
            clip_ids - 100000,
            positions // CLIP_SIZE,
        ).astype(np.int64)

        def candidate_mask(object_id: int) -> np.ndarray:
            result = np.zeros((end - start, 96, 96), bool)
            selected = (
                (object_ids == int(object_id))
                & (online_clips == online_clip)
            )
            for record_index in np.flatnonzero(selected).tolist():
                pos = int(positions[record_index])
                if start <= pos < end:
                    result[pos - start] |= masks[record_index]
            return result

        def candidate_stats(object_id: int) -> dict:
            if object_id < 0:
                cm = p1_masks[start:end]
            else:
                cm = candidate_mask(object_id)
            intersections = []
            unions = []
            for local_index in range(end - start):
                if not bool(present[start + local_index]):
                    continue
                a = cm[local_index]
                b = gt[start + local_index]
                intersections.append(
                    int(np.count_nonzero(a & b))
                )
                unions.append(
                    int(np.count_nonzero(a | b))
                )
            return {
                "object_id": int(object_id),
                "target_gain": (
                    float(
                        gain.get(
                            (
                                task_index,
                                online_clip,
                                int(object_id),
                            ),
                            0.0,
                        )
                    )
                    if object_id >= 0
                    else 0.0
                ),
                "mean_gt_iou": (
                    float(
                        np.mean(
                            [
                                i / max(u, 1)
                                for i, u in zip(
                                    intersections, unions
                                )
                            ]
                        )
                    )
                    if unions
                    else 0.0
                ),
                "mean_area_fraction": float(
                    cm.reshape(end - start, -1).mean()
                ),
                "coverage": float(
                    np.any(
                        cm.reshape(end - start, -1), axis=1
                    ).mean()
                ),
            }

        call_rows = {}
        final_key = (clip_index, "real_text", "final")
        if final_key in calls:
            final_call = calls[final_key]
            call_rows["final"] = [
                {
                    **candidate_stats(
                        int(item["object_id"])
                    ),
                    "rank": int(item.get("rank", 0)),
                    "kind": str(item["kind"]),
                    "prob": float(
                        final_call["probabilities"][index]
                    ),
                }
                for index, item in enumerate(
                    final_call["options"]
                )
            ]
        for stage_key, call in sorted(calls.items()):
            if (
                stage_key[0] == clip_index
                and stage_key[1] == "real_text"
                and stage_key[2].startswith("group_")
            ):
                call_rows[stage_key[2]] = [
                    {
                        **candidate_stats(
                            int(item["object_id"])
                        ),
                        "rank": int(item.get("rank", 0)),
                        "kind": str(item["kind"]),
                        "prob": float(
                            call["probabilities"][index]
                        ),
                    }
                    for index, item in enumerate(
                        call["options"]
                    )
                ]
        output.append(
            {
                "clip_index": clip_index,
                "task": task_index,
                "video": video,
                "online_clip": online_clip,
                "expression": clip["primary"]["expression"],
                "selected": choices[
                    (clip_index, "real_text")
                ]["selected"],
                "calls": call_rows,
            }
        )

    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
