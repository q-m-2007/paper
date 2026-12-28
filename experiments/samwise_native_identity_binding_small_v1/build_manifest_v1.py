#!/usr/bin/env python3
"""Build a disjoint small-sample manifest for internal identity binding."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path("/mnt/data0/qiaomai/Documents")
UP = ROOT / "reports/upstream_candidate_recovery_v1"
CODE_DIR = UP
sys.path.insert(0, str(CODE_DIR))

import audit_causal_clip_set_oracle_v1 as oracle  # noqa: E402


CLIP_SIZE = 8
FIXED100 = UP / "text_counterfactual_pair_mvp_v1/pair_manifest.json"
NATURAL32 = UP / "DOT_NATIVE_P1_NATURAL32_MANIFEST_2026-12-28.json"
CONFLICT17 = UP / "DOT_NATIVE_P1_CONFLICT17_MANIFEST_2026-12-28.json"


def rank_hash(seed: int, text: str) -> str:
    return hashlib.sha256(f"{seed}:{text}".encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--track-dir", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, default=oracle.TASKS)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--per-fold", type=int, default=4)
    parser.add_argument("--min-candidate-iou", type=float, default=0.60)
    parser.add_argument("--max-overlap", type=float, default=0.10)
    parser.add_argument("--min-co-present", type=int, default=4)
    parser.add_argument("--min-candidate-present-frac", type=float, default=0.75)
    args = parser.parse_args()

    tasks = json.loads(args.tasks.read_text())
    meta = json.loads(oracle.META.read_text())["videos"]
    mask_dict = json.loads(oracle.MASK_DICT.read_text())

    fixed = json.loads(FIXED100.read_text())
    natural = json.loads(NATURAL32.read_text())
    conflict = json.loads(CONFLICT17.read_text())
    excluded_videos = {str(row["video"]) for row in fixed["pairs"]}
    excluded_videos |= {str(row["video"]) for row in natural["tasks"]}
    excluded_videos |= {
        str(tasks[int(i)]["video"]) for i in natural["excluded_tasks"]
    }
    excluded_videos |= {str(row["video"]) for row in conflict["queries"]}
    excluded_tasks = set(int(i) for i in natural["excluded_tasks"])
    excluded_tasks |= {int(row["task"]) for row in fixed["pairs"]}
    excluded_tasks |= {int(row["task"]) for row in natural["tasks"]}
    excluded_tasks |= {int(row["task"]) for row in conflict["queries"]}

    candidates = []
    for task_index, task in enumerate(tasks):
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        if (
            task_index in excluded_tasks
            or video in excluded_videos
            or video not in meta
            or exp_id not in meta[video]["expressions"]
        ):
            continue
        info = meta[video]
        primary = info["expressions"][exp_id]
        primary_annos = [int(v) for v in primary.get("anno_id", [])]
        primary_text = str(primary.get("exp", "")).strip()
        if len(primary_annos) != 1 or not primary_text:
            continue
        alternatives = []
        for alt_id, alt in info["expressions"].items():
            alt_id = str(alt_id)
            alt_annos = [int(v) for v in alt.get("anno_id", [])]
            alt_text = str(alt.get("exp", "")).strip()
            if (
                alt_id == exp_id
                or len(alt_annos) != 1
                or alt_annos[0] == primary_annos[0]
                or not alt_text
                or alt_text.lower() == primary_text.lower()
            ):
                continue
            alternatives.append(
                {
                    "exp_id": alt_id,
                    "anno_id": alt_annos[0],
                    "expression": alt_text,
                }
            )
        if not alternatives:
            continue
        alternatives.sort(
            key=lambda row: rank_hash(
                args.seed, f"{video}:{exp_id}:{row['exp_id']}"
            )
        )
        candidates.append(
            {
                "task": task_index,
                "fold": int(task.get("fold", 0)),
                "video": video,
                "primary": {
                    "exp_id": exp_id,
                    "anno_id": primary_annos[0],
                    "expression": primary_text,
                },
                "alternate": alternatives[0],
            }
        )

    qualifying = []
    scan = []
    for base in candidates:
        task_index = int(base["task"])
        video = base["video"]
        task = tasks[task_index]
        n_frames = int(task["frames"])
        track_path = args.track_dir / f"task_{task_index:04d}_sam3_points.npz"
        if not track_path.exists():
            continue
        _, _, gt_a, present_a = oracle.audit.decode_gt(
            mask_dict, [str(base["primary"]["anno_id"])], n_frames
        )
        _, _, gt_b, present_b = oracle.audit.decode_gt(
            mask_dict, [str(base["alternate"]["anno_id"])], n_frames
        )
        with np.load(track_path, allow_pickle=False) as archive:
            positions = archive["frame_pos"].astype(np.int64)
            object_ids = archive["obj_id"].astype(np.int64)
            clip_ids = archive["clip_id"].astype(np.int64)
            masks = oracle.unpack96(archive["packed_masks"])
        nonempty = masks.reshape(len(masks), -1).any(axis=1)
        by_clip = defaultdict(list)
        for record_index, pos in enumerate(positions.tolist()):
            if not bool(nonempty[record_index]):
                continue
            raw_clip = int(clip_ids[record_index])
            online_clip = (
                raw_clip - 100000
                if raw_clip >= 100000
                else int(pos) // CLIP_SIZE
            )
            by_clip[int(online_clip)].append(record_index)

        qualifying_clips = 0
        best_clip = None
        for online_clip in sorted(by_clip):
            start = online_clip * CLIP_SIZE
            end = min(start + CLIP_SIZE, n_frames)
            co_present = present_a[start:end] & present_b[start:end]
            if int(co_present.sum()) < args.min_co_present:
                continue
            track_groups = defaultdict(list)
            for record_index in by_clip[online_clip]:
                pos = int(positions[record_index])
                if start <= pos < end:
                    track_groups[int(object_ids[record_index])].append(record_index)
            if len(track_groups) < 2:
                continue
            ids = sorted(track_groups)
            clip_masks = np.zeros(
                (len(ids), end - start, 96, 96), dtype=bool
            )
            for local_id, object_id in enumerate(ids):
                for record_index in track_groups[object_id]:
                    pos = int(positions[record_index])
                    clip_masks[local_id, pos - start] |= masks[record_index]
            ga = gt_a[start:end]
            gb = gt_b[start:end]
            inter_a = (
                clip_masks[:, co_present] & ga[None, co_present]
            ).sum(axis=(1, 2, 3))
            union_a = (
                clip_masks[:, co_present] | ga[None, co_present]
            ).sum(axis=(1, 2, 3))
            inter_b = (
                clip_masks[:, co_present] & gb[None, co_present]
            ).sum(axis=(1, 2, 3))
            union_b = (
                clip_masks[:, co_present] | gb[None, co_present]
            ).sum(axis=(1, 2, 3))
            iou_a = inter_a / np.maximum(union_a, 1)
            iou_b = inter_b / np.maximum(union_b, 1)
            best_a = int(np.argmax(iou_a))
            best_b = int(np.argmax(iou_b))
            if best_a == best_b:
                continue
            qa, qb = float(iou_a[best_a]), float(iou_b[best_b])
            if qa < args.min_candidate_iou or qb < args.min_candidate_iou:
                continue
            overlap = float(
                (clip_masks[best_a][co_present] & clip_masks[best_b][co_present]).sum()
                / max(
                    int(
                        (
                            clip_masks[best_a][co_present]
                            | clip_masks[best_b][co_present]
                        ).sum()
                    ),
                    1,
                )
            )
            if overlap > args.max_overlap:
                continue
            need_present = max(
                1, int(math.ceil(args.min_candidate_present_frac * int(co_present.sum())))
            )
            present_frames_a = int(
                np.sum(np.any(clip_masks[best_a], axis=(1, 2)) & co_present)
            )
            present_frames_b = int(
                np.sum(np.any(clip_masks[best_b], axis=(1, 2)) & co_present)
            )
            if min(present_frames_a, present_frames_b) < need_present:
                continue
            qualifying_clips += 1
            row = {
                "clip": int(online_clip),
                "start": int(start),
                "end": int(end),
                "co_present_frames": int(co_present.sum()),
                "candidate_a_object_id": int(ids[best_a]),
                "candidate_b_object_id": int(ids[best_b]),
                "candidate_a_iou_target_a": qa,
                "candidate_b_iou_target_b": qb,
                "candidate_ab_overlap": overlap,
                "candidate_a_present_co_present": present_frames_a,
                "candidate_b_present_co_present": present_frames_b,
                "quality_sum": qa + qb,
                "num_candidates_clip": int(len(ids)),
            }
            if best_clip is None or row["quality_sum"] > best_clip["quality_sum"]:
                best_clip = row
        scan.append(
            {
                "task": task_index,
                "video": video,
                "fold": int(base["fold"]),
                "qualifying_clips": qualifying_clips,
            }
        )
        if best_clip is None:
            continue
        qualifying.append(
            {
                "pair_id": (
                    f"{base['fold']:01d}:{video}:"
                    f"{base['primary']['exp_id']}:{base['alternate']['exp_id']}"
                ),
                "task": task_index,
                "fold": int(base["fold"]),
                "video": video,
                "primary": base["primary"],
                "alternate": base["alternate"],
                "clip": best_clip,
                "qualifying_clips": int(qualifying_clips),
            }
        )

    selected = []
    by_fold = defaultdict(list)
    for row in qualifying:
        by_fold[int(row["fold"])].append(row)
    for fold in sorted(by_fold):
        rows = sorted(
            by_fold[fold],
            key=lambda row: rank_hash(args.seed, row["pair_id"]),
        )
        selected.extend(rows[: args.per_fold])
    selected.sort(key=lambda row: (row["fold"], row["pair_id"]))
    manifest = {
        "protocol": {
            "name": "build_manifest_v1",
            "split": "MeViS train529 only",
            "causal_scope": "full causal history to fixed target clip end; K8",
            "selection": (
                "video-disjoint from fixed100, natural32, their excluded tasks, "
                "and conflict17; deterministic alternate and SHA256 rank; "
                "GT used only to construct clean identity-discrimination pairs"
            ),
            "seed": args.seed,
            "per_fold": args.per_fold,
            "min_candidate_iou": args.min_candidate_iou,
            "max_candidate_overlap": args.max_overlap,
            "min_co_present": args.min_co_present,
            "min_candidate_present_frac": args.min_candidate_present_frac,
            "excluded_videos": len(excluded_videos),
            "excluded_tasks": len(excluded_tasks),
        },
        "eligible_tasks_before_scan": len(candidates),
        "qualifying_pairs_before_quota": len(qualifying),
        "selected_pairs": len(selected),
        "selected_by_fold": {
            str(fold): sum(int(r["fold"]) == fold for r in selected)
            for fold in range(5)
        },
        "pairs": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    (args.output.parent / "manifest_sha256.txt").write_text(digest + "\n")
    print(json.dumps(
        {
            "eligible": len(candidates),
            "qualifying": len(qualifying),
            "selected": len(selected),
            "by_fold": manifest["selected_by_fold"],
            "sha256": digest,
            "output": str(args.output),
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
