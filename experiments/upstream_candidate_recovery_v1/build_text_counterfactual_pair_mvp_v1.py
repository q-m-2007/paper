#!/usr/bin/env python3
"""Build ~100 same-video, different-target text counterfactual pairs.

This is a development diagnostic on MeViS train videos only.  GT is used
to select a clip where both singleton targets are simultaneously visible
and each already has a distinct high-quality candidate track in the
fixed full529 candidate pool.  The selection is diagnostic: it isolates
the semantic identity-recognition question from candidate recall and
mask-quality failures.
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


CLIP_SIZE = 8


def deterministic_rank(seed: int, video: str) -> str:
    return hashlib.sha256(
        f"{seed}:{video}".encode("utf-8")
    ).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, default=oracle.TASKS)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--per-fold", type=int, default=20)
    parser.add_argument("--min-candidate-iou", type=float, default=0.5)
    parser.add_argument("--max-candidate-overlap", type=float, default=0.2)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tasks = json.loads(args.tasks.read_text())
    meta = json.loads(oracle.META.read_text())["videos"]
    mask_dict = json.loads(oracle.MASK_DICT.read_text())

    candidates = []
    for task_index, task in enumerate(tasks):
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        video_meta = meta[video]
        primary = video_meta["expressions"][exp_id]
        primary_annos = [
            int(value) for value in primary.get("anno_id", [])
        ]
        if len(primary_annos) != 1:
            continue
        primary_anno = primary_annos[0]
        primary_text = str(primary.get("exp", "")).strip()
        alternatives = []
        for alt_exp_id, alt in video_meta["expressions"].items():
            alt_exp_id = str(alt_exp_id)
            if alt_exp_id == exp_id:
                continue
            alt_annos = [
                int(value) for value in alt.get("anno_id", [])
            ]
            alt_text = str(alt.get("exp", "")).strip()
            if (
                len(alt_annos) != 1
                or alt_annos[0] == primary_anno
                or not alt_text
                or alt_text.lower() == primary_text.lower()
            ):
                continue
            alternatives.append(
                {
                    "exp_id": alt_exp_id,
                    "anno_id": alt_annos[0],
                    "expression": alt_text,
                }
            )
        if not alternatives:
            continue
        alternatives.sort(
            key=lambda item: deterministic_rank(
                args.seed, f"{video}:{item['exp_id']}"
            )
        )
        candidates.append(
            {
                "task": int(task_index),
                "fold": int(
                    task.get("fold")
                    if task.get("fold") is not None
                    else 0
                ),
                "video": video,
                "primary": {
                    "exp_id": exp_id,
                    "anno_id": primary_anno,
                    "expression": primary_text,
                },
                # One deterministic alternate per video prevents
                # selecting an easy target after looking at the video.
                "alternatives": alternatives[:1],
            }
        )

    qualifying = []
    scan_rows = []
    for candidate in candidates:
        task_index = int(candidate["task"])
        video = candidate["video"]
        task = tasks[task_index]
        n_frames = int(task["frames"])
        track_path = args.track_dir / (
            f"task_{task_index:04d}_sam3_points.npz"
        )
        if not track_path.exists():
            continue
        _, _, gt1_all, present1_all = oracle.audit.decode_gt(
            mask_dict,
            [str(candidate["primary"]["anno_id"])],
            n_frames,
        )
        with np.load(track_path, allow_pickle=False) as archive:
            positions = archive["frame_pos"].astype(np.int64)
            object_ids = archive["obj_id"].astype(np.int64)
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

        for alt in candidate["alternatives"]:
            _, _, gt2_all, present2_all = oracle.audit.decode_gt(
                mask_dict,
                [str(alt["anno_id"])],
                n_frames,
            )
            best_clip = None
            qualifying_clips = 0
            for online_clip in sorted(records_by_clip):
                start = online_clip * CLIP_SIZE
                end = min(start + CLIP_SIZE, n_frames)
                co_present = (
                    present1_all[start:end]
                    & present2_all[start:end]
                )
                if int(co_present.sum()) < 2:
                    continue
                track_groups: dict[int, list[int]] = defaultdict(list)
                for record_index in records_by_clip[online_clip]:
                    pos = int(positions[record_index])
                    if start <= pos < end:
                        track_groups[
                            int(object_ids[record_index])
                        ].append(record_index)
                if len(track_groups) < 2:
                    continue
                ids = sorted(track_groups)
                clip_masks = np.zeros(
                    (len(ids), end - start, 96, 96),
                    dtype=bool,
                )
                for local_index, object_id in enumerate(ids):
                    for record_index in track_groups[object_id]:
                        pos = int(positions[record_index])
                        clip_masks[
                            local_index, pos - start
                        ] |= masks[record_index]
                gt1 = gt1_all[start:end]
                gt2 = gt2_all[start:end]
                present_mask = co_present
                inter1 = (
                    clip_masks[:, present_mask]
                    & gt1[None, present_mask]
                ).sum(axis=(1, 2, 3))
                union1 = (
                    clip_masks[:, present_mask]
                    | gt1[None, present_mask]
                ).sum(axis=(1, 2, 3))
                inter2 = (
                    clip_masks[:, present_mask]
                    & gt2[None, present_mask]
                ).sum(axis=(1, 2, 3))
                union2 = (
                    clip_masks[:, present_mask]
                    | gt2[None, present_mask]
                ).sum(axis=(1, 2, 3))
                iou1 = inter1 / np.maximum(union1, 1)
                iou2 = inter2 / np.maximum(union2, 1)
                best1 = int(np.argmax(iou1))
                best2 = int(np.argmax(iou2))
                quality1 = float(iou1[best1])
                quality2 = float(iou2[best2])
                if (
                    best1 == best2
                    or quality1 < args.min_candidate_iou
                    or quality2 < args.min_candidate_iou
                ):
                    continue
                overlap_inter = (
                    clip_masks[best1][present_mask]
                    & clip_masks[best2][present_mask]
                ).sum()
                overlap_union = (
                    clip_masks[best1][present_mask]
                    | clip_masks[best2][present_mask]
                ).sum()
                overlap = float(
                    overlap_inter / max(int(overlap_union), 1)
                )
                if overlap > args.max_candidate_overlap:
                    continue
                qualifying_clips += 1
                score = quality1 + quality2
                if best_clip is None or score > best_clip["quality_sum"]:
                    best_clip = {
                        "clip": int(online_clip),
                        "start": int(start),
                        "end": int(end),
                        "co_present_frames": int(co_present.sum()),
                        "candidate_a_object_id": int(ids[best1]),
                        "candidate_b_object_id": int(ids[best2]),
                        "candidate_a_iou_target_a": quality1,
                        "candidate_b_iou_target_b": quality2,
                        "candidate_ab_overlap": overlap,
                        "quality_sum": score,
                    }
            scan_rows.append(
                {
                    "task": task_index,
                    "fold": candidate["fold"],
                    "video": video,
                    "primary_exp_id": candidate["primary"]["exp_id"],
                    "alternate_exp_id": alt["exp_id"],
                    "qualifying_clips": qualifying_clips,
                }
            )
            if best_clip is None:
                continue
            qualifying.append(
                {
                    "pair_id": (
                        f"{candidate['fold']:01d}:{video}:"
                        f"{candidate['primary']['exp_id']}:"
                        f"{alt['exp_id']}"
                    ),
                    "task": task_index,
                    "fold": candidate["fold"],
                    "video": video,
                    "primary": candidate["primary"],
                    "alternate": alt,
                    "clip": best_clip,
                    "qualifying_clips": int(qualifying_clips),
                }
            )

    selected = []
    by_fold: dict[int, list[dict]] = defaultdict(list)
    for row in qualifying:
        by_fold[int(row["fold"])].append(row)
    for fold in sorted(by_fold):
        rows = sorted(
            by_fold[fold],
            key=lambda row: deterministic_rank(
                args.seed, row["video"]
            ),
        )
        selected.extend(rows[: args.per_fold])
    selected.sort(key=lambda row: (row["fold"], row["pair_id"]))

    manifest = {
        "protocol": {
            "name": "build_text_counterfactual_pair_mvp_v1",
            "split": "MeViS train529 videos only",
            "causal_scope": "current 8-frame clip; fixed candidate pool",
            "gt_policy": (
                "GT is used only to construct a diagnostic pair clip "
                "with both singleton targets present and to select a "
                "high-quality fixed candidate for each target; it is "
                "not a deployable selector rule"
            ),
            "pair_policy": (
                "same video, distinct singleton anno_id, different text, "
                "both fixed candidates have mean IoU >= 0.5 on "
                "co-present clip frames, candidate overlap <= 0.2"
            ),
            "sampling": (
                "deterministic SHA-256 video hash; up to per-fold quota"
            ),
            "seed": args.seed,
            "per_fold_quota": args.per_fold,
        },
        "eligible_videos_before_scan": len(candidates),
        "qualifying_pairs_before_quota": len(qualifying),
        "selected_pairs": len(selected),
        "selected_by_fold": {
            str(fold): int(
                sum(row["fold"] == fold for row in selected)
            )
            for fold in sorted(by_fold)
        },
        "pairs": selected,
    }
    (args.output_dir / "pair_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    with (args.output_dir / "scan_summary.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(scan_rows[0])
        )
        writer.writeheader()
        writer.writerows(scan_rows)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
