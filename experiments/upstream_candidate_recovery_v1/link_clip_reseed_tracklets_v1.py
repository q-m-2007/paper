#!/usr/bin/env python3
"""Causally link adjacent clip-local tracklets into persistent track IDs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


MATCH_IOU = 0.50
TOKEN_COS_MIN = 0.80
CENTER_DIST_MAX = 0.12
AREA_RATIO_MAX = 2.0


def unpack96(packed: np.ndarray) -> np.ndarray:
    packed = np.asarray(packed, dtype=np.uint8)
    if packed.shape[-2:] == (96, 12):
        reshaped = packed
    elif packed.shape[-1] == 1152:
        reshaped = packed.reshape(*packed.shape[:-1], 96, 12)
    else:
        raise ValueError(("unexpected packed shape", packed.shape))
    return np.unpackbits(
        reshaped, axis=-1, bitorder="big"
    )[..., :96].astype(bool)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int(np.count_nonzero(a | b))
    if union == 0:
        return 0.0
    return float(np.count_nonzero(a & b) / union)


def area(mask: np.ndarray) -> float:
    return float(mask.mean())


def centroid(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.asarray([0.5, 0.5], dtype=np.float32)
    return np.asarray(
        [
            (float(xs.mean()) + 0.5) / 96.0,
            (float(ys.mean()) + 0.5) / 96.0,
        ],
        dtype=np.float32,
    )


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return -1.0
    return float(np.dot(a, b) / denom)


def edge_score(
    prev_mask: np.ndarray,
    curr_mask: np.ndarray,
    prev_ptr: np.ndarray,
    curr_ptr: np.ndarray,
) -> tuple[bool, float, float]:
    mask_iou = iou(prev_mask, curr_mask)
    prev_area = area(prev_mask)
    curr_area = area(curr_mask)
    ratio = max(
        prev_area / max(curr_area, 1e-8),
        curr_area / max(prev_area, 1e-8),
    )
    center_dist = float(
        np.linalg.norm(
            centroid(prev_mask) - centroid(curr_mask)
        )
    )
    token_cos = cosine(prev_ptr, curr_ptr)
    geometry = (
        mask_iou >= MATCH_IOU
        or (
            token_cos >= TOKEN_COS_MIN
            and center_dist <= CENTER_DIST_MAX
            and ratio <= AREA_RATIO_MAX
        )
    )
    score = (
        1.5 * mask_iou
        + 0.8 * max(0.0, token_cos)
        + 0.5 * max(0.0, 1.0 - center_dist * 5.0)
        - 0.15 * max(0.0, ratio - 1.0)
    )
    return geometry, float(score), mask_iou


def link_task(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    with np.load(path, allow_pickle=False) as archive:
        arrays = {
            str(key): archive[key].copy()
            for key in archive.files
        }
    masks = unpack96(arrays["packed_masks"])
    positions = arrays["frame_pos"].astype(np.int64)
    clip_ids = arrays["clip_id"].astype(np.int64)
    obj_ids = arrays["obj_id"].astype(np.int64)
    pointers = arrays["obj_ptr"].astype(np.float32)
    clip_starts = arrays["clip_starts"].astype(np.int64)
    track_clip_ids = arrays["track_clip_id"].astype(np.int64)
    track_seed_frames = arrays[
        "track_seed_frame_global"
    ].astype(np.int64)
    n_tracks = len(arrays["seed_points"])
    track_persistent = np.full(
        n_tracks, -1, dtype=np.int64
    )
    linked_from = np.full(n_tracks, -1, dtype=np.int64)
    link_score_track = np.zeros(n_tracks, dtype=np.float32)
    link_iou_track = np.zeros(n_tracks, dtype=np.float32)
    records_by_obj: dict[int, list[int]] = defaultdict(list)
    for record, obj_id in enumerate(obj_ids.tolist()):
        records_by_obj[int(obj_id)].append(record)
    boundaries = []
    next_persistent = 0
    matched_total = 0
    noncausal = 0
    for clip_id in range(1, int(clip_ids.max()) + 1):
        prev_objects = np.flatnonzero(
            track_clip_ids == clip_id - 1
        ).tolist()
        curr_objects = np.flatnonzero(
            track_clip_ids == clip_id
        ).tolist()
        if not prev_objects or not curr_objects:
            continue
        prev_repr = {}
        curr_repr = {}
        for obj_id in prev_objects:
            record_list = records_by_obj.get(int(obj_id), [])
            if not record_list:
                continue
            last = max(
                record_list,
                key=lambda idx: int(positions[idx]),
            )
            if int(positions[last]) >= int(clip_starts[clip_id]):
                noncausal += 1
                continue
            prev_repr[int(obj_id)] = last
        for obj_id in curr_objects:
            record_list = records_by_obj.get(int(obj_id), [])
            if not record_list:
                continue
            first = min(
                record_list,
                key=lambda idx: int(positions[idx]),
            )
            if int(positions[first]) < int(clip_starts[clip_id]):
                noncausal += 1
                continue
            curr_repr[int(obj_id)] = first
        prev_ids = sorted(prev_repr)
        curr_ids = sorted(curr_repr)
        matches = []
        if prev_ids and curr_ids:
            cost = np.full(
                (len(prev_ids), len(curr_ids)),
                1e6,
                dtype=np.float64,
            )
            edge_cache = {}
            for i, prev_id in enumerate(prev_ids):
                prev_record = prev_repr[prev_id]
                for j, curr_id in enumerate(curr_ids):
                    curr_record = curr_repr[curr_id]
                    allowed, score, mask_iou = edge_score(
                        masks[prev_record],
                        masks[curr_record],
                        pointers[prev_record],
                        pointers[curr_record],
                    )
                    if allowed:
                        cost[i, j] = -score
                        edge_cache[(i, j)] = (
                            score,
                            mask_iou,
                        )
            rows, cols = linear_sum_assignment(cost)
            for row, col in zip(rows.tolist(), cols.tolist()):
                if cost[row, col] >= 1e5:
                    continue
                prev_id = prev_ids[row]
                curr_id = curr_ids[col]
                score, mask_iou = edge_cache[(row, col)]
                if track_persistent[prev_id] < 0:
                    track_persistent[prev_id] = next_persistent
                    next_persistent += 1
                track_persistent[curr_id] = track_persistent[
                    prev_id
                ]
                linked_from[curr_id] = prev_id
                link_score_track[curr_id] = score
                link_iou_track[curr_id] = mask_iou
                matches.append(
                    {
                        "prev_obj_id": prev_id,
                        "curr_obj_id": curr_id,
                        "persistent_id": int(
                            track_persistent[curr_id]
                        ),
                        "score": float(score),
                        "mask_iou": float(mask_iou),
                    }
                )
        for curr_id in curr_ids:
            if track_persistent[curr_id] < 0:
                track_persistent[curr_id] = next_persistent
                next_persistent += 1
        matched_total += len(matches)
        boundaries.append(
            {
                "clip_id": int(clip_id),
                "clip_start": int(clip_starts[clip_id]),
                "prev_tracklets": len(prev_ids),
                "curr_tracklets": len(curr_ids),
                "matched": len(matches),
                "matches": matches,
            }
        )
    # Ensure persistent IDs exist even for clips without a boundary pair.
    for obj_id in range(n_tracks):
        if track_persistent[obj_id] < 0:
            track_persistent[obj_id] = next_persistent
            next_persistent += 1
    record_persistent = np.zeros(
        len(positions), dtype=np.int64
    )
    for record, obj_id in enumerate(obj_ids.tolist()):
        record_persistent[record] = track_persistent[
            int(obj_id)
        ]
    arrays["persistent_id"] = record_persistent.astype(
        np.int32
    )
    arrays["track_persistent_id"] = (
        track_persistent.astype(np.int32)
    )
    arrays["track_linked_from_obj_id"] = (
        linked_from.astype(np.int32)
    )
    arrays["track_link_score"] = link_score_track
    arrays["track_link_mask_iou"] = link_iou_track
    persistent_lengths = defaultdict(int)
    for pid in track_persistent.tolist():
        persistent_lengths[pid] += 1
    report = {
        "tasks": 1,
        "records": int(len(positions)),
        "clip_tracklets": int(n_tracks),
        "persistent_tracks": int(next_persistent),
        "boundaries": boundaries,
        "boundary_pairs": int(len(boundaries)),
        "matched_boundary_pairs": int(matched_total),
        "boundary_link_rate": float(
            matched_total
            / max(
                sum(
                    min(
                        row["prev_tracklets"],
                        row["curr_tracklets"],
                    )
                    for row in boundaries
                ),
                1,
            )
        ),
        "noncausal_violations": int(noncausal),
        "tracklets_merged": int(
            n_tracks - next_persistent
        ),
        "max_clip_tracklets_per_persistent": int(
            max(persistent_lengths.values())
        )
        if persistent_lengths
        else 0,
        "thresholds": {
            "match_iou": MATCH_IOU,
            "token_cos_min": TOKEN_COS_MIN,
            "center_dist_max": CENTER_DIST_MAX,
            "area_ratio_max": AREA_RATIO_MAX,
        },
    }
    return arrays, report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--normalized-output-dir",
        type=Path,
        default=None,
        help=(
            "Optional legacy-audit view with obj_id replaced by "
            "persistent_id and track-level arrays collapsed."
        ),
    )
    parser.add_argument("--task-indices", type=int, nargs="*")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("invalid shard")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.normalized_output_dir is not None:
        args.normalized_output_dir.mkdir(
            parents=True, exist_ok=True
        )
    task_indices = sorted(
        args.task_indices
        if args.task_indices
        else [
            int(path.name.split("_")[1])
            for path in args.track_dir.glob(
                "task_*_sam3_points.npz"
            )
        ]
    )
    task_indices = [
        task_index
        for position, task_index in enumerate(task_indices)
        if position % args.shard_count == args.shard_index
    ]
    reports = []
    for task_index in task_indices:
        path = args.track_dir / (
            f"task_{task_index:04d}_sam3_points.npz"
        )
        arrays, report = link_task(path)
        report["task"] = int(task_index)
        np.savez_compressed(
            args.output_dir
            / f"task_{task_index:04d}_linked.npz",
            **arrays,
        )
        if args.normalized_output_dir is not None:
            normalized = dict(arrays)
            track_persistent = arrays[
                "track_persistent_id"
            ].astype(np.int64)
            n_persistent = int(track_persistent.max()) + 1
            first_track_by_pid = {}
            for track_index, pid in enumerate(
                track_persistent.tolist()
            ):
                first_track_by_pid.setdefault(
                    int(pid), track_index
                )
            first_tracks = [
                first_track_by_pid[pid]
                for pid in range(n_persistent)
            ]
            normalized["tracklet_obj_id"] = arrays[
                "obj_id"
            ].astype(np.int32)
            normalized["obj_id"] = arrays[
                "persistent_id"
            ].astype(np.int32)
            for key in (
                "seed_points",
                "point_sources",
                "track_clip_id",
                "track_seed_frame_global",
            ):
                if key in arrays:
                    normalized[key] = arrays[key][
                        first_tracks
                    ]
            normalized["config_seed_mode"] = np.asarray(
                "pure_amg_grid_clip_reseed_linked"
            )
            normalized[
                "config_normalized_persistent_ids"
            ] = np.asarray(True)
            normalized[
                "audit_persistent_track_count"
            ] = np.asarray(n_persistent, dtype=np.int32)
            np.savez_compressed(
                args.normalized_output_dir
                / f"task_{task_index:04d}_linked_normalized.npz",
                **normalized,
            )
        reports.append(report)
        print(
            json.dumps(
                {
                    "task": task_index,
                    "clip_tracklets": report[
                        "clip_tracklets"
                    ],
                    "persistent_tracks": report[
                        "persistent_tracks"
                    ],
                    "matched_boundary_pairs": report[
                        "matched_boundary_pairs"
                    ],
                    "noncausal_violations": report[
                        "noncausal_violations"
                    ],
                }
            ),
            flush=True,
        )
    summary = {
        "tasks": len(reports),
        "records": sum(row["records"] for row in reports),
        "clip_tracklets": sum(
            row["clip_tracklets"] for row in reports
        ),
        "persistent_tracks": sum(
            row["persistent_tracks"] for row in reports
        ),
        "boundary_pairs": sum(
            row["boundary_pairs"] for row in reports
        ),
        "matched_boundary_pairs": sum(
            row["matched_boundary_pairs"]
            for row in reports
        ),
        "link_opportunities": sum(
            min(
                boundary["prev_tracklets"],
                boundary["curr_tracklets"],
            )
            for row in reports
            for boundary in row["boundaries"]
        ),
        "noncausal_violations": sum(
            row["noncausal_violations"] for row in reports
        ),
        "tracklets_merged": sum(
            row["tracklets_merged"] for row in reports
        ),
        "by_task": reports,
    }
    summary["boundary_link_rate"] = float(
        summary["matched_boundary_pairs"]
        / max(summary["link_opportunities"], 1)
    )
    (args.output_dir / "link_report.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
