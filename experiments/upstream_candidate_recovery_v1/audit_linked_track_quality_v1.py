#!/usr/bin/env python3
"""Audit causal cross-clip tracklet linking against GT identities."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco_mask
from scipy.optimize import linear_sum_assignment


DOC = Path("/mnt/data0/qiaomai/Documents")
TASKS = DOC / "reports/p1_rgle_v11/out/d17_baseline/tasks.json"
META = DOC / "data/MeViS_v1/train/meta_expressions.json"
MASK_DICT = DOC / "data/MeViS_v1/train/mask_dict.json"


def unpack96(packed: np.ndarray) -> np.ndarray:
    packed = np.asarray(packed, dtype=np.uint8)
    reshaped = packed.reshape(*packed.shape[:-1], 96, 12)
    return np.unpackbits(
        reshaped, axis=-1, bitorder="big"
    )[..., :96].astype(bool)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int(np.count_nonzero(a | b))
    if union == 0:
        return 0.0
    return float(np.count_nonzero(a & b) / union)


def decode_gt(
    mask_dict: dict,
    anno_ids: list[str],
    pos: int,
) -> tuple[list[int], list[np.ndarray]]:
    slots = []
    masks = []
    for slot, anno_id in enumerate(anno_ids):
        seq = mask_dict.get(str(anno_id))
        if not isinstance(seq, list) or pos >= len(seq):
            continue
        rle = seq[pos]
        if rle is None:
            continue
        decoded = np.asarray(
            coco_mask.decode(rle), dtype=np.uint8
        )
        mask = (
            cv2.resize(
                decoded,
                (96, 96),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
        if mask.any():
            slots.append(slot)
            masks.append(mask)
    return slots, masks


def match_one_to_one(
    targets: list[np.ndarray],
    candidates: list[np.ndarray],
    threshold: float = 0.5,
) -> list[tuple[int, int]]:
    if not targets or not candidates:
        return []
    matrix = np.zeros(
        (len(targets), len(candidates)), dtype=np.float64
    )
    for i, target in enumerate(targets):
        for j, candidate in enumerate(candidates):
            matrix[i, j] = iou(target, candidate)
    cost = np.where(
        matrix >= threshold,
        -100.0 - matrix,
        100.0,
    )
    rows, cols = linear_sum_assignment(cost)
    return [
        (int(row), int(col))
        for row, col in zip(rows.tolist(), cols.tolist())
        if matrix[row, col] >= threshold
    ]


def audit_task(
    task_index: int,
    task: dict,
    meta: dict,
    mask_dict: dict,
    linked_dir: Path,
    link_row: dict,
) -> dict:
    path = linked_dir / f"task_{task_index:04d}_linked.npz"
    with np.load(path, allow_pickle=False) as archive:
        masks = unpack96(archive["packed_masks"])
        positions = archive["frame_pos"].astype(np.int64)
        persistent_ids = archive["persistent_id"].astype(np.int64)
        object_ids = archive["obj_id"].astype(np.int64)
        clip_ids = archive["clip_id"].astype(np.int64)
    video = str(task["video"])
    exp_id = str(task["exp_id"])
    n_frames = int(task["frames"])
    anno_ids = [
        str(value)
        for value in meta[video]["expressions"][exp_id].get(
            "anno_id", []
        )
    ]
    by_frame: dict[int, list[int]] = defaultdict(list)
    for record, pos in enumerate(positions.tolist()):
        if masks[record].any():
            by_frame[int(pos)].append(record)
    record_gt_slot: dict[int, int] = {}
    matched_by_pid: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for pos in range(n_frames):
        slots, targets = decode_gt(
            mask_dict, anno_ids, pos
        )
        records = by_frame.get(pos, [])
        candidates = [masks[record] for record in records]
        pairs = match_one_to_one(targets, candidates)
        for target_index, candidate_index in pairs:
            record = records[candidate_index]
            gt_slot = slots[target_index]
            record_gt_slot[record] = gt_slot
            pid = int(persistent_ids[record])
            matched_by_pid[pid].append(
                (pos, gt_slot)
            )
    track_stats = []
    for pid, observations in matched_by_pid.items():
        observations.sort()
        slot_counts = Counter(
            slot for _, slot in observations
        )
        dominant_slot, dominant_count = slot_counts.most_common(1)[0]
        switches = sum(
            left[1] != right[1]
            for left, right in zip(
                observations, observations[1:]
            )
        )
        frames = [frame for frame, _ in observations]
        fragmentation = sum(
            int(right > left + 1)
            for left, right in zip(frames, frames[1:])
        )
        clip_set = {
            int(clip_ids[record])
            for record, slot in record_gt_slot.items()
            if int(persistent_ids[record]) == pid
        }
        track_stats.append(
            {
                "persistent_id": int(pid),
                "matched_records": len(observations),
                "dominant_slot": int(dominant_slot),
                "dominant_count": int(dominant_count),
                "purity": float(
                    dominant_count / len(observations)
                ),
                "switches": int(switches),
                "fragmentation": int(fragmentation),
                "spanning_clips": int(len(clip_set)),
            }
        )
    # Locate records for link pair audit.
    first_record_by_obj: dict[int, int] = {}
    last_record_by_obj: dict[int, int] = {}
    for record, obj_id in enumerate(object_ids.tolist()):
        obj_id = int(obj_id)
        if obj_id not in first_record_by_obj:
            first_record_by_obj[obj_id] = record
        last_record_by_obj[obj_id] = record
    link_pairs = 0
    both_matched = 0
    same_slot = 0
    different_slot = 0
    one_unmatched = 0
    for boundary in link_row["boundaries"]:
        for pair in boundary["matches"]:
            link_pairs += 1
            prev_record = last_record_by_obj[
                int(pair["prev_obj_id"])
            ]
            curr_record = first_record_by_obj[
                int(pair["curr_obj_id"])
            ]
            prev_slot = record_gt_slot.get(prev_record)
            curr_slot = record_gt_slot.get(curr_record)
            if prev_slot is None and curr_slot is None:
                one_unmatched += 1
            elif prev_slot is None or curr_slot is None:
                one_unmatched += 1
            else:
                both_matched += 1
                if prev_slot == curr_slot:
                    same_slot += 1
                else:
                    different_slot += 1
    return {
        "task": int(task_index),
        "matched_records": len(record_gt_slot),
        "matched_persistent_tracks": len(track_stats),
        "persistent_tracks_spanning_multiple_clips": int(
            sum(row["spanning_clips"] > 1 for row in track_stats)
        ),
        "matched_track_switches": int(
            sum(row["switches"] for row in track_stats)
        ),
        "matched_track_fragmentation": int(
            sum(row["fragmentation"] for row in track_stats)
        ),
        "weighted_purity": float(
            sum(
                row["dominant_count"] for row in track_stats
            )
            / max(len(record_gt_slot), 1)
        ),
        "link_pairs": link_pairs,
        "link_pairs_both_gt_matched": both_matched,
        "link_pairs_same_gt_slot": same_slot,
        "link_pairs_different_gt_slot": different_slot,
        "link_pairs_one_or_both_unmatched": one_unmatched,
        "link_same_gt_slot_rate_among_both_matched": float(
            same_slot / max(both_matched, 1)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--linked-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tasks = json.loads(TASKS.read_text())
    meta = json.loads(META.read_text())["videos"]
    mask_dict = json.loads(MASK_DICT.read_text())
    link_report = json.loads(
        (args.linked_dir / "link_report.json").read_text()
    )
    rows = [
        audit_task(
            int(row["task"]),
            tasks[int(row["task"])],
            meta,
            mask_dict,
            args.linked_dir,
            row,
        )
        for row in link_report["by_task"]
    ]
    total_both = sum(
        row["link_pairs_both_gt_matched"] for row in rows
    )
    total_same = sum(
        row["link_pairs_same_gt_slot"] for row in rows
    )
    report = {
        "tasks": len(rows),
        "matched_records": sum(
            row["matched_records"] for row in rows
        ),
        "matched_persistent_tracks": sum(
            row["matched_persistent_tracks"]
            for row in rows
        ),
        "persistent_tracks_spanning_multiple_clips": sum(
            row["persistent_tracks_spanning_multiple_clips"]
            for row in rows
        ),
        "matched_track_switches": sum(
            row["matched_track_switches"] for row in rows
        ),
        "matched_track_fragmentation": sum(
            row["matched_track_fragmentation"]
            for row in rows
        ),
        "weighted_purity": float(
            sum(row["weighted_purity"] * row["matched_records"] for row in rows)
            / max(
                sum(row["matched_records"] for row in rows),
                1,
            )
        ),
        "link_pairs": sum(row["link_pairs"] for row in rows),
        "link_pairs_both_gt_matched": int(total_both),
        "link_pairs_same_gt_slot": int(total_same),
        "link_pairs_different_gt_slot": sum(
            row["link_pairs_different_gt_slot"]
            for row in rows
        ),
        "link_pairs_one_or_both_unmatched": sum(
            row["link_pairs_one_or_both_unmatched"]
            for row in rows
        ),
        "link_same_gt_slot_rate_among_both_matched": float(
            total_same / max(total_both, 1)
        ),
        "by_task": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
