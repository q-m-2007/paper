#!/usr/bin/env python3
"""Audit cached causal candidate sources on train529 upstream-gap frames.

This is a read-only exact96 audit. It does not alter P1, train a selector, or
read any sealed blind split. Candidate gains are reported with the complete
529-expression denominator so partial-frame coverage cannot inflate results.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco


DOC = Path("/mnt/data0/qiaomai/Documents")
REPORTS = DOC / "reports"
TASKS = REPORTS / "p1_rgle_v11/out/d17_baseline/tasks.json"
PACKED = REPORTS / "p1_rgle_v11/out/d17_baseline/packed.npz"
REPLAY = REPORTS / "p1_rgle_v11/out/d17_baseline/replay_decisions.npz"
META = DOC / "data/MeViS_v1/train/meta_expressions.json"
MASK_DICT_PATH = DOC / "data/MeViS_v1/train/mask_dict.json"
ORACLE = (
    REPORTS
    / "p2_identity_metric_v1/k8_always_train529_v1"
    / "expanded_oracle_exact96_v2.npz"
)
TRACK_RECORDS = (
    REPORTS
    / "p3_track_bank_causal_v2/out/track_bank_train529full.records.json"
)

CODES = (0, 1, 2, 3, 4, 6)


def unpack_branches(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(np.asarray(packed, dtype=np.uint8), axis=-1)[
        ..., :96
    ].astype(bool)


def compose(branches: np.ndarray, code: int) -> np.ndarray:
    if code in (0, 1, 2, 3):
        return branches[code]
    if code == 4:
        return branches[0] | branches[1]
    if code == 6:
        return np.logical_or.reduce(branches, axis=0)
    raise ValueError(code)


def make_gt_decoder(mask_dict: dict):
    cache: dict[tuple[str, int], np.ndarray] = {}

    def decode(aid: str, pos: int) -> np.ndarray:
        key = (str(aid), int(pos))
        value = cache.get(key)
        if value is not None:
            return value
        seq = mask_dict.get(str(aid))
        if not isinstance(seq, list) or pos >= len(seq) or seq[pos] is None:
            value = np.zeros((96, 96), dtype=bool)
        else:
            rle = seq[pos]
            if float(coco.area(rle)) <= 0:
                value = np.zeros((96, 96), dtype=bool)
            else:
                native = np.asarray(coco.decode(rle), dtype=np.uint8)
                value = (
                    cv2.resize(
                        native,
                        (96, 96),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    > 0
                )
        cache[key] = value
        return value

    return decode


def mask_iou(mask: np.ndarray, gt: np.ndarray) -> float:
    inter = int((mask & gt).sum())
    union = int((mask | gt).sum())
    return 1.0 if union == 0 else inter / union


def summarize(values: list[float]) -> dict | None:
    if not values:
        return None
    x = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(x)),
        "mean": float(x.mean()),
        "p50": float(np.percentile(x, 50)),
        "p75": float(np.percentile(x, 75)),
        "p90": float(np.percentile(x, 90)),
        "max": float(x.max()),
    }


def main() -> None:
    tasks = json.loads(TASKS.read_text())
    meta_expr = json.loads(META.read_text())["videos"]
    mask_dict = json.loads(MASK_DICT_PATH.read_text())
    decode_gt = make_gt_decoder(mask_dict)

    packed_data = dict(np.load(PACKED, allow_pickle=True))
    packed_masks = packed_data["masks"]
    packed_meta = packed_data["meta"]
    replay = np.load(REPLAY, allow_pickle=True)["combined"]
    oracle = np.load(ORACLE, allow_pickle=True)
    oracle_map = {
        (int(task), int(pos)): float(score)
        for task, pos, score in zip(
            oracle["task_id"],
            oracle["frame_pos"],
            oracle["scores"][:, 0],
        )
    }
    oracle_present = {
        (int(task), int(pos)): bool(present)
        for task, pos, present in zip(
            oracle["task_id"],
            oracle["frame_pos"],
            oracle["gt_present"],
        )
    }

    row_map: dict[tuple[int, int], tuple[int, int]] = {}
    for row, (task_idx, block, count) in enumerate(packed_meta):
        for h in range(int(count)):
            row_map[(int(task_idx), int(block) * 8 + h)] = (row, h)

    records_all = json.loads(TRACK_RECORDS.read_text())
    by_frame: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for record in records_all:
        by_frame[(int(record["task"]), int(record["frame_pos"]))].append(
            record
        )

    task_frames = np.asarray(
        [int(task["frames"]) for task in tasks], dtype=np.int64
    )
    p1_task_sum = np.zeros(len(tasks), dtype=np.float64)
    oracle_task_sum = np.zeros(len(tasks), dtype=np.float64)
    quality_top1_task_sum = np.zeros(len(tasks), dtype=np.float64)
    gdino_top1_task_sum = np.zeros(len(tasks), dtype=np.float64)

    no_good_count = 0
    with_candidates = 0
    with_r50_candidate = 0
    with_positive_gain = 0
    with_eligible_candidate = 0
    with_eligible_r50 = 0
    with_eligible_positive = 0
    gt_area_buckets = Counter()
    no_good_positive_buckets = Counter()
    no_good_r50_buckets = Counter()
    loc_invalid = 0
    gains: list[float] = []
    best_ious: list[float] = []
    best_candidate_counts: list[int] = []

    for tid, task in enumerate(tasks):
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        target_ids = [
            str(value)
            for value in meta_expr[video]["expressions"][exp_id].get(
                "anno_id", []
            )
        ]
        n_frames = task_frames[tid]
        for pos in range(int(n_frames)):
            row, h = row_map[(tid, pos)]
            branches = unpack_branches(packed_masks[row, h])
            actions = {
                code: compose(branches, code) for code in CODES
            }
            gt = np.zeros((96, 96), dtype=bool)
            for aid in target_ids:
                gt |= decode_gt(aid, pos)
            present = bool(gt.any())
            if present != oracle_present[(tid, pos)]:
                raise RuntimeError(
                    ("gt_present_mismatch", tid, pos, present)
                )

            p1_jf = oracle_map[(tid, pos)]
            p1_task_sum[tid] += p1_jf
            oracle_task_sum[tid] += p1_jf
            quality_top1_task_sum[tid] += p1_jf
            gdino_top1_task_sum[tid] += p1_jf

            if not present:
                continue
            best_iou = max(
                mask_iou(actions[code], gt) for code in CODES
            )
            if best_iou >= 0.5:
                continue

            no_good_count += 1
            gt_area = float(gt.sum()) / (96.0 * 96.0)
            area_bucket = (
                "lt_1pct"
                if gt_area < 0.01
                else "1_to_5pct"
                if gt_area < 0.05
                else "ge_5pct"
            )
            gt_area_buckets[area_bucket] += 1
            box = packed_data["loc"][row, h]
            if not (
                float(box[2]) > float(box[0])
                and float(box[3]) > float(box[1])
            ):
                loc_invalid += 1

            candidates = by_frame.get((tid, pos), [])
            if not candidates:
                continue
            with_candidates += 1
            eligible = [
                record
                for record in candidates
                if float(record.get("eligible", 0.0)) > 0.5
            ]
            if eligible:
                with_eligible_candidate += 1

            best_record = max(
                candidates, key=lambda record: float(record["jf"])
            )
            best_cand_jf = float(best_record["jf"])
            best_cand_iou = float(best_record["j"])
            gain = max(0.0, best_cand_jf - p1_jf)
            oracle_task_sum[tid] += gain
            if gain > 0.05:
                with_positive_gain += 1
                no_good_positive_buckets[area_bucket] += 1
            if best_cand_iou >= 0.5:
                with_r50_candidate += 1
                no_good_r50_buckets[area_bucket] += 1
            if eligible:
                best_eligible = max(
                    eligible, key=lambda record: float(record["jf"])
                )
                if float(best_eligible["j"]) >= 0.5:
                    with_eligible_r50 += 1
                if float(best_eligible["jf"]) - p1_jf > 0.05:
                    with_eligible_positive += 1

            quality_top1 = max(
                candidates, key=lambda record: float(record["quality"])
            )
            gdino_top1 = max(
                candidates, key=lambda record: float(record["gdino"])
            )
            quality_top1_task_sum[tid] += max(
                0.0, float(quality_top1["jf"]) - p1_jf
            )
            gdino_top1_task_sum[tid] += max(
                0.0, float(gdino_top1["jf"]) - p1_jf
            )
            gains.append(gain)
            best_ious.append(best_cand_iou)
            best_candidate_counts.append(len(candidates))

    def macro(task_sums: np.ndarray) -> float:
        return float(np.mean(task_sums / task_frames))

    baseline_macro = macro(p1_task_sum)
    report = {
        "scope": {
            "dataset": "MeViS train529",
            "tasks": len(tasks),
            "frames": int(task_frames.sum()),
            "metric": "exact96 J&F, expression macro, complete denominator",
            "strictly_causal_k8": True,
            "future_frames": False,
            "blind_splits_touched": False,
            "p1_modified": False,
        },
        "upstream_gap": {
            "definition": (
                "GT-present frame with max mask IoU over legal P1 actions "
                "{0,1,2,3,4,6} below 0.5"
            ),
            "frames": no_good_count,
            "frame_share": no_good_count / float(task_frames.sum()),
            "loc_invalid_frames": loc_invalid,
            "gt_area_buckets": dict(gt_area_buckets),
        },
        "cached_source": {
            "name": "track_bank_train529full",
            "records": len(records_all),
            "no_good_frames_with_any_candidate": with_candidates,
            "no_good_frames_with_any_candidate_share": (
                with_candidates / max(no_good_count, 1)
            ),
            "no_good_frames_with_any_r50_candidate": with_r50_candidate,
            "no_good_frames_with_any_r50_candidate_share": (
                with_r50_candidate / max(no_good_count, 1)
            ),
            "no_good_frames_with_any_positive_gain": with_positive_gain,
            "no_good_frames_with_eligible_candidate": (
                with_eligible_candidate
            ),
            "no_good_frames_with_eligible_r50": with_eligible_r50,
            "no_good_frames_with_eligible_positive": (
                with_eligible_positive
            ),
            "positive_gain_by_gt_area": dict(
                no_good_positive_buckets
            ),
            "r50_by_gt_area": dict(no_good_r50_buckets),
            "best_candidate_iou": summarize(best_ious),
            "per_frame_oracle_gain": summarize(gains),
            "candidate_count_per_covered_frame": summarize(
                [float(value) for value in best_candidate_counts]
            ),
        },
        "metrics_exact96": {
            "p1_baseline_jf": baseline_macro,
            "oracle_if_replace_on_no_good_frames": macro(
                oracle_task_sum
            ),
            "oracle_delta_jf": macro(oracle_task_sum) - baseline_macro,
            "quality_top1_delta_jf": (
                macro(quality_top1_task_sum) - baseline_macro
            ),
            "gdino_top1_delta_jf": (
                macro(gdino_top1_task_sum) - baseline_macro
            ),
        },
    }
    out = Path(__file__).resolve().parent / "cached_source_audit_v1.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
