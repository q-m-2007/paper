#!/usr/bin/env python3
"""Exact 96x96 J&F evaluation for clip-selector frame decisions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco_mask


DOC = Path("/mnt/data0/qiaomai/Documents")
ROOT = DOC / "reports/upstream_candidate_recovery_v1"
TASKS = DOC / "reports/p1_rgle_v11/out/d17_baseline/tasks.json"
FROZEN = (
    DOC
    / "reports/p2_identity_metric_v1/k8_always_train529_v1/tasks/"
    "cache249_plus_extra200_plus_v3"
)
SAM3 = DOC / "reports/sam3_causal_track_gate0_v1"
AMG = DOC / "reports/sam2_zoom_amg_triggered_v1"
DATA_ROOT = DOC / "data/MeViS_v1/train"
sys.path.insert(
    0, str(DOC / "reports/p2_identity_metric_v1/code")
)
from fast_patch_metrics_v1 import score_masks_fast  # noqa: E402


def unpack96(packed: np.ndarray) -> np.ndarray:
    packed = np.asarray(packed, dtype=np.uint8)
    if packed.shape[-2:] == (96, 12):
        reshaped = packed
    elif packed.shape[-1] == 1152:
        reshaped = packed.reshape(*packed.shape[:-1], 96, 12)
    else:
        raise ValueError(("unexpected packed shape", packed.shape))
    return np.unpackbits(
        reshaped,
        axis=-1,
        bitorder="big",
    )[..., :96].astype(bool)


def decode_gt(mask_dict: dict, anno_ids: list[str], pos: int):
    gt = np.zeros((96, 96), dtype=bool)
    present = False
    for anno_id in anno_ids:
        sequence = mask_dict.get(str(anno_id))
        if (
            not isinstance(sequence, list)
            or pos >= len(sequence)
            or sequence[pos] is None
        ):
            continue
        decoded = coco_mask.decode(sequence[pos])
        mask = (
            cv2.resize(
                np.asarray(decoded, dtype=np.uint8),
                (96, 96),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
        present |= bool(mask.any())
        gt |= mask
    return gt, present


def baseline_for_fold(
    fold: int,
    tasks: list[dict],
    meta_view: dict,
    mask_dict: dict,
) -> dict[int, dict[int, float]]:
    cache_path = (
        ROOT
        / f"clip_set_selector_v2/baseline_p1_fold{fold}.npz"
    )
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cache:
            result = {}
            for task, pos, value in zip(
                cache["task"],
                cache["pos"],
                cache["jf"],
            ):
                result.setdefault(int(task), {})[
                    int(pos)
                ] = float(value)
        return result
    frozen_tasks = json.loads(
        (FROZEN / "tasks.json").read_text()
    )
    key_to_index = {
        (str(task["video"]), str(task["exp_id"])): index
        for index, task in enumerate(frozen_tasks)
    }
    result = {}
    rows_task = []
    rows_pos = []
    rows_jf = []
    for task_index, task in enumerate(tasks):
        if task.get("fold") != fold:
            continue
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        current = np.load(task["full_path"], allow_pickle=False)
        full_packed = current["masks"].astype(np.uint8)
        del current
        frozen_index = key_to_index[(video, exp_id)]
        with np.load(
            FROZEN
            / "task_masks"
            / f"{frozen_index:04d}.npz",
            allow_pickle=False,
        ) as frozen:
            p1_masks = unpack96(frozen["p1_masks"])
        annos = [
            str(value)
            for value in meta_view[video]["expressions"][
                exp_id
            ].get("anno_id", [])
        ]
        n_frames = len(p1_masks)
        result[task_index] = {}
        for pos in range(n_frames):
            gt, _ = decode_gt(mask_dict, annos, pos)
            jf = float(
                score_masks_fast(gt, p1_masks[pos][None])[2][
                    0
                ]
            )
            result[task_index][pos] = jf
            rows_task.append(task_index)
            rows_pos.append(pos)
            rows_jf.append(jf)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        task=np.asarray(rows_task, dtype=np.int32),
        pos=np.asarray(rows_pos, dtype=np.int16),
        jf=np.asarray(rows_jf, dtype=np.float32),
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--held-fold", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--scored-output", type=Path, default=None
    )
    args = parser.parse_args()
    tasks = json.loads(TASKS.read_text())
    meta_view = json.loads(
        (DATA_ROOT / "meta_expressions.json").read_text()
    )["videos"]
    mask_dict = json.loads(
        (DATA_ROOT / "mask_dict.json").read_text()
    )
    baseline = baseline_for_fold(
        args.held_fold, tasks, meta_view, mask_dict
    )
    task_indices = sorted(baseline)
    task_macro_base = float(
        np.mean(
            [
                np.mean(list(baseline[task].values()))
                for task in task_indices
            ]
        )
    )
    with np.load(args.prediction, allow_pickle=False) as data:
        prediction = {
            key: data[key].copy() for key in data.files
        }
    # Cache candidate J&F by prediction row.
    candidate_jf = np.full(
        len(prediction["task"]), np.nan, dtype=np.float64
    )
    p1_full_cache = {}
    sam3_cache = {}
    amg_cache = {}
    gt_cache = {}
    for row in range(len(candidate_jf)):
        task_index = int(prediction["task"][row])
        pos = int(prediction["position"][row])
        source = int(prediction["top_source"][row])
        if source < 0 or source == 3:
            continue
        task = tasks[task_index]
        key = task_index
        if key not in gt_cache:
            video = str(task["video"])
            exp_id = str(task["exp_id"])
            annos = [
                str(value)
                for value in meta_view[video]["expressions"][
                    exp_id
                ].get("anno_id", [])
            ]
            p1_full_cache[key] = unpack96(
                np.load(task["full_path"], allow_pickle=False)[
                    "masks"
                ]
            )
            sam_path = SAM3 / f"task_{task_index:04d}_sam3_masks.npz"
            sam3_cache[key] = (
                np.load(sam_path, allow_pickle=False)[
                    "packed_masks"
                ].astype(np.uint8)
                if sam_path.exists()
                else None
            )
            amg_path = AMG / f"task_{task_index:04d}_zoom_amg.npz"
            amg_cache[key] = (
                np.load(amg_path, allow_pickle=False)[
                    "packed_masks"
                ].astype(np.uint8)
                if amg_path.exists()
                else None
            )
            gt_cache[key] = annos
        if source == 0:
            mask = p1_full_cache[key][
                pos, int(prediction["top_node_id"][row])
            ]
        elif source == 1:
            record = int(prediction["top_record_idx"][row])
            mask = unpack96(sam3_cache[key][record][None])[0]
        elif source == 2:
            record = int(prediction["top_record_idx"][row])
            mask = unpack96(amg_cache[key][record][None])[0]
        else:
            continue
        gt = np.zeros((96, 96), dtype=bool)
        for anno_id in gt_cache[key]:
            sequence = mask_dict.get(str(anno_id))
            if (
                not isinstance(sequence, list)
                or pos >= len(sequence)
                or sequence[pos] is None
            ):
                continue
            decoded = coco_mask.decode(sequence[pos])
            gt |= (
                cv2.resize(
                    np.asarray(decoded, dtype=np.uint8),
                    (96, 96),
                    interpolation=cv2.INTER_NEAREST,
                )
                > 0
            )
        candidate_jf[row] = float(
            score_masks_fast(gt, mask[None])[2][0]
        )
    margin = prediction["margin"].astype(np.float64)
    prediction_p1 = prediction["p1_jf"].astype(np.float64)
    rows_task = prediction["task"].astype(np.int64)
    rows_pos = prediction["position"].astype(np.int64)
    thresholds = [
        float(value)
        for value in np.unique(
            np.concatenate(
                [
                    np.arange(-1.0, 6.01, 0.5),
                    np.quantile(
                        margin[np.isfinite(margin[:])],
                        [
                            0.80,
                            0.85,
                            0.90,
                            0.92,
                            0.94,
                            0.95,
                            0.96,
                            0.97,
                            0.98,
                            0.99,
                        ],
                    ),
                ]
            )
        )
    ]
    curve = []
    for threshold in thresholds:
        per_task_delta = {
            task: [] for task in task_indices
        }
        selected = (
            (margin > threshold)
            & np.isfinite(candidate_jf)
        )
        for row in np.flatnonzero(selected):
            delta = candidate_jf[row] - prediction_p1[row]
            per_task_delta[int(rows_task[row])].append(
                delta
            )
        delta_macro = float(
            np.mean(
                [
                    (
                        np.sum(per_task_delta[task])
                        / len(baseline[task])
                    )
                    for task in task_indices
                ]
            )
        )
        chosen_delta = (
            candidate_jf[selected] - prediction_p1[selected]
        )
        curve.append(
            {
                "threshold": float(threshold),
                "delta_jf": delta_macro,
                "switch_frames": int(selected.sum()),
                "switch_rate": float(
                    selected.sum() / len(selected)
                ),
                "wins_gt_0.5": int(
                    np.sum(chosen_delta > 0.5)
                ),
                "losses_lt_-0.5": int(
                    np.sum(chosen_delta < -0.5)
                ),
                "ties": int(
                    np.sum(np.abs(chosen_delta) <= 0.5)
                ),
                "source_counts": {
                    str(source): int(
                        np.sum(
                            prediction["top_source"][
                                selected
                            ]
                            == source
                        )
                    )
                    for source in (0, 1, 2)
                },
            }
        )
    curve_by_source = {}
    for source in (0, 1, 2):
        source_curve = []
        for threshold in thresholds:
            selected = (
                (margin > threshold)
                & np.isfinite(candidate_jf)
                & (prediction["top_source"] == source)
            )
            per_task_delta = {
                task: [] for task in task_indices
            }
            for row in np.flatnonzero(selected):
                per_task_delta[int(rows_task[row])].append(
                    candidate_jf[row] - prediction_p1[row]
                )
            delta_macro = float(
                np.mean(
                    [
                        np.sum(per_task_delta[task])
                        / len(baseline[task])
                        for task in task_indices
                    ]
                )
            )
            chosen_delta = (
                candidate_jf[selected] - prediction_p1[selected]
            )
            source_curve.append(
                {
                    "threshold": float(threshold),
                    "delta_jf": delta_macro,
                    "switch_frames": int(selected.sum()),
                    "wins_gt_0.5": int(
                        np.sum(chosen_delta > 0.5)
                    ),
                    "losses_lt_-0.5": int(
                        np.sum(chosen_delta < -0.5)
                    ),
                }
            )
        curve_by_source[str(source)] = source_curve
    best = max(curve, key=lambda row: row["delta_jf"])
    report = {
        "held_fold": args.held_fold,
        "baseline_p1_task_macro_jf": task_macro_base,
        "prediction_frames": len(candidate_jf),
        "scored_candidates": int(
            np.isfinite(candidate_jf).sum()
        ),
        "best_threshold": best,
        "curve": curve,
        "curve_by_source": curve_by_source,
    }
    if args.scored_output is not None:
        args.scored_output.parent.mkdir(
            parents=True, exist_ok=True
        )
        np.savez_compressed(
            args.scored_output,
            candidate_jf=candidate_jf,
            margin=margin,
            p1_jf=prediction_p1,
            task=rows_task,
            position=rows_pos,
            top_source=prediction["top_source"],
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
