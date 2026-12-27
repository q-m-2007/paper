#!/usr/bin/env python3
"""Calibrate one query-vs-P1 trajectory margin on fold1 and test fold0."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import train_cached_utility_head_v1 as metrics_util


def load_rows(directory: Path) -> dict[str, np.ndarray]:
    paths = sorted(directory.glob("shard_*.npz"))
    if not paths:
        raise RuntimeError(("no shards", directory))
    arrays = [np.load(path, allow_pickle=False) for path in paths]
    keys = [
        "local_tid",
        "global_tid",
        "pos",
        "clip_start",
        "p1_jf",
        "query_jf_all",
        "window_score",
        "gt_present",
        "gt_area",
    ]
    return {
        key: np.concatenate([array[key] for array in arrays], axis=0)
        for key in keys
    }


def group_windows(
    rows: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    groups: dict[tuple[int, int], list[int]] = {}
    for index in range(len(rows["pos"])):
        key = (
            int(rows["global_tid"][index]),
            int(rows["clip_start"][index]),
        )
        groups.setdefault(key, []).append(index)
    group_indices = []
    best_query = []
    margin = []
    for _, indices in sorted(groups.items()):
        idx = np.asarray(indices, dtype=np.int64)
        score = rows["window_score"][idx[0]].astype(np.float32)
        best = int(score[1:16].argmax())
        group_indices.append(idx)
        best_query.append(best + 1)
        margin.append(float(score[best + 1] - score[0]))
    return (
        np.asarray(best_query, dtype=np.int64),
        np.asarray(margin, dtype=np.float32),
        np.zeros(len(group_indices), dtype=np.int64),
        group_indices,
    )


def evaluate_threshold(
    rows: dict[str, np.ndarray],
    best_query: np.ndarray,
    margin: np.ndarray,
    group_indices: list[np.ndarray],
    threshold: float,
) -> dict:
    chosen = rows["p1_jf"].astype(np.float64).copy()
    selected_count = 0
    for g, indices in enumerate(group_indices):
        if margin[g] <= threshold:
            continue
        q = int(best_query[g])
        chosen[indices] = rows["query_jf_all"][
            indices, q - 1
        ].astype(np.float64)
        selected_count += len(indices)
    p1 = rows["p1_jf"].astype(np.float64)
    delta = chosen - p1
    weights = metrics_util.macro_weights(
        rows["global_tid"].astype(np.int64)
    )
    present = rows["gt_present"].astype(bool)
    area = rows["gt_area"].astype(np.float64)

    def slice_mean(mask: np.ndarray) -> float:
        return float(delta[mask].mean()) if mask.any() else 0.0

    slices = {
        "gt_present": slice_mean(present),
        "gt_absent": slice_mean(~present),
        "area_lt_1pct": slice_mean(
            present & (area < 0.01)
        ),
        "area_1_to_5pct": slice_mean(
            present & (area >= 0.01) & (area < 0.05)
        ),
        "area_ge_5pct": slice_mean(
            present & (area >= 0.05)
        ),
    }
    return {
        "threshold": float(threshold),
        "delta_jf": float((weights * delta).sum()),
        "switch_rate": float(
            selected_count / len(rows["pos"])
        ),
        "win_gt_0_5": int((delta > 0.5).sum()),
        "lose_lt_minus_0_5": int((delta < -0.5).sum()),
        "tie_le_0_5": int((np.abs(delta) <= 0.5).sum()),
        "worst_slice_delta": float(min(slices.values())),
        "slices": slices,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--calibration-shards", type=Path, required=True
    )
    parser.add_argument(
        "--test-shards", type=Path, required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cal_rows = load_rows(args.calibration_shards)
    test_rows = load_rows(args.test_shards)
    cal_best, cal_margin, _, cal_indices = group_windows(cal_rows)
    test_best, test_margin, _, test_indices = group_windows(test_rows)

    order = np.argsort(cal_margin)
    candidates = [float("inf")]
    for rate in np.linspace(0.0025, 0.20, 160):
        count = max(1, int(np.ceil(rate * len(cal_margin))))
        position = len(cal_margin) - count
        candidates.append(float(cal_margin[order[position]]))
    candidates = sorted(set(candidates))
    best = evaluate_threshold(
        cal_rows,
        cal_best,
        cal_margin,
        cal_indices,
        float("inf"),
    )
    curve = []
    for threshold in candidates:
        result = evaluate_threshold(
            cal_rows,
            cal_best,
            cal_margin,
            cal_indices,
            threshold,
        )
        if len(curve) < 40:
            curve.append(result)
        safe = (
            result["switch_rate"] <= 0.15
            and result["worst_slice_delta"] >= -0.02
        )
        if safe and result["delta_jf"] > best["delta_jf"]:
            best = result
    threshold = best["threshold"]
    test = evaluate_threshold(
        test_rows,
        test_best,
        test_margin,
        test_indices,
        threshold,
    )
    report = {
        "calibration": best,
        "test": test,
        "curve_sample": curve,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
