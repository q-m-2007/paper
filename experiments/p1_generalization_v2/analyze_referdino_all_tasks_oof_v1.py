#!/usr/bin/env python3
"""Pre-registered OOF gate for ReferDINO Base-to-Fresh activation."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def _fresh_stats(
    rows: list[dict],
    mode: str,
    threshold: float,
    denominator_rows: int,
) -> dict:
    fireable = [
        row
        for row in rows
        if all(code == 0 for code in row["current_codes"])
        and int(row["packed_ref_branch"]) == 1
    ]
    selected = [
        row
        for row in fireable
        if mode == "top1" or float(row[mode]) >= threshold
    ]
    task_contrib = defaultdict(float)
    for row in selected:
        task_contrib[int(row["task"])] += float(row["delta"]) / max(
            int(row["task_frames"]), 1
        )
    deltas = np.asarray([row["delta"] for row in selected], dtype=np.float64)
    return {
        "mode": mode,
        "threshold": float(threshold),
        "eligible_rows": denominator_rows,
        "fireable_rows": len(fireable),
        "triggered": len(selected),
        "trigger_rate": (
            float(len(selected) / denominator_rows)
            if denominator_rows
            else 0.0
        ),
        "macro": float(sum(task_contrib.values()) / 529.0),
        "wins_gt_0_5": int(np.sum(deltas > 0.5)),
        "losses_lt_minus_0_5": int(np.sum(deltas < -0.5)),
        "mean_delta": float(deltas.mean()) if len(deltas) else 0.0,
    }


def _fold_macros(rows: list[dict], mode: str, threshold: float) -> dict[int, float]:
    output = {}
    for fold in range(5):
        subset = [
            row
            for row in rows
            if row["split"] == "train" and int(row["fold"]) == fold
        ]
        output[fold] = _fresh_stats(
            subset, mode, threshold, len(subset)
        )["macro"]
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.replay.read_text())
    rows = report["rows"]
    train = [row for row in rows if row["split"] == "train"]
    val = [row for row in rows if row["split"] == "val"]
    test = [row for row in rows if row["split"] == "test"]

    thresholds = np.round(np.arange(0.0, 0.91, 0.05), 4)
    candidates = []
    for mode in ("branch_margin", "query_margin"):
        for threshold in thresholds:
            stats = _fresh_stats(train, mode, float(threshold), len(train))
            folds = _fold_macros(rows, mode, float(threshold))
            active_folds = [
                value
                for fold, value in folds.items()
                if _fresh_stats(
                    [
                        row
                        for row in rows
                        if row["split"] == "train"
                        and int(row["fold"]) == fold
                    ],
                    mode,
                    float(threshold),
                    len(
                        [
                            row
                            for row in rows
                            if row["split"] == "train"
                            and int(row["fold"]) == fold
                        ]
                    ),
                )["triggered"]
                > 0
            ]
            candidates.append(
                {
                    **stats,
                    "train_fold_macro": {
                        str(fold): value for fold, value in folds.items()
                    },
                    "active_fold_worst_macro": (
                        min(active_folds) if active_folds else None
                    ),
                    "active_fold_positive": (
                        all(value > 0 for value in active_folds)
                        if active_folds
                        else False
                    ),
                }
            )

    # Frozen acceptance constraints, chosen before inspecting all-window J&F.
    viable = [
        item
        for item in candidates
        if item["triggered"] >= 10
        and item["trigger_rate"] <= 0.20
        and item["active_fold_positive"]
        and item["macro"] > 0
    ]
    selected = (
        max(
            viable,
            key=lambda item: (
                item["macro"],
                item["active_fold_worst_macro"] or -1e9,
                item["triggered"],
            ),
        )
        if viable
        else None
    )
    result = {
        "protocol": {
            "selection_split": "train only",
            "acceptance_constraints": {
                "triggered_min": 10,
                "trigger_rate_max": 0.20,
                "all_active_train_folds_positive": True,
                "train_macro_gt": 0.0,
            },
            "validation_policy": "one-shot after freezing threshold",
        },
        "all_top1_control": _fresh_stats(rows, "top1", 0.0, len(rows)),
        "train_top1_control": _fresh_stats(train, "top1", 0.0, len(train)),
        "val_top1_control": _fresh_stats(val, "top1", 0.0, len(val)),
        "test_top1_control": _fresh_stats(test, "top1", 0.0, len(test)),
        "candidates": candidates,
        "selected": selected,
    }
    if selected is not None:
        mode = selected["mode"]
        threshold = selected["threshold"]
        result["frozen_eval"] = {
            "train": _fresh_stats(train, mode, threshold, len(train)),
            "val": _fresh_stats(val, mode, threshold, len(val)),
            "test": _fresh_stats(test, mode, threshold, len(test)),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    compact = {
        key: result[key]
        for key in (
            "all_top1_control",
            "train_top1_control",
            "val_top1_control",
            "test_top1_control",
            "selected",
            "frozen_eval",
        )
        if key in result
    }
    print(json.dumps(compact, indent=2), flush=True)


if __name__ == "__main__":
    main()
