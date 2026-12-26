#!/usr/bin/env python3
"""Select one global uncertainty penalty and threshold on training-domain OOF."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from calibrate_uncertainty_policy_v1 import (
    _choices,
    _domain_deltas,
    _eligible_prediction,
    _relative,
)


def _task_delta(
    selected: np.ndarray,
    jf: np.ndarray,
    task: np.ndarray,
) -> float:
    return float(
        np.mean(
            [
                selected[task == value].mean()
                - jf[task == value, 0].mean()
                for value in np.unique(task)
            ]
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--fold-scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--valid-dataset", type=Path, required=True)
    parser.add_argument("--valid-fold-scores", type=Path, required=True)
    parser.add_argument("--valid-old-p1", type=Path, required=True)
    parser.add_argument("--lambda-override", type=float, default=None)
    parser.add_argument("--threshold-override", type=float, default=None)
    args = parser.parse_args()
    with np.load(args.dataset, allow_pickle=True) as z:
        data = {key: z[key] for key in z.files}
    with np.load(args.fold_scores, allow_pickle=True) as z:
        rows = z["rows"].astype(np.int64)
        fold_scores = z["fold_scores"].astype(np.float32)
    jf = data["branch_jf"].astype(np.float32)[rows]
    frame_task = data["frame_task"].astype(np.int64)[rows]
    frame_domain = data["task_domain"][data["frame_task"]][rows]
    frame_fold = data["task_fold"][data["frame_task"]][rows]
    lambda_grid = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
    threshold_grid = np.linspace(-0.25, 1.5, 71)
    candidates = []
    for lam in lambda_grid:
        _, adjusted = _eligible_prediction(
            fold_scores, frame_fold, lam
        )
        for threshold in threshold_grid:
            choice = _choices(adjusted, float(threshold))
            selected = jf[np.arange(len(jf)), choice]
            domain_delta = _domain_deltas(
                choice, jf, frame_task, frame_domain
            )
            fold_delta = {
                str(fold): _task_delta(
                    selected[frame_fold == fold],
                    jf[frame_fold == fold],
                    frame_task[frame_fold == fold],
                )
                for fold in range(5)
            }
            key = (
                min(domain_delta.values()),
                min(fold_delta.values()),
                float(np.mean(list(domain_delta.values()))),
                -float(threshold),
            )
            candidates.append(
                {
                    "key": key,
                    "lambda": float(lam),
                    "threshold": float(threshold),
                    "domain_delta": domain_delta,
                    "fold_delta": fold_delta,
                    "trigger_rate": float(np.mean(choice != 0)),
                }
            )
    candidates.sort(key=lambda item: item["key"], reverse=True)
    if (
        args.lambda_override is not None
        and args.threshold_override is not None
    ):
        best = {
            "lambda": float(args.lambda_override),
            "threshold": float(args.threshold_override),
            "domain_delta": {},
            "fold_delta": {},
            "trigger_rate": float("nan"),
        }
    else:
        best = candidates[0]

    with np.load(args.valid_dataset, allow_pickle=True) as z:
        valid = {key: z[key] for key in z.files}
    with np.load(args.valid_fold_scores, allow_pickle=True) as z:
        valid_rows = z["rows"].astype(np.int64)
        valid_fold = z["fold_scores"].astype(np.float32)
    with np.load(args.valid_old_p1, allow_pickle=True) as z:
        old_rows = z["rows"].astype(np.int64)
        old_lookup = {
            int(row): index for index, row in enumerate(old_rows.tolist())
        }
        old_idx = np.asarray([old_lookup[int(row)] for row in valid_rows])
        old_jf = z["p1_jf"].astype(np.float32)[old_idx]
        old_raw = z["raw_code"].astype(np.int16)[old_idx]
    mean_relative = _relative(valid_fold).mean(axis=0)
    std_relative = _relative(valid_fold).std(axis=0)
    adjusted = mean_relative - best["lambda"] * std_relative
    choice = _choices(adjusted, best["threshold"])
    valid_jf = valid["branch_jf"].astype(np.float32)[valid_rows]
    direct = valid_jf[np.arange(len(valid_jf)), choice]
    additive = np.where(old_raw != 0, old_jf, direct)
    valid_task = valid["frame_task"].astype(np.int64)[valid_rows]

    def macro(values: np.ndarray) -> float:
        return float(
            np.mean(
                [
                    values[valid_task == task].mean()
                    for task in np.unique(valid_task)
                ]
            )
        )

    valid_result = {
        "old_p1_macro_jf": macro(old_jf),
        "direct_macro_jf": macro(direct),
        "additive_macro_jf": macro(additive),
        "additive_delta_vs_old_p1": macro(additive) - macro(old_jf),
        "new_action_frames_on_base": int(
            np.sum((old_raw == 0) & (choice != 0))
        ),
    }
    adjusted_scores = np.zeros((len(valid_rows), 4), dtype=np.float32)
    adjusted_scores[:, 1:] = adjusted.astype(np.float32)
    np.savez_compressed(
        args.out.with_suffix(".npz"),
        rows=valid_rows,
        scores=adjusted_scores,
        choice=choice.astype(np.int16),
    )
    result = {
        "best": {
            key: value
            for key, value in best.items()
            if key != "key"
        },
        "top10": [
            {
                key: value
                for key, value in item.items()
                if key != "key"
            }
            for item in candidates[:10]
        ],
        "valid793_frozen": valid_result,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
