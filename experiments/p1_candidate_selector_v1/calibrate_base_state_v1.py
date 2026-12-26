#!/usr/bin/env python3
"""Select uncertainty penalty and Base-state thresholds on training OOF."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from calibrate_uncertainty_policy_v1 import (
    _eligible_prediction,
    _relative,
)


def _task_contributions(
    adjusted: np.ndarray,
    jf: np.ndarray,
    frame_task: np.ndarray,
    state_mask: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    tasks = np.unique(frame_task)
    task_index = np.searchsorted(tasks, frame_task)
    counts = np.bincount(task_index, minlength=len(tasks)).astype(
        np.float64
    )
    base_mean = (
        np.bincount(
            task_index,
            weights=jf[:, 0].astype(np.float64),
            minlength=len(tasks),
        )
        / np.maximum(counts, 1.0)
    )
    out = np.zeros((len(tasks), len(thresholds)), dtype=np.float64)
    best = adjusted.argmax(1)
    top = adjusted[np.arange(len(adjusted)), best]
    for t_index, threshold in enumerate(thresholds):
        chosen = np.where(
            state_mask & (top > threshold), best + 1, 0
        )
        selected = jf[np.arange(len(jf)), chosen]
        selected_mean = (
            np.bincount(
                task_index,
                weights=selected.astype(np.float64),
                minlength=len(tasks),
            )
            / np.maximum(counts, 1.0)
        )
        out[:, t_index] = selected_mean - base_mean
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--fold-scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--valid-dataset", type=Path, required=True)
    parser.add_argument("--valid-fold-scores", type=Path, required=True)
    parser.add_argument("--valid-old-p1", type=Path, required=True)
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
    base_empty = data["static"].astype(np.float32)[rows, 0, 0] < 0.5
    tasks = np.unique(frame_task)
    task_domain = []
    task_fold = []
    for task in tasks:
        index = np.flatnonzero(frame_task == task)[0]
        task_domain.append(str(frame_domain[index]))
        task_fold.append(int(frame_fold[index]))
    task_domain = np.asarray(task_domain)
    task_fold = np.asarray(task_fold)
    domains = sorted(set(task_domain.tolist()))
    folds = sorted(set(task_fold.tolist()))
    thresholds = np.linspace(0.0, 1.5, 61)
    lambda_grid = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
    best = None
    for lam in lambda_grid:
        _, adjusted = _eligible_prediction(
            fold_scores, frame_fold, lam
        )
        c_empty = _task_contributions(
            adjusted, jf, frame_task, base_empty, thresholds
        )
        c_nonempty = _task_contributions(
            adjusted, jf, frame_task, ~base_empty, thresholds
        )
        for i in range(len(thresholds)):
            for j in range(len(thresholds)):
                task_delta = c_empty[:, i] + c_nonempty[:, j]
                domain_delta = {
                    domain: float(
                        task_delta[task_domain == domain].mean()
                    )
                    for domain in domains
                }
                fold_delta = {
                    fold: float(task_delta[task_fold == fold].mean())
                    for fold in folds
                }
                key = (
                    min(domain_delta.values()),
                    min(fold_delta.values()),
                    float(np.mean(list(domain_delta.values()))),
                )
                if best is None or key > best[0]:
                    best = (
                        key,
                        {
                            "lambda": float(lam),
                            "threshold_empty": float(thresholds[i]),
                            "threshold_nonempty": float(
                                thresholds[j]
                            ),
                            "domain_delta": domain_delta,
                            "fold_delta": fold_delta,
                            "mean_delta": key[2],
                        },
                    )
    selected = best[1]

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
    adjusted = mean_relative - selected["lambda"] * std_relative
    valid_base_empty = valid["static"].astype(np.float32)[
        valid_rows, 0, 0
    ] < 0.5
    threshold = np.where(
        valid_base_empty,
        selected["threshold_empty"],
        selected["threshold_nonempty"],
    )
    effective = adjusted - threshold[:, None]
    choice = np.where(
        effective.max(1) > 0.0, effective.argmax(1) + 1, 0
    )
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
    effective_scores = np.zeros((len(valid_rows), 4), dtype=np.float32)
    effective_scores[:, 1:] = effective.astype(np.float32)
    np.savez_compressed(
        args.out.with_suffix(".npz"),
        rows=valid_rows,
        scores=effective_scores,
        choice=choice.astype(np.int16),
    )
    result = {
        "selected": selected,
        "valid793_frozen": valid_result,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
