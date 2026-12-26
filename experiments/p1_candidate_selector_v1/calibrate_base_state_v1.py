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


def _log_sigmoid(values: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, -values)


def _eligible_presence(
    fold_presence: np.ndarray,
    row_fold: np.ndarray,
) -> np.ndarray:
    out = np.zeros(len(row_fold), dtype=np.float32)
    for fold in range(5):
        mask = row_fold == fold
        if not mask.any():
            continue
        eligible = [fold, (fold - 1) % 5]
        out[mask] = fold_presence[eligible][:, mask].mean(axis=0)
    return out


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
    parser.add_argument("--valid-dataset", type=Path, default=None)
    parser.add_argument("--valid-fold-scores", type=Path, default=None)
    parser.add_argument("--valid-old-p1", type=Path, default=None)
    parser.add_argument("--target-dataset", type=Path, default=None)
    parser.add_argument("--target-fold-scores", type=Path, default=None)
    parser.add_argument("--target-domain", type=str, default=None)
    parser.add_argument(
        "--include-train-domain",
        action="append",
        default=None,
        help="Restrict threshold calibration to these training domains.",
    )
    parser.add_argument(
        "--empty-only",
        action="store_true",
        help="Keep non-empty Base unchanged and calibrate only Base-empty.",
    )
    parser.add_argument(
        "--train-old-p1",
        type=Path,
        default=None,
        help=(
            "Source old-P1 cache. When set, calibration only scores frames "
            "where old P1 selected Base."
        ),
    )
    parser.add_argument(
        "--selection-mode",
        choices=("max-min", "constrained-mean"),
        default="max-min",
    )
    parser.add_argument("--min-fold-delta", type=float, default=-0.05)
    parser.add_argument("--use-presence", action="store_true")
    args = parser.parse_args()
    with np.load(args.dataset, allow_pickle=True) as z:
        data = {key: z[key] for key in z.files}
    with np.load(args.fold_scores, allow_pickle=True) as z:
        rows = z["rows"].astype(np.int64)
        fold_scores = z["fold_scores"].astype(np.float32)
        fold_presence = (
            z["fold_presence"].astype(np.float32)
            if args.use_presence and "fold_presence" in z.files
            else None
        )
    jf = data["branch_jf"].astype(np.float32)[rows]
    frame_task = data["frame_task"].astype(np.int64)[rows]
    frame_domain = data["task_domain"][data["frame_task"]][rows]
    frame_fold = data["task_fold"][data["frame_task"]][rows]
    base_empty = data["static"].astype(np.float32)[rows, 0, 0] < 0.5
    train_eligible = base_empty.copy()
    if args.train_old_p1 is not None:
        with np.load(args.train_old_p1, allow_pickle=True) as old:
            old_raw = old["raw_code"].astype(np.int16)
        source_mask = frame_domain == "mevis_train529"
        if not source_mask.any():
            raise RuntimeError("source domain missing from calibration rows")
        source_rows = rows[source_mask]
        if source_rows.max() >= len(old_raw):
            raise RuntimeError("source rows do not align with old-P1 cache")
        old_base = np.ones(len(rows), dtype=bool)
        old_base[source_mask] = old_raw[source_rows] == 0
        train_eligible &= old_base
    calibration_rows = np.arange(len(rows), dtype=np.int64)
    if args.include_train_domain:
        calibration_rows = np.flatnonzero(
            np.isin(
                frame_domain,
                np.asarray(args.include_train_domain, dtype=str),
            )
        )
    if len(calibration_rows) == 0:
        raise RuntimeError("no calibration rows after domain filter")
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
    presence_betas = (
        (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)
        if fold_presence is not None
        else (0.0,)
    )
    best = None
    for lam in lambda_grid:
        _, adjusted = _eligible_prediction(
            fold_scores, frame_fold, lam
        )
        presence_adjusted = (
            _log_sigmoid(
                _eligible_presence(fold_presence, frame_fold)
            )
            if fold_presence is not None
            else np.zeros(len(rows), dtype=np.float32)
        )
        for beta in presence_betas:
            candidate_scores = adjusted + beta * presence_adjusted[:, None]
            adjusted_c = candidate_scores[calibration_rows]
            jf_c = jf[calibration_rows]
            task_c = frame_task[calibration_rows]
            empty_c = train_eligible[calibration_rows]
            domain_c = frame_domain[calibration_rows]
            fold_c = frame_fold[calibration_rows]
            c_empty = _task_contributions(
                adjusted_c, jf_c, task_c, empty_c, thresholds
            )
            if args.empty_only:
                task_indices = np.unique(task_c)
                task_domain_c = np.asarray(
                    [
                        str(domain_c[np.flatnonzero(task_c == task)[0]])
                        for task in task_indices
                    ]
                )
                task_fold_c = np.asarray(
                    [
                        int(fold_c[np.flatnonzero(task_c == task)[0]])
                        for task in task_indices
                    ]
                )
                domains_c = sorted(set(task_domain_c.tolist()))
                folds_c = sorted(set(task_fold_c.tolist()))
                for i in range(len(thresholds)):
                    task_delta = c_empty[:, i]
                    domain_delta = {
                        domain: float(
                            task_delta[task_domain_c == domain].mean()
                        )
                        for domain in domains_c
                    }
                    fold_delta = {
                        fold: float(
                            task_delta[task_fold_c == fold].mean()
                        )
                        for fold in folds_c
                    }
                    min_domain = min(domain_delta.values())
                    min_fold = min(fold_delta.values())
                    mean_domain = float(
                        np.mean(list(domain_delta.values()))
                    )
                    if args.selection_mode == "constrained-mean":
                        feasible = (
                            min_domain >= 0.0
                            and min_fold >= args.min_fold_delta
                        )
                        key = (
                            int(feasible),
                            mean_domain if feasible else min_domain,
                            min_domain,
                            min_fold,
                            -float(thresholds[i]),
                        )
                    else:
                        key = (
                            min_domain,
                            min_fold,
                            mean_domain,
                            -float(thresholds[i]),
                        )
                    if best is None or key > best[0]:
                        best = (
                            key,
                            {
                                "lambda": float(lam),
                                "presence_beta": float(beta),
                                "threshold_empty": float(
                                    thresholds[i]
                                ),
                                "threshold_nonempty": float("inf"),
                                "domain_delta": domain_delta,
                                "fold_delta": fold_delta,
                                "mean_delta": mean_domain,
                                "feasible": (
                                    bool(key[0])
                                    if args.selection_mode
                                    == "constrained-mean"
                                    else min_domain >= 0.0
                                    and min_fold >= args.min_fold_delta
                                ),
                            },
                        )
                continue
            c_nonempty = _task_contributions(
                adjusted_c, jf_c, task_c, ~empty_c, thresholds
            )
            task_indices = np.unique(task_c)
            task_domain_c = np.asarray(
                [
                    str(domain_c[np.flatnonzero(task_c == task)[0]])
                    for task in task_indices
                ]
            )
            task_fold_c = np.asarray(
                [
                    int(fold_c[np.flatnonzero(task_c == task)[0]])
                    for task in task_indices
                ]
            )
            domains_c = sorted(set(task_domain_c.tolist()))
            folds_c = sorted(set(task_fold_c.tolist()))
            for i in range(len(thresholds)):
                for j in range(len(thresholds)):
                    task_delta = c_empty[:, i] + c_nonempty[:, j]
                    domain_delta = {
                        domain: float(
                            task_delta[task_domain_c == domain].mean()
                        )
                        for domain in domains_c
                    }
                    fold_delta = {
                        fold: float(
                            task_delta[task_fold_c == fold].mean()
                        )
                        for fold in folds_c
                    }
                    min_domain = min(domain_delta.values())
                    min_fold = min(fold_delta.values())
                    mean_domain = float(
                        np.mean(list(domain_delta.values()))
                    )
                    if args.selection_mode == "constrained-mean":
                        feasible = (
                            min_domain >= 0.0
                            and min_fold >= args.min_fold_delta
                        )
                        key = (
                            int(feasible),
                            mean_domain if feasible else min_domain,
                            min_domain,
                            min_fold,
                            -float(thresholds[i]),
                            -float(thresholds[j]),
                        )
                    else:
                        key = (
                            min_domain,
                            min_fold,
                            mean_domain,
                        )
                    if best is None or key > best[0]:
                        best = (
                            key,
                            {
                                "lambda": float(lam),
                                "presence_beta": float(beta),
                                "threshold_empty": float(
                                    thresholds[i]
                                ),
                                "threshold_nonempty": float(
                                    thresholds[j]
                                ),
                                "domain_delta": domain_delta,
                                "fold_delta": fold_delta,
                                "mean_delta": mean_domain,
                                "feasible": (
                                    bool(key[0])
                                    if args.selection_mode
                                    == "constrained-mean"
                                    else min_domain >= 0.0
                                    and min_fold >= args.min_fold_delta
                                ),
                            },
                        )
    selected = best[1]

    result = {
        "selected": selected,
    }
    valid_paths = (
        args.valid_dataset,
        args.valid_fold_scores,
        args.valid_old_p1,
    )
    if any(path is not None for path in valid_paths):
        if any(path is None for path in valid_paths):
            raise RuntimeError("all three valid793 inputs are required")
        with np.load(args.valid_dataset, allow_pickle=True) as z:
            valid = {key: z[key] for key in z.files}
        with np.load(args.valid_fold_scores, allow_pickle=True) as z:
            valid_rows = z["rows"].astype(np.int64)
            valid_fold = z["fold_scores"].astype(np.float32)
            valid_presence = (
                z["fold_presence"].astype(np.float32)
                if args.use_presence and "fold_presence" in z.files
                else None
            )
        with np.load(args.valid_old_p1, allow_pickle=True) as z:
            old_rows = z["rows"].astype(np.int64)
            old_lookup = {
                int(row): index
                for index, row in enumerate(old_rows.tolist())
            }
            old_idx = np.asarray(
                [old_lookup[int(row)] for row in valid_rows]
            )
            old_jf = z["p1_jf"].astype(np.float32)[old_idx]
            old_raw = z["raw_code"].astype(np.int16)[old_idx]
        mean_relative = _relative(valid_fold).mean(axis=0)
        std_relative = _relative(valid_fold).std(axis=0)
        adjusted = mean_relative - selected["lambda"] * std_relative
        if valid_presence is not None:
            adjusted = adjusted + (
                selected.get("presence_beta", 0.0)
                * _log_sigmoid(valid_presence.mean(axis=0))[:, None]
            )
        valid_base_empty = valid["static"].astype(np.float32)[
            valid_rows, 0, 0
        ] < 0.5
        threshold = np.full(
            len(valid_rows),
            float(selected["threshold_empty"]),
            dtype=np.float32,
        )
        if not args.empty_only:
            threshold = np.where(
                valid_base_empty,
                selected["threshold_empty"],
                selected["threshold_nonempty"],
            )
        effective = adjusted - threshold[:, None]
        choice = np.where(
            effective.max(1) > 0.0, effective.argmax(1) + 1, 0
        )
        if args.empty_only:
            choice = np.where(valid_base_empty, choice, 0)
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

        result["valid793_frozen"] = {
            "old_p1_macro_jf": macro(old_jf),
            "direct_macro_jf": macro(direct),
            "additive_macro_jf": macro(additive),
            "additive_delta_vs_old_p1": macro(additive) - macro(old_jf),
            "new_action_frames_on_base": int(
                np.sum((old_raw == 0) & (choice != 0))
            ),
        }
        effective_scores = np.zeros(
            (len(valid_rows), 4), dtype=np.float32
        )
        effective_scores[:, 1:] = effective.astype(np.float32)
        np.savez_compressed(
            args.out.with_suffix(".npz"),
            rows=valid_rows,
            scores=effective_scores,
            choice=choice.astype(np.int16),
        )
    if args.target_dataset is not None:
        if args.target_fold_scores is None:
            raise RuntimeError("target evaluation requires fold scores")
        with np.load(args.target_dataset, allow_pickle=True) as z:
            target = {key: z[key] for key in z.files}
        with np.load(args.target_fold_scores, allow_pickle=True) as z:
            target_rows = z["rows"].astype(np.int64)
            target_fold = z["fold_scores"].astype(np.float32)
            target_presence = (
                z["fold_presence"].astype(np.float32)
                if args.use_presence and "fold_presence" in z.files
                else None
            )
        target_rel = _relative(target_fold)
        target_adjusted = target_rel.mean(0) - (
            selected["lambda"] * target_rel.std(0)
        )
        if target_presence is not None:
            target_adjusted = target_adjusted + (
                selected.get("presence_beta", 0.0)
                * _log_sigmoid(
                    target_presence.mean(axis=0)
                )[:, None]
            )
        target_base_empty = target["static"].astype(np.float32)[
            target_rows, 0, 0
        ] < 0.5
        target_choice = np.where(
            target_base_empty
            & (
                target_adjusted.max(1)
                > selected["threshold_empty"]
            ),
            target_adjusted.argmax(1) + 1,
            0,
        )
        target_jf = target["branch_jf"].astype(np.float32)[target_rows]
        target_selected = target_jf[
            np.arange(len(target_jf)), target_choice
        ]
        target_task = target["frame_task"].astype(np.int64)[target_rows]
        target_domain = target["task_domain"][
            target["frame_task"]
        ][target_rows]
        target_split = target["task_split"][
            target["frame_task"]
        ][target_rows]
        target_video = target["task_video"].astype(str)

        def target_metric(mask: np.ndarray) -> dict:
            task_ids = np.unique(target_task[mask])
            task_delta = {
                int(task): float(
                    target_selected[
                        mask & (target_task == task)
                    ].mean()
                    - target_jf[
                        mask & (target_task == task), 0
                    ].mean()
                )
                for task in task_ids
            }
            videos = sorted(
                set(target_video[task_ids].tolist())
            )
            worst_delta = float(np.mean(list(task_delta.values())))
            worst_video = None
            for video in videos:
                keep = [
                    value
                    for task, value in task_delta.items()
                    if str(target_video[task]) != video
                ]
                if keep and float(np.mean(keep)) < worst_delta:
                    worst_delta = float(np.mean(keep))
                    worst_video = video
            triggered = mask & (target_choice != 0)
            gain = (
                target_selected[triggered]
                - target_jf[triggered, 0]
            )
            return {
                "frames": int(mask.sum()),
                "tasks": int(len(task_ids)),
                "base_task_macro_jf": float(
                    np.mean(
                        [
                            target_jf[
                                mask & (target_task == task), 0
                            ].mean()
                            for task in task_ids
                        ]
                    )
                ),
                "policy_task_macro_jf": float(
                    np.mean(
                        [
                            target_selected[
                                mask & (target_task == task)
                            ].mean()
                            for task in task_ids
                        ]
                    )
                ),
                "delta_task_macro_jf": float(
                    np.mean(list(task_delta.values()))
                ),
                "trigger_rate": float(triggered.sum() / mask.sum()),
                "wins_gt_0_5": int(np.sum(gain > 0.5)),
                "losses_lt_minus_0_5": int(np.sum(gain < -0.5)),
                "worst_leave_one_video_out_delta": worst_delta,
                "worst_video": worst_video,
            }

        domain_mask = np.ones(len(target_rows), dtype=bool)
        if args.target_domain is not None:
            domain_mask &= target_domain == args.target_domain
        target_result = {
            "overall": target_metric(domain_mask),
            "by_split": {},
        }
        for split in sorted(
            set(target_split[domain_mask].tolist())
        ):
            split_mask = domain_mask & (target_split == split)
            if split_mask.any():
                target_result["by_split"][split] = target_metric(
                    split_mask
                )
        result["target_frozen"] = target_result
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
