#!/usr/bin/env python3
"""Nested uncertainty calibration for the setwise ranker on training domains."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from audit_setwise_oof_v1 import _lovo, _metrics


def _relative(scores: np.ndarray) -> np.ndarray:
    return scores[..., 1:] - scores[..., 0:1]


def _eligible_prediction(
    fold_scores: np.ndarray,
    row_fold: np.ndarray,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Use the two fold models that never saw each row's fold."""
    n = len(row_fold)
    relative = _relative(fold_scores)
    means = np.zeros((n, 4), dtype=np.float32)
    adjusted = np.zeros((n, 3), dtype=np.float32)
    for fold in range(5):
        mask = row_fold == fold
        if not mask.any():
            continue
        eligible = [fold, (fold - 1) % 5]
        selected = fold_scores[eligible][:, mask]
        mean_scores = selected.mean(axis=0)
        rel = _relative(selected)
        mean_relative = rel.mean(axis=0)
        std_relative = rel.std(axis=0)
        means[mask] = mean_scores
        adjusted[mask] = mean_relative - lam * std_relative
    return means, adjusted


def _choices(adjusted: np.ndarray, threshold: float) -> np.ndarray:
    best = adjusted.argmax(1)
    top = adjusted[np.arange(len(adjusted)), best]
    return np.where(top > threshold, best + 1, 0)


def _domain_deltas(
    choices: np.ndarray,
    jf: np.ndarray,
    frame_task: np.ndarray,
    domain: np.ndarray,
) -> dict[str, float]:
    out = {}
    selected = jf[np.arange(len(jf)), choices]
    for name in sorted(set(domain.tolist())):
        mask = domain == name
        task_ids = np.unique(frame_task[mask])
        deltas = []
        for task in task_ids:
            current = mask & (frame_task == task)
            deltas.append(
                float(selected[current].mean() - jf[current, 0].mean())
            )
        out[name] = float(np.mean(deltas)) if deltas else 0.0
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--fold-scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--valid-dataset", type=Path, default=None)
    parser.add_argument("--valid-fold-scores", type=Path, default=None)
    parser.add_argument("--valid-old-p1", type=Path, default=None)
    args = parser.parse_args()
    with np.load(args.dataset, allow_pickle=True) as z:
        data = {key: z[key] for key in z.files}
    with np.load(args.fold_scores, allow_pickle=True) as z:
        rows = z["rows"].astype(np.int64)
        fold_scores = z["fold_scores"].astype(np.float32)
    jf = data["branch_jf"].astype(np.float32)[rows]
    frame_task = data["frame_task"].astype(np.int64)[rows]
    frame_pos = data["frame_pos"].astype(np.int64)[rows]
    frame_domain = data["task_domain"][data["frame_task"]][rows]
    frame_fold = data["task_fold"][data["frame_task"]][rows]
    task_video = data["task_video"].astype(str)

    lambda_grid = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
    threshold_grid = np.r_[
        np.linspace(-0.5, 1.5, 81),
        np.inf,
    ]
    selections = []
    for held_fold in range(5):
        inner_fold = (held_fold + 1) % 5
        inner_mask = frame_fold == inner_fold
        inner_rows = np.flatnonzero(inner_mask)
        best = None
        for lam in lambda_grid:
            _, adjusted_all = _eligible_prediction(
                fold_scores, frame_fold, lam
            )
            adjusted = adjusted_all[inner_rows]
            for threshold in threshold_grid:
                choices = _choices(adjusted, float(threshold))
                deltas = _domain_deltas(
                    choices,
                    jf[inner_rows],
                    frame_task[inner_rows],
                    frame_domain[inner_rows],
                )
                min_delta = min(deltas.values())
                mean_delta = float(np.mean(list(deltas.values())))
                key = (min_delta, mean_delta, -float(threshold))
                if best is None or key > best[0]:
                    best = (
                        key,
                        {
                            "lambda": float(lam),
                            "threshold": float(threshold),
                            "inner_domain_deltas": deltas,
                            "inner_min_delta": min_delta,
                            "inner_mean_delta": mean_delta,
                        },
                    )
        selections.append(
            {"held_fold": held_fold, **best[1]}
        )

    oof_choice = np.zeros(len(rows), dtype=np.int16)
    oof_scores = np.zeros((len(rows), 4), dtype=np.float32)
    oof_fold_reports = []
    for item in selections:
        held_fold = int(item["held_fold"])
        _, adjusted_all = _eligible_prediction(
            fold_scores, frame_fold, float(item["lambda"])
        )
        held_mask = frame_fold == held_fold
        oof_choice[held_mask] = _choices(
            adjusted_all[held_mask], float(item["threshold"])
        )
        means, _ = _eligible_prediction(
            fold_scores, frame_fold, 0.0
        )
        oof_scores[held_mask] = means[held_mask]
        fold_selected = jf[held_mask][
            np.arange(int(held_mask.sum())),
            oof_choice[held_mask],
        ]
        fold_domain = frame_domain[held_mask]
        fold_task = frame_task[held_mask]
        fold_by_domain = {}
        for domain in sorted(set(fold_domain.tolist())):
            domain_mask = fold_domain == domain
            task_ids = np.unique(fold_task[domain_mask])
            fold_by_domain[domain] = float(
                np.mean(
                    [
                        fold_selected[
                            domain_mask & (fold_task == task)
                        ].mean()
                        - jf[held_mask][
                            domain_mask & (fold_task == task), 0
                        ].mean()
                        for task in task_ids
                    ]
                )
            )
        oof_fold_reports.append(
            {
                "held_fold": held_fold,
                "by_domain_delta": fold_by_domain,
                "trigger_rate": float(
                    np.mean(oof_choice[held_mask] != 0)
                ),
            }
        )
    selected_jf = jf[np.arange(len(jf)), oof_choice]
    overall = {
        "base_task_macro_jf": _metrics(
            oof_scores, jf, frame_task, np.inf
        )["base_task_macro_jf"],
        "policy_task_macro_jf": float(
            np.mean(
                [
                    selected_jf[frame_task == task].mean()
                    for task in np.unique(frame_task)
                ]
            )
        ),
        "delta_task_macro_jf": float(
            np.mean(
                [
                    selected_jf[frame_task == task].mean()
                    - jf[frame_task == task, 0].mean()
                    for task in np.unique(frame_task)
                ]
            )
        ),
        "trigger_rate": float(np.mean(oof_choice != 0)),
        "wins_gt_0_5": int(
            np.sum(
                selected_jf[oof_choice != 0]
                - jf[oof_choice != 0, 0]
                > 0.5
            )
        ),
        "losses_lt_minus_0_5": int(
            np.sum(
                selected_jf[oof_choice != 0]
                - jf[oof_choice != 0, 0]
                < -0.5
            )
        ),
    }
    task_delta = {}
    for task in np.unique(frame_task):
        mask = frame_task == task
        task_delta[int(task)] = float(
            selected_jf[mask].mean() - jf[mask, 0].mean()
        )
    videos = sorted(set(task_video[np.unique(frame_task)].tolist()))
    video_delta = {}
    for video in videos:
        values = [
            value
            for task, value in task_delta.items()
            if str(task_video[task]) == video
        ]
        video_delta[video] = float(np.mean(values))
    worst_video = min(video_delta, key=video_delta.get)
    overall["worst_leave_one_video_out_delta"] = float(
        np.mean(
            [
                value
                for task, value in task_delta.items()
                if str(task_video[task]) != worst_video
            ]
        )
    )
    overall["worst_video"] = worst_video
    domain_delta = _domain_deltas(
        oof_choice, jf, frame_task, frame_domain
    )
    by_domain = {}
    for domain in sorted(set(frame_domain.tolist())):
        mask = frame_domain == domain
        by_domain[domain] = {
            "delta_task_macro_jf": domain_delta[domain],
            "trigger_rate": float(np.mean(oof_choice[mask] != 0)),
        }

    result = {
        "version": "p1_candidate_selector_v1_uncertainty_calibration",
        "lambda_grid": list(lambda_grid),
        "selections": selections,
        "median_lambda": float(np.median([x["lambda"] for x in selections])),
        "median_threshold": float(
            np.median([x["threshold"] for x in selections])
        ),
        "oof": overall,
        "oof_by_domain": by_domain,
        "oof_folds": oof_fold_reports,
    }
    if args.valid_dataset is not None:
        if (
            args.valid_fold_scores is None
            or args.valid_old_p1 is None
        ):
            raise RuntimeError("valid793 evaluation requires fold scores and old P1")
        with np.load(args.valid_dataset, allow_pickle=True) as z:
            valid = {key: z[key] for key in z.files}
        with np.load(args.valid_fold_scores, allow_pickle=True) as z:
            valid_rows = z["rows"].astype(np.int64)
            valid_fold = z["fold_scores"].astype(np.float32)
        with np.load(args.valid_old_p1, allow_pickle=True) as z:
            old_rows = z["rows"].astype(np.int64)
            old_lookup = {
                int(row): i for i, row in enumerate(old_rows.tolist())
            }
            old_idx = np.asarray(
                [old_lookup[int(row)] for row in valid_rows]
            )
            old_jf = z["p1_jf"].astype(np.float32)[old_idx]
            old_raw = z["raw_code"].astype(np.int16)[old_idx]
        lam = float(result["median_lambda"])
        threshold = float(result["median_threshold"])
        mean_relative = _relative(valid_fold).mean(axis=0)
        std_relative = _relative(valid_fold).std(axis=0)
        adjusted = mean_relative - lam * std_relative
        choice = _choices(adjusted, threshold)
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
            "lambda": lam,
            "threshold": threshold,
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
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
