#!/usr/bin/env python3
"""Audit setwise ranker OOF at one frozen threshold, including LOVO stability."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def _metrics(
    scores: np.ndarray,
    jf: np.ndarray,
    frame_task: np.ndarray,
    threshold: float,
) -> dict:
    relative = scores[:, 1:] - scores[:, 0:1]
    best = relative.argmax(1)
    top = relative[np.arange(len(relative)), best]
    chosen = np.where(top > threshold, best + 1, 0)
    selected = jf[np.arange(len(jf)), chosen]
    task_ids = np.unique(frame_task)
    task_delta = []
    for task in task_ids:
        mask = frame_task == task
        task_delta.append(
            float(selected[mask].mean() - jf[mask, 0].mean())
        )
    triggered = chosen != 0
    gain = selected[triggered] - jf[triggered, 0]
    y, s = [], []
    for candidate in range(3):
        usable = np.abs(jf[:, candidate + 1] - jf[:, 0]) > 0.5
        y.append((jf[usable, candidate + 1] > jf[usable, 0]).astype(int))
        s.append(relative[usable, candidate])
    y_all = np.concatenate(y) if y else np.zeros(0, dtype=int)
    s_all = np.concatenate(s) if s else np.zeros(0)
    auroc = (
        float(roc_auc_score(y_all, s_all))
        if len(y_all) and np.unique(y_all).size == 2
        else float("nan")
    )
    return {
        "frames": int(len(jf)),
        "tasks": int(len(task_ids)),
        "base_task_macro_jf": float(
            np.mean([jf[frame_task == task, 0].mean() for task in task_ids])
        ),
        "policy_task_macro_jf": float(
            np.mean([selected[frame_task == task].mean() for task in task_ids])
        ),
        "delta_task_macro_jf": float(np.mean(task_delta)),
        "trigger_rate": float(triggered.mean()) if len(triggered) else 0.0,
        "triggered_mean_delta": float(gain.mean()) if len(gain) else 0.0,
        "wins_gt_0_5": int(np.sum(gain > 0.5)),
        "losses_lt_minus_0_5": int(np.sum(gain < -0.5)),
        "candidate_relative_auroc": auroc,
    }


def _lovo(
    scores: np.ndarray,
    jf: np.ndarray,
    frame_task: np.ndarray,
    task_video: np.ndarray,
    threshold: float,
) -> dict:
    relative = scores[:, 1:] - scores[:, 0:1]
    best = relative.argmax(1)
    top = relative[np.arange(len(relative)), best]
    chosen = np.where(top > threshold, best + 1, 0)
    selected = jf[np.arange(len(jf)), chosen]
    task_ids = np.unique(frame_task)
    task_delta = {}
    for task in task_ids:
        mask = frame_task == task
        task_delta[int(task)] = float(
            selected[mask].mean() - jf[mask, 0].mean()
        )
    videos = sorted(set(task_video[task_ids].tolist()))
    overall = float(np.mean(list(task_delta.values())))
    worst_delta = overall
    worst_video = None
    for video in videos:
        keep_tasks = [
            task
            for task in task_ids.tolist()
            if str(task_video[task]) != video
        ]
        if not keep_tasks:
            continue
        value = float(np.mean([task_delta[task] for task in keep_tasks]))
        if value < worst_delta:
            worst_delta = value
            worst_video = video
    return {
        "videos": len(videos),
        "overall_delta": overall,
        "worst_leave_one_video_out_delta": worst_delta,
        "worst_video": worst_video,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--oof", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.dataset, allow_pickle=True) as z:
        data = {key: z[key] for key in z.files}
    with np.load(args.oof, allow_pickle=True) as z:
        rows = z["rows"].astype(np.int64)
        scores = z["scores"].astype(np.float32)
    frame_task = data["frame_task"].astype(np.int64)
    task_video = data["task_video"].astype(str)
    task_domain = data["task_domain"].astype(str)
    task_fold = data["task_fold"].astype(np.int64)
    jf = data["branch_jf"].astype(np.float32)
    frame_domain = task_domain[frame_task]
    frame_fold = task_fold[frame_task]
    result = {
        "threshold": args.threshold,
        "overall": _metrics(scores, jf[rows], frame_task[rows], args.threshold)
        | _lovo(
            scores,
            jf[rows],
            frame_task[rows],
            task_video,
            args.threshold,
        ),
        "by_domain": {},
        "by_fold": {},
    }
    for domain in sorted(set(frame_domain[rows].tolist())):
        mask = frame_domain[rows] == domain
        metrics = _metrics(
            scores[mask],
            jf[rows[mask]],
            frame_task[rows[mask]],
            args.threshold,
        )
        metrics |= _lovo(
            scores[mask],
            jf[rows[mask]],
            frame_task[rows[mask]],
            task_video,
            args.threshold,
        )
        result["by_domain"][domain] = metrics
    for fold in range(5):
        mask = frame_fold[rows] == fold
        result["by_fold"][str(fold)] = _metrics(
            scores[mask],
            jf[rows[mask]],
            frame_task[rows[mask]],
            args.threshold,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
