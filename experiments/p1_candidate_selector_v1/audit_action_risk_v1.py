#!/usr/bin/env python3
"""Diagnose risk correlates of new actions on a frozen validation split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    if len(labels) == 0 or np.unique(labels).size < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--old-p1", type=Path, required=True)
    parser.add_argument("--eval-npz", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.dataset, allow_pickle=True) as z:
        data = {key: z[key] for key in z.files}
    with np.load(args.old_p1, allow_pickle=True) as z:
        old_rows = z["rows"].astype(np.int64)
        old_jf_all = z["p1_jf"].astype(np.float32)
        raw_all = z["raw_code"].astype(np.int16)
    with np.load(args.eval_npz, allow_pickle=True) as z:
        rows = z["rows"].astype(np.int64)
        scores = z["scores"].astype(np.float32)
        fold_scores = z["fold_scores"].astype(np.float32)
    lookup = {int(row): index for index, row in enumerate(old_rows.tolist())}
    old_idx = np.asarray([lookup[int(row)] for row in rows])
    old_jf = old_jf_all[old_idx]
    raw = raw_all[old_idx]
    jf = data["branch_jf"].astype(np.float32)[rows]
    static = data["static"].astype(np.float32)[rows]
    relative = scores[:, 1:] - scores[:, 0:1]
    best = relative.argmax(1)
    best_score = relative[np.arange(len(relative)), best]
    choice = np.where(best_score > args.threshold, best + 1, 0)
    changed = (raw == 0) & (choice != 0)
    rows_changed = np.flatnonzero(changed)
    selected_jf = jf[rows_changed, choice[rows_changed]]
    delta = selected_jf - old_jf[rows_changed]
    fold_relative = fold_scores[:, :, 1:] - fold_scores[:, :, 0:1]
    chosen_fold = fold_relative[
        :, rows_changed, np.maximum(choice[rows_changed] - 1, 0)
    ]
    disagreement = chosen_fold.std(0)
    candidate_quality = static[
        rows_changed, choice[rows_changed], 11
    ]
    base_quality = static[rows_changed, 0, 11]
    base_nonempty = static[rows_changed, 0, 0]
    candidate_nonempty = static[
        rows_changed, choice[rows_changed], 0
    ]
    features = {
        "ensemble_std": disagreement,
        "best_score": best_score[rows_changed],
        "candidate_quality": candidate_quality,
        "base_quality": base_quality,
        "quality_delta": candidate_quality - base_quality,
        "base_nonempty": base_nonempty,
        "candidate_nonempty": candidate_nonempty,
    }
    result = {
        "new_actions": int(len(rows_changed)),
        "wins_gt_0p5": int(np.sum(delta > 0.5)),
        "losses_lt_minus_0p5": int(np.sum(delta < -0.5)),
        "mean_delta": float(delta.mean()) if len(delta) else 0.0,
        "risk_auroc_for_loss": {},
        "risk_auroc_for_severe_loss": {},
    }
    loss = delta < 0
    severe = delta < -0.5
    for name, values in features.items():
        result["risk_auroc_for_loss"][name] = _auc(loss, values)
        result["risk_auroc_for_severe_loss"][name] = _auc(severe, values)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
