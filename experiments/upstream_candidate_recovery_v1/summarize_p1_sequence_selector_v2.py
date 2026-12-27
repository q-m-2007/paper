#!/usr/bin/env python3
"""Aggregate folds1-4 cross-fit predictions for the lean sequence selector."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import train_p1_window_branch_selector_v1 as common
import train_p1_sequence_selector_v1 as seq
import train_p1_window_selector_v3 as v3


DEFAULT_ROOT = (
    common.REMOTE_RECOVERY
    / "ref_joint/p1_sequence_selector_v2"
)
DEFAULT_OUTPUT = (
    common.REMOTE_RECOVERY
    / "ref_joint/p1_sequence_selector_v2_summary.json"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    data = v3.load_data(
        common.DEFAULT_CACHE,
        common.DEFAULT_PACKED,
        v3.TRAJECTORY,
    )
    indices = np.flatnonzero(
        np.isin(data["folds"], [1, 2, 3, 4])
    )
    report = {"configs": {}}
    for config_dir in sorted(args.root.glob("*")):
        folds = sorted(config_dir.glob("fold_*.npz"))
        if len(folds) != 4:
            continue
        epoch_set = None
        for path in folds:
            with np.load(path, allow_pickle=False) as data_fold:
                epochs = set(data_fold["snapshots"].astype(int).tolist())
            epoch_set = epochs if epoch_set is None else epoch_set & epochs
        for epoch in sorted(epoch_set or []):
            branch_full = np.zeros(
                (len(data["folds"]), 4), dtype=np.float64
            )
            keep_full = np.zeros(
                len(data["folds"]), dtype=np.float64
            )
            covered = []
            for path in folds:
                with np.load(path, allow_pickle=False) as data_fold:
                    fold_indices = data_fold["indices"].astype(np.int64)
                    branch_full[fold_indices] = data_fold[
                        f"epoch_{epoch}_branch"
                    ]
                    keep_full[fold_indices] = data_fold[
                        f"epoch_{epoch}_keep"
                    ]
                    covered.extend(fold_indices.tolist())
            if sorted(covered) != indices.tolist():
                raise RuntimeError(
                    ("coverage mismatch", config_dir, epoch)
                )
            modes = seq.score_modes(
                branch_full[indices], keep_full[indices]
            )
            mode_reports = {}
            for mode_name, (score_indices, proposed_indices) in modes.items():
                score_full = np.full(
                    len(data["folds"]), -np.inf, dtype=np.float64
                )
                proposed_full = np.zeros(
                    len(data["folds"]), dtype=np.int64
                )
                score_full[indices] = score_indices
                proposed_full[indices] = proposed_indices
                calibration = common.select_threshold(
                    data,
                    indices,
                    score_full,
                    proposed_full,
                    0.12,
                    0.45,
                )
                metrics = common.evaluate_policy(
                    data,
                    indices,
                    score_full,
                    proposed_full,
                    calibration["threshold"],
                )
                mode_reports[mode_name] = {
                    "calibration": calibration,
                    "metrics": metrics,
                }
            report["configs"][
                f"{config_dir.name}_epoch{epoch}"
            ] = mode_reports
    ranked = []
    for config_name, modes in report["configs"].items():
        for mode_name, payload in modes.items():
            ranked.append(
                {
                    "config": config_name,
                    "mode": mode_name,
                    "delta_jf": payload["metrics"]["delta_jf"],
                    "worst_fold_delta": payload["metrics"][
                        "worst_fold_delta"
                    ],
                    "switch_rate": payload["metrics"]["switch_rate"],
                    "selected_windows": payload["metrics"][
                        "selected_windows"
                    ],
                    "win_windows": payload["metrics"]["win_windows"],
                    "lose_windows": payload["metrics"]["lose_windows"],
                }
            )
    ranked.sort(
        key=lambda row: (
            row["delta_jf"],
            row["worst_fold_delta"],
        ),
        reverse=True,
    )
    report["ranked"] = ranked
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(ranked[:15], indent=2))


if __name__ == "__main__":
    main()
