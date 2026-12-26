#!/usr/bin/env python3
"""Check setwise candidate arbitration only where old P1 selected Base."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dataset", type=Path, required=True)
    parser.add_argument("--oof", type=Path, required=True)
    parser.add_argument("--old-p1", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.source_dataset, allow_pickle=True) as z:
        data = {key: z[key] for key in z.files}
    with np.load(args.oof, allow_pickle=True) as z:
        rows = z["rows"].astype(np.int64)
        scores = z["scores"].astype(np.float32)
    with np.load(args.old_p1, allow_pickle=True) as z:
        old_jf = z["old_p1_jf"].astype(np.float32)
        raw_code = z["raw_code"].astype(np.int16)
        branch_jf_audit = z["branch_jf_audit96"].astype(np.float32)
    source_rows = rows[rows < len(data["frame_task"])]
    source_scores = scores[rows < len(data["frame_task"])]
    jf = branch_jf_audit[source_rows]
    frame_task = data["frame_task"].astype(np.int64)[source_rows]
    active = raw_code != 0

    def macro(values: np.ndarray) -> float:
        return float(
            np.mean(
                [
                    values[frame_task == task].mean()
                    for task in np.unique(frame_task)
                ]
            )
        )

    relative = source_scores[:, 1:] - source_scores[:, 0:1]
    best = relative.argmax(1)
    best_score = relative[np.arange(len(relative)), best]
    result = {
        "old_p1_macro_jf": macro(old_jf[source_rows]),
        "base_macro_jf_same_scorer": macro(jf[:, 0]),
        "old_p1_active_rows": int(active.sum()),
        "thresholds": [],
    }
    for threshold in np.linspace(0.2, 1.2, 11):
        new_choice = np.where(best_score > threshold, best + 1, 0)
        selected = np.where(
            active,
            old_jf[source_rows],
            jf[np.arange(len(jf)), new_choice],
        )
        direct = jf[np.arange(len(jf)), new_choice]
        result["thresholds"].append(
            {
                "threshold": float(threshold),
                "macro_jf": macro(selected),
                "delta_vs_old_p1": macro(selected)
                - macro(old_jf[source_rows]),
                "direct_macro_jf": macro(direct),
                "direct_delta_vs_base": macro(direct) - macro(jf[:, 0]),
                "new_action_rate_on_base": float(
                    np.mean(new_choice[~active] != 0)
                ),
                "new_action_frames": int(np.sum(new_choice[~active] != 0)),
            }
        )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
