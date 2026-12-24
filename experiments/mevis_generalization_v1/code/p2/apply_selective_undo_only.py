#!/usr/bin/env python3
"""Veto an existing P2 clear action; never create a new clear action.

The upstream route must already provide:
  - task_id, frame_pos, clear_action
  - frame-level global_prop_veto_score

The frozen selective-undo-only rule is:

    trigger = clear_action and global_prop_veto_score >= 0.542
    final_clear_action = clear_action and not trigger

This is deliberately a post-clear safeguard.  A pipeline without clear
actions, including the paper P1+P2+P3 Final-v2 composition, remains unchanged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


FROZEN_THRESHOLD = 0.542


def frame_keys(task_id: np.ndarray, frame_pos: np.ndarray) -> np.ndarray:
    return task_id.astype(np.int64) * 100000 + frame_pos.astype(np.int64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--actions", type=Path, required=True)
    parser.add_argument("--veto-scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=FROZEN_THRESHOLD)
    args = parser.parse_args()
    if args.threshold != FROZEN_THRESHOLD:
        raise ValueError(
            ("selective undo threshold is frozen", args.threshold)
        )

    with np.load(args.actions, allow_pickle=True) as z:
        arrays = {key: z[key] for key in z.files}
    with np.load(args.veto_scores, allow_pickle=True) as z:
        score_task = z["task_id"].astype(np.int64)
        score_pos = z["frame_pos"].astype(np.int64)
        score = z["global_prop_veto_score"].astype(np.float32)
        if len(score) != len(
            np.unique(score_task * 100000 + score_pos)
        ):
            raise ValueError("duplicate veto score frame key")

    task_id = arrays["task_id"].astype(np.int64)
    frame_pos = arrays["frame_pos"].astype(np.int64)
    clear_action = arrays["clear_action"].astype(bool)
    actions_key = frame_keys(task_id, frame_pos)
    score_key = frame_keys(score_task, score_pos)
    order = np.argsort(score_key)
    score_key = score_key[order]
    score = score[order]
    idx = np.searchsorted(score_key, actions_key)
    found = (idx < len(score_key)) & (
        score_key[np.minimum(idx, len(score_key) - 1)] == actions_key
    )
    aligned_score = np.zeros(len(actions_key), dtype=np.float32)
    aligned_score[found] = score[idx[found]]

    # Missing scores are conservative: they cannot veto an existing clear.
    trigger = clear_action & found & (aligned_score >= args.threshold)
    final_clear = clear_action & ~trigger
    if np.any(final_clear & ~clear_action):
        raise AssertionError("selective undo created a new clear action")

    arrays.update(
        {
            "clear_action_before_selective_undo": clear_action,
            "clear_action": final_clear,
            "selective_undo_trigger": trigger,
            "global_prop_veto_score": aligned_score,
            "global_prop_veto_score_found": found,
        }
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    summary = {
        "threshold": float(args.threshold),
        "existing_clear_actions": int(clear_action.sum()),
        "vetoed_clear_actions": int(trigger.sum()),
        "remaining_clear_actions": int(final_clear.sum()),
        "missing_score_on_clear_actions": int(
            (clear_action & ~found).sum()
        ),
        "creates_new_clear_actions": False,
        "noop_when_no_existing_clear": bool(not clear_action.any()),
    }
    args.out.with_suffix(".json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
