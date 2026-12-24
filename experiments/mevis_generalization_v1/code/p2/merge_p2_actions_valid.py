#!/usr/bin/env python3
"""Validate P2 supported-always actions for the P1+P2-only export."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common.provenance import write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--p2-actions", type=Path, required=True)
    parser.add_argument("--feature-views", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    p2 = np.load(args.p2_actions, allow_pickle=True)
    fv = np.load(args.feature_views, allow_pickle=True)
    task_id = fv["task_id"].astype(np.int64)
    frame_pos = fv["frame_pos"].astype(np.int64)
    if not (
        np.array_equal(p2["task_id"].astype(np.int64), task_id)
        and np.array_equal(
            p2["frame_pos"].astype(np.int64), frame_pos
        )
    ):
        raise ValueError("P2 supported actions alignment mismatch")
    branch1_action = np.zeros(len(task_id), dtype=bool)
    v8_clear_action = np.zeros(len(task_id), dtype=bool)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        task_id=task_id.astype(np.int32),
        frame_pos=frame_pos.astype(np.int32),
        task_frames=fv["task_frames"].astype(np.int32),
        task_video=fv["task_video"].astype(str),
        task_exp_id=fv["task_exp_id"].astype(str),
        p2_action=p2["p2_action"].astype(np.int8),
        a_selected=p2["a_selected"].astype(bool),
        b_selected=p2["b_selected"].astype(bool),
        p2_b_score=p2["b_score"].astype(np.float32),
        branch1_action=branch1_action,
        v8_clear_action=v8_clear_action,
    )
    summary = {
        "frames": int(len(task_id)),
        "P2_actions": int((p2["p2_action"] > 0).sum()),
        "P2_A_actions": int(p2["a_selected"].sum()),
        "P2_B_actions": int(p2["b_selected"].sum()),
        "p3_enabled": False,
        "branch1_candidates": int(branch1_action.sum()),
    }
    write_json(args.out.with_suffix(".json"), summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
