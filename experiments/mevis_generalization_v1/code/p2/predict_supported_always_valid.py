#!/usr/bin/env python3
"""Apply the frozen P2 K8 A+B supported-always policy on official valid."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from common.provenance import write_json


B_THRESHOLD = 0.44586453783512114
CORRECT_MAX = 0.8


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-views", type=Path, required=True)
    parser.add_argument("--b-model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    with np.load(args.feature_views, allow_pickle=True) as z:
        x = z["x_semantic_stable"].astype(np.float32)
        task_id = z["task_id"].astype(np.int32)
        frame_pos = z["frame_pos"].astype(np.int32)
        p1_nonempty = z["p1_nonempty"].astype(bool)
        always_nonempty = z["always_nonempty"].astype(bool)
        correct = z["correct_prob"].astype(np.float32)
        raw_code = z["raw_code"].astype(np.int16)
        task_video = z["task_video"].astype(str)
        task_exp_id = z["task_exp_id"].astype(str)
        task_frames = z["task_frames"].astype(np.int32)
    if x.shape[1] != 181:
        raise ValueError(("B feature dim mismatch", x.shape))

    bundle = joblib.load(args.b_model)
    models = bundle["c15"]["p_models"]
    p_pos = np.mean(
        [model.predict_proba(x)[:, 1] for model in models],
        axis=0,
    ).astype(np.float32)

    a_selected = (~p1_nonempty) & always_nonempty
    b_mask = p1_nonempty & always_nonempty
    b_selected = (
        b_mask
        & np.isfinite(p_pos)
        & (p_pos >= B_THRESHOLD)
        & (correct < CORRECT_MAX)
    )
    p2_action = np.where(
        a_selected,
        np.int8(1),
        np.where(b_selected, np.int8(2), np.int8(0)),
    ).astype(np.int8)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        task_id=task_id,
        frame_pos=frame_pos,
        p1_nonempty=p1_nonempty,
        always_nonempty=always_nonempty,
        a_selected=a_selected,
        b_selected=b_selected,
        b_score=p_pos,
        p2_action=p2_action,
        correct_prob=correct,
        raw_code=raw_code,
        task_video=task_video,
        task_exp_id=task_exp_id,
        task_frames=task_frames,
    )
    summary = {
        "frames": int(len(task_id)),
        "P2_A_actions": int(a_selected.sum()),
        "P2_B_actions": int(b_selected.sum()),
        "P2_total_actions": int((p2_action > 0).sum()),
        "b_threshold": B_THRESHOLD,
        "correct_max": CORRECT_MAX,
    }
    write_json(args.out.with_suffix(".json"), summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

