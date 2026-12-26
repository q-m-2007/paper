#!/usr/bin/env python3
"""Evaluate within-clip score averaging on frozen ranker scores."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from audit_setwise_oof_v1 import _metrics


def _smooth(scores: np.ndarray, keys: np.ndarray) -> np.ndarray:
    out = np.zeros_like(scores)
    for key in np.unique(keys, axis=0):
        mask = (keys == key).all(axis=1)
        out[mask] = scores[mask].mean(axis=0, keepdims=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--save-smooth", type=Path, default=None)
    args = parser.parse_args()
    with np.load(args.dataset, allow_pickle=True) as z:
        data = {key: z[key] for key in z.files}
    with np.load(args.scores, allow_pickle=True) as z:
        rows = z["rows"].astype(np.int64)
        scores = z["scores"].astype(np.float32)
    frame_task = data["frame_task"].astype(np.int64)
    frame_pos = data["frame_pos"].astype(np.int64)
    frame_domain = data["task_domain"][frame_task]
    frame_fold = data["task_fold"][frame_task]
    keys = np.stack(
        [frame_task[rows], frame_pos[rows] // 8], axis=1
    )
    smooth = _smooth(scores, keys)
    jf = data["branch_jf"].astype(np.float32)
    result = {"threshold": args.threshold}
    for name, value in (("raw", scores), ("clip_mean", smooth)):
        item = {
            "overall": _metrics(
                value, jf[rows], frame_task[rows], args.threshold
            ),
            "by_domain": {},
            "by_fold": {},
        }
        for domain in sorted(set(frame_domain[rows].tolist())):
            mask = frame_domain[rows] == domain
            item["by_domain"][domain] = _metrics(
                value[mask],
                jf[rows[mask]],
                frame_task[rows[mask]],
                args.threshold,
            )
        for fold in sorted(set(frame_fold[rows].tolist())):
            if fold < 0:
                continue
            mask = frame_fold[rows] == fold
            item["by_fold"][str(fold)] = _metrics(
                value[mask],
                jf[rows[mask]],
                frame_task[rows[mask]],
                args.threshold,
            )
        result[name] = item
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    if args.save_smooth is not None:
        np.savez_compressed(
            args.save_smooth,
            rows=rows,
            scores=smooth,
        )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
