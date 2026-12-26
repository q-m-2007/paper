#!/usr/bin/env python3
"""Append strictly causal K=8 rolling-relative features to a P2 feature table."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


BASE_FEATURES = (
    "p1_always_iou",
    "always_over_p1",
    "always_support_mean",
    "p1_support_mean",
    "added_area_frac",
    "added_support_mean",
    "added_identity_cos",
)
REL_SUFFIXES = ("k8_delta", "k8_z")
NEW_NAMES = tuple(
    f"{name}_{suffix}"
    for name in BASE_FEATURES
    for suffix in REL_SUFFIXES
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.features, allow_pickle=True) as z:
        data = {k: z[k] for k in z.files}
    features = data["features"].astype(np.float32)
    names = [str(x) for x in data["feature_names"].astype(str)]
    if any(name in names for name in NEW_NAMES):
        raise RuntimeError("relative features already present")
    index = {name: i for i, name in enumerate(names)}
    task_id = data["task_id"].astype(np.int64)
    frame_pos = data["frame_pos"].astype(np.int64)
    out = np.zeros((len(features), len(NEW_NAMES)), dtype=np.float32)
    for tid in np.unique(task_id).tolist():
        rows = np.flatnonzero(task_id == tid)
        rows = rows[np.argsort(frame_pos[rows])]
        columns = np.asarray(
            [index[name] for name in BASE_FEATURES], dtype=np.int64
        )
        values = features[
            rows[:, None], columns[None, :]
        ].astype(np.float64)
        for pos in range(len(rows)):
            if pos == 0:
                delta = np.zeros(len(BASE_FEATURES), dtype=np.float64)
                zz = np.zeros(len(BASE_FEATURES), dtype=np.float64)
            else:
                history = values[max(0, pos - 8) : pos]
                mean = history.mean(axis=0)
                std = history.std(axis=0)
                delta = values[pos] - mean
                zz = delta / (std + 1e-3)
            for base_index in range(len(BASE_FEATURES)):
                out[rows[pos], 2 * base_index] = float(delta[base_index])
                out[rows[pos], 2 * base_index + 1] = float(zz[base_index])
    payload = {
        **data,
        "features": np.concatenate([features, out], axis=1),
        "feature_names": np.asarray(names + list(NEW_NAMES)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **payload)
    print(
        {
            "input": str(args.features),
            "out": str(args.out),
            "frames": int(len(features)),
            "features": int(payload["features"].shape[1]),
        }
    )


if __name__ == "__main__":
    main()
