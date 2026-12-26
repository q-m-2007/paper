#!/usr/bin/env python3
"""Build causal K8 history-anchor identity features from existing pool caches."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


FEATURE_NAMES = [
    "anchor_valid",
    "anchor_age_norm",
    "anchor_quality",
    "cos_b1",
    "cos_b2",
    "cos_b3",
    "last_cos_b1",
    "last_cos_b2",
    "last_cos_b3",
    "max_cos",
    "mean_cos",
    "max_minus_second",
    "rel_cos_b1",
    "rel_cos_b2",
    "rel_cos_b3",
    "anchor_base_nonempty_rate8",
]


def _unit(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return values / np.maximum(
        np.linalg.norm(values, axis=-1, keepdims=True), 1e-8
    )


def _features(data: dict[str, np.ndarray]) -> np.ndarray:
    identity = _unit(data["identity"].astype(np.float32))
    static = data["static"].astype(np.float32)
    nonempty = static[:, :, 0] > 0.5
    quality = static[:, :, 11]
    frame_task = data["frame_task"].astype(np.int64)
    frame_pos = data["frame_pos"].astype(np.int64)
    out = np.zeros((len(frame_task), len(FEATURE_NAMES)), dtype=np.float32)
    for task in np.unique(frame_task):
        rows = np.flatnonzero(frame_task == task)
        rows = rows[np.argsort(frame_pos[rows])]
        proto = np.zeros(identity.shape[-1], dtype=np.float32)
        last = np.zeros_like(proto)
        have_last = False
        anchor_age = 0
        anchor_quality = 0.0
        nonempty_hist = []
        for row in rows.tolist():
            base_nonempty = bool(nonempty[row, 0])
            nonempty_hist.append(float(base_nonempty))
            if base_nonempty:
                base_id = identity[row, 0]
                if np.linalg.norm(proto) < 1e-6:
                    proto = base_id
                else:
                    proto = _unit(0.85 * proto + 0.15 * base_id)
                last = base_id
                have_last = True
                anchor_age = 0
                anchor_quality = max(
                    anchor_quality * 0.9, float(quality[row, 0])
                )
            else:
                anchor_age += 1
            if np.linalg.norm(proto) < 1e-6:
                out[row, 0] = 0.0
                out[row, 1] = 1.0
                continue
            cos = identity[row, 1:4] @ proto
            last_cos = (
                identity[row, 1:4] @ last
                if have_last
                else np.zeros(3, dtype=np.float32)
            )
            order = np.argsort(cos)[::-1]
            max_cos = float(cos[order[0]])
            second_cos = float(cos[order[1]]) if len(cos) > 1 else 0.0
            mean_cos = float(cos.mean())
            rel = cos - mean_cos
            out[row] = np.asarray(
                [
                    1.0,
                    min(anchor_age, 8) / 8.0,
                    anchor_quality,
                    *cos.tolist(),
                    *last_cos.tolist(),
                    max_cos,
                    mean_cos,
                    max_cos - second_cos,
                    *rel.tolist(),
                    float(np.mean(nonempty_hist[-8:])),
                ],
                dtype=np.float32,
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.dataset, allow_pickle=True) as z:
        data = {key: z[key] for key in z.files}
    features = _features(data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        features=features.astype(np.float16),
        feature_names=np.asarray(FEATURE_NAMES),
    )
    print(
        json.dumps(
            {
                "dataset": str(args.dataset),
                "rows": len(features),
                "features": len(FEATURE_NAMES),
                "anchor_valid_rate": float(
                    np.mean(features[:, 0] > 0.5)
                ),
                "out": str(args.out),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
