#!/usr/bin/env python3
"""Append CLIP patch features without GT-dependent AUC logging."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--clip-maps", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    with np.load(args.gate, allow_pickle=True) as z:
        gate = {key: z[key] for key in z.files}
    with np.load(args.clip_maps, allow_pickle=True) as z:
        maps = z["maps"].astype(np.float32)
        map_task = z["frame_task"].astype(np.int64)
        map_pos = z["frame_pos"].astype(np.int64)
        map_names = [str(v) for v in z["map_names"].astype(str)]
    row_map = {
        (int(task), int(pos)): i
        for i, (task, pos) in enumerate(zip(map_task, map_pos))
    }
    gate_frame = gate["patch_frame"].astype(np.int64)
    gate_task = gate["frame_task"].astype(np.int64)[gate_frame]
    gate_pos = gate["frame_pos"].astype(np.int64)[gate_frame]
    patch_idx = gate["patch_idx"].astype(np.int64)
    frame_rows = np.asarray(
        [
            row_map[(int(task), int(pos))]
            for task, pos in zip(gate_task, gate_pos)
        ],
        dtype=np.int64,
    )
    py = patch_idx // 16
    px = patch_idx % 16
    values = maps[frame_rows, :, py, px].astype(np.float32)
    extra = np.column_stack(
        [
            values[:, 0],
            values[:, 1],
            values[:, 2],
            values[:, 0] - values[:, 2],
            values[:, 0] - values[:, 1],
        ]
    ).astype(np.float16)
    names = [f"clip_patch:{name}" for name in map_names] + [
        "clip_patch:target_minus_neg",
        "clip_patch:target_minus_expr",
    ]
    gate["features"] = np.concatenate(
        [gate["features"].astype(np.float16), extra], axis=1
    )
    gate["feature_names"] = np.asarray(
        [str(v) for v in gate["feature_names"].astype(str)]
        + names
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **gate)
    print(
        json.dumps(
            {
                "out": str(args.out),
                "rows": len(gate["patch_frame"]),
                "features": int(gate["features"].shape[1]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
