"""Merge E2 dense/D5 shards and validate row identity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    loaded = [np.load(p, allow_pickle=True) for p in args.inputs]
    index = np.concatenate([z["action_index"] for z in loaded])
    if len(index) != len(set(index.tolist())):
        raise RuntimeError("duplicate action rows across shards")
    order = np.argsort(index)
    output = {}
    meta_keys = {
        "action_index",
        "task",
        "frame_pos",
        "video",
        "category",
        "gain_apply",
        "gain_undo",
        "old_x",
        "old_names",
        "dense",
        "dense_names",
        "dense_valid",
        "dense_valid_names",
        "d5",
        "d5_names",
        "d5_valid",
        "d5_valid_names",
    }
    name_keys = {
        "old_names",
        "dense_names",
        "dense_valid_names",
        "d5_names",
        "d5_valid_names",
    }
    for key in meta_keys - name_keys:
        values = []
        for z in loaded:
            values.append(z[key])
        merged = np.concatenate(values, axis=0)
        output[key] = merged[order]
    for key in name_keys:
        output[key] = loaded[0][key]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **output)
    summary = {
        "rows": int(len(index)),
        "A": int((output["category"] == 0).sum()),
        "B": int((output["category"] == 1).sum()),
        "videos": len(set(output["video"].astype(str).tolist())),
        "dense_dim": int(output["dense"].shape[1]),
        "dense_valid_dim": int(output["dense_valid"].shape[1]),
        "d5_dim": int(output["d5"].shape[1]),
        "d5_valid_dim": int(output["d5_valid"].shape[1]),
    }
    args.out.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
