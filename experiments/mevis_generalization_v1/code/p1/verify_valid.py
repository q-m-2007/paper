#!/usr/bin/env python3
"""Run Qwen mask verification for official MeViS valid."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from common.gpu2 import assert_not_valid_u_or_train, require_gpu2
from common.paths import DATA_ROOT, add_frozen_paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    assert_not_valid_u_or_train(args.data_root)
    require_gpu2()
    add_frozen_paths()
    import verify as frozen_verify
    from p1_multi import descriptor_inputs

    tasks = json.loads(args.tasks.read_text())[
        : args.limit or None
    ]
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError((args.shard_index, args.num_shards))
    meta = json.loads(
        (args.data_root / "meta_expressions.json").read_text()
    )["videos"]
    args.out.mkdir(parents=True, exist_ok=True)
    verifier = frozen_verify.MaskVerifier()

    elapsed = 0.0
    total = 0
    for task_index, task in enumerate(tasks):
        if task_index % args.num_shards != args.shard_index:
            continue
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        dest = args.out / f"{video}_{exp_id}.npy"
        if args.resume and dest.exists():
            continue
        src = args.pairs / f"{video}_{exp_id}.npz"
        if not src.exists():
            raise FileNotFoundError(src)
        tick = time.monotonic()
        with np.load(src) as archive:
            data = descriptor_inputs(archive)
        paths = [
            args.data_root / "JPEGImages" / video / f"{frame}.jpg"
            for frame in meta[video]["frames"]
        ]
        if len(paths) != len(data["masks"]):
            raise ValueError(("frame mismatch", video, exp_id))
        rows, hashes = [], []
        for start in range(0, len(paths), 8):
            window = slice(start, start + 8)
            sample = {
                key: value[window] for key, value in data.items()
            }
            hashes.append(
                frozen_verify.fingerprint(
                    sample,
                    paths[window],
                    str(task["expression"]),
                )
            )
            scores, used = verifier.window(
                sample,
                paths[window],
                str(task["expression"]),
            )
            rows.append(scores)
            total += used
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.save(stream, np.stack(rows))
        dest.with_suffix(".txt").write_text("\n".join(hashes))
        tmp.replace(dest)
        elapsed += time.monotonic() - tick
        print(
            task_index + 1,
            len(tasks),
            video,
            exp_id,
            total,
            round(elapsed, 2),
            flush=True,
        )


if __name__ == "__main__":
    main()

