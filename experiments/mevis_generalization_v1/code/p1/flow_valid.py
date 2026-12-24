#!/usr/bin/env python3
"""Run the frozen P1 optical-flow feature extractor on official valid."""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from common.gpu2 import assert_not_valid_u_or_train
from common.paths import DATA_ROOT, DOC_ROOT, add_frozen_paths


def _flow_module():
    import importlib

    name = (
        "p1_flow_features_calibrated"
        if os.environ.get("P1_FLOW_STEP_CALIBRATION") == "1"
        else "p1_flow_features"
    )
    return importlib.import_module(name)


def _init_worker(
    packed_path: str,
    tasks_path: str,
    data_root: str,
    root: str,
    split: str,
) -> None:
    flow = _flow_module()

    flow.X = dict(np.load(packed_path, allow_pickle=True))
    flow.META = flow.X["meta"]
    flow.TASKS = json.loads(Path(tasks_path).read_text())
    flow.SPLIT = split
    flow.ROOT = Path(root)
    meta = json.loads(
        (
            Path(data_root)
            / "meta_expressions.json"
        ).read_text()
    )["videos"]
    flow.FRAMES = {k: value["frames"] for k, value in meta.items()}
    flow.VIDEO_EXPR = {}
    for j, task in enumerate(flow.TASKS):
        rows = np.flatnonzero(flow.META[:, 0] == j)
        if len(rows):
            flow.VIDEO_EXPR.setdefault(
                str(task["video"]), []
            ).append((j, rows))


def _one_video(video: str):
    flow = _flow_module()

    return flow.one_video(video)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    assert_not_valid_u_or_train(args.data_root)
    add_frozen_paths()
    flow = _flow_module()

    tasks = json.loads(args.tasks.read_text())
    packed = np.load(args.packed, allow_pickle=True)
    meta = packed["meta"]
    data_root = Path(os.path.abspath(args.data_root))
    if len(data_root.parents) < 3:
        raise ValueError(data_root)
    root = data_root.parents[2]
    split = data_root.name
    if root / "data/MeViS_v1" / split != data_root:
        raise ValueError(
            (
                "flow data-root must end with data/MeViS_v1/<split>",
                data_root,
            )
        )
    videos = sorted({str(tasks[j]["video"]) for j in meta[:, 0]})
    out = np.zeros(
        (len(meta), 4, len(flow.FLOW_NAMES)), dtype=np.float32
    )
    seen = np.zeros(len(meta), dtype=bool)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(
            str(args.packed),
            str(args.tasks),
            str(args.data_root),
            str(root),
            split,
        ),
    ) as pool:
        for k, result in enumerate(pool.map(_one_video, videos)):
            for i, value in result.items():
                out[i] = value
                seen[i] = True
            if (k + 1) % 10 == 0 or k + 1 == len(videos):
                print(
                    "video",
                    k + 1,
                    len(videos),
                    "windows",
                    int(seen.sum()),
                    flush=True,
                )
    if not seen.all():
        raise RuntimeError(
            f"flow extraction missed {int((~seen).sum())} windows"
        )
    if not np.isfinite(out).all():
        raise FloatingPointError("non-finite flow features")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        flow=out,
        flow_feature_names=np.asarray(flow.FLOW_NAMES),
        keys=packed["keys"],
        meta=meta,
    )
    if os.environ.get("P1_FLOW_STEP_CALIBRATION") == "1":
        payload["frame_step_calibrated"] = np.array(True)
        payload["frame_step_reference"] = np.float32(1.0)
    np.savez_compressed(args.out, **payload)
    print(
        json.dumps(
            {
                "out": str(args.out),
                "shape": list(out.shape),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
