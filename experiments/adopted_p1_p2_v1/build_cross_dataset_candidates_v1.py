#!/usr/bin/env python3
"""Build P1-candidate feature datasets for Ref-DAVIS17/YTVOS valid."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
SELECTOR_CODE = DOC_ROOT / "reports/p1_candidate_selector_v1/code"
if str(SELECTOR_CODE) not in sys.path:
    sys.path.insert(0, str(SELECTOR_CODE))

from build_multidomain_candidate_dataset_v1 import (  # noqa: E402
    STATIC_NAMES,
    TEMPORAL_NAMES,
    _shape,
    _static_features,
    _temporal_features,
)


def _raw_by_key(decisions_path: Path) -> dict[tuple[str, str], np.ndarray]:
    with np.load(decisions_path, allow_pickle=True) as z:
        meta = z["meta"].astype(np.int64)
        keys = z["keys"].astype(str)
        raw = z["raw"].astype(np.int16)
    out = {}
    for j, (video, exp) in enumerate(keys.tolist()):
        rows = np.flatnonzero(meta[:, 0] == j)
        rows = rows[np.argsort(meta[rows, 1])]
        parts = [raw[row, : int(meta[row, 2])] for row in rows.tolist()]
        out[(str(video), str(exp))] = np.concatenate(parts)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("davis", "ytvos"), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    root = (
        DOC_ROOT
        / "reports/p1p2_zero_empty_cross_dataset_v1"
        / args.dataset
        / "main/p1"
    )
    tasks = json.loads((root / "tasks.json").read_text())
    raw_by_key = _raw_by_key(root / "decisions.npz")
    arrays = {
        "identity": [],
        "clip": [],
        "shape": [],
        "static": [],
        "temporal": [],
        "branch_jf": [],
        "gt_present": [],
        "frame_task": [],
        "frame_pos": [],
    }
    task_video = []
    task_exp_id = []
    task_domain = []
    task_split = []
    task_fold = []
    task_frames = []
    task_full_path = []
    task_labels_path = []
    old_raw_parts = []
    for ti, task in enumerate(tasks):
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        full = Path(str(task["full_path"]))
        with np.load(full, allow_pickle=True) as z:
            masks = np.unpackbits(z["masks"].astype(np.uint8), axis=-1)[
                ..., :96
            ].reshape(-1, 4, 96, 96).astype(bool)
            identity = np.nan_to_num(
                z["identity"].astype(np.float32),
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            )
            clip = np.nan_to_num(
                z["clip"].astype(np.float32),
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            )
            quality = np.nan_to_num(
                z["quality"].astype(np.float32),
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            )
            boxes = np.nan_to_num(
                z["boxes"].astype(np.float32),
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            )
        if len(masks) != int(task["frames"]):
            raise RuntimeError(("frame count mismatch", ti, len(masks), task["frames"]))
        raw = raw_by_key[(video, exp_id)]
        if len(raw) != len(masks):
            raise RuntimeError(("raw count mismatch", ti, len(raw), len(masks)))
        arrays["identity"].append(identity.astype(np.float16))
        arrays["clip"].append(clip.astype(np.float16))
        arrays["shape"].append(_shape(masks))
        arrays["static"].append(
            _static_features(masks, identity, quality, clip, boxes).astype(
                np.float16
            )
        )
        arrays["temporal"].append(
            _temporal_features(masks, identity, quality, boxes).astype(
                np.float16
            )
        )
        arrays["branch_jf"].append(
            np.zeros((len(masks), 4), dtype=np.float16)
        )
        arrays["gt_present"].append(np.zeros(len(masks), dtype=bool))
        arrays["frame_task"].append(
            np.full(len(masks), ti, dtype=np.int32)
        )
        arrays["frame_pos"].append(np.arange(len(masks), dtype=np.int32))
        old_raw_parts.append(raw.astype(np.int16))
        task_video.append(video)
        task_exp_id.append(exp_id)
        task_domain.append(f"{args.dataset}_valid")
        task_split.append("outer")
        task_fold.append(-1)
        task_frames.append(len(masks))
        task_full_path.append(str(full))
        task_labels_path.append(str(full))
        if (ti + 1) % 50 == 0 or ti + 1 == len(tasks):
            print(json.dumps({"dataset": args.dataset, "tasks": ti + 1}), flush=True)

    payload = {
        **{key: np.concatenate(value, axis=0) for key, value in arrays.items()},
        "static_names": np.asarray(STATIC_NAMES),
        "temporal_names": np.asarray(TEMPORAL_NAMES),
        "task_video": np.asarray(task_video),
        "task_exp_id": np.asarray(task_exp_id),
        "task_domain": np.asarray(task_domain),
        "task_split": np.asarray(task_split),
        "task_fold": np.asarray(task_fold, dtype=np.int16),
        "task_frames": np.asarray(task_frames, dtype=np.int32),
        "task_full_path": np.asarray(task_full_path),
        "task_labels_path": np.asarray(task_labels_path),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_dir / "candidates.npz", **payload)
    np.savez_compressed(
        args.out_dir / "old_p1.npz",
        raw_code=np.concatenate(old_raw_parts).astype(np.int16),
    )
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "tasks": len(tasks),
                "frames": int(len(payload["frame_task"])),
                "static_features": len(STATIC_NAMES),
                "temporal_features": len(TEMPORAL_NAMES),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
