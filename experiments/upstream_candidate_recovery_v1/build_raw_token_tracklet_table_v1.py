#!/usr/bin/env python3
"""Build raw obj_ptr/maskmem tracklet tokens aligned with scalar features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import train_clip_tracklet_selector_oof_v1 as base


DOC = Path("/mnt/data0/qiaomai/Documents")
ROOT = DOC / "reports/upstream_candidate_recovery_v1"


def normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / max(norm, 1e-8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-features", type=Path, required=True)
    parser.add_argument("--track-dir", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument(
        "--ref-dir", type=Path, default=ROOT / "referdino_train529_v1"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    X, y, folds, tasks, feature_names, metadata = (
        base.build_tracklet_table(
            args.candidate_features,
            args.track_dir,
            args.audit_dir,
            args.ref_dir,
            None,
        )
    )
    keep_columns = [
        index
        for index, name in enumerate(feature_names)
        if not name.startswith("clip_")
        and name != "clip_score_available"
    ]
    X = np.nan_to_num(
        X[:, keep_columns].astype(np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    feature_names = [feature_names[index] for index in keep_columns]

    ptr_tokens = np.zeros((len(metadata), 256), dtype=np.float32)
    mem_tokens = np.zeros((len(metadata), 64), dtype=np.float32)
    entry_offsets = [0]
    entry_fids = []
    entry_gains = []
    metadata_by_task: dict[int, list[int]] = {}
    for index, row in enumerate(metadata):
        metadata_by_task.setdefault(int(row["task"]), []).append(index)

    for task_index, row_indices in sorted(metadata_by_task.items()):
        track_path = args.track_dir / (
            f"task_{task_index:04d}_sam3_points.npz"
        )
        with np.load(track_path, allow_pickle=False) as archive:
            positions = archive["frame_pos"].astype(np.int64)
            object_ids = archive["obj_id"].astype(np.int64)
            obj_ptrs = archive["obj_ptr"].astype(np.float32)
            maskmems = archive["maskmem_mean"].astype(np.float32)
        ptr_normalized = obj_ptrs / np.maximum(
            np.linalg.norm(obj_ptrs, axis=1, keepdims=True), 1e-8
        )
        mem_normalized = maskmems / np.maximum(
            np.linalg.norm(maskmems, axis=1, keepdims=True), 1e-8
        )
        by_key = {}
        for index in range(len(positions)):
            by_key[
                (int(positions[index]), int(object_ids[index]))
            ] = index
        for row_index in row_indices:
            row = metadata[row_index]
            ptr_values = []
            mem_values = []
            for fid, gain in row["entries"]:
                pos = int(fid) - task_index * 100000
                record_index = by_key.get(
                    (pos, int(row["object_id"]))
                )
                if record_index is None:
                    continue
                ptr_values.append(ptr_normalized[record_index])
                mem_values.append(mem_normalized[record_index])
                entry_fids.append(int(fid))
                entry_gains.append(float(gain))
            entry_offsets.append(len(entry_fids))
            if ptr_values:
                mean_ptr = np.mean(ptr_values, axis=0)
                mean_mem = np.mean(mem_values, axis=0)
                ptr_tokens[row_index] = normalize(mean_ptr)
                mem_tokens[row_index] = normalize(mean_mem)

    meta_task = np.asarray(
        [row["task"] for row in metadata], dtype=np.int64
    )
    meta_fold = np.asarray(
        [row["fold"] for row in metadata], dtype=np.int64
    )
    meta_clip = np.asarray(
        [row["online_clip"] for row in metadata], dtype=np.int64
    )
    meta_object = np.asarray(
        [row["object_id"] for row in metadata], dtype=np.int64
    )
    np.savez_compressed(
        args.output,
        features=X.astype(np.float32),
        feature_names=np.asarray(feature_names),
        ptr_tokens=ptr_tokens,
        mem_tokens=mem_tokens,
        target_total_gain=y.astype(np.float32),
        folds=meta_fold.astype(np.int64),
        tasks=meta_task.astype(np.int64),
        online_clip=meta_clip.astype(np.int64),
        object_id=meta_object.astype(np.int64),
        entry_offsets=np.asarray(entry_offsets, dtype=np.int64),
        entry_fids=np.asarray(entry_fids, dtype=np.int64),
        entry_gains=np.asarray(entry_gains, dtype=np.float32),
    )
    print(
        json.dumps(
            {
                "rows": len(metadata),
                "features": len(feature_names),
                "nonzero_ptr": int(
                    np.sum(
                        np.linalg.norm(ptr_tokens, axis=1) > 1e-6
                    )
                ),
                "nonzero_mem": int(
                    np.sum(
                        np.linalg.norm(mem_tokens, axis=1) > 1e-6
                    )
                ),
                "entries": len(entry_fids),
                "output": str(args.output),
            }
        )
    )


if __name__ == "__main__":
    main()
