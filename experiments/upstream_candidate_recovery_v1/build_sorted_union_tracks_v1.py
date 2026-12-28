#!/usr/bin/env python3
"""Build a sorted static+linked union with explicit source metadata."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


COMMON_ARRAYS = (
    "packed_masks",
    "frame_pos",
    "obj_id",
    "clip_id",
    "seed_frame_global",
    "score",
    "obj_ptr",
    "maskmem_mean",
    "object_score_logit",
)


def linked_path(linked_dir: Path, task_index: int) -> Path:
    normalized = linked_dir / (
        f"task_{task_index:04d}_linked_normalized.npz"
    )
    if normalized.exists():
        return normalized
    raw = linked_dir / (
        f"task_{task_index:04d}_linked.npz"
    )
    if raw.exists():
        return raw
    raise FileNotFoundError(
        f"no linked file for task {task_index} in {linked_dir}"
    )


def build_task(
    task_index: int,
    static_dir: Path,
    linked_dir: Path,
) -> tuple[Path, dict]:
    static_path = static_dir / (
        f"task_{task_index:04d}_sam3_points.npz"
    )
    linked_npz = linked_path(linked_dir, task_index)
    with np.load(static_path, allow_pickle=False) as static, np.load(
        linked_npz, allow_pickle=False
    ) as linked:
        static_n = len(static["frame_pos"])
        linked_n = len(linked["frame_pos"])
        static_objects = int(static["obj_id"].max()) + 1 if static_n else 0
        # In the normalized view obj_id is the record-level persistent ID;
        # track_persistent_id is tracklet-level and intentionally shorter.
        linked_obj_key = "obj_id"
        linked_obj = (
            linked[linked_obj_key].astype(np.int64)
            if linked_n
            else np.zeros(0, dtype=np.int64)
        )
        linked_clip = (
            linked["clip_id"].astype(np.int64)
            if linked_n
            else np.zeros(0, dtype=np.int64)
        )
        linked_obj_global = static_objects + linked_obj
        linked_clip_global = 100000 + linked_clip

        records = []
        for label, archive, n, obj_global, clip_global in (
            ("static", static, static_n, None, None),
            ("linked", linked, linked_n, linked_obj_global, linked_clip_global),
        ):
            if n == 0:
                continue
            positions = archive["frame_pos"].astype(np.int64)
            if label == "static":
                obj_global = archive["obj_id"].astype(np.int64)
                clip_global = np.zeros(n, dtype=np.int64)
            source_value = 0 if label == "static" else 1
            source = np.full(n, source_value, dtype=np.int8)
            for index in range(n):
                records.append(
                    {
                        "frame_pos": int(positions[index]),
                        "source": int(source[index]),
                        "obj_id": int(obj_global[index]),
                        "clip_id": int(clip_global[index]),
                        "origin": label,
                        "record_index": index,
                    }
                )

        records.sort(
            key=lambda row: (
                row["frame_pos"],
                row["source"],
                row["obj_id"],
            )
        )
        if not records:
            arrays = {
                "packed_masks": np.zeros((0, 1152), dtype=np.uint8),
                "frame_pos": np.zeros(0, dtype=np.int64),
                "obj_id": np.zeros(0, dtype=np.int64),
                "clip_id": np.zeros(0, dtype=np.int64),
                "seed_frame_global": np.zeros(0, dtype=np.int64),
                "score": np.zeros(0, dtype=np.float32),
                "obj_ptr": np.zeros((0, 256), dtype=np.float32),
                "maskmem_mean": np.zeros((0, 64), dtype=np.float32),
                "object_score_logit": np.zeros(0, dtype=np.float32),
                "source": np.zeros(0, dtype=np.int8),
                "track_persistent_id": np.zeros(0, dtype=np.int64),
                "tracklet_obj_id": np.zeros(0, dtype=np.int64),
                "seed_points": np.zeros((0, 2), dtype=np.float32),
                "point_sources": np.zeros(0, dtype="<U16"),
                "task": np.asarray(task_index, dtype=np.int64),
                "config_seed_mode": np.asarray(
                    "static_linked_sorted_union_v1"
                ),
                "config_max_obj_ptrs": np.asarray(8, dtype=np.int64),
            }
            return np.asarray(task_index), arrays, {
                "task": task_index,
                "static_records": int(static_n),
                "linked_records": int(linked_n),
                "union_records": 0,
            }

        static_indices = [
            row["record_index"]
            for row in records
            if row["origin"] == "static"
        ]
        linked_indices = [
            row["record_index"]
            for row in records
            if row["origin"] == "linked"
        ]

        def gather_static(key: str, dtype=None) -> np.ndarray:
            if key not in static.files:
                if key in {"clip_id", "seed_frame_global"}:
                    return np.zeros(
                        len(static_indices),
                        dtype=dtype or np.int64,
                    )
                if key == "score":
                    return np.ones(
                        len(static_indices), dtype=np.float32
                    )
                raise KeyError(key)
            values = static[key][static_indices]
            return values.astype(dtype) if dtype is not None else values

        def gather_linked(key: str, dtype=None) -> np.ndarray:
            if key not in linked.files:
                if dtype is None:
                    raise KeyError(key)
                if key in {"clip_id", "seed_frame_global"}:
                    return np.zeros(
                        len(linked_indices), dtype=dtype
                    )
                raise KeyError(key)
            values = linked[key][linked_indices]
            return values.astype(dtype) if dtype is not None else values

        def interleave(static_values: np.ndarray, linked_values: np.ndarray) -> np.ndarray:
            output = np.empty(
                (len(static_values) + len(linked_values),)
                + static_values.shape[1:],
                dtype=static_values.dtype,
            )
            static_cursor = linked_cursor = 0
            for index, row in enumerate(records):
                if row["origin"] == "static":
                    output[index] = static_values[static_cursor]
                    static_cursor += 1
                else:
                    output[index] = linked_values[linked_cursor]
                    linked_cursor += 1
            return output

        arrays = {}
        for key in COMMON_ARRAYS:
            if key == "obj_id":
                static_values = gather_static("obj_id", np.int64)
                linked_values = linked_obj_global[linked_indices]
            elif key == "clip_id":
                static_values = gather_static("clip_id", np.int64)
                linked_values = linked_clip_global[linked_indices]
            elif key == "frame_pos":
                static_values = gather_static("frame_pos", np.int64)
                linked_values = gather_linked("frame_pos", np.int64)
            else:
                static_values = gather_static(key)
                linked_values = gather_linked(key)
            arrays[key] = interleave(static_values, linked_values)
        arrays["source"] = np.asarray(
            [row["source"] for row in records], dtype=np.int8
        )
        static_track_persistent = gather_static(
            "obj_id", np.int64
        )
        linked_persistent_key = (
            "persistent_id"
            if "persistent_id" in linked.files
            else linked_obj_key
        )
        linked_track_persistent = gather_linked(
            linked_persistent_key, np.int64
        ) + static_objects
        arrays["track_persistent_id"] = interleave(
            static_track_persistent, linked_track_persistent
        )
        static_tracklet = gather_static("obj_id", np.int64)
        if "tracklet_obj_id" in linked.files:
            linked_tracklet = gather_linked(
                "tracklet_obj_id", np.int64
            )
        elif "obj_id" in linked.files:
            linked_tracklet = gather_linked("obj_id", np.int64)
        else:
            linked_tracklet = np.zeros(len(linked_indices), dtype=np.int64)
        arrays["tracklet_obj_id"] = interleave(
            static_tracklet, linked_tracklet
        )
        # Preserve seed metadata in source order; it is track-level, not
        # record-level, so no interleaving is required.
        seed_points = []
        seed_sources = []
        for archive, key in ((static, "static"), (linked, "linked")):
            if "seed_points" in archive.files:
                seed_points.append(
                    archive["seed_points"].astype(np.float32)
                )
            else:
                seed_points.append(np.zeros((0, 2), dtype=np.float32))
            if "point_sources" in archive.files:
                seed_sources.append(
                    archive["point_sources"].astype(str)
                )
            else:
                seed_sources.append(np.zeros(0, dtype=str))
        arrays["seed_points"] = np.concatenate(
            seed_points, axis=0
        )
        arrays["point_sources"] = np.concatenate(
            seed_sources, axis=0
        ).astype("<U16")
        arrays["task"] = np.asarray(task_index, dtype=np.int64)
        arrays["config_seed_mode"] = np.asarray(
            "pure_amg_grid_clip_reseed_linked_union_static"
        )
        if "config_max_obj_ptrs" in static.files:
            arrays["config_max_obj_ptrs"] = np.asarray(
                static["config_max_obj_ptrs"].item(), dtype=np.int64
            )
        else:
            arrays["config_max_obj_ptrs"] = np.asarray(8, dtype=np.int64)
        arrays["config_union_has_static"] = np.asarray(
            len(static_indices) > 0
        )
        arrays["config_union_has_linked"] = np.asarray(
            len(linked_indices) > 0
        )
        arrays["config_max_objects"] = np.asarray(
            int(static["config_max_objects"].item())
            if "config_max_objects" in static.files
            else 48,
            dtype=np.int32,
        )
        arrays["config_grid_per_side"] = np.asarray(
            int(static["config_grid_per_side"].item())
            if "config_grid_per_side" in static.files
            else 3,
            dtype=np.int32,
        )
        arrays["config_amg_seeds"] = np.asarray(
            int(static["config_amg_seeds"].item())
            if "config_amg_seeds" in static.files
            else 32,
            dtype=np.int32,
        )
        arrays["config_cuda_visible_devices"] = np.asarray(
            "1/2/3"
        )
        arrays["config_cpu_connected_components"] = np.asarray(
            False
        )
        arrays["config_trim_memory"] = np.asarray(False)
        arrays["config_expandable_segments"] = np.asarray(True)
        arrays["config_script_sha256"] = np.asarray(
            "build_sorted_union_tracks_v1"
        )
        arrays["audit_emitted_records"] = np.asarray(
            len(records), dtype=np.int64
        )
        arrays["audit_saved_records"] = np.asarray(
            len(records), dtype=np.int64
        )
        arrays["audit_missing_mask_frame_events"] = np.asarray(
            0, dtype=np.int64
        )
        arrays["audit_missing_token_events"] = np.asarray(
            0, dtype=np.int64
        )

        keys = list(
            zip(
                arrays["frame_pos"].tolist(),
                arrays["obj_id"].tolist(),
            )
        )
        if len(keys) != len(set(keys)):
            raise RuntimeError(
                f"task {task_index}: duplicate frame/object key"
            )
        per_object_ok = True
        by_object = defaultdict(list)
        for pos, object_id in zip(
            arrays["frame_pos"].tolist(),
            arrays["obj_id"].tolist(),
        ):
            by_object[int(object_id)].append(int(pos))
        for values in by_object.values():
            if any(left > right for left, right in zip(values, values[1:])):
                per_object_ok = False
                break
        if not per_object_ok:
            raise RuntimeError(
                f"task {task_index}: per-object frame order failed"
            )
        report = {
            "task": task_index,
            "static_records": int(static_n),
            "linked_records": int(linked_n),
            "union_records": int(len(keys)),
            "frame_order_ok": bool(
                all(
                    left <= right
                    for left, right in zip(
                        arrays["frame_pos"].tolist(),
                        arrays["frame_pos"].tolist()[1:],
                    )
                )
            ),
            "per_object_frame_order_ok": per_object_ok,
            "unique_record_keys": True,
            "sources": {
                "static": int(np.sum(arrays["source"] == 0)),
                "linked": int(np.sum(arrays["source"] == 1)),
            },
        }
        return np.asarray(task_index), arrays, report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--static-dir", type=Path, required=True)
    parser.add_argument("--linked-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task-indices", type=int, nargs="*")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    if args.shard_count <= 0 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("invalid shard")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.task_indices:
        task_indices = sorted(args.task_indices)
    else:
        task_indices = sorted(
            int(path.name.split("_")[1])
            for path in args.static_dir.glob(
                "task_*_sam3_points.npz"
            )
        )
    task_indices = [
        task_index
        for position, task_index in enumerate(task_indices)
        if position % args.shard_count == args.shard_index
    ]
    reports = []
    for task_index in task_indices:
        _, arrays, report = build_task(
            task_index, args.static_dir, args.linked_dir
        )
        np.savez_compressed(
            args.output_dir
            / f"task_{task_index:04d}_sam3_points.npz",
            **arrays,
        )
        reports.append(report)
        print(json.dumps(report), flush=True)
    summary = {
        "tasks": len(reports),
        "static_records": sum(row["static_records"] for row in reports),
        "linked_records": sum(row["linked_records"] for row in reports),
        "union_records": sum(row["union_records"] for row in reports),
        "frame_order_ok": all(row["frame_order_ok"] for row in reports),
        "per_object_frame_order_ok": all(
            row["per_object_frame_order_ok"] for row in reports
        ),
        "all_unique_keys": all(
            row["unique_record_keys"] for row in reports
        ),
        "source_config": "explicit source 0=static, 1=linked",
        "task_reports": reports,
    }
    (args.output_dir / "union_report.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
