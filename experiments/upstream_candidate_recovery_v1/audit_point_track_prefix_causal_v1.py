#!/usr/bin/env python3
"""Compare full-video and truncated-prefix SAM3 point-track arrivals."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


DOC = Path("/mnt/data0/qiaomai/Documents")
DEFAULT_ROOT = (
    DOC
    / "reports/upstream_candidate_recovery_v1"
)
DEFAULT_FULL = (
    DEFAULT_ROOT / "point_track_gate0_k8_folds1to4_v1"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def key_map(
    data: dict,
) -> tuple[dict[tuple[int, int], int], int]:
    mapping = {
        (int(pos), int(obj_id)): index
        for index, (pos, obj_id) in enumerate(
            zip(data["frame_pos"], data["obj_id"])
        )
    }
    return mapping, len(data["frame_pos"]) - len(mapping)


def compare_task(
    full_path: Path,
    prefix_path: Path,
    prefix_frames: int,
) -> dict:
    with np.load(full_path, allow_pickle=False) as archive:
        full = {
            key: archive[key].copy()
            for key in archive.files
        }
    with np.load(prefix_path, allow_pickle=False) as archive:
        prefix = {
            key: archive[key].copy()
            for key in archive.files
        }
    keep_full = full["frame_pos"] < prefix_frames
    full_restricted = {
        key: value[keep_full]
        for key, value in full.items()
        if value.ndim > 0
        and len(value) == len(full["frame_pos"])
    }
    # Seeds and point sources are object-level metadata, not record-level.
    for key in ("seed_points", "point_sources", "task"):
        if key in full and key in prefix:
            full_restricted[key] = full[key]
    full_keys, full_duplicates = key_map(full_restricted)
    prefix_keys, prefix_duplicates = key_map(prefix)
    common_keys = sorted(set(full_keys) & set(prefix_keys))
    missing_in_prefix = sorted(
        set(full_keys) - set(prefix_keys)
    )
    extra_in_prefix = sorted(
        set(prefix_keys) - set(full_keys)
    )
    full_indices = [full_keys[key] for key in common_keys]
    prefix_indices = [prefix_keys[key] for key in common_keys]
    mask_exact = np.zeros(len(common_keys), dtype=bool)
    mask_pixel_diff = 0
    mask_pixel_union = 0
    if common_keys:
        full_packed = full_restricted["packed_masks"][
            full_indices
        ]
        prefix_packed = prefix["packed_masks"][
            prefix_indices
        ]
        mask_exact = np.all(
            full_packed == prefix_packed, axis=1
        )
        full_bits = np.unpackbits(
            full_packed, axis=1
        )
        prefix_bits = np.unpackbits(
            prefix_packed, axis=1
        )
        mask_pixel_diff = int(
            np.count_nonzero(full_bits != prefix_bits)
        )
        mask_pixel_union = int(
            np.count_nonzero(full_bits | prefix_bits)
        )
        ptr_full = full_restricted["obj_ptr"][
            full_indices
        ].astype(np.float32)
        ptr_prefix = prefix["obj_ptr"][
            prefix_indices
        ].astype(np.float32)
        ptr_mae = float(
            np.mean(np.abs(ptr_full - ptr_prefix))
        )
        ptr_max = float(
            np.max(np.abs(ptr_full - ptr_prefix))
        )
        full_norm = np.linalg.norm(
            ptr_full, axis=1, keepdims=True
        )
        prefix_norm = np.linalg.norm(
            ptr_prefix, axis=1, keepdims=True
        )
        cosine = np.sum(
            ptr_full * ptr_prefix, axis=1
        ) / np.maximum(
            (full_norm * prefix_norm).reshape(-1), 1e-12
        )
        ptr_cos_min = float(cosine.min())
        mem_full = full_restricted[
            "maskmem_mean"
        ][full_indices].astype(np.float32)
        mem_prefix = prefix["maskmem_mean"][
            prefix_indices
        ].astype(np.float32)
        mem_mae = float(
            np.mean(np.abs(mem_full - mem_prefix))
        )
        mem_max = float(
            np.max(np.abs(mem_full - mem_prefix))
        )
        mem_full_norm = np.linalg.norm(
            mem_full, axis=1, keepdims=True
        )
        mem_prefix_norm = np.linalg.norm(
            mem_prefix, axis=1, keepdims=True
        )
        mem_cos = np.sum(
            mem_full * mem_prefix, axis=1
        ) / np.maximum(
            (mem_full_norm * mem_prefix_norm).reshape(-1),
            1e-12,
        )
        mem_cos_min = float(mem_cos.min())
        score_max = float(
            np.max(
                np.abs(
                    full_restricted["score"][
                        full_indices
                    ].astype(np.float32)
                    - prefix["score"][
                        prefix_indices
                    ].astype(np.float32)
                )
            )
        )
        logit_mae = float(
            np.mean(
                np.abs(
                    full_restricted[
                        "object_score_logit"
                    ][full_indices].astype(np.float32)
                    - prefix["object_score_logit"][
                        prefix_indices
                    ].astype(np.float32)
                )
            )
        )
    else:
        ptr_mae = ptr_max = ptr_cos_min = logit_mae = None
        mem_mae = mem_max = mem_cos_min = score_max = None
    full_order = [
        key
        for key in zip(
            full_restricted["frame_pos"].tolist(),
            full_restricted["obj_id"].tolist(),
        )
        if key in set(prefix_keys)
    ]
    prefix_order = [
        key
        for key in zip(
            prefix["frame_pos"].tolist(),
            prefix["obj_id"].tolist(),
        )
        if key in set(full_keys)
    ]
    seeds_equal = bool(
        full["seed_points"].shape
        == prefix["seed_points"].shape
        and np.array_equal(
            full["seed_points"], prefix["seed_points"]
        )
    )
    sources_equal = bool(
        np.array_equal(
            full["point_sources"],
            prefix["point_sources"],
        )
    )
    return {
        "task": int(prefix["task"]),
        "prefix_frames": int(prefix_frames),
        "full_records_total": int(len(full["frame_pos"])),
        "full_records_in_prefix": int(
            len(full_restricted["frame_pos"])
        ),
        "prefix_records": int(len(prefix["frame_pos"])),
        "common_keys": len(common_keys),
        "full_duplicate_keys": int(full_duplicates),
        "prefix_duplicate_keys": int(prefix_duplicates),
        "all_full_keys_in_prefix": bool(
            not missing_in_prefix
        ),
        "record_order_equal": bool(
            full_order == prefix_order
        ),
        "missing_in_prefix": len(missing_in_prefix),
        "extra_in_prefix": len(extra_in_prefix),
        "key_match": bool(
            not missing_in_prefix and not extra_in_prefix
        ),
        "mask_exact_records": int(mask_exact.sum()),
        "mask_exact_rate": float(
            mask_exact.mean() if len(mask_exact) else 0.0
        ),
        "mask_pixel_diff": int(mask_pixel_diff),
        "mask_pixel_union": int(mask_pixel_union),
        "mask_pixel_mismatch_rate": float(
            mask_pixel_diff / mask_pixel_union
            if mask_pixel_union
            else 0.0
        ),
        "obj_ptr_mae": ptr_mae,
        "obj_ptr_max_abs": ptr_max,
        "obj_ptr_min_cosine": ptr_cos_min,
        "maskmem_mae": mem_mae,
        "maskmem_max_abs": mem_max,
        "maskmem_min_cosine": mem_cos_min,
        "score_max_abs": score_max,
        "object_score_logit_mae": logit_mae,
        "seed_points_equal": seeds_equal,
        "point_sources_equal": sources_equal,
        "full_sha256": sha256(full_path),
        "prefix_sha256": sha256(prefix_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--full-dir", type=Path, default=DEFAULT_FULL
    )
    parser.add_argument(
        "--prefix-dir", type=Path, required=True
    )
    parser.add_argument(
        "--prefix-frames", type=int, required=True
    )
    parser.add_argument(
        "--tasks", type=int, nargs="+", required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for task_index in args.tasks:
        filename = (
            f"task_{task_index:04d}_sam3_points.npz"
        )
        rows.append(
            compare_task(
                args.full_dir / filename,
                args.prefix_dir / filename,
                args.prefix_frames,
            )
        )
    report = {
        "prefix_frames": args.prefix_frames,
        "tasks": rows,
        "all_keys_match": all(
            row["key_match"] for row in rows
        ),
        "all_seeds_equal": all(
            row["seed_points_equal"] for row in rows
        ),
        "all_sources_equal": all(
            row["point_sources_equal"] for row in rows
        ),
        "records_compared": sum(
            row["common_keys"] for row in rows
        ),
        "mask_exact_rate": float(
            sum(
                row["mask_exact_records"]
                for row in rows
            )
            / max(
                sum(row["common_keys"] for row in rows),
                1,
            )
        ),
        "max_obj_ptr_abs": max(
            [
                row["obj_ptr_max_abs"]
                for row in rows
                if row["obj_ptr_max_abs"] is not None
            ],
            default=None,
        ),
        "max_maskmem_abs": max(
            [
                row["maskmem_max_abs"]
                for row in rows
                if row["maskmem_max_abs"] is not None
            ],
            default=None,
        ),
        "all_duplicate_free": all(
            row["full_duplicate_keys"] == 0
            and row["prefix_duplicate_keys"] == 0
            for row in rows
        ),
        "all_record_order_equal": all(
            row["record_order_equal"] for row in rows
        ),
        "passed": bool(
            rows
            and sum(row["common_keys"] for row in rows) > 0
            and all(row["key_match"] for row in rows)
            and all(row["seed_points_equal"] for row in rows)
            and all(row["point_sources_equal"] for row in rows)
            and all(
                row["full_duplicate_keys"] == 0
                and row["prefix_duplicate_keys"] == 0
                for row in rows
            )
            and all(
                row["record_order_equal"] for row in rows
            )
            and all(
                row["mask_pixel_diff"] == 0
                and row["obj_ptr_max_abs"] == 0.0
                and row["maskmem_max_abs"] == 0.0
                and row["score_max_abs"] == 0.0
                and row["object_score_logit_mae"]
                == 0.0
                for row in rows
            )
        ),
    }
    args.output.parent.mkdir(
        parents=True, exist_ok=True
    )
    args.output.write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
