#!/usr/bin/env python3
"""Build offline per-frame evidence tables for the ReferDINO Base->Fresh rule."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path("/mnt/data0/qiaomai/Documents")


def _stability(masks: np.ndarray) -> np.ndarray:
    if len(masks) == 1:
        return np.ones(1, dtype=np.float32)
    values = []
    for first, second in zip(masks[:-1], masks[1:]):
        union = np.logical_or(first, second).sum()
        values.append(
            np.logical_and(first, second).sum() / max(union, 1)
        )
    return np.full(
        len(masks), float(np.mean(values)), dtype=np.float32
    )


def _mevis() -> dict[str, np.ndarray]:
    rows = json.loads(
        (
            ROOT
            / "reports/p1_generalization_v2/results/"
            "referdino_all_tasks_perframe_v1/referdino_jf_replay.json"
        ).read_text()
    )["rows"]
    groups = {
        int(group["group_id"]): group
        for group in json.loads(
            (
                ROOT / "reports/p3_ctvc_v1/query_local_v1/manifest.json"
            ).read_text()
        )["groups"]
    }
    packed = np.load(
        ROOT / "reports/p1_rgle_v11/out/d17_baseline/packed.npz",
        allow_pickle=True,
    )
    meta = packed["meta"]
    masks_all = packed["masks"][:]
    quality_all = packed["quality"][:]
    row_by_pos = {}
    for row, (task_id, block, count) in enumerate(meta):
        for offset in range(int(count)):
            row_by_pos[(int(task_id), int(block) * 8 + offset)] = (
                row,
                offset,
            )
    output = {key: [] for key in (
        "task", "position", "task_frames", "split", "fold", "delta", "qdiff",
        "base_q", "fresh_q", "base_stab", "fresh_stab",
        "base_area", "fresh_area", "overlap", "branch_margin",
        "query_margin",
    )}
    for record in rows:
        group = groups[int(record["group_id"])]
        task = int(record["task"])
        positions = [int(value) for value in group["positions"]]
        occurrences = [row_by_pos[(task, position)] for position in positions]
        packed_masks = np.stack(
            [masks_all[row, offset] for row, offset in occurrences]
        )
        masks = np.unpackbits(packed_masks, axis=-1)[..., :96].astype(bool)
        quality = np.stack(
            [quality_all[row, offset] for row, offset in occurrences]
        )
        similarity = np.asarray(
            record["branch_similarity_per_frame"], dtype=np.float64
        )
        candidate_jf = np.asarray(
            record["candidate_jf_per_frame"], dtype=np.float64
        )
        base_jf = np.asarray(record["base_jf_per_frame"], dtype=np.float64)
        base_stability = _stability(masks[:, 0].reshape(len(masks), -1))
        fresh_stability = _stability(masks[:, 1].reshape(len(masks), -1))
        for frame_index, code in enumerate(record["current_codes"]):
            if int(code) != 0:
                continue
            order = np.argsort(-similarity[frame_index])
            if int(order[0]) != 1:
                continue
            base_flat = masks[frame_index, 0].reshape(-1)
            fresh_flat = masks[frame_index, 1].reshape(-1)
            union = np.logical_or(base_flat, fresh_flat).sum()
            overlap = np.logical_and(base_flat, fresh_flat).sum() / max(
                union, 1
            )
            if overlap >= 0.1:
                continue
            output["task"].append(task)
            output["position"].append(positions[frame_index])
            output["task_frames"].append(int(record["task_frames"]))
            output["split"].append(str(record["split"]))
            output["fold"].append(int(record["fold"]))
            output["delta"].append(
                float(candidate_jf[1, frame_index] - base_jf[frame_index])
            )
            output["qdiff"].append(
                float(quality[frame_index, 1] - quality[frame_index, 0])
            )
            output["base_q"].append(float(quality[frame_index, 0]))
            output["fresh_q"].append(float(quality[frame_index, 1]))
            output["base_stab"].append(float(base_stability[frame_index]))
            output["fresh_stab"].append(float(fresh_stability[frame_index]))
            output["base_area"].append(float(base_flat.mean()))
            output["fresh_area"].append(float(fresh_flat.mean()))
            output["overlap"].append(float(overlap))
            output["branch_margin"].append(
                float(
                    similarity[frame_index, order[0]]
                    - similarity[frame_index, order[1]]
                )
            )
            output["query_margin"].append(float(record["query_margin"]))
    return {key: np.asarray(value) for key, value in output.items()}


def _cross(dataset: str) -> dict[str, np.ndarray]:
    records = []
    for shard in (0, 1):
        records.extend(
            json.loads(
                (
                    ROOT
                    / "reports/p1_generalization_v2/results/"
                    f"referdino_cross_dataset_v1/{dataset}_s{shard}.json"
                ).read_text()
            )["records"]
        )
    packed = np.load(
        ROOT
        / "reports/p1p2_zero_empty_cross_dataset_v1"
        / dataset
        / "main/p1/packed.npz",
        allow_pickle=True,
    )
    masks_all = packed["masks"][:]
    quality_all = packed["quality"][:]
    output = {key: [] for key in (
        "task", "position", "task_frames", "split", "fold", "delta", "qdiff",
        "base_q", "fresh_q", "base_stab", "fresh_stab",
        "base_area", "fresh_area", "overlap", "branch_margin",
        "query_margin",
    )}
    for record in records:
        row = int(record["row"])
        count = int(record["count"])
        masks = np.unpackbits(
            masks_all[row, :count], axis=-1
        )[..., :96].astype(bool)
        quality = quality_all[row, :count]
        similarity = np.asarray(
            record["branch_similarity_per_frame"], dtype=np.float64
        )
        base_stability = _stability(masks[:, 0].reshape(count, -1))
        fresh_stability = _stability(masks[:, 1].reshape(count, -1))
        for frame_index, code in enumerate(record["old_codes"]):
            position = int(record["positions"][frame_index])
            if int(code) != 0 or (dataset == "ytvos" and position == 0):
                continue
            order = np.argsort(-similarity[frame_index])
            if int(order[0]) != 1:
                continue
            base_flat = masks[frame_index, 0].reshape(-1)
            fresh_flat = masks[frame_index, 1].reshape(-1)
            union = np.logical_or(base_flat, fresh_flat).sum()
            overlap = np.logical_and(base_flat, fresh_flat).sum() / max(
                union, 1
            )
            if overlap >= 0.1:
                continue
            output["task"].append(int(record["task_id"]))
            output["position"].append(position)
            output["task_frames"].append(int(record["task_frames"]))
            output["split"].append("all")
            output["fold"].append(-1)
            output["delta"].append(
                float(
                    record["fresh_jf_per_frame"][frame_index]
                    - record["base_jf_per_frame"][frame_index]
                )
            )
            output["qdiff"].append(
                float(quality[frame_index, 1] - quality[frame_index, 0])
            )
            output["base_q"].append(float(quality[frame_index, 0]))
            output["fresh_q"].append(float(quality[frame_index, 1]))
            output["base_stab"].append(float(base_stability[frame_index]))
            output["fresh_stab"].append(float(fresh_stability[frame_index]))
            output["base_area"].append(float(base_flat.mean()))
            output["fresh_area"].append(float(fresh_flat.mean()))
            output["overlap"].append(float(overlap))
            output["branch_margin"].append(
                float(
                    similarity[frame_index, order[0]]
                    - similarity[frame_index, order[1]]
                )
            )
            output["query_margin"].append(float(record["query_margin"]))
    return {key: np.asarray(value) for key, value in output.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    arrays = {
        "mevis": _mevis(),
        "davis": _cross("davis"),
        "ytvos": _cross("ytvos"),
    }
    payload = {}
    for domain, values in arrays.items():
        for key, value in values.items():
            payload[f"{domain}__{key}"] = value
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **payload)
    print(
        json.dumps(
            {
                domain: len(values["delta"])
                for domain, values in arrays.items()
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
