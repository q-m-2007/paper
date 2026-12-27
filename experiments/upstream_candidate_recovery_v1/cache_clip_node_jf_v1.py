#!/usr/bin/env python3
"""Cache exact 96x96 J&F for every clip-node record."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco_mask


DOC = Path("/mnt/data0/qiaomai/Documents")
ROOT = DOC / "reports/upstream_candidate_recovery_v1"
DATA = ROOT / "clip_set_selector_v2/data_folds1to4_v2"
TASKS = DOC / "reports/p1_rgle_v11/out/d17_baseline/tasks.json"
SAM3 = DOC / "reports/sam3_causal_track_gate0_v1"
AMG = DOC / "reports/sam2_zoom_amg_triggered_v1"
METADATA = DOC / "data/MeViS_v1/train/meta_expressions.json"
MASK_DICT = DOC / "data/MeViS_v1/train/mask_dict.json"
OUTPUT = DATA / "node_jf_exact_v1.npz"
sys.path.insert(
    0, str(DOC / "reports/p2_identity_metric_v1/code")
)
from fast_patch_metrics_v1 import score_masks_fast  # noqa: E402


def unpack96(packed: np.ndarray) -> np.ndarray:
    packed = np.asarray(packed, dtype=np.uint8)
    if packed.shape[-2:] == (96, 12):
        reshaped = packed
    elif packed.shape[-1] == 1152:
        reshaped = packed.reshape(*packed.shape[:-1], 96, 12)
    else:
        raise ValueError(("unexpected packed shape", packed.shape))
    return np.unpackbits(
        reshaped, axis=-1, bitorder="big"
    )[..., :96].astype(bool)


def decode_gt(
    mask_dict: dict,
    anno_ids: list[str],
    pos: int,
) -> np.ndarray:
    gt = np.zeros((96, 96), dtype=bool)
    for anno_id in anno_ids:
        sequence = mask_dict.get(str(anno_id))
        if (
            not isinstance(sequence, list)
            or pos >= len(sequence)
            or sequence[pos] is None
        ):
            continue
        decoded = coco_mask.decode(sequence[pos])
        gt |= (
            cv2.resize(
                np.asarray(decoded, dtype=np.uint8),
                (96, 96),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
    return gt


def main() -> None:
    rows = [
        json.loads(line)
        for line in (DATA / "clip_index.jsonl").read_text().splitlines()
        if line.strip()
    ]
    tasks = json.loads(TASKS.read_text())
    meta_view = json.loads(METADATA.read_text())["videos"]
    mask_dict = json.loads(MASK_DICT.read_text())
    by_task: dict[int, list[tuple[int, dict]]] = {}
    for row_index, row in enumerate(rows):
        by_task.setdefault(int(row["task"]), []).append(
            (row_index, row)
        )
    outputs = [None] * len(rows)
    processed = 0
    for task_index, task_rows in sorted(by_task.items()):
        task = tasks[task_index]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        annos = [
            str(value)
            for value in meta_view[video]["expressions"][exp_id].get(
                "anno_id", []
            )
        ]
        with np.load(task["full_path"], allow_pickle=False) as full:
            p1_jf = full["jf"].astype(np.float32)
        sam_path = SAM3 / f"task_{task_index:04d}_sam3_masks.npz"
        sam = (
            np.load(sam_path, allow_pickle=False)[
                "packed_masks"
            ].astype(np.uint8)
            if sam_path.exists()
            else None
        )
        amg_path = AMG / f"task_{task_index:04d}_zoom_amg.npz"
        amg = (
            np.load(amg_path, allow_pickle=False)[
                "packed_masks"
            ].astype(np.uint8)
            if amg_path.exists()
            else None
        )
        gt_by_position = {}
        for _, row in task_rows:
            for pos in row["positions"]:
                if int(pos) not in gt_by_position:
                    gt_by_position[int(pos)] = decode_gt(
                        mask_dict, annos, int(pos)
                    )
        for row_index, row in task_rows:
            with np.load(
                ROOT / row["clip_path"], allow_pickle=False
            ) as clip:
                frame = clip["node_frame"].astype(np.int64)
                source = clip["node_source"].astype(np.int64)
                node_id = clip["node_id"].astype(np.int64)
                record_idx = clip["node_record_idx"].astype(np.int64)
                positions = row["positions"]
                p1_frame_jf = clip["frame_p1_jf"].astype(np.float32)
            node_jf = np.zeros(len(frame), dtype=np.float32)
            for index in range(len(frame)):
                if source[index] == 0:
                    pos = int(positions[int(frame[index])])
                    branch = int(node_id[index])
                    node_jf[index] = float(
                        50.0
                        * (
                            p1_jf[pos, branch, 0]
                            + p1_jf[pos, branch, 1]
                        )
                    )
                elif source[index] == 3:
                    node_jf[index] = float(
                        p1_frame_jf[int(frame[index])]
                    )
            for relative in range(len(positions)):
                pos = int(positions[relative])
                gt = gt_by_position[pos]
                indices = np.flatnonzero(
                    (frame == relative) & (source >= 1) & (source <= 2)
                )
                if not len(indices):
                    continue
                masks = []
                for index in indices:
                    if source[index] == 1:
                        if sam is None:
                            masks.append(np.zeros((96, 96), dtype=bool))
                        else:
                            masks.append(
                                unpack96(
                                    sam[int(record_idx[index])][None]
                                )[0]
                            )
                    else:
                        if amg is None:
                            masks.append(np.zeros((96, 96), dtype=bool))
                        else:
                            masks.append(
                                unpack96(
                                    amg[int(record_idx[index])][None]
                                )[0]
                            )
                scores = score_masks_fast(gt, np.stack(masks, axis=0))[2]
                node_jf[indices] = scores.astype(np.float32)
            outputs[row_index] = node_jf
            processed += 1
        if processed % 100 < len(task_rows) or processed == len(rows):
            print(
                json.dumps(
                    {
                        "stage": "node_jf",
                        "clips_done": processed,
                        "clips_total": len(rows),
                    }
                ),
                flush=True,
            )
    lengths = np.asarray([len(value) for value in outputs], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    np.savez_compressed(
        OUTPUT,
        offsets=offsets,
        node_jf=np.concatenate(outputs).astype(np.float16),
    )
    print(
        json.dumps(
            {
                "output": str(OUTPUT),
                "clips": len(rows),
                "nodes": int(offsets[-1]),
            }
        )
    )


if __name__ == "__main__":
    main()
