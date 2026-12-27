#!/usr/bin/env python3
"""Build clip-level candidate-node tables with auditable record identities."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco_mask

import sys


DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
DATA_ROOT = DOC_ROOT / "data/MeViS_v1/train"
DEFAULT_TASKS = (
    DOC_ROOT / "reports/p1_rgle_v11/out/d17_baseline/tasks.json"
)
DEFAULT_SAM3_DIR = (
    DOC_ROOT / "reports/sam3_causal_track_gate0_v1"
)
DEFAULT_AMG_DIR = (
    DOC_ROOT / "reports/sam2_zoom_amg_triggered_v1"
)
DEFAULT_FROZEN_P1 = (
    DOC_ROOT
    / "reports/p2_identity_metric_v1/k8_always_train529_v1/tasks/"
    "cache249_plus_extra200_plus_v3"
)
sys.path.insert(
    0,
    str(DOC_ROOT / "reports/p2_identity_metric_v1/code"),
)
from fast_patch_metrics_v1 import score_masks_fast  # noqa: E402


def unpack_96(packed: np.ndarray) -> np.ndarray:
    packed = np.asarray(packed, dtype=np.uint8)
    if packed.shape[-1] == 1152:
        packed = packed.reshape(*packed.shape[:-1], 96, 12)
    if packed.shape[-1] != 12:
        raise ValueError(f"unexpected packed shape: {packed.shape}")
    return np.unpackbits(packed, axis=-1)[..., :96].astype(bool)


def gt_instances_96(
    mask_dict: dict, anno_ids: list[str], pos: int
) -> list[np.ndarray]:
    instances = []
    for anno_id in anno_ids:
        sequence = mask_dict.get(str(anno_id))
        if (
            not isinstance(sequence, list)
            or pos >= len(sequence)
            or sequence[pos] is None
        ):
            continue
        native = coco_mask.decode(sequence[pos]).astype(np.uint8)
        if not native.any():
            continue
        mask = (
            cv2.resize(
                native,
                (96, 96),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
        if mask.any():
            instances.append(mask)
    return instances


def iou(left: np.ndarray, right: np.ndarray) -> float:
    inter = int(np.count_nonzero(left & right))
    union = int(np.count_nonzero(left | right))
    return 1.0 if union == 0 else inter / union


def max_iou(mask: np.ndarray, targets: list[np.ndarray]) -> float:
    if not targets:
        return 0.0
    return max(iou(mask, target) for target in targets)


def union_mask(targets: list[np.ndarray]) -> np.ndarray:
    result = np.zeros((96, 96), dtype=bool)
    for target in targets:
        result |= target
    return result


def mask_geometry(mask: np.ndarray) -> tuple[float, ...]:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return (math.log(1e-4), 0.5, 0.5, 0.0, 0.0, 0.0)
    x0, x1 = float(xs.min()), float(xs.max() + 1)
    y0, y1 = float(ys.min()), float(ys.max() + 1)
    height, width = mask.shape
    area = float(mask.mean())
    box_w = (x1 - x0) / width
    box_h = (y1 - y0) / height
    cx = 0.5 * (x0 + x1) / width
    cy = 0.5 * (y0 + y1) / height
    aspect = math.log((box_w + 1e-4) / (box_h + 1e-4))
    return (
        math.log(area + 1e-4),
        cx,
        cy,
        box_w,
        box_h,
        aspect,
    )


def downsample16(mask: np.ndarray) -> np.ndarray:
    resized = cv2.resize(
        mask.astype(np.uint8),
        (16, 16),
        interpolation=cv2.INTER_AREA,
    )
    return (resized > 0).astype(np.uint8)


def load_sam3_by_frame(path: Path, max_per_frame: int):
    result = defaultdict(list)
    if not path.exists():
        return result
    with np.load(path, allow_pickle=False) as archive:
        masks = unpack_96(archive["packed_masks"])
        positions = archive["frame_pos"].astype(int)
        object_ids = archive["obj_id"].astype(int)
        scores = archive["score"].astype(np.float32)
        pointers = archive["obj_ptr"].astype(np.float16)
        memories = archive["maskmem_mean"].astype(np.float16)
        object_logits = archive[
            "object_score_logit"
        ].astype(np.float32)
    per_frame = defaultdict(list)
    for index, pos in enumerate(positions.tolist()):
        per_frame[int(pos)].append(index)
    for pos, indices in per_frame.items():
        ranked = sorted(
            indices,
            key=lambda index: (
                -float(object_logits[index]),
                -float(scores[index]),
                int(object_ids[index]),
            ),
        )[:max_per_frame]
        for index in ranked:
            result[pos].append(
                {
                    "record_index": int(index),
                    "obj_id": int(object_ids[index]),
                    "mask": masks[index],
                    "token": pointers[index],
                    "aux": memories[index],
                    "quality": float(scores[index]),
                    "object_logit": float(object_logits[index]),
                }
            )
    return result


def load_amg_by_frame(path: Path, max_per_frame: int):
    result = defaultdict(list)
    if not path.exists():
        return result
    with np.load(path, allow_pickle=False) as archive:
        masks = unpack_96(archive["packed_masks"])
        positions = archive["frame_pos"].astype(int)
        tokens = archive["amg_token"].astype(np.float16)
        qualities = archive["amg_quality"].astype(np.float32)
    per_frame = defaultdict(list)
    for index, pos in enumerate(positions.tolist()):
        per_frame[int(pos)].append(index)
    for pos, indices in per_frame.items():
        ranked = sorted(
            indices,
            key=lambda index: -float(qualities[index]),
        )[:max_per_frame]
        for index in ranked:
            result[pos].append(
                {
                    "record_index": int(index),
                    "obj_id": -1,
                    "mask": masks[index],
                    "token": tokens[index],
                    "aux": np.zeros(64, dtype=np.float16),
                    "quality": float(qualities[index]),
                    "object_logit": 0.0,
                }
            )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--sam3-dir", type=Path, default=DEFAULT_SAM3_DIR)
    parser.add_argument("--amg-dir", type=Path, default=DEFAULT_AMG_DIR)
    parser.add_argument(
        "--frozen-p1-dir", type=Path, default=DEFAULT_FROZEN_P1
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="*", default=[1, 2, 3, 4])
    parser.add_argument("--clip-len", type=int, default=8)
    parser.add_argument("--max-sam3-per-frame", type=int, default=24)
    parser.add_argument("--max-amg-per-frame", type=int, default=32)
    parser.add_argument("--task-indices", type=int, nargs="*")
    parser.add_argument("--max-tasks", type=int, default=0)
    args = parser.parse_args()

    tasks = json.loads(args.tasks.read_text())
    frozen_tasks = json.loads(
        (args.frozen_p1_dir / "tasks.json").read_text()
    )
    frozen_key_to_index = {
        (str(task["video"]), str(task["exp_id"])): index
        for index, task in enumerate(frozen_tasks)
    }
    meta = json.loads(
        (DATA_ROOT / "meta_expressions.json").read_text()
    )["videos"]
    mask_dict = json.loads(
        (DATA_ROOT / "mask_dict.json").read_text()
    )
    if args.task_indices:
        indices = sorted(set(int(x) for x in args.task_indices))
    else:
        selected_folds = set(int(x) for x in args.folds)
        indices = [
            index
            for index, task in enumerate(tasks)
            if task.get("fold") in selected_folds
        ]
    if args.max_tasks:
        indices = indices[: args.max_tasks]

    clip_dir = args.out_dir / "clips"
    clip_dir.mkdir(parents=True, exist_ok=True)
    index_path = args.out_dir / "clip_index.jsonl"
    index_path.write_text("")
    summary_path = args.out_dir / "dataset_summary.json"
    started = time.monotonic()
    clip_count = 0
    node_count = 0
    errors = []

    for order, task_index in enumerate(indices, start=1):
        task = tasks[task_index]
        try:
            video = str(task["video"])
            exp_id = str(task["exp_id"])
            expression = str(task["expression"])
            p1 = np.load(task["full_path"], allow_pickle=True)
            p1_masks = unpack_96(p1["masks"])
            p1_identity = p1["identity"].astype(np.float16)
            p1_quality = p1["quality"].astype(np.float32)
            n_frames = min(
                int(task.get("frames") or len(p1_masks)),
                len(p1_masks),
            )
            anno_ids = [
                str(x)
                for x in meta[video]["expressions"][exp_id].get(
                    "anno_id", []
                )
            ]
            frozen_index = frozen_key_to_index[(video, exp_id)]
            frozen = np.load(
                args.frozen_p1_dir
                / "task_masks"
                / f"{frozen_index:04d}.npz",
                allow_pickle=False,
            )
            frozen_masks = np.unpackbits(
                frozen["p1_masks"].astype(np.uint8),
                axis=-1,
            )[..., :96].astype(bool)
            sam3 = load_sam3_by_frame(
                args.sam3_dir
                / f"task_{task_index:04d}_sam3_masks.npz",
                args.max_sam3_per_frame,
            )
            amg = load_amg_by_frame(
                args.amg_dir
                / f"task_{task_index:04d}_zoom_amg.npz",
                args.max_amg_per_frame,
            )

            for clip_index, start in enumerate(
                range(0, n_frames, args.clip_len)
            ):
                positions = list(
                    range(
                        start,
                        min(start + args.clip_len, n_frames),
                    )
                )
                node_frame = []
                node_source = []
                node_id = []
                node_record_idx = []
                node_token = []
                node_aux = []
                node_geom = []
                node_mask16 = []
                node_iou = []
                node_instance_iou = []
                frame_present = []
                frame_max_iou = []
                frame_p1_jf = []

                for relative_frame, pos in enumerate(positions):
                    targets = gt_instances_96(
                        mask_dict, anno_ids, pos
                    )
                    target_union = union_mask(targets)
                    frame_present.append(int(bool(targets)))
                    frame_max_iou.append(0.0)
                    frame_p1_jf.append(
                        float(
                            score_masks_fast(
                                target_union,
                                frozen_masks[pos][None],
                            )[2][0]
                        )
                    )

                    def add_node(
                        source: int,
                        source_id: int,
                        record_index: int,
                        mask: np.ndarray,
                        token: np.ndarray,
                        aux: np.ndarray,
                        quality: float,
                        object_logit: float,
                    ) -> None:
                        if not mask.any():
                            return
                        instance_value = max_iou(mask, targets)
                        value = iou(mask, target_union)
                        geom = mask_geometry(mask)
                        frame_max_iou[-1] = max(
                            frame_max_iou[-1], value
                        )
                        node_frame.append(relative_frame)
                        node_source.append(source)
                        node_id.append(source_id)
                        node_record_idx.append(record_index)
                        node_token.append(token)
                        node_aux.append(aux)
                        node_geom.append(
                            [
                                geom[0],
                                geom[1],
                                geom[2],
                                geom[3],
                                geom[4],
                                geom[5],
                                float(quality),
                                float(object_logit),
                                float(quality),
                                1.0,
                            ]
                        )
                        node_mask16.append(downsample16(mask))
                        node_iou.append(value)
                        node_instance_iou.append(instance_value)

                    for branch in range(4):
                        add_node(
                            0,
                            branch,
                            branch,
                            p1_masks[pos, branch],
                            p1_identity[pos, branch],
                            np.zeros(64, dtype=np.float16),
                            float(p1_quality[pos, branch]),
                            0.0,
                        )
                    for candidate in sam3.get(pos, []):
                        add_node(
                            1,
                            int(candidate["obj_id"]),
                            int(candidate["record_index"]),
                            candidate["mask"],
                            candidate["token"],
                            candidate["aux"],
                            float(candidate["quality"]),
                            float(candidate["object_logit"]),
                        )
                    for candidate in amg.get(pos, []):
                        add_node(
                            2,
                            int(candidate["obj_id"]),
                            int(candidate["record_index"]),
                            candidate["mask"],
                            candidate["token"],
                            candidate["aux"],
                            float(candidate["quality"]),
                            float(candidate["object_logit"]),
                        )
                    keep_mask = frozen_masks[pos]
                    if keep_mask.any():
                        overlaps = [
                            iou(keep_mask, p1_masks[pos, branch])
                            for branch in range(4)
                        ]
                        keep_branch = int(np.argmax(overlaps))
                        add_node(
                            3,
                            -1,
                            -1,
                            keep_mask,
                            p1_identity[pos, keep_branch],
                            np.zeros(64, dtype=np.float16),
                            float(p1_quality[pos, keep_branch]),
                            0.0,
                        )

                if not node_frame:
                    continue
                clip_path = clip_dir / (
                    f"task_{task_index:04d}_clip_{clip_index:03d}.npz"
                )
                np.savez_compressed(
                    clip_path,
                    node_frame=np.asarray(
                        node_frame, dtype=np.int8
                    ),
                    node_source=np.asarray(
                        node_source, dtype=np.uint8
                    ),
                    node_id=np.asarray(node_id, dtype=np.int16),
                    node_record_idx=np.asarray(
                        node_record_idx, dtype=np.int32
                    ),
                    node_token=np.stack(
                        node_token, axis=0
                    ).astype(np.float16),
                    node_aux=np.stack(
                        node_aux, axis=0
                    ).astype(np.float16),
                    node_geom=np.asarray(
                        node_geom, dtype=np.float32
                    ),
                    node_mask16=np.stack(
                        node_mask16, axis=0
                    ).astype(np.uint8),
                    node_iou=np.asarray(
                        node_iou, dtype=np.float32
                    ),
                    node_instance_iou=np.asarray(
                        node_instance_iou, dtype=np.float32
                    ),
                    frame_present=np.asarray(
                        frame_present, dtype=np.uint8
                    ),
                    frame_max_iou=np.asarray(
                        frame_max_iou, dtype=np.float32
                    ),
                    frame_p1_jf=np.asarray(
                        frame_p1_jf, dtype=np.float32
                    ),
                    frame_gt_present=np.asarray(
                        frame_present, dtype=np.uint8
                    ),
                    positions=np.asarray(
                        positions, dtype=np.int16
                    ),
                )
                row = {
                    "task": task_index,
                    "fold": task.get("fold"),
                    "video": video,
                    "exp_id": exp_id,
                    "expression": expression,
                    "clip_index": clip_index,
                    "positions": positions,
                    "clip_path": str(clip_path),
                    "nodes": len(node_frame),
                    "positive_nodes": int(
                        sum(value >= 0.5 for value in node_iou)
                    ),
                    "frame_present": frame_present,
                    "frame_max_iou": frame_max_iou,
                    "frame_p1_jf": frame_p1_jf,
                }
                with index_path.open(
                    "a", encoding="utf-8"
                ) as handle:
                    handle.write(json.dumps(row) + "\n")
                clip_count += 1
                node_count += len(node_frame)
        except Exception as exc:
            errors.append(
                {
                    "task": task_index,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

        if order % 10 == 0 or order == len(indices):
            summary = {
                "version": "clip_set_selector_dataset_v2",
                "selected_tasks": len(indices),
                "processed_tasks": order,
                "clips": clip_count,
                "nodes": node_count,
                "error_count": len(errors),
                "errors": errors[-20:],
                "elapsed_s": time.monotonic() - started,
            }
            summary_path.write_text(
                json.dumps(summary, indent=2) + "\n"
            )
            print(json.dumps(summary), flush=True)

    print(
        json.dumps(
            {
                "stage": "done",
                "clips": clip_count,
                "nodes": node_count,
                "errors": len(errors),
                "elapsed_s": time.monotonic() - started,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
