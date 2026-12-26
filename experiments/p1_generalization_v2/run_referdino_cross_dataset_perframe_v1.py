#!/usr/bin/env python3
"""Run the causal ReferDINO per-frame Base->Fresh screen on DAVIS/YTVOS."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from pycocotools import mask as coco


PATH_CONFIG = {
    "davis": {
        "report": Path(
            "/mnt/data0/qiaomai/Documents/reports/"
            "p1p2_zero_empty_cross_dataset_v1/davis/main/p1"
        ),
        "data_root": Path(
            "/mnt/data0/qiaomai/Documents/data/ref-davis/valid"
        ),
        "meta": Path(
            "/mnt/data0/qiaomai/Documents/data/ref-davis/"
            "meta_expressions/valid/meta_expressions.json"
        ),
        "annotations": Path(
            "/mnt/data0/qiaomai/Documents/data/ref-davis/valid/Annotations"
        ),
    },
    "ytvos": {
        "report": Path(
            "/mnt/data0/qiaomai/Documents/reports/"
            "p1p2_zero_empty_cross_dataset_v1/ytvos/main/p1"
        ),
        "data_root": Path(
            "/mnt/data0/qiaomai/Documents/data/ref-youtube-vos-1fps/valid"
        ),
        "meta": Path(
            "/mnt/data0/qiaomai/Documents/data/ref-youtube-vos-1fps/"
            "meta_expressions/valid/meta_expressions.json"
        ),
        "annotations": Path(
            "/mnt/data0/qiaomai/Documents/data/ref-youtube-vos/"
            "valid/Annotations"
        ),
    },
    "mevis793": {
        "report": Path(
            "/mnt/data0/qiaomai/Documents/reports/"
            "gdino_swinb_aligned_valid793_v1"
        ),
        "data_root": Path(
            "/mnt/data0/qiaomai/Documents/data/MeViS_v1/valid_u"
        ),
        "meta": Path(
            "/mnt/data0/qiaomai/Documents/data/MeViS_v1/"
            "valid_u/meta_expressions.json"
        ),
        "mask_dict": Path(
            "/mnt/data0/qiaomai/Documents/data/MeViS_v1/"
            "valid_u/mask_dict.json"
        ),
    },
}


def _fast_jf(gt: np.ndarray, pred: np.ndarray) -> float:
    gt = gt.astype(bool)
    pred = pred.astype(bool)
    inter = np.count_nonzero(gt & pred)
    union = np.count_nonzero(gt | pred)
    j = float(inter / union) if union else 1.0

    def boundary(mask):
        pad = np.pad(mask, 1)
        core = pad[1:-1, 1:-1]
        eroded = (
            core
            & pad[:-2, 1:-1]
            & pad[2:, 1:-1]
            & pad[1:-1, :-2]
            & pad[1:-1, 2:]
        )
        return core & ~eroded

    def dilate(mask):
        pad = np.pad(mask, 1)
        out = np.zeros_like(mask)
        h, w = mask.shape
        for dy in range(3):
            for dx in range(3):
                out |= pad[dy : dy + h, dx : dx + w]
        return out

    bg, bp = boundary(gt), boundary(pred)
    dg, dp = dilate(bg), dilate(bp)
    bg_n = int(bg.sum())
    bp_n = int(bp.sum())
    precision = int((bp & dg).sum()) / max(bp_n, 1)
    recall = int((bg & dp).sum()) / max(bg_n, 1)
    f = (
        2 * precision * recall / max(precision + recall, 1e-8)
        if bg_n or bp_n
        else 1.0
    )
    return float(50.0 * (j + f))


def _target_mask(
    dataset: str,
    annotations_root: Path,
    video: str,
    frame: str,
    obj_ids: list[int],
) -> np.ndarray:
    path = annotations_root / video / f"{frame}.png"
    with Image.open(path) as image:
        annotation = np.asarray(image)
    mask = np.isin(annotation, np.asarray(obj_ids, dtype=annotation.dtype))
    return (
        cv2.resize(
            mask.astype(np.uint8), (96, 96), interpolation=cv2.INTER_NEAREST
        )
        > 0
    )


def _mevis_target_mask(
    mask_dict: dict,
    anno_ids: list[str],
    position: int,
) -> np.ndarray:
    mask = np.zeros((96, 96), dtype=bool)
    for anno_id in anno_ids:
        sequence = mask_dict.get(str(anno_id))
        if (
            not isinstance(sequence, list)
            or position >= len(sequence)
            or sequence[position] is None
        ):
            continue
        full = coco.decode(sequence[position]).astype(np.uint8)
        mask |= (
            cv2.resize(
                full, (96, 96), interpolation=cv2.INTER_NEAREST
            )
            > 0
        )
    return mask


def _unpack(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(np.asarray(packed, dtype=np.uint8), axis=-1)[
        ..., :96
    ].astype(bool)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=("davis", "ytvos", "mevis793"),
        required=True,
    )
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in {"2", "3"}:
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be 2 or 3")
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("invalid shard index")

    script_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(script_dir))
    from probe_referdino_external_v1 import (
        SOURCE_ROOT,
        VENDOR_ROOT,
        _build_model,
        _load_cfg,
        _load_clip,
        _run_once,
    )
    sys.path.insert(0, str(VENDOR_ROOT))
    sys.path.insert(0, str(SOURCE_ROOT))

    paths = PATH_CONFIG[args.dataset]
    report_root = paths["report"]
    tasks = json.loads((report_root / "tasks.json").read_text())
    meta_expr = json.loads(paths["meta"].read_text())["videos"]
    packed_data = np.load(report_root / "packed.npz", allow_pickle=True)
    packed_meta = packed_data["meta"]
    packed_masks = packed_data["masks"]
    decision_path = (
        report_root / "decisions_d17.npz"
        if args.dataset == "mevis793"
        else report_root / "decisions.npz"
    )
    decisions = np.load(decision_path, allow_pickle=True)["combined"]
    mask_dict = (
        json.loads(paths["mask_dict"].read_text())
        if args.dataset == "mevis793"
        else None
    )

    candidates = []
    skipped_not_base = 0
    skipped_no_low_overlap = 0
    for row, (task_id, block, count) in enumerate(packed_meta):
        task_id = int(task_id)
        block = int(block)
        count = int(count)
        codes = decisions[row, :count].astype(int)
        if not np.all(codes == 0):
            skipped_not_base += 1
            continue
        branch = _unpack(packed_masks[row, :count])  # [T,4,96,96]
        base = branch[:, 0].reshape(count, -1)
        fresh = branch[:, 1].reshape(count, -1)
        inter = np.logical_and(base, fresh).sum(axis=1)
        union = np.logical_or(base, fresh).sum(axis=1)
        iou = np.where(
            fresh.any(axis=1), inter / np.maximum(union, 1), 1.0
        )
        if not np.any(iou < 0.1):
            skipped_no_low_overlap += 1
            continue
        candidates.append((row, task_id, block, count, codes))
    candidates = candidates[args.shard_index :: args.shard_count]
    if args.limit > 0:
        candidates = candidates[: args.limit]

    cfg = _load_cfg()
    started = time.monotonic()
    model = _build_model(cfg)
    print(
        json.dumps(
            {
                "stage": "model_ready",
                "dataset": args.dataset,
                "selected": len(candidates),
                "skipped_not_base": skipped_not_base,
                "skipped_no_low_overlap": skipped_no_low_overlap,
                "elapsed_s": round(time.monotonic() - started, 2),
            }
        ),
        flush=True,
    )

    records = []
    for local_index, (row, task_id, block, count, codes) in enumerate(
        candidates
    ):
        task = tasks[task_id]
        video = str(task["video"])
        source_exp_id = str(
            task.get("source_exp_id", task["exp_id"])
        )
        expression = str(task["expression"])
        video_meta = meta_expr[video]
        frames = video_meta["frames"][block * 8 : block * 8 + count]
        if len(frames) != count:
            raise RuntimeError(
                ("frame count mismatch", args.dataset, task_id, block, count)
            )
        expression_meta = video_meta["expressions"][source_exp_id]
        obj_value = expression_meta.get("obj_id")
        obj_ids = (
            (
                [int(value) for value in obj_value]
                if isinstance(obj_value, list)
                else [int(obj_value)]
            )
            if obj_value is not None
            else []
        )
        anno_ids = [
            str(value) for value in expression_meta.get("anno_id", [])
        ]
        clip, sizes = _load_clip(paths["data_root"], video, frames)
        branch = _unpack(packed_masks[row, :count])  # [T,4,96,96]
        inference = _run_once(
            model,
            cfg,
            clip,
            expression,
            None,
            sizes,
            branch_masks=branch,
        )
        returned_scores = np.sort(
            np.asarray(inference["returned_query_scores"], dtype=np.float64)
        )
        query_margin = float(returned_scores[-1] - returned_scores[-2])
        base_jf = []
        fresh_jf = []
        base_fresh_iou = []
        for frame_index, frame in enumerate(frames):
            if args.dataset == "mevis793":
                gt = _mevis_target_mask(
                    mask_dict, anno_ids, block * 8 + frame_index
                )
            else:
                gt = _target_mask(
                    args.dataset,
                    paths["annotations"],
                    video,
                    frame,
                    obj_ids,
                )
            base_jf.append(_fast_jf(gt, branch[frame_index, 0]))
            fresh_jf.append(_fast_jf(gt, branch[frame_index, 1]))
            base_flat = branch[frame_index, 0].reshape(-1)
            fresh_flat = branch[frame_index, 1].reshape(-1)
            union = int(np.logical_or(base_flat, fresh_flat).sum())
            base_fresh_iou.append(
                float(
                    np.logical_and(base_flat, fresh_flat).sum()
                    / max(union, 1)
                )
                if fresh_flat.any()
                else 1.0
            )
        records.append(
            {
                "dataset": args.dataset,
                "row": int(row),
                "task_id": int(task_id),
                "video": video,
                "exp_id": str(task["exp_id"]),
                "source_exp_id": source_exp_id,
                "expression": expression,
                "block": block,
                "count": count,
                "task_frames": int(
                    task.get("frames", len(video_meta["frames"]))
                ),
                "positions": list(range(block * 8, block * 8 + count)),
                "obj_ids": obj_ids,
                "anno_ids": anno_ids,
                "old_codes": codes.tolist(),
                "query_margin": query_margin,
                "branch_similarity_per_frame": inference[
                    "branch_similarity_per_frame"
                ],
                "base_jf_per_frame": base_jf,
                "fresh_jf_per_frame": fresh_jf,
                "base_fresh_iou": base_fresh_iou,
            }
        )
        if (local_index + 1) % 20 == 0 or local_index + 1 == len(candidates):
            print(
                json.dumps(
                    {
                        "stage": "progress",
                        "dataset": args.dataset,
                        "done": local_index + 1,
                        "total": len(candidates),
                        "elapsed_s": round(time.monotonic() - started, 1),
                    }
                ),
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "dataset": args.dataset,
                "shard_index": args.shard_index,
                "shard_count": args.shard_count,
                "skipped_not_base": skipped_not_base,
                "skipped_no_low_overlap": skipped_no_low_overlap,
                "records": records,
            },
            indent=2,
        )
    )
    print(
        json.dumps(
            {
                "stage": "complete",
                "dataset": args.dataset,
                "records": len(records),
                "out": str(args.out),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
