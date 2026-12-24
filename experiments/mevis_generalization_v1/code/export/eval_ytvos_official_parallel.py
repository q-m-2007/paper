#!/usr/bin/env python3
"""Parallel expression-level wrapper around the frozen YTVOS scorer.

The scoring functions and resize/protocol details are imported from the
existing official-scorer wrapper. Only independent expressions are distributed
across processes.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def _score_one(payload):
    (
        samwise_root,
        data_root,
        pred_root,
        video,
        frames,
        exp_id,
        oids,
    ) = payload
    if samwise_root not in sys.path:
        sys.path.insert(0, samwise_root)
    from experiments.eval_ytvos_official import (
        IMAGE_SIZE,
        calc_boundary,
        calc_iou,
    )

    gt_dir = Path(data_root) / "valid/Annotations" / video
    pred_dir = Path(pred_root) / video / str(exp_id)
    je, fe = [], []
    for frame in frames[1:]:
        gt_path = gt_dir / f"{frame}.png"
        pred_path = pred_dir / f"{frame}.png"
        if not (gt_path.exists() and pred_path.exists()):
            continue
        with Image.open(gt_path) as gt_image:
            gt_size = gt_image.size
            gt_array = np.asarray(gt_image)
        with Image.open(pred_path) as pred_image:
            if pred_image.size != gt_size:
                pred_image = pred_image.resize(
                    gt_size, resample=Image.NEAREST
                )
            pred_array = np.asarray(pred_image) > 0
            width, height = gt_size
            if width < height:
                height = int(IMAGE_SIZE * height / width)
            else:
                width = int(IMAGE_SIZE * width / height)
            pred_scaled = (
                np.asarray(
                    pred_image.resize(
                        (width, height), resample=Image.NEAREST
                    )
                )
                > 0
            )
        with Image.open(gt_path) as gt_image:
            gt_scaled_image = gt_image.resize(
                (width, height), resample=Image.NEAREST
            )
            gt_scaled = np.asarray(gt_scaled_image)
        truth = np.zeros(gt_array.shape, dtype=bool)
        truth_scaled = np.zeros(gt_scaled.shape, dtype=bool)
        for object_id in oids:
            truth |= gt_array == object_id
            truth_scaled |= gt_scaled == object_id
        je.append(calc_iou(truth, pred_array))
        fe.append(calc_boundary(truth_scaled, pred_scaled))
    if not je:
        return None
    return video, exp_id, len(je), float(np.mean(je)), float(np.mean(fe))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--pred", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--samwise-root", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    data_root = Path(args.root)
    meta_path = (
        data_root / "meta_expressions/valid/meta_expressions.json"
    )
    # The prepared YTVOS view retains the dataset metadata at its root.
    if not meta_path.exists():
        meta_path = data_root / "meta_expressions.json"
    meta = json.loads(meta_path.read_text())["videos"]
    payloads = []
    for video, video_data in meta.items():
        for exp_id, expression in video_data["expressions"].items():
            raw_ids = expression["obj_id"]
            if not isinstance(raw_ids, (list, tuple)):
                raw_ids = [raw_ids]
            payloads.append(
                (
                    args.samwise_root,
                    str(data_root),
                    args.pred,
                    video,
                    video_data["frames"],
                    exp_id,
                    [int(value) for value in raw_ids],
                )
            )
    if args.limit:
        payloads = payloads[: args.limit]

    context = mp.get_context("fork")
    with context.Pool(processes=max(1, args.workers)) as pool:
        rows = pool.map(_score_one, payloads)
    rows = [row for row in rows if row is not None]
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        handle.write("video,exp_id,frames_used,J,F,JF\n")
        for video, exp_id, used, j, f in rows:
            handle.write(
                f"{video},{exp_id},{used},{j:.6f},{f:.6f},"
                f"{(j + f) / 2:.6f}\n"
            )
    skipped = len(payloads) - len(rows)
    print(f"评测表达式 {len(rows)} 条，跳过 {skipped} 条（缺 GT 或预测）")
    if rows:
        j = float(np.mean([row[3] for row in rows]))
        f = float(np.mean([row[4] for row in rows]))
        print(
            f"J = {j * 100:.2f}  F = {f * 100:.2f}  "
            f"J&F = {(j + f) / 2 * 100:.2f}"
        )
        print("论文（官方服务器口径）: J 67.8 / F 70.6 / J&F 69.2")


if __name__ == "__main__":
    main()
