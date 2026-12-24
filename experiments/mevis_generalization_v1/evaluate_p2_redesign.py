"""Counterfactual evaluation of short-gap P2-A and residual-only P2-B."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco

from evaluate_fresh_cache import (
    bootstrap,
    frame_jf,
    gt_mask,
    read,
    unpack_masks,
)


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def summarize(name: str, scores: np.ndarray, p1: np.ndarray, actions: int):
    paired = scores - p1
    order = np.argsort(paired)[::-1]
    return {
        "name": name,
        "jf": float(scores.mean()),
        "delta_vs_p1": float(paired.mean()),
        "ci95": bootstrap(paired),
        "median_delta": float(np.median(paired)),
        "improved_gt_0_5": int((paired > 0.5).sum()),
        "regressed_lt_minus_0_5": int((paired < -0.5).sum()),
        "drop_top1_delta": float(np.delete(paired, order[:1]).mean()),
        "drop_top3_delta": float(np.delete(paired, order[:3]).mean()),
        "drop_top5_delta": float(np.delete(paired, order[:5]).mean()),
        "actions": int(actions),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root", type=Path, default=Path("/mnt/data0/qiaomai/Documents")
    )
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    root = args.root
    sys.path.insert(0, str(root / "code/SAMWISE"))
    from tools.metrics import db_eval_boundary, db_eval_iou

    tasks = read(args.work / "main/p1/tasks.json")
    p2 = np.load(args.work / "main/p2/p2_actions.npz", allow_pickle=True)
    a_orig = p2["a_selected"].astype(bool)
    b_orig = p2["b_selected"].astype(bool)
    offsets = np.r_[0, np.cumsum([int(t["frames"]) for t in tasks])]

    train_root = root / "data/MeViS_v1/train"
    meta = read(train_root / "meta_expressions.json")["videos"]
    mask_dict = read(train_root / "mask_dict.json")

    names = (
        "p1",
        "current_ab",
        "a_short2",
        "a_short4",
        "a_short2_b_current",
        "b_residual_r2_q50",
        "b_residual_r2_q100",
        "a_short2_b_residual_r2_q50",
        "a_short4_b_residual_r2_q50",
    )
    scores = {name: np.zeros(len(tasks), dtype=np.float64) for name in names}
    counts = {name: 0 for name in names}

    for ti, task in enumerate(tasks):
        lo, hi = int(offsets[ti]), int(offsets[ti + 1])
        video, exp_id = str(task["video"]), str(task["exp_id"])
        frames = meta[video]["frames"]
        anno_ids = [str(x) for x in meta[video]["expressions"][exp_id]["anno_id"]]
        with np.load(
            args.work / f"main/p2/k8_always/task_masks/{ti:04d}.npz",
            allow_pickle=True,
        ) as archive:
            p1_masks = unpack_masks(archive["p1_masks"])
            always_masks = unpack_masks(archive["always_masks"])
        seen = False
        gap_age = None
        values = {name: [] for name in names}
        for pos in range(len(frames)):
            row = lo + pos
            base = p1_masks[pos]
            always = always_masks[pos]
            if base.any():
                seen = True
                gap_age = 0
            elif seen:
                gap_age = 1 if gap_age is None else gap_age + 1
            else:
                gap_age = None

            a2 = bool(a_orig[row] and seen and gap_age is not None and gap_age <= 2)
            a4 = bool(a_orig[row] and seen and gap_age is not None and gap_age <= 4)
            residual = always & dilate(base, 2)
            added = residual & ~base
            base_area = max(int(base.sum()), 1)
            q50 = bool(
                b_orig[row]
                and int(added.sum()) <= 0.50 * base_area
            )
            q100 = bool(
                b_orig[row]
                and int(added.sum()) <= 1.00 * base_area
            )

            preds = {
                "p1": base,
                "current_ab": (
                    always if a_orig[row]
                    else (base | always if b_orig[row] else base)
                ),
                "a_short2": always if a2 else base,
                "a_short4": always if a4 else base,
                "a_short2_b_current": (
                    always if a2 else (base | always if b_orig[row] else base)
                ),
                "b_residual_r2_q50": (
                    base | residual if q50 else base
                ),
                "b_residual_r2_q100": (
                    base | residual if q100 else base
                ),
                "a_short2_b_residual_r2_q50": (
                    always if a2 else (base | residual if q50 else base)
                ),
                "a_short4_b_residual_r2_q50": (
                    always if a4 else (base | residual if q50 else base)
                ),
            }
            for name, pred in preds.items():
                if name != "p1" and not np.array_equal(pred, base):
                    counts[name] += 1
                gt = gt_mask(mask_dict, anno_ids, pos)
                values[name].append(
                    frame_jf(pred, gt, db_eval_iou, db_eval_boundary)
                )
        for name in names:
            scores[name][ti] = float(np.mean(values[name]))

    report = {
        "version": "mevis_fresh70_p2_redesign_v1",
        "protocol": {
            "videos": len(tasks),
            "metric": "96x96 proxy J&F, expression/video macro",
            "a_short": "seen committed P1 target and causal gap_age <= threshold",
            "b_residual": "B action adds only always-shadow pixels within 2px dilation of P1 and bounded area",
            "gt_used_only_for_evaluation": True,
        },
        "variants": [
            summarize(name, scores[name], scores["p1"], counts[name])
            for name in names
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["variants"], indent=2))


if __name__ == "__main__":
    main()
