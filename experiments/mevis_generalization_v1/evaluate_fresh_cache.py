"""Evaluate frozen P1/P2 action variants on the isolated fresh70 split."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco


def read(path: Path):
    return json.loads(path.read_text())


def unpack_masks(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed, axis=-1).reshape(
        len(packed), 96, 96
    ).astype(bool)


def gt_mask(mask_dict: dict, anno_ids: list[str], pos: int) -> np.ndarray:
    native = None
    for anno in anno_ids:
        seq = mask_dict[str(anno)]
        encoded = seq[pos] if pos < len(seq) else None
        if encoded is None:
            continue
        cur = coco.decode(encoded).astype(bool)
        native = cur if native is None else native | cur
    if native is None:
        return np.zeros((96, 96), dtype=bool)
    return (
        cv2.resize(
            native.astype(np.uint8),
            (96, 96),
            interpolation=cv2.INTER_NEAREST,
        )
        > 0
    )


def frame_jf(pred: np.ndarray, gt: np.ndarray, iou_fn, boundary_fn) -> float:
    if not pred.any() and not gt.any():
        return 100.0
    if not pred.any() or not gt.any():
        return 0.0
    j = float(iou_fn(gt[None], pred[None])[0])
    f = float(boundary_fn(gt[None], pred[None])[0])
    return 50.0 * (j + f)


def bootstrap(values: np.ndarray, seed=20261225) -> list[float]:
    rng = np.random.default_rng(seed)
    draw = values[
        rng.integers(0, len(values), (10000, len(values)))
    ].mean(1)
    return np.quantile(draw, [0.025, 0.975]).tolist()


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
    action = p2["p2_action"].astype(np.int8)
    a_selected = p2["a_selected"].astype(bool)
    b_selected = p2["b_selected"].astype(bool)
    task_id = p2["task_id"].astype(np.int32)
    frame_pos = p2["frame_pos"].astype(np.int32)
    if not (len(tasks) == 70 and len(action) == 9583):
        raise ValueError((len(tasks), len(action)))

    train_root = root / "data/MeViS_v1/train"
    meta = read(train_root / "meta_expressions.json")["videos"]
    mask_dict = read(train_root / "mask_dict.json")
    variants = ("p1_only", "p1_p2_a", "p1_p2_b", "p1_p2_ab")
    scores = {name: np.zeros(len(tasks), dtype=np.float64) for name in variants}

    offsets = np.r_[0, np.cumsum([int(t["frames"]) for t in tasks])]
    for ti, task in enumerate(tasks):
        lo, hi = int(offsets[ti]), int(offsets[ti + 1])
        if not (
            np.array_equal(task_id[lo:hi], np.full(hi - lo, ti))
            and np.array_equal(frame_pos[lo:hi], np.arange(hi - lo))
        ):
            raise ValueError(("p2 ordering", ti))
        video, exp_id = str(task["video"]), str(task["exp_id"])
        frames = meta[video]["frames"]
        anno_ids = [str(x) for x in meta[video]["expressions"][exp_id]["anno_id"]]
        with np.load(
            args.work / f"main/p2/k8_always/task_masks/{ti:04d}.npz",
            allow_pickle=True,
        ) as archive:
            p1_masks = unpack_masks(archive["p1_masks"])
            always_masks = unpack_masks(archive["always_masks"])
        if len(p1_masks) != len(frames):
            raise ValueError((ti, len(p1_masks), len(frames)))
        values = {name: [] for name in variants}
        for pos in range(len(frames)):
            gt = gt_mask(mask_dict, anno_ids, pos)
            base = p1_masks[pos]
            preds = {
                "p1_only": base,
                "p1_p2_a": always_masks[pos] if a_selected[lo + pos] else base,
                "p1_p2_b": (base | always_masks[pos]) if b_selected[lo + pos] else base,
                "p1_p2_ab": (
                    always_masks[pos]
                    if action[lo + pos] == 1
                    else (
                        base | always_masks[pos]
                        if action[lo + pos] == 2
                        else base
                    )
                ),
            }
            for name, pred in preds.items():
                values[name].append(
                    frame_jf(pred, gt, db_eval_iou, db_eval_boundary)
                )
        for name in variants:
            scores[name][ti] = float(np.mean(values[name]))

    paired = {
        "a_vs_p1": scores["p1_p2_a"] - scores["p1_only"],
        "b_vs_p1": scores["p1_p2_b"] - scores["p1_only"],
        "ab_vs_p1": scores["p1_p2_ab"] - scores["p1_only"],
    }
    report = {
        "version": "mevis_fresh70_frozen_p1p2_eval_v1",
        "protocol": {
            "videos": len(tasks),
            "expressions": len(tasks),
            "frames": len(action),
            "mask_resolution": 96,
            "metric": "96x96 proxy J&F; expression/video macro",
            "gt_used_only_for_evaluation": True,
            "valid_u_used": False,
            "official_valid_used": False,
        },
        "metrics": {
            name: {
                "jf": float(scores[name].mean()),
                "by_video_std": float(scores[name].std()),
            }
            for name in variants
        },
        "paired_deltas": {
            name: {
                "mean": float(values.mean()),
                "ci95": bootstrap(values),
                "improved": int((values > 0.5).sum()),
                "regressed": int((values < -0.5).sum()),
            }
            for name, values in paired.items()
        },
        "action_counts": {
            "p2_a": int(a_selected.sum()),
            "p2_b": int(b_selected.sum()),
            "p2_total": int((action > 0).sum()),
        },
        "per_expression": {
            **{
                name: scores[name].tolist()
                for name in variants
            },
            "video": [str(t["video"]) for t in tasks],
            "expression": [str(t["expression"]) for t in tasks],
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["metrics"], indent=2))
    print(json.dumps(report["paired_deltas"], indent=2))


if __name__ == "__main__":
    main()
