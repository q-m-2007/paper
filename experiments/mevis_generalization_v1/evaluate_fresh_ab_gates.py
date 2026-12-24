"""Evaluate frozen A/B gates on fresh70 action masks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np

from evaluate_fresh_cache import (
    bootstrap,
    frame_jf,
    gt_mask,
    read,
    unpack_masks,
)


def summarize(name, score, p1, actions):
    paired = score - p1
    order = np.argsort(paired)[::-1]
    return {
        "name": name,
        "jf": float(score.mean()),
        "delta_vs_p1": float(paired.mean()),
        "ci95": bootstrap(paired),
        "improved_gt_0_5": int((paired > 0.5).sum()),
        "regressed_lt_minus_0_5": int((paired < -0.5).sum()),
        "drop_top1": float(np.delete(paired, order[:1]).mean()),
        "drop_top3": float(np.delete(paired, order[:3]).mean()),
        "drop_top5": float(np.delete(paired, order[:5]).mean()),
        "actions": int(actions),
    }


def gate_mask(bundle, fv, base_mask):
    names = [str(x) for x in fv["feature_names_semantic_b_clip"]]
    index = [names.index(x) for x in bundle["common_features"]]
    rows = np.flatnonzero(base_mask)
    pred = bundle["model"].predict(
        fv["x_semantic_b_clip"][rows][:, index].astype(np.float32)
    )
    keep = pred >= float(bundle["threshold"])
    out = np.zeros(len(base_mask), dtype=bool)
    out[rows[keep]] = True
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root", type=Path, default=Path("/mnt/data0/qiaomai/Documents")
    )
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--a-gate", type=Path, required=True)
    ap.add_argument("--b-gate", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    root = args.root
    sys.path.insert(0, str(root / "code/SAMWISE"))
    from tools.metrics import db_eval_boundary, db_eval_iou

    fv = np.load(
        args.work / "main/p2/feature_views_b/feature_views.npz",
        allow_pickle=True,
    )
    p2 = np.load(args.work / "main/p2/p2_actions.npz", allow_pickle=True)
    a_orig = p2["a_selected"].astype(bool)
    b_orig = p2["b_selected"].astype(bool)
    a_keep = gate_mask(joblib.load(args.a_gate), fv, a_orig)
    b_keep = gate_mask(joblib.load(args.b_gate), fv, b_orig)

    tasks = read(args.work / "main/p1/tasks.json")
    offsets = np.r_[0, np.cumsum([int(t["frames"]) for t in tasks])]
    train_root = root / "data/MeViS_v1/train"
    meta = read(train_root / "meta_expressions.json")["videos"]
    mask_dict = read(train_root / "mask_dict.json")
    names = (
        "p1",
        "current_ab",
        "a_gate_b_current",
        "a_current_b_gate",
        "a_gate_b_gate",
        "a_gate_only",
        "b_gate_only",
    )
    scores = {name: np.zeros(len(tasks), dtype=np.float64) for name in names}
    counts = {name: 0 for name in names}
    for ti, task in enumerate(tasks):
        lo, hi = int(offsets[ti]), int(offsets[ti + 1])
        video, exp_id = str(task["video"]), str(task["exp_id"])
        frames = meta[video]["frames"]
        anno_ids = [
            str(x)
            for x in meta[video]["expressions"][exp_id]["anno_id"]
        ]
        with np.load(
            args.work / f"main/p2/k8_always/task_masks/{ti:04d}.npz",
            allow_pickle=True,
        ) as archive:
            p1_masks = unpack_masks(archive["p1_masks"])
            always_masks = unpack_masks(archive["always_masks"])
        values = {name: [] for name in names}
        for pos in range(len(frames)):
            row = lo + pos
            base = p1_masks[pos]
            always = always_masks[pos]
            union = base | always
            preds = {
                "p1": base,
                "current_ab": always if a_orig[row] else (union if b_orig[row] else base),
                "a_gate_b_current": always if a_keep[row] else (union if b_orig[row] else base),
                "a_current_b_gate": always if a_orig[row] else (union if b_keep[row] else base),
                "a_gate_b_gate": always if a_keep[row] else (union if b_keep[row] else base),
                "a_gate_only": always if a_keep[row] else base,
                "b_gate_only": union if b_keep[row] else base,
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
        "version": "mevis_fresh70_frozen_ab_gates_v1",
        "actions": {
            "a_original": int(a_orig.sum()),
            "a_kept": int(a_keep.sum()),
            "b_original": int(b_orig.sum()),
            "b_kept": int(b_keep.sum()),
        },
        "variants": [
            summarize(name, scores[name], scores["p1"], counts[name])
            for name in names
        ],
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
