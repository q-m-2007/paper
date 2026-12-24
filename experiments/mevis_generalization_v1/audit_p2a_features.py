"""Inspect whether existing P2 features separate useful from harmful A actions."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from pycocotools import mask as coco

from evaluate_fresh_cache import frame_jf, gt_mask, read, unpack_masks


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
    fv = np.load(
        args.work / "main/p2/feature_views_b/feature_views.npz",
        allow_pickle=True,
    )
    features = fv["x_semantic_stable"].astype(np.float32)
    names = [str(x) for x in fv["feature_names_semantic_stable"]]
    a_selected = p2["a_selected"].astype(bool)
    task_id = p2["task_id"].astype(np.int32)
    frame_pos = p2["frame_pos"].astype(np.int32)
    train_root = root / "data/MeViS_v1/train"
    meta = read(train_root / "meta_expressions.json")["videos"]
    mask_dict = read(train_root / "mask_dict.json")
    rows = np.flatnonzero(a_selected)

    records = []
    for row in rows:
        ti = int(task_id[row])
        pos = int(frame_pos[row])
        task = tasks[ti]
        video, exp_id = str(task["video"]), str(task["exp_id"])
        anno_ids = [
            str(x)
            for x in meta[video]["expressions"][exp_id]["anno_id"]
        ]
        with np.load(
            args.work / f"main/p2/k8_always/task_masks/{ti:04d}.npz",
            allow_pickle=True,
        ) as archive:
            always = unpack_masks(archive["always_masks"])[pos]
        gt = gt_mask(mask_dict, anno_ids, pos)
        empty = np.zeros_like(always)
        utility = (
            frame_jf(always, gt, db_eval_iou, db_eval_boundary)
            - frame_jf(empty, gt, db_eval_iou, db_eval_boundary)
        )
        records.append(
            {
                "row": int(row),
                "task": ti,
                "pos": pos,
                "utility": float(utility),
                "gt_present": bool(gt.any()),
                "always_area": int(always.sum()),
                "features": features[row],
            }
        )

    utilities = np.asarray([x["utility"] for x in records])
    report = {
        "version": "mevis_fresh70_p2a_feature_audit_v1",
        "actions": len(records),
        "utility": {
            "positive": int((utilities > 0).sum()),
            "negative": int((utilities < 0).sum()),
            "zero": int((utilities == 0).sum()),
            "mean": float(utilities.mean()),
            "sum": float(utilities.sum()),
            "gt_present": int(sum(x["gt_present"] for x in records)),
        },
        "feature_correlations": [],
        "top_positive": [],
        "top_negative": [],
    }
    for i, name in enumerate(names):
        values = np.asarray([x["features"][i] for x in records])
        if not np.isfinite(values).all() or values.std() <= 1e-8:
            corr = 0.0
        else:
            corr = float(np.corrcoef(values, utilities)[0, 1])
        report["feature_correlations"].append(
            {
                "index": i,
                "name": name,
                "pearson": corr,
                "mean_positive": float(values[utilities > 0].mean())
                if (utilities > 0).any()
                else None,
                "mean_negative": float(values[utilities < 0].mean())
                if (utilities < 0).any()
                else None,
            }
        )
    report["feature_correlations"].sort(
        key=lambda x: abs(x["pearson"]), reverse=True
    )
    order = np.argsort(utilities)
    for index in order[::-1][:20]:
        item = records[int(index)]
        report["top_positive"].append(
            {
                "row": item["row"],
                "task": item["task"],
                "pos": item["pos"],
                "utility": item["utility"],
                "gt_present": item["gt_present"],
            }
        )
    for index in order[:20]:
        item = records[int(index)]
        report["top_negative"].append(
            {
                "row": item["row"],
                "task": item["task"],
                "pos": item["pos"],
                "utility": item["utility"],
                "gt_present": item["gt_present"],
            }
        )
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["utility"], indent=2))
    print(json.dumps(report["feature_correlations"][:20], indent=2))


if __name__ == "__main__":
    main()
