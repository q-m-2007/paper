#!/usr/bin/env python3
"""Merge ReferDINO conflict probes and report branch-ranking metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def _metrics(records: list[dict]) -> dict:
    positive = np.asarray(
        [item["positive_mask"] for item in records], dtype=bool
    )
    quality = np.asarray(
        [item["quality_scores"] for item in records], dtype=np.float32
    )
    best_ious = np.asarray(
        [item["p1_best_ious"] for item in records], dtype=np.float32
    )
    ref_sims = np.asarray(
        [item["k8"]["branch_similarity_mean_iou"] for item in records],
        dtype=np.float32,
    )
    ref_pred = ref_sims.argmax(1)
    quality_pred = quality.argmax(1)
    ref_top1 = positive[np.arange(len(records)), ref_pred]
    quality_top1 = positive[np.arange(len(records)), quality_pred]
    y, score = [], []
    for row in range(len(records)):
        pos = np.flatnonzero(positive[row])
        neg = np.flatnonzero(~positive[row])
        for p_index in pos:
            for n_index in neg:
                y.extend([1, 0])
                score.extend(
                    [float(ref_sims[row, p_index]), float(ref_sims[row, n_index])]
                )
    auc = (
        float(roc_auc_score(y, score))
        if y and len(set(y)) == 2
        else None
    )
    hard = (best_ious < 0.1).any(axis=1)
    result = {
        "rows": len(records),
        "positive_branch_base_rate": float(positive.mean()),
        "quality_top1_positive": float(quality_top1.mean()),
        "ref_top1_positive": float(ref_top1.mean()),
        "ref_minus_quality": float(ref_top1.mean() - quality_top1.mean()),
        "ref_pairwise_auroc": auc,
        "hard_rows": int(hard.sum()),
        "hard_positive_branch_base_rate": float(positive[hard].mean())
        if hard.any()
        else None,
        "hard_quality_top1_positive": float(quality_top1[hard].mean())
        if hard.any()
        else None,
        "hard_ref_top1_positive": float(ref_top1[hard].mean())
        if hard.any()
        else None,
    }
    if records and "top1_iou_mean" in records[0]["k8"]:
        ref_gt = np.asarray(
            [item["k8"]["top1_iou_mean"] for item in records], dtype=np.float32
        )
        oracle_gt = np.asarray(
            [item["k8"]["returned_oracle_iou_mean"] for item in records],
            dtype=np.float32,
        )
        p1_best = best_ious.max(axis=1)
        result.update(
            {
                "ref_top1_gt_iou_mean": float(ref_gt.mean()),
                "ref_oracle_gt_iou_mean": float(oracle_gt.mean()),
                "p1_pool_best_gt_iou_mean": float(p1_best.mean()),
                "ref_beats_p1_pool_fraction": float(
                    (ref_gt > p1_best).mean()
                ),
                "ref_gt_iou_p10_p50_p90": [
                    float(x)
                    for x in np.quantile(ref_gt, [0.1, 0.5, 0.9])
                ],
            }
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    groups = []
    provenance = {}
    for path in args.shards:
        data = json.loads(path.read_text())
        provenance[str(path)] = {
            "n_groups": data["summary"]["n_groups"],
            "mixed_only": data.get("mixed_only"),
            "skip_gt": data.get("skip_gt"),
            "shard_index": data.get("shard_index"),
            "shard_count": data.get("shard_count"),
        }
        groups.extend(data["groups"])
    groups.sort(key=lambda item: int(item["group_id"]))
    ids = [int(item["group_id"]) for item in groups]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate group IDs across shards")
    splits = np.asarray([item["split"] for item in groups])
    report = {
        "n_groups": len(groups),
        "unique_group_ids": len(set(ids)),
        "provenance": provenance,
        "overall": _metrics(groups),
        "by_split": {
            split: _metrics(
                [item for item in groups if str(item["split"]) == split]
            )
            for split in sorted(set(splits.tolist()))
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
