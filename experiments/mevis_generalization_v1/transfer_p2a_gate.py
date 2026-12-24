"""Train a P2-A risk gate on train529 and transfer it to fresh70."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from evaluate_fresh_cache import (
    bootstrap,
    frame_jf,
    gt_mask,
    read,
    unpack_masks,
)


def model(seed: int):
    return HistGradientBoostingRegressor(
        max_iter=35,
        learning_rate=0.05,
        max_leaf_nodes=7,
        min_samples_leaf=30,
        l2_regularization=30,
        max_features=0.35,
        max_bins=32,
        early_stopping=False,
        random_state=seed,
    )


def weighted_delta(selected, label, task, frames, n_tasks):
    gain = np.where(selected, label, 0.0)
    per_task = np.bincount(task, weights=gain, minlength=n_tasks) / np.maximum(
        frames, 1
    )
    return float(per_task.mean())


def summarize(name, scores, p1, actions):
    paired = scores - p1
    order = np.argsort(paired)[::-1]
    return {
        "name": name,
        "jf": float(scores.mean()),
        "delta_vs_p1": float(paired.mean()),
        "ci95": bootstrap(paired),
        "drop_top1": float(np.delete(paired, order[:1]).mean()),
        "drop_top3": float(np.delete(paired, order[:3]).mean()),
        "drop_top5": float(np.delete(paired, order[:5]).mean()),
        "improved_gt_0_5": int((paired > 0.5).sum()),
        "regressed_lt_minus_0_5": int((paired < -0.5).sum()),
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

    train_path = (
        root
        / "reports/p3_r4_audit_v1/out/r4_train529_action_dataset.npz"
    )
    train = np.load(train_path, allow_pickle=True)
    train_names = [str(x) for x in train["feature_names"]]
    fresh_features_path = (
        args.work / "main/p2/feature_views_b/feature_views.npz"
    )
    fresh_fv = np.load(fresh_features_path, allow_pickle=True)
    fresh_names = [
        str(x) for x in fresh_fv["feature_names_semantic_b_clip"]
    ]
    common = sorted(set(train_names) & set(fresh_names))
    train_idx = [train_names.index(x) for x in common]
    fresh_idx = [fresh_names.index(x) for x in common]

    is_a = train["category"].astype(np.int64) == 0
    x_train = train["features_before_action"][is_a][:, train_idx].astype(
        np.float32
    )
    y_train = train["gain_apply"][is_a].astype(np.float32)
    video_train = train["video"][is_a].astype(str)
    task_train = train["task"][is_a].astype(np.int64)

    frame_deltas = np.load(
        root
        / "reports/p2_identity_metric_v1/supported_always_policy_v1/train_frame_deltas.npz",
        allow_pickle=True,
    )
    task_frames = np.bincount(
        frame_deltas["task_id"].astype(np.int64)
    ).astype(np.float64)

    oof = np.zeros(len(y_train), dtype=np.float32)
    folds = list(GroupKFold(n_splits=5).split(x_train, y_train, video_train))
    for fold, (fit, val) in enumerate(folds):
        m = model(1000 + fold)
        m.fit(x_train[fit], y_train[fit])
        oof[val] = m.predict(x_train[val])

    grid = np.quantile(oof, np.linspace(0.0, 0.95, 96))
    best = (None, -1e9, 0)
    for threshold in grid:
        selected = oof >= threshold
        delta = weighted_delta(
            selected,
            y_train,
            task_train,
            task_frames,
            len(task_frames),
        )
        if delta > best[1]:
            best = (float(threshold), delta, int(selected.sum()))
    threshold = best[0]

    final_model = model(20261225)
    final_model.fit(x_train, y_train)

    p2 = np.load(args.work / "main/p2/p2_actions.npz", allow_pickle=True)
    a_selected = p2["a_selected"].astype(bool)
    b_selected = p2["b_selected"].astype(bool)
    a_rows = np.flatnonzero(a_selected)
    x_fresh = fresh_fv["x_semantic_b_clip"][a_rows][:, fresh_idx].astype(
        np.float32
    )
    pred = final_model.predict(x_fresh).astype(np.float32)
    keep = pred >= threshold
    gate_by_row = np.zeros(len(a_selected), dtype=bool)
    gate_by_row[a_rows[keep]] = True

    tasks = read(args.work / "main/p1/tasks.json")
    offsets = np.r_[0, np.cumsum([int(t["frames"]) for t in tasks])]
    train_root = root / "data/MeViS_v1/train"
    meta = read(train_root / "meta_expressions.json")["videos"]
    mask_dict = read(train_root / "mask_dict.json")

    names = (
        "p1",
        "current_ab",
        "a_gated_b_current",
        "a_gated_b_residual",
        "a_gated_only",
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
        kernel = np.ones((5, 5), np.uint8)
        for pos in range(len(frames)):
            row = lo + pos
            base = p1_masks[pos]
            always = always_masks[pos]
            a_keep = bool(a_selected[row] and gate_by_row[row])
            residual = always & (
                cv2.dilate(base.astype(np.uint8), kernel).astype(bool)
            )
            preds = {
                "p1": base,
                "current_ab": (
                    always
                    if a_selected[row]
                    else (base | always if b_selected[row] else base)
                ),
                "a_gated_b_current": (
                    always
                    if a_keep
                    else (base | always if b_selected[row] else base)
                ),
                "a_gated_b_residual": (
                    always
                    if a_keep
                    else (
                        base | residual
                        if b_selected[row]
                        and int((residual & ~base).sum())
                        <= 0.5 * max(int(base.sum()), 1)
                        else base
                    )
                ),
                "a_gated_only": always if a_keep else base,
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
        "version": "mevis_fresh70_transfer_p2a_gate_v1",
        "model": {
            "type": "HistGradientBoostingRegressor",
            "common_features": len(common),
            "train_a_actions": int(is_a.sum()),
            "threshold": threshold,
            "oof_weighted_delta": best[1],
            "oof_selected": best[2],
        },
        "fresh": {
            "a_actions": int(len(a_rows)),
            "a_kept": int(keep.sum()),
            "a_rejected": int((~keep).sum()),
            "variants": [
                summarize(name, scores[name], scores["p1"], counts[name])
                for name in names
            ],
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
