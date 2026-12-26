#!/usr/bin/env python3
"""Small component-level separability probe for causal P2 union."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


sys.path[:0] = [
    "/mnt/data0/qiaomai/Documents/reports/p2_identity_metric_v1",
    "/mnt/data0/qiaomai/Documents/reports/p2_identity_metric_v1/code",
]
from fast_patch_metrics_v1 import score_masks_fast  # noqa: E402
from evaluate_patch_gate_jf_v1 import _gt_mask  # noqa: E402


ROOT = Path(
    "/mnt/data0/qiaomai/Documents/reports/p1_candidate_selector_v1/"
    "results/p2_cross_domain_train_v3"
)
TASKS = Path(
    "/mnt/data0/qiaomai/Documents/reports/p2_identity_metric_v1/"
    "k8_always_train529_v1/tasks/cache249_plus_extra200_plus_v3/tasks.json"
)
K8 = Path(
    "/mnt/data0/qiaomai/Documents/reports/p2_identity_metric_v1/"
    "k8_always_train529_v1/tasks/cache249_plus_extra200_plus_v3/task_masks"
)


def _selected(branches, code):
    if code == 0:
        return branches[0]
    if 1 <= code <= 3:
        return branches[code]
    if code == 4:
        return branches[0] | branches[1]
    if code == 6:
        return branches.any(axis=0)
    raise ValueError(code)


def _unit(value):
    return value / max(float(np.linalg.norm(value)), 1e-8)


def main() -> None:
    with np.load(ROOT / "train529_features.npz", allow_pickle=True) as z:
        f = {k: z[k] for k in z.files}
    feature_names = [str(x) for x in f["feature_names"].astype(str)]
    index = {name: i for i, name in enumerate(feature_names)}
    tasks = json.loads(TASKS.read_text())
    key_to_task = {
        (str(task["video"]), str(task["exp_id"])): i
        for i, task in enumerate(tasks)
    }
    meta = json.loads(
        (
            Path("/mnt/data0/qiaomai/Documents/data/MeViS_v1/train")
            / "meta_expressions.json"
        ).read_text()
    )["videos"]
    mask_dict = json.loads(
        (
            Path("/mnt/data0/qiaomai/Documents/data/MeViS_v1/train")
            / "mask_dict.json"
        ).read_text()
    )
    X_frame = f["features"].astype(np.float32)
    effective = (
        X_frame[:, index["always_area_frac"]] > 0
    ) & (
        X_frame[:, index["inter_area_frac"]]
        < X_frame[:, index["always_area_frac"]] - 1e-7
    )
    rows = np.flatnonzero(effective)[::5][:1600]
    by_key = {}
    for row in rows.tolist():
        key = (
            str(f["task_video"][row]),
            str(f["task_exp_id"][row]),
        )
        by_key.setdefault(key, []).append(row)
    comp_features = []
    comp_labels = []
    comp_rows = []
    for (video, expid), tasks_rows in by_key.items():
        ti = key_to_task[(video, expid)]
        task_rows = sorted(
            tasks_rows, key=lambda r: int(f["frame_pos"][r])
        )
        full_path = Path(tasks[ti]["full_path"])
        with np.load(full_path, allow_pickle=True) as z:
            branches = np.unpackbits(
                z["masks"].astype(np.uint8), axis=-1
            )[..., :96].astype(bool)
            identity = np.nan_to_num(
                z["identity"].astype(np.float32)
            )
            identity = identity / np.maximum(
                np.linalg.norm(identity, axis=-1, keepdims=True),
                1e-8,
            )
        with np.load(
            K8 / f"{ti:04d}.npz", allow_pickle=True
        ) as z:
            always = np.unpackbits(
                z["always_masks"].astype(np.uint8), axis=-1
            )[..., :96].astype(bool)
        frame_cache = {}
        for row in task_rows:
            pos = int(f["frame_pos"][row])
            br = branches[pos]
            al = always[pos]
            p1 = _selected(br, int(f["new_raw"][row]))
            added = al & ~p1
            ncc, labels = cv2.connectedComponents(
                added.astype(np.uint8), 8
            )
            if ncc <= 1:
                continue
            anno = meta[video]["expressions"][expid]["anno_id"]
            ids = [
                str(x)
                for x in (anno if isinstance(anno, list) else [anno])
            ]
            gt = _gt_mask(mask_dict, ids, pos)
            if not gt.any():
                continue
            p1_w = (br & p1[None]).sum((1, 2)).astype(np.float32)
            p1_id = (
                _unit((identity[pos] * p1_w[:, None]).sum(0))
                if p1_w.sum() > 0
                else np.zeros(identity.shape[-1], dtype=np.float32)
            )
            support = br.sum(axis=0)
            prev_p1 = frame_cache.get("prev_p1")
            prev_added = frame_cache.get("prev_added")
            frame_cache["prev_p1"] = p1
            frame_cache["prev_added"] = added
            for cid in range(1, ncc):
                comp = labels == cid
                area = int(comp.sum())
                if not area:
                    continue
                cov = (br & comp[None]).sum((1, 2)).astype(np.float32)
                cid_vec = (
                    _unit((identity[pos] * cov[:, None]).sum(0))
                    if cov.sum() > 0
                    else np.zeros(identity.shape[-1], dtype=np.float32)
                )
                vals = support[comp]
                eligible = cov >= max(1.0, 0.1 * area)
                branch_cos = identity[pos] @ p1_id
                branch_max = (
                    float(branch_cos[eligible].max())
                    if eligible.any()
                    else 0.0
                )
                branch_min = (
                    float(branch_cos[eligible].min())
                    if eligible.any()
                    else 0.0
                )
                feats = [
                    area / (96.0 * 96.0),
                    float(p1.sum()) / (96.0 * 96.0),
                    float(vals.mean()) / 4.0,
                    float((vals >= 2).mean()),
                    float((vals >= 3).mean()),
                    float((vals >= 4).mean()),
                    float(p1_id @ cid_vec),
                    branch_max,
                    branch_min,
                    float((comp & p1).sum()) / max(1, area),
                    float((comp & prev_p1).sum()) / max(1, area)
                    if prev_p1 is not None
                    else 0.0,
                    float((comp & prev_added).sum()) / max(1, area)
                    if prev_added is not None
                    else 0.0,
                ]
                _, _, jf = score_masks_fast(
                    gt, np.stack([p1, p1 | comp])
                )
                comp_features.append(feats)
                comp_labels.append(float(jf[1] - jf[0]))
                comp_rows.append(row)
    X = np.asarray(comp_features, dtype=np.float32)
    y_delta = np.asarray(comp_labels, dtype=np.float64)
    y = (y_delta > 0.5).astype(np.int32)
    print(
        json.dumps(
            {
                "components": len(X),
                "positive_rate": float(y.mean()),
                "mean_delta": float(y_delta.mean()),
                "oracle_mean_delta": float(
                    np.mean(np.maximum(y_delta, 0.0))
                ),
            },
            indent=2,
        )
    )
    for i in range(X.shape[1]):
        print(
            i,
            round(float(roc_auc_score(y, X[:, i])), 3),
            flush=True,
        )
    fold = np.asarray(
        [int(f["task_fold"][r]) for r in comp_rows], dtype=np.int64
    )
    prob = np.zeros(len(y), dtype=np.float32)
    for f_no in range(5):
        fit = fold != f_no
        val = fold == f_no
        if val.any():
            model = HistGradientBoostingClassifier(
                max_iter=120,
                learning_rate=0.05,
                max_leaf_nodes=7,
                min_samples_leaf=40,
                l2_regularization=20,
                early_stopping=False,
                random_state=20261226,
            ).fit(X[fit], y[fit])
            prob[val] = model.predict_proba(X[val])[:, 1]
    print(
        "component_oof_auc",
        round(float(roc_auc_score(y, prob)), 4),
    )
    for threshold in [0.5, 0.6, 0.7, 0.8, 0.9]:
        selected = prob >= threshold
        print(
            "threshold",
            threshold,
            "rate",
            round(float(selected.mean()), 4),
            "mean_component_delta_sum",
            round(float(y_delta[selected].sum() / max(1, len(set(comp_rows)))), 3),
        )


if __name__ == "__main__":
    main()
