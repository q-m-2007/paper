#!/usr/bin/env python3
"""Build a causal component-level union dataset from train domains."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


sys.path[:0] = [
    "/mnt/data0/qiaomai/Documents/reports/p2_identity_metric_v1",
    "/mnt/data0/qiaomai/Documents/reports/p2_identity_metric_v1/code",
]
from evaluate_patch_gate_jf_v1 import _gt_mask  # noqa: E402
from fast_patch_metrics_v1 import score_masks_fast  # noqa: E402

from build_p2_cross_domain_train_features_v3 import (  # noqa: E402
    _gt_png,
    _selected,
    _unpack,
)


DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
REPORTS = DOC_ROOT / "reports"
SELECTOR_ROOT = REPORTS / "p1_candidate_selector_v1"
VIEW_ROOT = SELECTOR_ROOT / "external_train_views_v1"
POOL_ROOT = SELECTOR_ROOT / "external_branch_pool_v1"
K8_ROOT = SELECTOR_ROOT / "results/external_train_k8_always_v1"
DINO_ROOT = SELECTOR_ROOT / "results/external_train_dino_v1"
TRAIN_K8_ROOT = (
    REPORTS
    / "p2_identity_metric_v1/k8_always_train529_v1/tasks/"
    "cache249_plus_extra200_plus_v3"
)

FEATURE_NAMES = [
    "comp_area_frac",
    "p1_area_frac",
    "support_mean",
    "support_ge2",
    "support_ge3",
    "support_ge4",
    "identity_cos",
    "branch_max_cos",
    "branch_min_cos",
    "p1_overlap_frac",
    "prev_p1_overlap_frac",
    "prev_added_overlap_frac",
]


def _unit(value: np.ndarray) -> np.ndarray:
    return value / max(float(np.linalg.norm(value)), 1e-8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=("train529", "davis_train", "ytvos_train"),
        required=True,
    )
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sample-stride", type=int, default=5)
    args = parser.parse_args()
    with np.load(args.features, allow_pickle=True) as z:
        data = {k: z[k] for k in z.files}
    task_id = data["task_id"].astype(np.int64)
    frame_pos = data["frame_pos"].astype(np.int64)
    new_raw = data["new_raw"].astype(np.int64)
    task_video = data["task_video"].astype(str)
    task_exp = data["task_exp_id"].astype(str)
    feature_names = [str(x) for x in data["feature_names"].astype(str)]
    f_index = {name: i for i, name in enumerate(feature_names)}

    if args.dataset == "train529":
        tasks = json.loads((TRAIN_K8_ROOT / "tasks.json").read_text())
        task_map = {
            (str(task["video"]), str(task["exp_id"])): index
            for index, task in enumerate(tasks)
        }
        meta = json.loads(
            (
                DOC_ROOT
                / "data/MeViS_v1/train/meta_expressions.json"
            ).read_text()
        )["videos"]
        mask_dict = json.loads(
            (
                DOC_ROOT
                / "data/MeViS_v1/train/mask_dict.json"
            ).read_text()
        )
        anno_root = None
        k8_root = TRAIN_K8_ROOT / "task_masks"
    else:
        name = "davis" if args.dataset == "davis_train" else "ytvos"
        view = VIEW_ROOT / f"{name}_train_view"
        all_tasks = json.loads((view / "tasks.json").read_text())
        filtered = [
            (orig, task)
            for orig, task in enumerate(all_tasks)
            if str(task.get("split", "")) == "train"
        ]
        task_map = {
            (str(task["video"]), str(task["exp_id"])): (orig, task)
            for orig, task in filtered
        }
        meta = json.loads((view / "meta_expressions.json").read_text())["videos"]
        mask_dict = None
        anno_root = (
            DOC_ROOT / "data/ref-davis/train/Annotations"
            if name == "davis"
            else DOC_ROOT / "data/youtube-vos-2019/train/Annotations"
        )
        k8_root = K8_ROOT / name / "task_masks"
    out_features = []
    out_labels = []
    out_task = []
    out_pos = []
    out_frame = []
    for tid in np.unique(task_id).tolist():
        rows = np.flatnonzero(task_id == tid)
        rows = rows[np.argsort(frame_pos[rows])]
        rows = rows[:: args.sample_stride]
        if len(rows) == 0:
            continue
        video = str(task_video[rows[0]])
        exp_id = str(task_exp[rows[0]])
        lookup = task_map[(video, exp_id)]
        if args.dataset == "train529":
            k8_task = int(lookup)
            task = tasks[k8_task]
            full_path = Path(str(task["full_path"]))
            k8_path = k8_root / f"{k8_task:04d}.npz"
            anno = meta[video]["expressions"][exp_id]["anno_id"]
            ids = [
                str(x)
                for x in (anno if isinstance(anno, list) else [anno])
            ]
        else:
            orig_index, task = lookup
            full_path = (
                POOL_ROOT
                / name
                / "shared/full"
                / f"{video}_{exp_id}.npz"
            )
            k8_path = k8_root / f"{orig_index:04d}.npz"
            anno = task.get("anno_id") or meta[video]["expressions"][
                exp_id
            ]["anno_id"]
            ids = [
                int(x)
                for x in (anno if isinstance(anno, list) else [anno])
            ]
        with np.load(full_path, allow_pickle=True) as z:
            branches = _unpack(z["masks"])
            identity = np.nan_to_num(z["identity"].astype(np.float32))
            identity = identity / np.maximum(
                np.linalg.norm(identity, axis=-1, keepdims=True), 1e-8
            )
        with np.load(k8_path, allow_pickle=True) as z:
            always = _unpack(z["always_masks"])
        n = len(branches)
        frame_names = list(meta[video]["frames"])[:n]
        prev_p1 = None
        prev_added = None
        for row in rows.tolist():
            pos = int(frame_pos[row])
            br = branches[pos]
            al = always[pos]
            code = int(new_raw[row])
            p1 = _selected(br, code)
            added = al & ~p1
            ncc, labels = cv2.connectedComponents(
                added.astype(np.uint8), 8
            )
            if ncc <= 1:
                prev_p1 = p1
                prev_added = added
                continue
            if args.dataset == "train529":
                gt = _gt_mask(mask_dict, ids, pos)
            else:
                gt = _gt_png(
                    anno_root / video / f"{frame_names[pos]}.png",
                    ids,
                )
            p1_area = float(p1.sum())
            p1_w = (br & p1[None]).sum((1, 2)).astype(np.float32)
            p1_id = (
                _unit((identity[pos] * p1_w[:, None]).sum(0))
                if p1_w.sum() > 0
                else np.zeros(identity.shape[-1], dtype=np.float32)
            )
            support = br.sum(axis=0)
            frame_features = data["features"][row]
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
                _, _, jf = score_masks_fast(
                    gt, np.stack([p1, p1 | comp])
                )
                out_features.append(
                    [
                        area / (96.0 * 96.0),
                        p1_area / (96.0 * 96.0),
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
                )
                out_labels.append(float(jf[1] - jf[0]))
                out_task.append(int(tid))
                out_pos.append(int(pos))
                out_frame.append(row)
            prev_p1 = p1
            prev_added = added
    payload = {
        "features": np.asarray(out_features, dtype=np.float32),
        "feature_names": np.asarray(FEATURE_NAMES),
        "delta": np.asarray(out_labels, dtype=np.float32),
        "task_id": np.asarray(out_task, dtype=np.int32),
        "frame_pos": np.asarray(out_pos, dtype=np.int32),
        "frame_row": np.asarray(out_frame, dtype=np.int64),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **payload)
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "components": len(payload["delta"]),
                "positive_rate": float((payload["delta"] > 0.5).mean()),
                "out": str(args.out),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
