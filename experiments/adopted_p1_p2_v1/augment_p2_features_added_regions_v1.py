#!/usr/bin/env python3
"""Append added-region P2 features to frozen evaluation feature tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from build_p2_cross_domain_train_features_v3 import (
    FEATURE_NAMES as TRAIN_FEATURE_NAMES,
    _identity_repr,
    _iou,
    _selected,
    _unpack,
)


DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
REPORTS = DOC_ROOT / "reports"
SELECTOR_ROOT = REPORTS / "p1_candidate_selector_v1/results"
P2_ROOT = REPORTS / "p2_identity_metric_v1"
NEW_NAMES = [
    str(x) for x in TRAIN_FEATURE_NAMES
][-15:]


def _candidate_map(name: str) -> tuple[dict[tuple[str, str], int], np.ndarray]:
    if name == "valid793":
        path = SELECTOR_ROOT / "valid793_canonical_v1/candidates.npz"
    else:
        path = (
            SELECTOR_ROOT
            / f"cross_valid_candidates_v1/{name}/candidates.npz"
        )
    with np.load(path, allow_pickle=True) as z:
        videos = z["task_video"].astype(str)
        exps = z["task_exp_id"].astype(str)
        full_paths = z["task_full_path"].astype(str)
    mapping = {
        (str(video), str(exp)): index
        for index, (video, exp) in enumerate(zip(videos, exps))
    }
    return mapping, full_paths


def _k8_path(name: str, task_id: int) -> Path:
    if name == "valid793":
        return (
            P2_ROOT
            / f"k8_always_valid793_v1/task_masks/{task_id:04d}.npz"
        )
    return (
        REPORTS
        / f"p1p2_zero_empty_cross_dataset_v1/{name}/main/p2"
        / f"k8_always/task_masks/{task_id:04d}.npz"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=("valid793", "davis", "ytvos"), required=True
    )
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.features, allow_pickle=True) as z:
        data = {k: z[k] for k in z.files}
    base_features = data["features"].astype(np.float32)
    base_names = [str(x) for x in data["feature_names"].astype(str)]
    if all(name in base_names for name in NEW_NAMES):
        raise RuntimeError("input feature table already contains added features")
    task_id = data["task_id"].astype(np.int64)
    frame_pos = data["frame_pos"].astype(np.int64)
    new_raw = data["new_raw"].astype(np.int64)
    task_video = data["task_video"].astype(str)
    task_exp = data["task_exp_id"].astype(str)
    cand_index, full_paths = _candidate_map(args.dataset)
    added = np.zeros(
        (len(task_id), len(NEW_NAMES)), dtype=np.float32
    )
    n_pix = 96.0 * 96.0
    for tid in np.unique(task_id).tolist():
        rows = np.flatnonzero(task_id == tid)
        rows = rows[np.argsort(frame_pos[rows])]
        n = len(rows)
        video = str(task_video[rows[0]])
        exp_id = str(task_exp[rows[0]])
        cti = cand_index.get((video, exp_id))
        if cti is None:
            raise KeyError(("candidate task missing", args.dataset, tid))
        full_path = Path(str(full_paths[cti]))
        if not full_path.is_absolute():
            full_path = DOC_ROOT / full_path
        with np.load(full_path, allow_pickle=True) as z:
            branches = _unpack(z["masks"]).reshape(n, 4, 96, 96)
            identity = np.nan_to_num(
                z["identity"].astype(np.float32),
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            )
            identity = identity / np.maximum(
                np.linalg.norm(identity, axis=-1, keepdims=True),
                1e-8,
            )
        k8_path = _k8_path(args.dataset, tid)
        with np.load(k8_path, allow_pickle=True) as z:
            always = _unpack(z["always_masks"])
        if len(branches) != n or len(always) != n:
            raise RuntimeError(
                ("task frame mismatch", args.dataset, tid, n, len(branches), len(always))
            )
        prev_p1 = None
        prev_added = None
        prev_p1_identity = None
        p1_id_ema = None
        for pos, row in enumerate(rows.tolist()):
            br = branches[pos]
            p1 = _selected(br, int(new_raw[row]))
            al = always[pos]
            added_mask = al & ~p1
            support = br.sum(axis=0)
            p1_n = int(p1.sum())
            al_n = int(al.sum())
            added_n = int(added_mask.sum())
            inter_n = int((p1 & al).sum())
            if added_n:
                vals = support[added_mask]
                added_mean = float(vals.mean()) / 4.0
                added_ge2 = float((vals >= 2).mean())
                added_ge3 = float((vals >= 3).mean())
                added_ge4 = float((vals >= 4).mean())
            else:
                added_mean = added_ge2 = added_ge3 = added_ge4 = 0.0
            p1_identity = _identity_repr(identity[pos], br, p1)
            added_identity = _identity_repr(
                identity[pos], br, added_mask
            )
            added_identity_cos = (
                float(p1_identity @ added_identity)
                if p1_identity is not None and added_identity is not None
                else 0.0
            )
            if p1_identity is not None and added_n:
                branch_cos = identity[pos] @ p1_identity
                added_cov = (br & added_mask[None]).sum((1, 2))
                eligible = added_cov >= max(1.0, 0.1 * float(added_n))
                added_max_branch_cos = (
                    float(branch_cos[eligible].max())
                    if eligible.any()
                    else 0.0
                )
            else:
                added_max_branch_cos = 0.0
            added_prev_iou = (
                1.0 if prev_added is None else _iou(added_mask, prev_added)
            )
            added_prev_p1_iou = (
                1.0 if prev_p1 is None else _iou(added_mask, prev_p1)
            )
            p1_prev_added_iou = (
                1.0 if prev_added is None else _iou(p1, prev_added)
            )
            added_ema_identity_cos = (
                float(added_identity @ p1_id_ema)
                if added_identity is not None and p1_id_ema is not None
                else 0.0
            )
            p1_ema_identity_cos = (
                float(p1_identity @ p1_id_ema)
                if p1_identity is not None and p1_id_ema is not None
                else 0.0
            )
            added_prev_p1_identity_cos = (
                float(added_identity @ prev_p1_identity)
                if added_identity is not None
                and prev_p1_identity is not None
                else 0.0
            )
            prev_p1 = p1
            prev_added = added_mask
            prev_p1_identity = p1_identity
            if p1_identity is not None:
                if p1_id_ema is None:
                    p1_id_ema = p1_identity
                else:
                    value = 0.85 * p1_id_ema + 0.15 * p1_identity
                    p1_id_ema = value / max(
                        float(np.linalg.norm(value)), 1e-8
                    )
            added[row] = [
                added_n / n_pix,
                float(added_n) / float(max(1, p1_n)),
                float(inter_n) / float(max(1, al_n)),
                added_mean,
                added_ge2,
                added_ge3,
                added_ge4,
                added_identity_cos,
                added_max_branch_cos,
                added_prev_iou,
                added_prev_p1_iou,
                p1_prev_added_iou,
                added_ema_identity_cos,
                p1_ema_identity_cos,
                added_prev_p1_identity_cos,
            ]
    names = base_names + NEW_NAMES
    features = np.concatenate([base_features, added], axis=1)
    if not np.isfinite(features).all():
        raise RuntimeError("non-finite augmented features")
    payload = {
        **data,
        "features": features.astype(np.float32),
        "feature_names": np.asarray(names),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **payload)
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "frames": int(len(features)),
                "features_before": len(base_names),
                "features_after": len(names),
                "out": str(args.out),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
