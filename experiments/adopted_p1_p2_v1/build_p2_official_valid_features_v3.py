#!/usr/bin/env python3
"""Build frozen-gate features for official valid adopted-P1 frames."""
from __future__ import annotations

import argparse
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from build_p2_cross_domain_train_features_v3 import (
    _identity_repr,
    _iou,
    _raw_codes,
    _selected,
    _unpack,
)


DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
REPORTS = DOC_ROOT / "reports"
ADOPTED_ROOT = (
    REPORTS / "p1_candidate_selector_v1/results/adopted_p1_official_valid_v1"
)
K8_ROOT = (
    REPORTS / "p1p2p3_official_valid_gpu3_v1/main/p2/k8_always/task_masks"
)

FEATURE_NAMES = [
    "base_empty",
    "p1_nonempty",
    "always_nonempty",
    "p1_area_frac",
    "always_area_frac",
    "union_area_frac",
    "inter_area_frac",
    "p1_always_iou",
    "always_over_p1",
    "always_support_mean",
    "always_support_ge2",
    "always_support_ge3",
    "always_support_ge4",
    "p1_support_mean",
    "p1_prev_iou",
    "always_prev_iou",
    "added_area_frac",
    "added_over_p1",
    "overlap_over_always",
    "added_support_mean",
    "added_support_ge2",
    "added_support_ge3",
    "added_support_ge4",
    "added_identity_cos",
    "added_max_branch_cos",
    "added_prev_iou",
    "added_prev_p1_iou",
    "p1_prev_added_iou",
    "added_ema_identity_cos",
    "p1_ema_identity_cos",
    "added_prev_p1_identity_cos",
]


def _eval(task: dict) -> dict:
    n = int(task["n_frames"])
    with np.load(task["full_path"], allow_pickle=True) as z:
        branches = _unpack(z["masks"]).reshape(n, 4, 96, 96)
        identity = np.nan_to_num(
            z["identity"].astype(np.float32),
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        )
        identity = identity / np.maximum(
            np.linalg.norm(identity, axis=-1, keepdims=True), 1e-8
        )
    with np.load(task["k8_mask_path"], allow_pickle=True) as z:
        always = _unpack(z["always_masks"])
    if len(branches) != n or len(always) != n:
        raise RuntimeError(
            ("frame mismatch", task["task_id"], n, len(branches), len(always))
        )
    new_raw = task["new_raw"].astype(np.int64)
    features = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
    p1_nonempty = np.zeros(n, dtype=bool)
    always_nonempty = np.zeros(n, dtype=bool)
    prev_p1 = None
    prev_al = None
    prev_added = None
    prev_p1_identity = None
    p1_id_ema = None
    n_pix = 96.0 * 96.0
    for pos in range(n):
        br = branches[pos]
        p1 = _selected(br, int(new_raw[pos]))
        al = always[pos]
        added = al & ~p1
        support = br.sum(axis=0)
        p1_n = int(p1.sum())
        al_n = int(al.sum())
        added_n = int(added.sum())
        union = p1 | al
        inter = p1 & al
        union_n = int(union.sum())
        p1_nonempty[pos] = p1_n > 0
        always_nonempty[pos] = al_n > 0
        p1_iou = (
            1.0 if union_n == 0 else float(inter.sum()) / float(union_n)
        )
        if al_n:
            vals = support[al]
            al_mean = float(vals.mean()) / 4.0
            al_ge2 = float((vals >= 2).mean())
            al_ge3 = float((vals >= 3).mean())
            al_ge4 = float((vals >= 4).mean())
        else:
            al_mean = al_ge2 = al_ge3 = al_ge4 = 0.0
        p1_mean = float(support[p1].mean()) / 4.0 if p1_n else 0.0
        if added_n:
            vals = support[added]
            added_mean = float(vals.mean()) / 4.0
            added_ge2 = float((vals >= 2).mean())
            added_ge3 = float((vals >= 3).mean())
            added_ge4 = float((vals >= 4).mean())
        else:
            added_mean = added_ge2 = added_ge3 = added_ge4 = 0.0
        p1_identity = _identity_repr(identity[pos], br, p1)
        added_identity = _identity_repr(identity[pos], br, added)
        added_identity_cos = (
            float(p1_identity @ added_identity)
            if p1_identity is not None and added_identity is not None
            else 0.0
        )
        if p1_identity is not None and added_n:
            branch_cos = identity[pos] @ p1_identity
            added_cov = (br & added[None]).sum((1, 2))
            eligible = added_cov >= max(1.0, 0.1 * float(added_n))
            added_max_branch_cos = (
                float(branch_cos[eligible].max()) if eligible.any() else 0.0
            )
        else:
            added_max_branch_cos = 0.0
        added_prev_iou = (
            1.0 if prev_added is None else _iou(added, prev_added)
        )
        added_prev_p1_iou = (
            1.0 if prev_p1 is None else _iou(added, prev_p1)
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
        p1_prev = 1.0 if prev_p1 is None else _iou(p1, prev_p1)
        al_prev = 1.0 if prev_al is None else _iou(al, prev_al)
        prev_p1 = p1
        prev_al = al
        prev_added = added
        prev_p1_identity = p1_identity
        if p1_identity is not None:
            if p1_id_ema is None:
                p1_id_ema = p1_identity
            else:
                value = 0.85 * p1_id_ema + 0.15 * p1_identity
                p1_id_ema = value / max(
                    float(np.linalg.norm(value)), 1e-8
                )
        features[pos] = np.asarray(
            [
                float(not br[0].any()),
                float(p1_n > 0),
                float(al_n > 0),
                p1_n / n_pix,
                al_n / n_pix,
                union_n / n_pix,
                int(inter.sum()) / n_pix,
                p1_iou,
                float(al_n) / float(max(1, p1_n)),
                al_mean,
                al_ge2,
                al_ge3,
                al_ge4,
                p1_mean,
                p1_prev,
                al_prev,
                added_n / n_pix,
                float(added_n) / float(max(1, p1_n)),
                float(int(inter.sum())) / float(max(1, al_n)),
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
            ],
            dtype=np.float32,
        )
    return {
        "task_id": np.full(n, int(task["task_id"]), dtype=np.int32),
        "frame_pos": np.arange(n, dtype=np.int32),
        "features": features,
        "task_video": np.full(n, task["video"], dtype=object),
        "task_exp_id": np.full(n, task["exp_id"], dtype=object),
        "new_raw": new_raw.astype(np.int16),
        "p1_nonempty": p1_nonempty,
        "always_nonempty": always_nonempty,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import json

    tasks = json.loads((ADOPTED_ROOT / "tasks.json").read_text())
    with np.load(ADOPTED_ROOT / "decisions.npz", allow_pickle=True) as z:
        decisions = {k: z[k] for k in ("raw", "meta", "keys")}
    key_to_index = {
        (str(key[0]), str(key[1])): index
        for index, key in enumerate(decisions["keys"])
    }
    full_dir = ADOPTED_ROOT / "full"
    out_tasks = []
    for ti, task in enumerate(tasks):
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        decision_index = key_to_index[(video, exp_id)]
        full_path = full_dir / f"{video}_{exp_id}.npz"
        with np.load(full_path, allow_pickle=True) as z:
            n = len(z["masks"])
        new_raw = _raw_codes(decisions, decision_index, n)
        out_tasks.append(
            {
                "task_id": ti,
                "video": video,
                "exp_id": exp_id,
                "n_frames": n,
                "full_path": str(full_path),
                "k8_mask_path": str(K8_ROOT / f"{ti:04d}.npz"),
                "new_raw": new_raw,
            }
        )
    context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(
        max_workers=max(1, args.workers), mp_context=context
    ) as pool:
        results = list(pool.map(_eval, out_tasks))
    payload = {
        "features": np.concatenate(
            [r["features"] for r in results], axis=0
        ),
        "feature_names": np.asarray(FEATURE_NAMES),
        "task_id": np.concatenate([r["task_id"] for r in results]),
        "frame_pos": np.concatenate([r["frame_pos"] for r in results]),
        "task_video": np.concatenate(
            [r["task_video"] for r in results]
        ).astype(str),
        "task_exp_id": np.concatenate(
            [r["task_exp_id"] for r in results]
        ).astype(str),
        "new_raw": np.concatenate([r["new_raw"] for r in results]),
        "p1_nonempty": np.concatenate(
            [r["p1_nonempty"] for r in results]
        ),
        "always_nonempty": np.concatenate(
            [r["always_nonempty"] for r in results]
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **payload)
    print(
        json.dumps(
            {
                "out": str(args.out),
                "tasks": len(out_tasks),
                "frames": int(len(payload["task_id"])),
                "features": len(FEATURE_NAMES),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
