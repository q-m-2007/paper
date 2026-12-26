#!/usr/bin/env python3
"""Compute exact96 deltas for union/always/inter on frozen validation sets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from augment_p2_features_added_regions_v1 import (
    _candidate_map,
    _k8_path,
)
from build_p2_cross_domain_train_features_v3 import (
    _gt_png,
    _selected,
    _unpack,
)
from evaluate_patch_gate_jf_v1 import _gt_mask
from fast_patch_metrics_v1 import score_masks_fast


DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")


def _gt_for_task(
    dataset: str,
    video: str,
    exp_id: str,
    frames: list[str],
):
    if dataset == "valid793":
        meta = json.loads(
            (
                DOC_ROOT
                / "data/MeViS_v1/valid_u/meta_expressions.json"
            ).read_text()
        )["videos"]
        mask_dict = json.loads(
            (
                DOC_ROOT
                / "data/MeViS_v1/valid_u/mask_dict.json"
            ).read_text()
        )
        anno = meta[video]["expressions"][exp_id]["anno_id"]
        ids = [
            str(x)
            for x in (anno if isinstance(anno, list) else [anno])
        ]
        return lambda pos: _gt_mask(mask_dict, ids, pos)
    if dataset == "davis":
        meta = json.loads(
            (
                DOC_ROOT
                / "data/ref-davis/meta_expressions/valid/"
                "meta_expressions.json"
            ).read_text()
        )["videos"]
        anno_root = DOC_ROOT / "data/ref-davis/valid/Annotations"
    else:
        meta = json.loads(
            (
                DOC_ROOT
                / "data/ref-youtube-vos-1fps/meta_expressions/valid/"
                "meta_expressions.json"
            ).read_text()
        )["videos"]
        anno_root = DOC_ROOT / "data/ref-youtube-vos-1fps/valid/Annotations"
    obj = meta[video]["expressions"][exp_id]["obj_id"]
    ids = [
        int(x)
        for x in (obj if isinstance(obj, list) else [obj])
    ]
    return lambda pos: _gt_png(
        anno_root / video / f"{frames[pos]}.png", ids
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
    task_id = data["task_id"].astype(np.int64)
    frame_pos = data["frame_pos"].astype(np.int64)
    new_raw = data["new_raw"].astype(np.int64)
    task_video = data["task_video"].astype(str)
    task_exp = data["task_exp_id"].astype(str)
    cand_index, full_paths = _candidate_map(args.dataset)
    if args.dataset == "davis":
        meta = json.loads(
            (
                DOC_ROOT
                / "data/ref-davis/meta_expressions/valid/"
                "meta_expressions.json"
            ).read_text()
        )["videos"]
    elif args.dataset == "ytvos":
        meta = json.loads(
            (
                DOC_ROOT
                / "data/ref-youtube-vos-1fps/meta_expressions/valid/"
                "meta_expressions.json"
            ).read_text()
        )["videos"]
    else:
        meta = json.loads(
            (
                DOC_ROOT
                / "data/MeViS_v1/valid_u/meta_expressions.json"
            ).read_text()
        )["videos"]
    delta_union = np.zeros(len(task_id), dtype=np.float32)
    delta_always = np.zeros(len(task_id), dtype=np.float32)
    delta_inter = np.zeros(len(task_id), dtype=np.float32)
    for tid in np.unique(task_id).tolist():
        rows = np.flatnonzero(task_id == tid)
        rows = rows[np.argsort(frame_pos[rows])]
        video = str(task_video[rows[0]])
        exp_id = str(task_exp[rows[0]])
        cti = cand_index[(video, exp_id)]
        full_path = Path(str(full_paths[cti]))
        if not full_path.is_absolute():
            full_path = DOC_ROOT / full_path
        with np.load(full_path, allow_pickle=True) as z:
            branches = _unpack(z["masks"])
        with np.load(_k8_path(args.dataset, tid), allow_pickle=True) as z:
            always = _unpack(z["always_masks"])
        if len(branches) != len(rows) or len(always) != len(rows):
            raise RuntimeError(
                ("frame mismatch", args.dataset, tid, len(rows), len(branches), len(always))
            )
        frames = list(meta[video]["frames"])[: len(rows)]
        gt_fn = _gt_for_task(args.dataset, video, exp_id, frames)
        for pos, row in enumerate(rows.tolist()):
            p1 = _selected(branches[pos], int(new_raw[row]))
            al = always[pos]
            union = p1 | al
            inter = p1 & al
            gt = gt_fn(pos)
            _, _, jf = score_masks_fast(
                gt, np.stack([p1, union, al, inter])
            )
            delta_union[row] = float(jf[1] - jf[0])
            delta_always[row] = float(jf[2] - jf[0])
            delta_inter[row] = float(jf[3] - jf[0])
    if args.dataset == "valid793":
        base_delta = data["delta_union"].astype(np.float32)
        parity = float(np.max(np.abs(delta_union - base_delta)))
        if parity > 1e-4:
            raise RuntimeError(("delta union parity", parity))
    payload = {
        "task_id": data["task_id"],
        "frame_pos": data["frame_pos"],
        "task_video": data["task_video"],
        "task_exp_id": data["task_exp_id"],
        "new_raw": data["new_raw"],
        "delta_union": delta_union,
        "delta_always": delta_always,
        "delta_inter": delta_inter,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **payload)
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "frames": int(len(task_id)),
                "delta_union_mean": float(delta_union.mean()),
                "delta_always_mean": float(delta_always.mean()),
                "delta_inter_mean": float(delta_inter.mean()),
                "out": str(args.out),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
