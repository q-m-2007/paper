#!/usr/bin/env python3
"""Evaluate bounded residual-union variants for the P2-B marginal verifier."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as coco

from audit_p2_protocol_v1 import (
    CROSS_ROOT,
    DOC_ROOT,
    MEG_ROOT,
    P2_REPORT_ROOT,
    frame_jf,
    resize_mask,
    unpack_masks,
)


REPORT_ROOT = DOC_ROOT / "reports/P2_GENERALIZATION_V4"
TABLE = REPORT_ROOT / "out/b_v2_feature_tables_v4.npz"
OUT = REPORT_ROOT / "out/b_v2_residual_gains.npz"
DOMAINS = ("train529", "fresh70", "davis", "ytvos")
VARIANTS = (
    "full_union",
    "always_only",
    "resid_any_branch",
    "resid_multi_branch",
    "resid_near_p1",
    "resid_any_near",
)
K5 = np.ones((5, 5), np.uint8)


def unpack_branches(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed, axis=-1).reshape(
        len(packed), 4, 96, 96
    ).astype(bool)


def mevis_gt(mask_dict: dict, anno_ids: list[str], pos: int) -> np.ndarray:
    native = None
    for anno in anno_ids:
        seq = mask_dict[str(anno)]
        encoded = seq[pos] if pos < len(seq) else None
        if encoded is None:
            continue
        cur = coco.decode(encoded).astype(bool)
        native = cur if native is None else native | cur
    return (
        np.zeros((96, 96), dtype=bool)
        if native is None
        else resize_mask(native)
    )


def source_config():
    root = DOC_ROOT / "data/MeViS_v1/train"
    return {
        "tasks": (
            P2_REPORT_ROOT
            / "k8_always_train529_v1/tasks/"
            "cache249_plus_extra200_plus_v3/tasks.json"
        ),
        "masks": (
            P2_REPORT_ROOT
            / "k8_always_train529_v1/tasks/"
            "cache249_plus_extra200_plus_v3/task_masks"
        ),
        "raw_root": None,
        "meta": json.loads(
            (root / "meta_expressions.json").read_text()
        )["videos"],
        "mask_dict": json.loads(
            (root / "mask_dict.json").read_text()
        ),
        "gt_root": None,
        "skip_first": False,
    }


def get_config(domain: str):
    if domain == "train529":
        return source_config()
    if domain == "fresh70":
        root = DOC_ROOT / "data/MeViS_v1/train"
        return {
            "tasks": (
                MEG_ROOT / "work70x1/main/p1/tasks.json"
            ),
            "masks": (
                MEG_ROOT / "work70x1/main/p2/k8_always/task_masks"
            ),
            "raw_root": MEG_ROOT / "work70x1/shared/raw/full",
            "meta": json.loads(
                (root / "meta_expressions.json").read_text()
            )["videos"],
            "mask_dict": json.loads(
                (root / "mask_dict.json").read_text()
            ),
            "gt_root": None,
            "skip_first": False,
        }
    if domain == "davis":
        dataset = CROSS_ROOT / "davis"
        meta = json.loads(
            (
                DOC_ROOT
                / "data/MeViS_v1/cross_davis17_valid/"
                "meta_expressions.json"
            ).read_text()
        )["videos"]
        return {
            "tasks": dataset / "main/p1/tasks.json",
            "masks": dataset / "main/p2/k8_always/task_masks",
            "raw_root": dataset / "shared/raw/full",
            "meta": meta,
            "mask_dict": None,
            "gt_root": DOC_ROOT / "data/ref-davis/valid/Annotations",
            "skip_first": False,
        }
    dataset = CROSS_ROOT / "ytvos"
    meta = json.loads(
        (
            DOC_ROOT
            / "data/ref-youtube-vos-1fps/meta_expressions/"
            "valid/meta_expressions.json"
        ).read_text()
    )["videos"]
    return {
        "tasks": dataset / "main/p1/tasks.json",
        "masks": dataset / "main/p2/k8_always/task_masks",
        "raw_root": dataset / "shared/raw/full",
        "meta": meta,
        "mask_dict": None,
        "gt_root": (
            DOC_ROOT
            / "data/ref-youtube-vos-1fps/valid/Annotations"
        ),
        "skip_first": True,
    }


def main() -> None:
    import sys

    sys.path.insert(0, str(DOC_ROOT / "code/SAMWISE"))
    from tools.metrics import db_eval_boundary, db_eval_iou

    table = np.load(TABLE, allow_pickle=True)
    payload = {}
    for domain in DOMAINS:
        started = time.monotonic()
        cfg = get_config(domain)
        tasks = json.loads(cfg["tasks"].read_text())
        task_id = table[f"{domain}__task"].astype(np.int64)
        frame_pos = table[f"{domain}__frame_pos"].astype(np.int64)
        e_area = table[f"{domain}__e_area"].astype(np.int64)
        rows_by_task: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for row, (ti, pos, area) in enumerate(
            zip(task_id, frame_pos, e_area)
        ):
            if area > 0:
                rows_by_task[int(ti)].append((int(pos), row))
        gains = {
            name: np.zeros(len(task_id), dtype=np.float32)
            for name in VARIANTS
        }
        for order, ti in enumerate(sorted(rows_by_task)):
            task = tasks[ti]
            video = str(task["video"])
            exp_id = str(task["exp_id"])
            with np.load(
                cfg["masks"] / f"{ti:04d}.npz", allow_pickle=True
            ) as archive:
                p1_all = unpack_masks(archive["p1_masks"])
                always_all = unpack_masks(archive["always_masks"])
                mask_pos = archive["frame_pos"].astype(np.int64)
            raw_path = (
                Path(str(task["full_path"]))
                if cfg["raw_root"] is None
                else cfg["raw_root"] / f"{video}_{exp_id}.npz"
            )
            with np.load(raw_path, allow_pickle=True) as archive:
                branches = unpack_branches(archive["masks"])
            pos_to_mask = {
                int(pos): i for i, pos in enumerate(mask_pos)
            }
            if domain in ("train529", "fresh70"):
                anno_ids = [
                    str(v)
                    for v in cfg["meta"][video]["expressions"][exp_id][
                        "anno_id"
                    ]
                ]
                frames = cfg["meta"][video]["frames"]
            else:
                expr = cfg["meta"][video]["expressions"][exp_id]
                raw_ids = expr.get("obj_id", [])
                if not isinstance(raw_ids, (list, tuple)):
                    raw_ids = [raw_ids]
                obj_ids = [int(v) for v in raw_ids]
                frames = cfg["meta"][video]["frames"]
            for pos, row in rows_by_task[ti]:
                if cfg["skip_first"] and pos == 0:
                    continue
                mask_i = pos_to_mask[pos]
                p1 = p1_all[mask_i]
                always = always_all[mask_i]
                extra = always & ~p1
                if not extra.any():
                    continue
                branch3 = branches[mask_i, 1:4]
                branch_count = branch3.sum(axis=0)
                any_support = branch_count >= 1
                multi_support = branch_count >= 2
                near = cv2.dilate(p1.astype(np.uint8), K5) > 0
                masks = {
                    "full_union": p1 | extra,
                    "always_only": always,
                    "resid_any_branch": p1 | (extra & any_support),
                    "resid_multi_branch": p1 | (extra & multi_support),
                    "resid_near_p1": p1 | (extra & near),
                    "resid_any_near": p1
                    | (extra & any_support & near),
                }
                if domain in ("train529", "fresh70"):
                    gt = mevis_gt(cfg["mask_dict"], anno_ids, pos)
                else:
                    labels = np.asarray(
                        Image.open(
                            cfg["gt_root"]
                            / video
                            / f"{frames[pos]}.png"
                        )
                    )
                    gt = resize_mask(np.isin(labels, obj_ids))
                base_score = frame_jf(
                    p1, gt, db_eval_iou, db_eval_boundary
                )
                for name, mask in masks.items():
                    gains[name][row] = (
                        frame_jf(
                            mask, gt, db_eval_iou, db_eval_boundary
                        )
                        - base_score
                    )
            if (order + 1) % 20 == 0 or order + 1 == len(rows_by_task):
                print(
                    f"[b-v2-residual] {domain} "
                    f"tasks={order + 1}/{len(rows_by_task)} "
                    f"elapsed={time.monotonic() - started:.1f}s",
                    flush=True,
                )
        for name in VARIANTS:
            payload[f"{domain}__{name}"] = gains[name]
        print(
            domain,
            {
                name: float(gains[name][np.abs(gains[name]) > 0.01].mean())
                if np.any(np.abs(gains[name]) > 0.01)
                else 0.0
                for name in VARIANTS
            },
            flush=True,
        )
    payload["variant_names"] = np.asarray(VARIANTS)
    np.savez_compressed(OUT, **payload)
    print(OUT)


if __name__ == "__main__":
    main()
