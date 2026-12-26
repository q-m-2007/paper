#!/usr/bin/env python3
"""Build causal marginal-region features for the P2-B v2 shadow model."""

from __future__ import annotations

import json
import sys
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
OUT = REPORT_ROOT / "out/b_v2_feature_tables.npz"
SEED = 20261226

EXISTING_FEATURES = [
    "nomem:nomem_support_margin",
    "nomem:extra_nomem_cov",
    "patchmem:al_minus_p1_c",
    "patchmem:al_minus_p1_raw",
    "region:extra_coh",
    "region:extra_minus_p1_coh",
    "region:extra_margin_p1_bg",
]
NEW_FEATURES = [
    "e_any_branch_frac",
    "e_multi_branch_frac",
    "e_connected_frac",
    "e_prev1_persist",
    "e_persist8",
]
FEATURE_NAMES = EXISTING_FEATURES + NEW_FEATURES

K5 = np.ones((5, 5), np.uint8)


def read_json(path: Path):
    return json.loads(path.read_text())


def unpack_branches(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed, axis=-1).reshape(
        len(packed), 4, 96, 96
    ).astype(bool)


def connected_fraction(extra: np.ndarray, p1: np.ndarray) -> float:
    area = int(extra.sum())
    if area == 0:
        return 0.0
    near = cv2.dilate(p1.astype(np.uint8), K5) > 0
    overlap = extra & near
    if not overlap.any():
        return 0.0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        extra.astype(np.uint8), connectivity=8
    )
    touching = np.unique(labels[overlap])
    touching = touching[touching > 0]
    if len(touching) == 0:
        return 0.0
    connected = int(stats[touching, cv2.CC_STAT_AREA].sum())
    return float(connected / area)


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


def extract_domain(
    domain: str,
    feature_path: Path,
    tasks_path: Path,
    task_masks: Path,
    raw_root: Path | None,
    current_actions_path: Path | None,
    source_gain: bool,
) -> dict[str, np.ndarray]:
    sys.path.insert(0, str(DOC_ROOT / "code/SAMWISE"))
    from tools.metrics import db_eval_boundary, db_eval_iou

    started = time.monotonic()
    if source_gain:
        source = np.load(feature_path, allow_pickle=True)
        x_stable = source["x_semantic_stable"].astype(np.float32)
        stable_names = [
            str(v) for v in source["feature_names_semantic_stable"]
        ]
        task_id = source["task_id"].astype(np.int64)
        frame_pos = source["frame_pos"].astype(np.int64)
        b_mask = source["B_mask"].astype(bool)
        gain_all = source["gain_union"].astype(np.float32)
        p1_nonempty = None
        always_nonempty = None
    else:
        source = np.load(feature_path, allow_pickle=True)
        x_stable = source["x_semantic_stable"].astype(np.float32)
        stable_names = [
            str(v) for v in source["feature_names_semantic_stable"]
        ]
        task_id = source["task_id"].astype(np.int64)
        frame_pos = source["frame_pos"].astype(np.int64)
        p1_nonempty = source["p1_nonempty"].astype(bool)
        always_nonempty = source["always_nonempty"].astype(bool)
        b_mask = p1_nonempty & always_nonempty
        gain_all = np.zeros(len(task_id), dtype=np.float32)

    stable_index = {
        name: i for i, name in enumerate(stable_names)
    }
    missing = [
        name for name in EXISTING_FEATURES if name not in stable_index
    ]
    if missing:
        raise KeyError((domain, "missing existing features", missing))
    existing = np.column_stack(
        [
            x_stable[:, stable_index[name]]
            for name in EXISTING_FEATURES
        ]
    ).astype(np.float32)

    tasks = read_json(tasks_path)
    task_frames = np.asarray(
        [int(t["frames"]) for t in tasks], dtype=np.int32
    )
    rows_by_task: dict[int, list[int]] = defaultdict(list)
    for row, ti in enumerate(task_id):
        if b_mask[row]:
            rows_by_task[int(ti)].append(row)

    if domain == "fresh70":
        meta = read_json(
            DOC_ROOT / "data/MeViS_v1/train/meta_expressions.json"
        )["videos"]
        mask_dict = read_json(
            DOC_ROOT / "data/MeViS_v1/train/mask_dict.json"
        )
        skip_first = False
    elif domain == "davis":
        meta = read_json(
            DOC_ROOT
            / "data/MeViS_v1/cross_davis17_valid/"
            "meta_expressions.json"
        )["videos"]
        gt_root = DOC_ROOT / "data/ref-davis/valid/Annotations"
        skip_first = False
    elif domain == "ytvos":
        meta = read_json(
            DOC_ROOT
            / "data/ref-youtube-vos-1fps/meta_expressions/"
            "valid/meta_expressions.json"
        )["videos"]
        gt_root = (
            DOC_ROOT
            / "data/ref-youtube-vos-1fps/valid/Annotations"
        )
        skip_first = True
    else:
        meta = None
        gt_root = None
        skip_first = False

    new_features = np.zeros((len(task_id), 5), dtype=np.float32)
    extra_area = np.zeros(len(task_id), dtype=np.int32)
    evaluable = np.ones(len(task_id), dtype=bool)

    for order, ti in enumerate(sorted(rows_by_task)):
        task = tasks[ti]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        row_list = rows_by_task[ti]
        row_lookup = {
            int(frame_pos[row]): row for row in row_list
        }
        if source_gain:
            raw_path = Path(str(task["full_path"]))
        else:
            raw_path = raw_root / f"{video}_{exp_id}.npz"
        if not raw_path.is_file():
            raise FileNotFoundError(raw_path)
        with np.load(
            task_masks / f"{ti:04d}.npz", allow_pickle=True
        ) as archive:
            p1_all = unpack_masks(archive["p1_masks"])
            always_all = unpack_masks(archive["always_masks"])
            mask_pos = archive["frame_pos"].astype(np.int64)
        with np.load(raw_path, allow_pickle=True) as archive:
            branches = unpack_branches(archive["masks"])
        pos_to_mask_index = {
            int(pos): i for i, pos in enumerate(mask_pos)
        }
        n_frames = len(p1_all)
        p1_nonempty_task = p1_all.any(axis=(1, 2))
        always_nonempty_task = always_all.any(axis=(1, 2))
        bmask_task = p1_nonempty_task & always_nonempty_task
        extra_seq = [
            (
                always_all[i] & ~p1_all[i]
                if bmask_task[i]
                else np.zeros((96, 96), dtype=bool)
            )
            for i in range(n_frames)
        ]
        extra_dil = [
            cv2.dilate(mask.astype(np.uint8), K5) > 0
            for mask in extra_seq
        ]

        if not source_gain and n_frames != len(meta[video]["frames"]):
            raise ValueError(
                ("frame count mismatch", domain, ti, n_frames)
            )

        if not source_gain and domain != "fresh70":
            expr = meta[video]["expressions"][exp_id]
            raw_ids = expr.get("obj_id", [])
            if not isinstance(raw_ids, (list, tuple)):
                raw_ids = [raw_ids]
            obj_ids = [int(v) for v in raw_ids]
            frames = meta[video]["frames"]
        elif domain == "fresh70":
            anno_ids = [
                str(v)
                for v in meta[video]["expressions"][exp_id]["anno_id"]
            ]
            frames = meta[video]["frames"]

        for pos, row in row_lookup.items():
            if skip_first and pos == 0:
                evaluable[row] = False
                continue
            if pos not in pos_to_mask_index:
                evaluable[row] = False
                continue
            mask_i = pos_to_mask_index[pos]
            if extra_area[row] == 0:
                extra_area[row] = int(extra_seq[mask_i].sum())
            extra = extra_seq[mask_i]
            e_area = int(extra.sum())
            if e_area == 0:
                if not source_gain:
                    gain_all[row] = 0.0
                continue

            branch3 = branches[mask_i, 1:4]
            support_count = branch3.sum(axis=0)
            new_features[row, 0] = float(
                ((support_count >= 1) & extra).sum() / e_area
            )
            new_features[row, 1] = float(
                ((support_count >= 2) & extra).sum() / e_area
            )
            new_features[row, 2] = connected_fraction(
                extra, p1_all[mask_i]
            )
            if mask_i > 0:
                new_features[row, 3] = float(
                    (extra & extra_dil[mask_i - 1]).sum() / e_area
                )
                starts = max(0, mask_i - 8)
                if starts < mask_i:
                    new_features[row, 4] = float(
                        np.mean(
                            [
                                (extra & extra_dil[j]).sum() / e_area
                                for j in range(starts, mask_i)
                            ]
                        )
                    )

            if not source_gain:
                if domain == "fresh70":
                    gt = mevis_gt(mask_dict, anno_ids, pos)
                else:
                    gt_path = gt_root / video / f"{frames[pos]}.png"
                    if not gt_path.is_file():
                        evaluable[row] = False
                        continue
                    labels = np.asarray(Image.open(gt_path))
                    gt = resize_mask(np.isin(labels, obj_ids))
                base = p1_all[mask_i]
                union = base | always_all[mask_i]
                gain_all[row] = frame_jf(
                    union, gt, db_eval_iou, db_eval_boundary
                ) - frame_jf(
                    base, gt, db_eval_iou, db_eval_boundary
                )

        if (order + 1) % 20 == 0 or order + 1 == len(rows_by_task):
            print(
                f"[b-v2-cache] {domain} tasks={order + 1}/"
                f"{len(rows_by_task)} rows={len(row_list)} "
                f"elapsed={time.monotonic() - started:.1f}s",
                flush=True,
            )

    keep = b_mask & evaluable
    rows = np.flatnonzero(keep)
    x12 = np.concatenate([existing[rows], new_features[rows]], axis=1)
    x12 = np.nan_to_num(x12, nan=0.0, posinf=1e6, neginf=-1e6)

    if current_actions_path is not None:
        actions = np.load(current_actions_path, allow_pickle=True)
        if source_gain:
            current_b = actions["b_selected"].astype(bool)
        else:
            current_b = actions["b_selected"].astype(bool)
        if len(current_b) != len(task_id):
            raise ValueError(
                ("current B action length mismatch", domain)
            )
    else:
        current_b = np.zeros(len(task_id), dtype=bool)

    task_video = np.asarray(
        [
            str(
                tasks[int(ti)]["video"]
                if int(ti) < len(tasks)
                else ""
            )
            for ti in task_id[rows]
        ],
        dtype=str,
    )
    return {
        "x": x12.astype(np.float32),
        "gain": gain_all[rows].astype(np.float32),
        "task": task_id[rows].astype(np.int32),
        "frame_pos": frame_pos[rows].astype(np.int32),
        "video": task_video,
        "task_frames": task_frames,
        "e_area": extra_area[rows].astype(np.int32),
        "current_b_selected": current_b[rows].astype(bool),
        "evaluable": evaluable[rows].astype(bool),
    }


def main() -> None:
    fresh_root = MEG_ROOT / "work70x1"
    davis_root = CROSS_ROOT / "davis"
    ytvos_root = CROSS_ROOT / "ytvos"
    payload = {}
    configs = {
        "train529": dict(
            feature_path=REPORT_ROOT / "out/train529_exact_stable.npz",
            tasks_path=(
                P2_REPORT_ROOT
                / "k8_always_train529_v1/tasks/"
                "cache249_plus_extra200_plus_v3/tasks.json"
            ),
            task_masks=(
                P2_REPORT_ROOT
                / "k8_always_train529_v1/tasks/"
                "cache249_plus_extra200_plus_v3/task_masks"
            ),
            raw_root=None,
            current_actions_path=(
                P2_REPORT_ROOT
                / "supported_always_policy_v1/train_frame_deltas.npz"
            ),
            source_gain=True,
        ),
        "fresh70": dict(
            feature_path=(
                fresh_root
                / "main/p2/feature_views_b/feature_views.npz"
            ),
            tasks_path=fresh_root / "main/p1/tasks.json",
            task_masks=fresh_root / "main/p2/k8_always/task_masks",
            raw_root=fresh_root / "shared/raw/full",
            current_actions_path=fresh_root / "main/p2/p2_actions.npz",
            source_gain=False,
        ),
        "davis": dict(
            feature_path=(
                davis_root
                / "main/p2/feature_views_b/feature_views.npz"
            ),
            tasks_path=davis_root / "main/p1/tasks.json",
            task_masks=davis_root / "main/p2/k8_always/task_masks",
            raw_root=davis_root / "shared/raw/full",
            current_actions_path=davis_root / "main/p2/p2_actions.npz",
            source_gain=False,
        ),
        "ytvos": dict(
            feature_path=(
                ytvos_root
                / "main/p2/feature_views_b/feature_views.npz"
            ),
            tasks_path=ytvos_root / "main/p1/tasks.json",
            task_masks=ytvos_root / "main/p2/k8_always/task_masks",
            raw_root=ytvos_root / "shared/raw/full",
            current_actions_path=ytvos_root / "main/p2/p2_actions.npz",
            source_gain=False,
        ),
    }
    for domain, cfg in configs.items():
        result = extract_domain(domain, **cfg)
        for key, value in result.items():
            payload[f"{domain}__{key}"] = value
        print(
            {
                "domain": domain,
                "rows": int(len(result["gain"])),
                "selected_current": int(
                    result["current_b_selected"].sum()
                ),
                "gain_positive": float(
                    (result["gain"] > 0).mean()
                ),
            },
            flush=True,
        )
    payload["feature_names"] = np.asarray(FEATURE_NAMES)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **payload)
    print(
        json.dumps(
            {
                "out": str(OUT),
                "features": FEATURE_NAMES,
                "domains": {
                    d: int(len(payload[f"{d}__gain"]))
                    for d in configs
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
