#!/usr/bin/env python3
"""Build one causal four-candidate dataset from MeViS and external train pools."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


DOC = Path("/mnt/data0/qiaomai/Documents")
REPORTS = DOC / "reports"
SOURCE_TASKS = REPORTS / "G1/local_bundle/raw/train529_tasks.json"
EXTERNAL_ROOT = (
    REPORTS / "p1_candidate_selector_v1/external_branch_pool_v1"
)
VIEW_ROOT = (
    REPORTS / "p1_candidate_selector_v1/external_train_views_v1"
)
VALID793_DIR = (
    REPORTS
    / "p2_identity_metric_v1/valid793_counterfactual_base_v2/features_v1"
)

STATIC_NAMES = [
    "nonempty",
    "log_area",
    "area_frac",
    "bbox_cx",
    "bbox_cy",
    "bbox_w",
    "bbox_h",
    "bbox_fill",
    "border_ratio",
    "box_present",
    "box_score",
    "quality",
    "quality_rank",
    "quality_softmax",
    "quality_max_other_delta",
    "peer_iou_mean",
    "peer_iou_max",
    "peer_id_cos_mean",
    "peer_id_cos_max",
    "majority_iou",
    "quality_weighted_mask_iou",
    "quality_weighted_id_cos",
    "iou_to_base",
    "contain_to_base",
    "id_cos_to_base",
]

TEMPORAL_NAMES = [
    "same_prev_iou",
    "max_prev_iou",
    "same_prev_id_cos",
    "max_prev_id_cos",
    "same_lag4_iou",
    "max_lag4_iou",
    "same_lag4_id_cos",
    "max_lag4_id_cos",
    "ema_id_cos",
    "quality_delta",
    "log_area_delta",
    "center_step",
    "nonempty_age_log",
    "empty_age_log",
]


def _unit(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return values / np.maximum(
        np.linalg.norm(values, axis=-1, keepdims=True), 1e-8
    )


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.count_nonzero(a & b))
    union = int(np.count_nonzero(a | b))
    return float(inter / union) if union else 0.0


def _containment(a: np.ndarray, b: np.ndarray) -> float:
    area = int(np.count_nonzero(a))
    return float(np.count_nonzero(a & b) / area) if area else 0.0


def _bbox(mask: np.ndarray) -> list[float]:
    if not mask.any():
        return [0.0] * 6
    rows = np.flatnonzero(mask.any(1))
    cols = np.flatnonzero(mask.any(0))
    y0, y1 = int(rows[0]), int(rows[-1])
    x0, x1 = int(cols[0]), int(cols[-1])
    h, w = mask.shape
    area = float(mask.sum())
    bh = (y1 - y0 + 1) / h
    bw = (x1 - x0 + 1) / w
    fill = (area / (h * w)) / max(bh * bw, 1e-8)
    row_sum = mask.sum(1, dtype=np.float64)
    col_sum = mask.sum(0, dtype=np.float64)
    dy = (np.arange(h, dtype=np.float64) + 0.5) / h
    dx = (np.arange(w, dtype=np.float64) + 0.5) / w
    cy = float((row_sum * dy).sum() / max(area, 1.0))
    cx = float((col_sum * dx).sum() / max(area, 1.0))
    border = (
        mask[0].sum() + mask[-1].sum() + mask[:, 0].sum() + mask[:, -1].sum()
    ) / max(area, 1.0)
    return [cx, cy, bw, bh, fill, float(border)]


def _static_features(
    masks: np.ndarray,
    identity: np.ndarray,
    quality: np.ndarray,
    clip: np.ndarray,
    boxes: np.ndarray,
) -> np.ndarray:
    t_count = len(masks)
    out = np.zeros((t_count, 4, len(STATIC_NAMES)), dtype=np.float32)
    for t in range(t_count):
        area = masks[t].sum((1, 2)).astype(np.float32)
        nonempty = area > 0
        ids = _unit(identity[t])
        q = quality[t].astype(np.float32)
        bbox = np.asarray([_bbox(masks[t, b]) for b in range(4)], dtype=np.float32)
        iou = np.zeros((4, 4), dtype=np.float32)
        contain = np.zeros((4, 4), dtype=np.float32)
        for a in range(4):
            for b in range(4):
                if a == b:
                    iou[a, b] = float(nonempty[a])
                    contain[a, b] = float(nonempty[a])
                elif b > a:
                    iou[a, b] = iou[b, a] = _iou(masks[t, a], masks[t, b])
                    contain[a, b] = _containment(masks[t, a], masks[t, b])
                    contain[b, a] = _containment(masks[t, b], masks[t, a])
        cos = ids @ ids.T
        q_rank = np.argsort(np.argsort(q)).astype(np.float32) / 3.0
        q_exp = np.exp(8.0 * (q - q.max()))
        q_soft = q_exp / max(float(q_exp.sum()), 1e-8)
        q_weight = np.maximum(q, 0.05)
        q_weight = q_weight / q_weight.sum()
        weighted_id = _unit((ids * q_weight[:, None]).sum(0))
        weighted_mask = (
            masks[t].astype(np.float32) * q_weight[:, None, None]
        ).sum(0) >= 0.5
        majority = masks[t].astype(np.uint8).sum(0) >= 2
        full_area = float(masks.shape[-2] * masks.shape[-1])
        for b in range(4):
            other = [j for j in range(4) if j != b]
            out[t, b] = [
                float(nonempty[b]),
                float(np.log1p(area[b])),
                float(area[b] / full_area),
                *bbox[b],
                float(boxes[t, b, 4] > 0),
                float(boxes[t, b, 4]),
                float(q[b]),
                float(q_rank[b]),
                float(q_soft[b]),
                float(q[b] - q[other].max()),
                float(np.mean([iou[b, j] for j in other])),
                float(max(iou[b, j] for j in other)),
                float(np.mean([cos[b, j] for j in other])),
                float(max(cos[b, j] for j in other)),
                _iou(masks[t, b], majority),
                _iou(masks[t, b], weighted_mask),
                float(ids[b] @ weighted_id),
                float(iou[b, 0]),
                float(contain[b, 0]),
                float(cos[b, 0]),
            ]
    return out


def _temporal_features(
    masks: np.ndarray,
    identity: np.ndarray,
    quality: np.ndarray,
    boxes: np.ndarray,
) -> np.ndarray:
    t_count = len(masks)
    out = np.zeros((t_count, 4, len(TEMPORAL_NAMES)), dtype=np.float32)
    ids = _unit(identity)
    areas = masks.sum((1, 2)).astype(np.float32)
    centers = np.zeros((t_count, 4, 2), dtype=np.float32)
    centers[..., 0] = 0.5 * (boxes[..., 0] + boxes[..., 2])
    centers[..., 1] = 0.5 * (boxes[..., 1] + boxes[..., 3])
    ema = np.zeros((4, ids.shape[-1]), dtype=np.float32)
    nonempty_age = np.zeros(4, dtype=np.float32)
    empty_age = np.zeros(4, dtype=np.float32)
    for t in range(t_count):
        for b in range(4):
            valid = bool(areas[t, b] > 0)
            if valid:
                nonempty_age[b] += 1.0
                empty_age[b] = 0.0
            else:
                empty_age[b] += 1.0
                nonempty_age[b] = 0.0
            values = [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                math.log1p(nonempty_age[b]),
                math.log1p(empty_age[b]),
            ]
            if t > 0:
                values[0] = _iou(masks[t, b], masks[t - 1, b])
                values[1] = max(
                    _iou(masks[t, b], masks[t - 1, j]) for j in range(4)
                )
                values[2] = float(ids[t, b] @ ids[t - 1, b])
                values[3] = max(
                    float(ids[t, b] @ ids[t - 1, j]) for j in range(4)
                )
                values[9] = float(quality[t, b] - quality[t - 1, b])
                values[10] = float(
                    np.log1p(areas[t, b]) - np.log1p(areas[t - 1, b])
                )
                values[11] = float(
                    np.linalg.norm(centers[t, b] - centers[t - 1, b])
                )
            if t >= 4:
                values[4] = _iou(masks[t, b], masks[t - 4, b])
                values[5] = max(
                    _iou(masks[t, b], masks[t - 4, j]) for j in range(4)
                )
                values[6] = float(ids[t, b] @ ids[t - 4, b])
                values[7] = max(
                    float(ids[t, b] @ ids[t - 4, j]) for j in range(4)
                )
            if valid:
                if np.linalg.norm(ema[b]) <= 1e-6:
                    ema[b] = ids[t, b]
                else:
                    values[8] = float(ids[t, b] @ ema[b])
                    ema[b] = _unit(0.85 * ema[b] + 0.15 * ids[t, b])
            out[t, b] = values
    return out


def _shape(masks: np.ndarray) -> np.ndarray:
    return (
        masks.reshape(len(masks), 4, 24, 4, 24, 4)
        .mean(axis=(2, 4))
        .reshape(len(masks), 4, 16)
        .astype(np.float16)
    )


def _load_branch_labels(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=True) as z:
        if "branch_jf" in z.files:
            return z["branch_jf"].astype(np.float32)
        if "jf" in z.files:
            jf = z["jf"].astype(np.float32)
            return 50.0 * (jf[..., 0] + jf[..., 1])
    raise KeyError(("missing branch labels", path))


def _task_source() -> list[dict]:
    pool_path = (
        REPORTS
        / "p2_identity_metric_v1/counterfactual_pool_v4/"
        "train_features/pool.npz"
    )
    with np.load(pool_path, allow_pickle=True) as z:
        frame_task = z["frame_task"].astype(np.int64)
        frame_pos = z["frame_pos"].astype(np.int64)
        gt_present = z["gt_present"].astype(bool)
        videos = z["task_video"].astype(str)
        exp_ids = z["task_exp_id"].astype(str)
    presence = {}
    for task_index, (video, exp_id) in enumerate(
        zip(videos.tolist(), exp_ids.tolist())
    ):
        rows = np.flatnonzero(frame_task == task_index)
        order = np.argsort(frame_pos[rows])
        presence[(str(video), str(exp_id))] = gt_present[rows[order]]
    tasks = json.loads(SOURCE_TASKS.read_text())
    selected = []
    for task in tasks:
        if "fold" not in task:
            continue
        key = (str(task["video"]), str(task["exp_id"]))
        selected.append(
            {
                **task,
                "domain": "mevis_train529",
                "split": "oof",
                "fold": int(task["fold"]),
                "full_path": str(task["full_path"]),
                "label_mode": "source",
                "presence": presence[key].tolist(),
            }
        )
    return selected


def _task_external(name: str) -> list[dict]:
    view = VIEW_ROOT / f"{name}_train_view"
    pool = EXTERNAL_ROOT / name
    tasks = json.loads((view / "tasks.json").read_text())
    selected = []
    for task in tasks:
        stem = f"{task['video']}_{task['exp_id']}"
        full_path = pool / "shared/full" / f"{stem}.npz"
        labels_path = pool / "labels" / f"{stem}.npz"
        if not labels_path.exists():
            continue
        selected.append(
            {
                **task,
                "domain": (
                    "ref_davis17_train"
                    if name == "davis"
                    else "youtube_vos_train"
                ),
                "label_mode": "external_labels",
                "full_path": str(full_path),
                "labels_path": str(labels_path),
            }
        )
    return selected


def _task_valid793() -> list[dict]:
    tasks = json.loads((VALID793_DIR / "tasks.json").read_text())
    pool_path = VALID793_DIR / "pool.npz"
    with np.load(pool_path, allow_pickle=True) as z:
        videos = z["task_video"].astype(str)
        exp_ids = z["task_exp_id"].astype(str)
    pool_index = {
        (str(video), str(exp_id)): index
        for index, (video, exp_id) in enumerate(
            zip(videos.tolist(), exp_ids.tolist())
        )
    }
    selected = []
    for task in tasks:
        key = (str(task["video"]), str(task["exp_id"]))
        if key not in pool_index:
            raise KeyError(("valid793 task missing from pool", key))
        full = Path(task["full_path"])
        if not full.is_absolute():
            full = DOC / full
        selected.append(
            {
                **task,
                "domain": "mevis_valid793",
                "split": "valid793",
                "fold": -1,
                "full_path": str(full),
                "labels_path": str(pool_path),
                "label_mode": "valid793_pool",
                "pool_task_index": pool_index[key],
            }
        )
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["source", "davis", "ytvos"],
        choices=["source", "davis", "ytvos", "valid793"],
    )
    parser.add_argument("--max-tasks-per-domain", type=int, default=0)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_tasks = []
    for name in args.datasets:
        if name == "source":
            all_tasks.extend(_task_source())
        elif name == "valid793":
            all_tasks.extend(_task_valid793())
        else:
            all_tasks.extend(_task_external(name))
    if args.max_tasks_per_domain > 0:
        kept = []
        seen = {}
        for task in all_tasks:
            domain = str(task["domain"])
            count = seen.get(domain, 0)
            if count >= args.max_tasks_per_domain:
                continue
            seen[domain] = count + 1
            kept.append(task)
        all_tasks = kept
    if not all_tasks:
        raise RuntimeError("no tasks")

    arrays = {
        "identity": [],
        "clip": [],
        "shape": [],
        "static": [],
        "temporal": [],
        "branch_jf": [],
        "gt_present": [],
        "frame_task": [],
        "frame_pos": [],
    }
    task_video = []
    task_exp_id = []
    task_domain = []
    task_split = []
    task_fold = []
    task_frames = []
    task_full_path = []
    task_labels_path = []
    frame_offset = 0
    valid_old_p1_parts = []
    valid_old_rows = []
    valid_pool_cache = {}
    if any(task["label_mode"] == "valid793_pool" for task in all_tasks):
        with np.load(VALID793_DIR / "pool.npz", allow_pickle=True) as z:
            valid_pool_cache = {
                key: z[key]
                for key in (
                    "frame_task",
                    "frame_pos",
                    "branch_jf",
                    "gt_present",
                    "p1_jf",
                    "raw_code",
                )
            }
    for task_index, task in enumerate(all_tasks):
        full = Path(task["full_path"])
        if not full.exists():
            raise FileNotFoundError(full)
        with np.load(full, allow_pickle=True) as z:
            masks = np.unpackbits(z["masks"].astype(np.uint8), axis=-1)[
                ..., :96
            ].reshape(-1, 4, 96, 96).astype(bool)
            identity = np.nan_to_num(
                z["identity"].astype(np.float32),
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            )
            clip = np.nan_to_num(
                z["clip"].astype(np.float32),
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            )
            quality = np.nan_to_num(
                z["quality"].astype(np.float32),
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            )
            boxes = np.nan_to_num(
                z["boxes"].astype(np.float32),
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            )
        branch_jf = _load_branch_labels(
            Path(task["labels_path"])
            if task["label_mode"] in ("external_labels", "valid793_pool")
            else full
        )
        if task["label_mode"] == "valid793_pool":
            pool_task = int(task["pool_task_index"])
            pool_rows = np.flatnonzero(
                valid_pool_cache["frame_task"].astype(np.int64)
                == pool_task
            )
            pool_order = np.argsort(
                valid_pool_cache["frame_pos"][pool_rows]
            )
            pool_rows = pool_rows[pool_order]
            branch_jf = valid_pool_cache["branch_jf"][pool_rows].astype(
                np.float32
            )
        if len(masks) != len(branch_jf):
            raise RuntimeError(
                (
                    "label length mismatch",
                    task.get("task_id", task["video"]),
                )
            )
        frame_task = np.full(
            len(masks), task_index, dtype=np.int32
        )
        static = _static_features(masks, identity, quality, clip, boxes)
        temporal = _temporal_features(masks, identity, quality, boxes)
        if task["label_mode"] == "source":
            gt_present = np.asarray(task["presence"], dtype=bool)
            if len(gt_present) != len(masks):
                raise RuntimeError(("presence length mismatch", task["video"]))
        elif task["label_mode"] == "external_labels":
            with np.load(task["labels_path"], allow_pickle=True) as z:
                gt_present = z["gt_present"].astype(bool)
        elif task["label_mode"] == "valid793_pool":
            pool_task = int(task["pool_task_index"])
            pool_rows = np.flatnonzero(
                valid_pool_cache["frame_task"].astype(np.int64)
                == pool_task
            )
            pool_order = np.argsort(
                valid_pool_cache["frame_pos"][pool_rows]
            )
            pool_rows = pool_rows[pool_order]
            gt_present = valid_pool_cache["gt_present"][pool_rows].astype(bool)
            valid_old_p1_parts.append(
                np.stack(
                    [
                        valid_pool_cache["p1_jf"][pool_rows].astype(
                            np.float32
                        ),
                        valid_pool_cache["raw_code"][pool_rows].astype(
                            np.float32
                        ),
                    ],
                    axis=1,
                )
            )
            valid_old_rows.append(
                np.arange(
                    frame_offset, frame_offset + len(pool_rows), dtype=np.int32
                )
            )
        else:
            gt_present = branch_jf.max(1) > 0.0
        arrays["identity"].append(identity.astype(np.float16))
        arrays["clip"].append(clip.astype(np.float16))
        arrays["shape"].append(_shape(masks))
        arrays["static"].append(static.astype(np.float16))
        arrays["temporal"].append(temporal.astype(np.float16))
        arrays["branch_jf"].append(branch_jf.astype(np.float16))
        arrays["gt_present"].append(gt_present)
        arrays["frame_task"].append(frame_task)
        arrays["frame_pos"].append(np.arange(len(masks), dtype=np.int32))
        task_video.append(str(task["video"]))
        task_exp_id.append(str(task["exp_id"]))
        task_domain.append(str(task["domain"]))
        task_split.append(str(task["split"]))
        task_fold.append(int(task["fold"]))
        task_frames.append(int(len(masks)))
        task_full_path.append(str(full))
        task_labels_path.append(
            str(task.get("labels_path", full))
        )
        frame_offset += len(masks)
        if (task_index + 1) % 25 == 0 or task_index + 1 == len(all_tasks):
            print(
                json.dumps(
                    {
                        "tasks_done": task_index + 1,
                        "tasks_total": len(all_tasks),
                        "frames": sum(len(x) for x in arrays["frame_pos"]),
                    }
                ),
                flush=True,
            )

    payload = {
        **{key: np.concatenate(value, axis=0) for key, value in arrays.items()},
        "static_names": np.asarray(STATIC_NAMES),
        "temporal_names": np.asarray(TEMPORAL_NAMES),
        "task_video": np.asarray(task_video),
        "task_exp_id": np.asarray(task_exp_id),
        "task_domain": np.asarray(task_domain),
        "task_split": np.asarray(task_split),
        "task_fold": np.asarray(task_fold, dtype=np.int16),
        "task_frames": np.asarray(task_frames, dtype=np.int32),
        "task_full_path": np.asarray(task_full_path),
        "task_labels_path": np.asarray(task_labels_path),
    }
    np.savez_compressed(args.out_dir / "candidates.npz", **payload)
    if valid_old_p1_parts:
        old = np.concatenate(valid_old_p1_parts, axis=0)
        np.savez_compressed(
            args.out_dir / "valid793_old_p1.npz",
            rows=np.concatenate(valid_old_rows),
            p1_jf=old[:, 0].astype(np.float32),
            raw_code=old[:, 1].astype(np.int16),
        )
    summary = {
        "tasks": len(task_video),
        "frames": int(len(payload["frame_task"])),
        "domains": {
            domain: int(sum(x == domain for x in task_domain))
            for domain in sorted(set(task_domain))
        },
        "splits": {
            f"{domain}:{split}": int(
                sum(
                    d == domain and s == split
                    for d, s in zip(task_domain, task_split)
                )
            )
            for domain, split in sorted(
                set(zip(task_domain, task_split))
            )
        },
        "static_features": len(STATIC_NAMES),
        "temporal_features": len(TEMPORAL_NAMES),
        "identity_dim": int(payload["identity"].shape[-1]),
        "clip_dim": int(payload["clip"].shape[-1]),
        "shape_dim": int(payload["shape"].shape[-1]),
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
