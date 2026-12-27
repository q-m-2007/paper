#!/usr/bin/env python3
"""Build within-K=8 trajectory statistics for P1's four native branches.

All interactions are strictly inside one causal K=8 clip. No future clip,
future window, GT, or query-model output is read.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


REMOTE_RECOVERY = Path(
    "/mnt/data0/qiaomai/Documents/reports/upstream_candidate_recovery_v1"
)
CACHE = REMOTE_RECOVERY / "ref_joint/p1_window_branch_cache.npz"
PACKED = (
    REMOTE_RECOVERY.parent
    / "p1_rgle_v11/out/d17_baseline/packed.npz"
)
OUTPUT = (
    REMOTE_RECOVERY
    / "ref_joint/p1_branch_trajectory_features_v1.npz"
)


FEATURE_NAMES = [
    "mask_area_mean",
    "mask_area_std",
    "mask_log_area_last_first",
    "mask_nonempty_rate",
    "mask_temporal_iou_mean",
    "mask_temporal_iou_adjacent",
    "mask_temporal_iou_first_last",
    "mask_bbox_cx_mean",
    "mask_bbox_cy_mean",
    "mask_bbox_w_mean",
    "mask_bbox_h_mean",
    "mask_centroid_speed_mean",
    "mask_path_efficiency",
    "mask_border_contact_mean",
    "mask_bbox_fill_mean",
    "mask_area_volatility",
    "quality_mean",
    "quality_std",
    "quality_min",
    "quality_max",
    "quality_last_first",
    "quality_slope",
    "loc_valid_rate",
    "loc_mean",
    "loc_max",
    "loc_last_first",
    "box_conf_mean",
    "box_conf_std",
    "box_conf_last_first",
    *[f"clip_mean_{index}" for index in range(6)],
    *[f"clip_std_{index}" for index in range(6)],
    *[f"clip_last_first_{index}" for index in range(6)],
    *[f"sim_to_branch_mean_{index}" for index in range(4)],
    "sim_std_mean",
    "sim_max",
    "sim_min",
    "identity_to_proto_mean",
    "identity_to_proto_std",
    "identity_to_proto_min",
    "identity_adjacent_cos_mean",
    "identity_adjacent_cos_std",
    "identity_pairwise_cos_mean",
    "identity_to_base_proto",
    "identity_to_fresh_proto",
    "identity_best_other_proto",
    "identity_proto_margin",
    "quality_rank_mean",
    "loc_rank_mean",
    "clip_rank_mean",
]
IDX_ID_TO_BASE = FEATURE_NAMES.index("identity_to_base_proto")
IDX_ID_TO_FRESH = FEATURE_NAMES.index("identity_to_fresh_proto")
IDX_ID_BEST_OTHER = FEATURE_NAMES.index("identity_best_other_proto")
IDX_ID_PROTO_MARGIN = FEATURE_NAMES.index("identity_proto_margin")
IDX_QUALITY_RANK = FEATURE_NAMES.index("quality_rank_mean")
IDX_LOC_RANK = FEATURE_NAMES.index("loc_rank_mean")
IDX_CLIP_RANK = FEATURE_NAMES.index("clip_rank_mean")


def rank01(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, axis=1, kind="stable")
    ranks = np.empty_like(order, dtype=np.float32)
    rows = np.arange(values.shape[0])[:, None]
    ranks[rows, order] = np.arange(
        values.shape[1], dtype=np.float32
    )[None] / max(values.shape[1] - 1, 1)
    return ranks


def slope(values: np.ndarray) -> np.ndarray:
    count = values.shape[0]
    if count <= 1:
        return np.zeros(values.shape[1:], dtype=np.float32)
    x = np.arange(count, dtype=np.float32)
    x = x - x.mean()
    denom = float((x * x).sum())
    return np.tensordot(x, values.astype(np.float32), axes=(0, 0)) / denom


def unpack_masks(packed_masks: np.ndarray) -> np.ndarray:
    return np.unpackbits(
        packed_masks, axis=-1, bitorder="big"
    ).astype(bool)


def mask_box_stats(mask: np.ndarray) -> tuple[np.ndarray, ...]:
    rows = mask.any(axis=2)
    cols = mask.any(axis=1)
    n_rows = rows.sum(axis=1)
    n_cols = cols.sum(axis=1)
    y = np.arange(96, dtype=np.float32)[None, :]
    x = y.copy()
    area = mask.sum(axis=(1, 2))
    cx = (mask.sum(1) * x).sum(1) / np.maximum(area, 1)
    cy = (mask.sum(2) * y).sum(1) / np.maximum(area, 1)
    bw = n_cols.astype(np.float32) / 96.0
    bh = n_rows.astype(np.float32) / 96.0
    cx = np.where(area > 0, (cx + 0.5) / 96.0, 0.0)
    cy = np.where(area > 0, (cy + 0.5) / 96.0, 0.0)
    fill = (area.astype(np.float32) / 9216.0) / np.maximum(
        bw * bh, 1e-6
    )
    border = (
        mask[:, 0, :].sum(1)
        + mask[:, -1, :].sum(1)
        + mask[:, :, 0].sum(1)
        + mask[:, :, -1].sum(1)
    )
    border_contact = border / np.maximum(area, 1)
    return area, cx, cy, bw, bh, fill, border_contact


def pair_iou_over_time(
    flat_masks: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    count = len(flat_masks)
    pair = np.ones((count, count), dtype=np.float32)
    for left in range(count):
        if not valid[left]:
            continue
        for right in range(left + 1, count):
            if not valid[right]:
                continue
            inter = float(np.dot(flat_masks[left], flat_masks[right]))
            area_left = float(flat_masks[left].sum())
            area_right = float(flat_masks[right].sum())
            union = area_left + area_right - inter
            value = 1.0 if union <= 0 else inter / union
            pair[left, right] = value
            pair[right, left] = value
    mask = valid[:, None] & valid[None, :]
    np.fill_diagonal(mask, False)
    return pair, mask


def trajectory_vector(
    mask: np.ndarray,
    valid: np.ndarray,
    identity: np.ndarray,
    quality: np.ndarray,
    loc: np.ndarray,
    boxes: np.ndarray,
    clip: np.ndarray,
    sims: np.ndarray,
) -> np.ndarray:
    mask = mask[valid]
    identity = identity[valid].astype(np.float32)
    quality = quality[valid].astype(np.float32)
    loc = loc[valid].astype(np.float32)
    boxes = boxes[valid].astype(np.float32)
    clip = clip[valid].astype(np.float32)
    sims = sims[valid].astype(np.float32)
    count = int(valid.sum())
    if count == 0:
        return np.zeros(len(FEATURE_NAMES), dtype=np.float32)

    area, cx, cy, bw, bh, fill, border = mask_box_stats(mask)
    area_norm = area.astype(np.float32) / 9216.0
    flat = mask.reshape(count, -1).astype(np.float32)
    pair, pair_mask = pair_iou_over_time(flat, np.ones(count, bool))
    temporal_mean = (
        float(pair[pair_mask].mean()) if pair_mask.any() else 1.0
    )
    adjacent = np.diagonal(pair, offset=0)
    if count > 1:
        adjacent_iou = float(
            np.asarray(
                [pair[index, index + 1] for index in range(count - 1)]
            ).mean()
        )
        dx = np.diff(cx)
        dy = np.diff(cy)
        speed = np.hypot(dx, dy)
        path_length = float(speed.sum())
        endpoint = float(np.hypot(cx[-1] - cx[0], cy[-1] - cy[0]))
        path_efficiency = (
            endpoint / path_length if path_length > 1e-6 else 0.0
        )
        speed_mean = float(speed.mean())
    else:
        adjacent_iou = 1.0
        path_efficiency = 0.0
        speed_mean = 0.0

    identity_norm = np.linalg.norm(identity, axis=-1, keepdims=True)
    identity_unit = np.where(
        identity_norm > 1e-6,
        identity / np.maximum(identity_norm, 1e-6),
        0.0,
    )
    proto = identity_unit.mean(axis=0)
    proto = proto / max(float(np.linalg.norm(proto)), 1e-6)
    self_cos = identity_unit @ proto
    if count > 1:
        adjacent_cos = np.sum(
            identity_unit[1:] * identity_unit[:-1], axis=1
        )
        gram = identity_unit @ identity_unit.T
        upper = np.triu(np.ones_like(gram, dtype=bool), 1)
        pair_cos = float(gram[upper].mean())
    else:
        adjacent_cos = np.ones(1, dtype=np.float32)
        pair_cos = 1.0

    box_conf = boxes[:, 4]
    quality_lf = float(quality[-1] - quality[0])
    loc_lf = float(loc[-1] - loc[0])
    box_lf = float(box_conf[-1] - box_conf[0])
    clip_mean = clip.mean(axis=0)
    clip_std = clip.std(axis=0)
    clip_lf = clip[-1] - clip[0]
    sim_mean = sims.mean(axis=0)
    area_volatility = float(
        area_norm.std() / max(float(area_norm.mean()), 1e-4)
    )
    values = [
        float(area_norm.mean()),
        float(area_norm.std()),
        float(np.log(area[-1] + 1.0) - np.log(area[0] + 1.0)),
        float((area > 0).mean()),
        temporal_mean,
        adjacent_iou,
        float(pair[0, -1]) if count > 1 else 1.0,
        float(cx.mean()),
        float(cy.mean()),
        float(bw.mean()),
        float(bh.mean()),
        speed_mean,
        path_efficiency,
        float(border.mean()),
        float(fill.mean()),
        area_volatility,
        float(quality.mean()),
        float(quality.std()),
        float(quality.min()),
        float(quality.max()),
        quality_lf,
        float(slope(quality)),
        float((loc > 0).mean()),
        float(loc.mean()),
        float(loc.max()),
        loc_lf,
        float(box_conf.mean()),
        float(box_conf.std()),
        box_lf,
        *clip_mean.tolist(),
        *clip_std.tolist(),
        *clip_lf.tolist(),
        *sim_mean.tolist(),
        float(sims.std(axis=0).mean()),
        float(sims.max()),
        float(sims.min()),
        float(self_cos.mean()),
        float(self_cos.std()),
        float(self_cos.min()),
        float(adjacent_cos.mean()),
        float(adjacent_cos.std()),
        pair_cos,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]
    if len(values) != len(FEATURE_NAMES):
        raise RuntimeError(("feature length", len(values), len(FEATURE_NAMES)))
    return np.asarray(values, dtype=np.float32)


def main() -> None:
    with np.load(CACHE, allow_pickle=False) as cache:
        meta = cache["meta"].astype(np.int64)
        valid = cache["valid"].astype(bool)
        folds = cache["folds"].astype(np.int64)
    with np.load(PACKED, allow_pickle=False) as packed:
        packed_meta = packed["meta"].astype(np.int64)
        packed_masks = packed["masks"]
        identity = packed["identity"].astype(np.float32)
        quality = packed["quality"].astype(np.float32)
        loc = packed["loc"].astype(np.float32)
        boxes = packed["boxes"].astype(np.float32)
        clip = packed["clip"].astype(np.float32)
        sims = packed["sims"].astype(np.float32)
    if not np.array_equal(meta, packed_meta):
        raise RuntimeError("packed/meta mismatch")

    features = np.zeros(
        (len(meta), 4, len(FEATURE_NAMES)), dtype=np.float32
    )
    for window in range(len(meta)):
        masks = unpack_masks(packed_masks[window])
        window_valid = valid[window]
        for branch in range(4):
            features[window, branch] = trajectory_vector(
                masks[:, branch],
                window_valid,
                identity[window, :, branch],
                quality[window, :, branch],
                loc[window, :, branch],
                boxes[window, :, branch],
                clip[window, :, branch],
                sims[window, :, branch],
            )

        # Cross-branch prototype identity contrast.
        protos = []
        for branch in range(4):
            ids = identity[window, window_valid, branch]
            ids_norm = np.linalg.norm(ids, axis=1, keepdims=True)
            ids_unit = np.where(
                ids_norm > 1e-6,
                ids / np.maximum(ids_norm, 1e-6),
                0.0,
            )
            proto = ids_unit.mean(axis=0)
            protos.append(
                proto / max(float(np.linalg.norm(proto)), 1e-6)
            )
        protos = np.asarray(protos, dtype=np.float32)
        proto_sim = protos @ protos.T
        for branch in range(4):
            others = [
                other for other in range(4) if other != branch
            ]
            features[window, branch, IDX_ID_TO_BASE] = float(
                proto_sim[branch, 0]
            )
            features[window, branch, IDX_ID_TO_FRESH] = float(
                proto_sim[branch, 1]
            )
            features[window, branch, IDX_ID_BEST_OTHER] = float(
                proto_sim[branch, others].max()
            )
            features[window, branch, IDX_ID_PROTO_MARGIN] = float(
                proto_sim[branch, branch]
                - proto_sim[branch, others].max()
            )

        q = quality[window, window_valid]
        loc_window = loc[window, window_valid]
        clip_window = clip[window, window_valid].sum(axis=-1)
        features[window, :, IDX_QUALITY_RANK] = rank01(q).mean(axis=0)
        features[window, :, IDX_LOC_RANK] = rank01(loc_window).mean(axis=0)
        features[window, :, IDX_CLIP_RANK] = rank01(clip_window).mean(axis=0)

        if window % 250 == 0 or window + 1 == len(meta):
            print(
                json.dumps(
                    {
                        "stage": "trajectory_cache",
                        "windows_done": window + 1,
                        "windows_total": len(meta),
                    }
                ),
                flush=True,
            )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT,
        trajectory_features=features.astype(np.float16),
        feature_names=np.asarray(FEATURE_NAMES),
        meta=meta,
        folds=folds,
        valid=valid,
    )
    print(
        json.dumps(
            {
                "output": str(OUTPUT),
                "shape": list(features.shape),
                "features": len(FEATURE_NAMES),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
