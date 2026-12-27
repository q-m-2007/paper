#!/usr/bin/env python3
"""Differentiable K=8 trajectory features, selector, and window utility loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


TRAJECTORY_FEATURE_DIM = 96


def _normalize_mask_features(mask_features, t_count, dim=256):
    if mask_features.ndim == 5:
        mask_features = mask_features[0]
    if mask_features.ndim != 4:
        raise RuntimeError(
            ("unexpected mask_features", tuple(mask_features.shape))
        )
    if mask_features.shape[0] != t_count:
        mask_features = mask_features.reshape(
            t_count, dim, *mask_features.shape[-2:]
        )
    return mask_features


def _motion_features(boxes, centroids):
    """boxes: [T,N,4], centroids: [T,N,2] -> [T,N,18]."""
    t_count = boxes.shape[0]
    cx, cy, bw, bh = (
        boxes[..., 0],
        boxes[..., 1],
        boxes[..., 2],
        boxes[..., 3],
    )
    zeros = torch.zeros_like(cx[:1])
    dx = torch.cat([zeros, cx[1:] - cx[:-1]], dim=0)
    dy = torch.cat([zeros, cy[1:] - cy[:-1]], dim=0)
    speed = torch.sqrt(dx * dx + dy * dy + 1e-8)
    direction_cos = torch.where(
        speed > 1e-6,
        dx / speed.clamp_min(1e-6),
        torch.zeros_like(dx),
    )
    direction_sin = torch.where(
        speed > 1e-6,
        dy / speed.clamp_min(1e-6),
        torch.zeros_like(dy),
    )
    if t_count > 2:
        ddx = torch.cat(
            [zeros, zeros, dx[2:] - dx[1:-1]], dim=0
        )
        ddy = torch.cat(
            [zeros, zeros, dy[2:] - dy[1:-1]], dim=0
        )
    else:
        ddx = torch.zeros_like(dx)
        ddy = torch.zeros_like(dy)
    log_area = torch.log(
        (bw * bh).clamp_min(1e-6)
    )
    log_area_velocity = torch.cat(
        [zeros, log_area[1:] - log_area[:-1]], dim=0
    )
    area_ratio = torch.cat(
        [
            torch.ones_like(
                log_area[:1]
            ),
            torch.exp(
                log_area_velocity[1:].clamp(-5.0, 5.0)
            ),
        ],
        dim=0,
    )
    mask_dx = torch.cat(
        [zeros, centroids[1:, :, 0] - centroids[:-1, :, 0]],
        dim=0,
    )
    mask_dy = torch.cat(
        [zeros, centroids[1:, :, 1] - centroids[:-1, :, 1]],
        dim=0,
    )
    return torch.stack(
        [
            cx,
            cy,
            bw,
            bh,
            torch.cat(
                [
                    torch.zeros_like(cx[:1]),
                    torch.ones_like(cx[1:]),
                ],
                dim=0,
            ),
            dx,
            dy,
            speed,
            direction_cos,
            direction_sin,
            ddx,
            ddy,
            log_area_velocity,
            area_ratio,
            centroids[..., 0],
            centroids[..., 1],
            mask_dx,
            mask_dy,
        ],
        dim=-1,
    )


def _soft_centroids(probability):
    t_count, q_count, height, width = probability.shape
    flat = probability.reshape(
        t_count * q_count, -1
    )
    flat = flat / flat.sum(
        dim=1, keepdim=True
    ).clamp_min(1e-6)
    ys = (
        torch.arange(
            height, device=probability.device,
            dtype=probability.dtype
        ) + 0.5
    ) / float(height)
    xs = (
        torch.arange(
            width, device=probability.device,
            dtype=probability.dtype
        ) + 0.5
    ) / float(width)
    yy, xx = torch.meshgrid(
        ys, xs, indexing="ij"
    )
    cx = (flat * xx.reshape(1, -1)).sum(dim=1)
    cy = (flat * yy.reshape(1, -1)).sum(dim=1)
    return torch.stack([cx, cy], dim=1).reshape(
        t_count, q_count, 2
    )


def _p1_statistics(p1_bin):
    t_count, height, width = p1_bin.shape
    area = p1_bin.mean(dim=(-2, -1))
    ys = (
        torch.arange(
            height, device=p1_bin.device,
            dtype=p1_bin.dtype
        ) + 0.5
    ) / float(height)
    xs = (
        torch.arange(
            width, device=p1_bin.device,
            dtype=p1_bin.dtype
        ) + 0.5
    ) / float(width)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    sums = p1_bin.sum(dim=(-2, -1))
    cx = (p1_bin * xx[None]).sum(
        dim=(-2, -1)
    ) / sums.clamp_min(1.0)
    cy = (p1_bin * yy[None]).sum(
        dim=(-2, -1)
    ) / sums.clamp_min(1.0)
    row_any = p1_bin.amax(dim=-1) > 0.5
    col_any = p1_bin.amax(dim=-2) > 0.5
    row_idx = torch.arange(
        height, device=p1_bin.device,
        dtype=p1_bin.dtype
    )
    col_idx = torch.arange(
        width, device=p1_bin.device,
        dtype=p1_bin.dtype
    )
    y0 = torch.where(
        row_any, row_idx[None], height
    ).amin(dim=1) / float(height)
    y1 = (
        torch.where(
            row_any, row_idx[None] + 1.0, 0.0
        ).amax(dim=1)
        / float(height)
    )
    x0 = torch.where(
        col_any, col_idx[None], width
    ).amin(dim=1) / float(width)
    x1 = (
        torch.where(
            col_any, col_idx[None] + 1.0, 0.0
        ).amax(dim=1)
        / float(width)
    )
    boxes = torch.stack(
        [
            0.5 * (x0 + x1),
            0.5 * (y0 + y1),
            (x1 - x0).clamp_min(0.0),
            (y1 - y0).clamp_min(0.0),
        ],
        dim=-1,
    )
    flat = p1_bin.flatten(1)
    inter = flat @ flat.T
    union = (
        flat.sum(1)[:, None]
        + flat.sum(1)[None, :]
        - inter
    ).clamp_min(1.0)
    pair = inter / union
    if t_count > 1:
        adjacent = torch.stack(
            [pair[t, t + 1] for t in range(t_count - 1)],
            dim=0,
        )
        prev = torch.cat([adjacent[:1], adjacent], dim=0)
        nxt = torch.cat([adjacent, adjacent[-1:]], dim=0)
        clip = (
            pair.sum(1) - pair.diagonal()
        ) / float(t_count - 1)
    else:
        prev = torch.ones_like(area)
        nxt = torch.ones_like(area)
        clip = torch.ones_like(area)
    area_mean = area.mean().clamp_min(1e-4)
    area_dev = (area - area_mean).abs() / area_mean
    area_delta = torch.cat(
        [
            torch.zeros_like(area[:1]),
            (area[1:] - area[:-1]).abs(),
        ],
        dim=0,
    ) / area_mean
    edge = (
        (p1_bin[:, 1:] - p1_bin[:, :-1]).abs().sum((1, 2))
        + (p1_bin[:, :, 1:] - p1_bin[:, :, :-1])
        .abs()
        .sum((1, 2))
    )
    perimeter_area = edge / flat.sum(1).clamp_min(1.0)
    border_pixels = (
        p1_bin[:, 0].sum(1)
        + p1_bin[:, -1].sum(1)
        + p1_bin[:, :, 0].sum(1)
        + p1_bin[:, :, -1].sum(1)
    )
    border = border_pixels / flat.sum(1).clamp_min(1.0)
    return {
        "area": area,
        "centroids": torch.stack([cx, cy], dim=-1),
        "boxes": boxes,
        "prev": prev,
        "next": nxt,
        "clip": clip,
        "area_dev": area_dev,
        "area_delta": area_delta,
        "perimeter_area": perimeter_area,
        "border": border,
    }


class WindowTrajectoryUtility(nn.Module):
    def __init__(
        self,
        feature_dim: int = TRAJECTORY_FEATURE_DIM,
        dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.register_buffer("feature_mean", torch.zeros(feature_dim))
        self.register_buffer("feature_std", torch.ones(feature_dim))
        self.feature_proj = nn.Sequential(
            nn.Linear(feature_dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.type_embedding = nn.Embedding(2, dim)
        self.time_embedding = nn.Parameter(
            torch.randn(8, dim) * 0.02
        )
        self.temporal_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=4,
                dim_feedforward=dim * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            num_layers=1,
            enable_nested_tensor=False,
        )
        self.summary_proj = nn.Sequential(
            nn.Linear(dim * 3, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.set_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=4,
                dim_feedforward=dim * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            num_layers=1,
            enable_nested_tensor=False,
        )
        self.choice_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )
        self.gain_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )

    def forward(self, features):
        # features: [B, T, 16, F]
        features = features.permute(0, 2, 1, 3)
        x = (
            features - self.feature_mean
        ) / self.feature_std.clamp_min(1e-4)
        x = x.clamp(-12.0, 12.0)
        bsz, traj_count, t_count, _ = x.shape
        x = self.feature_proj(x)
        is_p1 = torch.zeros(
            traj_count, dtype=torch.long, device=x.device
        )
        is_p1[0] = 1
        x = (
            x
            + self.type_embedding(is_p1)[None, :, None, :]
            + self.time_embedding[
                :t_count
            ].unsqueeze(0).unsqueeze(0)
        )
        x = x.reshape(bsz * traj_count, t_count, -1)
        x = self.temporal_encoder(x).reshape(
            bsz, traj_count, t_count, -1
        )
        summary = torch.cat(
            [
                x.mean(dim=2),
                x.std(dim=2, unbiased=False),
                x.amax(dim=2),
            ],
            dim=-1,
        )
        summary = self.summary_proj(summary)
        encoded = self.set_encoder(summary)
        choice = self.choice_head(encoded).squeeze(-1)
        gain = self.gain_head(encoded).squeeze(-1)
        return choice, gain


def build_trajectory_features(
    inputs,
    outputs,
    p1_masks,
    captured,
):
    pred_masks = outputs["pred_masks"][0]
    pred_logits = outputs["pred_logits"][0]
    pred_boxes = outputs["pred_boxes"][0].float()
    t_count, q_count = pred_masks.shape[:2]
    mask_features = _normalize_mask_features(
        captured["mask_features"], t_count
    )
    feature_h, feature_w = mask_features.shape[-2:]
    query_prob = torch.sigmoid(pred_masks).reshape(
        t_count * q_count, 1,
        pred_masks.shape[-2], pred_masks.shape[-1]
    )
    query_prob = F.interpolate(
        query_prob,
        size=(feature_h, feature_w),
        mode="bilinear",
        align_corners=False,
    ).reshape(t_count, q_count, feature_h, feature_w)
    query_bin = (query_prob > 0.5).float()
    p1_bin = F.interpolate(
        p1_masks.float().unsqueeze(1),
        size=(feature_h, feature_w),
        mode="nearest",
    )[:, 0]
    p1_stats = _p1_statistics(p1_bin)
    qgeom = inputs["query_geom"]
    qpool = inputs["query_pool"]
    p1_pool = inputs["p1_pool"]
    class_prob = pred_logits.reshape(
        t_count, q_count, -1
    ).sigmoid().mean(dim=-1)
    class_logit = pred_logits.reshape(
        t_count, q_count, -1
    ).mean(dim=-1)
    q_centroids = _soft_centroids(query_prob)
    q_motion = _motion_features(pred_boxes, q_centroids)
    p1_motion = _motion_features(
        p1_stats["boxes"][:, None],
        p1_stats["centroids"][:, None],
    )[:, 0]
    rows = torch.arange(t_count, device=p1_bin.device)
    q_flat = query_bin.flatten(2)
    pair_inter = torch.einsum(
        "tqk,trk->tqr", q_flat, q_flat
    )
    q_area = q_flat.sum(2)
    pair_union = (
        q_area[:, :, None]
        + q_area[:, None, :]
        - pair_inter
    ).clamp_min(1.0)
    pair_iou = pair_inter / pair_union
    eye = torch.eye(
        q_count, device=pair_iou.device
    )[None]
    q_consensus = (
        pair_iou * (1.0 - eye)
    ).sum(2) / float(q_count - 1)
    p1_flat = p1_bin.flatten(1)
    inter_p1 = torch.einsum(
        "tk,tqk->tq", p1_flat, q_flat
    )
    area_p1 = p1_flat.sum(1)[:, None]
    union_p1 = (
        area_p1 + q_area - inter_p1
    ).clamp_min(1.0)
    iou_p1 = inter_p1 / union_p1
    p1_consensus = iou_p1.mean(1)
    qcos = F.cosine_similarity(
        qpool, p1_pool[:, None, :],
        dim=-1, eps=1e-6
    )
    p1_support_prob = (
        qcos * class_prob
    ).max(dim=1).values
    p1_support_logit = (
        qcos * class_logit
    ).max(dim=1).values
    features = qgeom.new_zeros(
        (t_count, 16, 48)
    )
    # Query trajectories.
    features[:, 1:, 0] = qgeom[..., 0]
    features[:, 1:, 1] = qgeom[..., 1]
    features[:, 1:, 2] = qgeom[..., 2]
    features[:, 1:, 3] = class_prob
    features[:, 1:, 4] = class_logit
    features[:, 1:, 5] = qgeom[..., 18]
    features[:, 1:, 6] = qgeom[..., 17]
    features[:, 1:, 7] = qgeom[..., 3]
    features[:, 1:, 8] = qgeom[..., 4]
    features[:, 1:, 9] = qgeom[..., 5]
    features[:, 1:, 10] = qgeom[..., 6]
    features[:, 1:, 11] = qgeom[..., 7]
    features[:, 1:, 12] = qgeom[..., 8]
    features[:, 1:, 13] = qgeom[..., 10]
    features[:, 1:, 14] = qgeom[..., 11]
    features[:, 1:, 15] = qgeom[..., 12]
    features[:, 1:, 16] = qgeom[..., 13]
    features[:, 1:, 17] = qgeom[..., 14]
    features[:, 1:, 18] = qgeom[..., 21]
    features[:, 1:, 19] = qgeom[..., 22]
    features[:, 1:, 20] = qgeom[..., 23]
    features[:, 1:, 21] = qgeom[..., 24]
    features[:, 1:, 22] = qgeom[..., 25]
    features[:, 1:, 23] = qgeom[..., 26]
    features[:, 1:, 24] = qgeom[..., 27]
    features[:, 1:, 25:43] = q_motion
    features[:, 1:, 43] = q_consensus
    features[:, 1:, 44] = 0.0
    features[:, 1:, 45] = (
        q_flat.sum(2) > 0
    ).float()
    # P1 trajectory.
    p1_area = p1_stats["area"]
    features[:, 0, 0] = p1_area
    features[:, 0, 1] = p1_area
    features[:, 0, 2] = torch.log(p1_area + 1e-4)
    features[:, 0, 3] = p1_support_prob
    features[:, 0, 4] = p1_support_logit
    features[:, 0, 5] = class_prob.std(
        dim=1, unbiased=False
    )
    prob = class_prob.clamp(1e-5, 1.0 - 1e-5)
    features[:, 0, 6] = -(
        prob * prob.log()
        + (1.0 - prob) * (1.0 - prob).log()
    ).mean(dim=1)
    features[:, 0, 7] = 1.0
    features[:, 0, 8] = 1.0
    features[:, 0, 9] = 1.0
    features[:, 0, 10] = 0.0
    features[:, 0, 11] = 1.0
    features[:, 0, 12] = qcos.max(dim=1).values
    features[:, 0, 13] = p1_stats["prev"]
    features[:, 0, 14] = p1_stats["next"]
    features[:, 0, 15] = p1_stats["clip"]
    features[:, 0, 16] = p1_stats["area_dev"]
    features[:, 0, 17] = p1_stats["area_delta"]
    features[:, 0, 18] = p1_stats["perimeter_area"]
    features[:, 0, 19] = p1_stats["border"]
    p1_box_area = (
        p1_stats["boxes"][:, 2]
        * p1_stats["boxes"][:, 3]
    ).clamp_min(1e-6)
    features[:, 0, 20] = p1_box_area
    features[:, 0, 21] = 1.0
    features[:, 0, 22] = 0.0
    features[:, 0, 23] = 0.0
    features[:, 0, 24] = torch.where(
        p1_box_area > 1e-5,
        p1_area / p1_box_area,
        torch.zeros_like(p1_area),
    ).clamp(0.0, 2.0)
    features[:, 0, 25:43] = p1_motion
    features[:, 0, 43] = p1_consensus
    features[:, 0, 44] = 1.0
    features[:, 0, 45] = (p1_area > 0).float()
    features[:, :, 46] = 1.0
    features[:, :, 47] = 1.0
    p1_features = features[:, 0:1]
    return torch.cat(
        [features, features - p1_features],
        dim=-1,
    )


def soft_iou(pred_prob, target):
    inter = (pred_prob * target).sum((-2, -1))
    union = (
        pred_prob.sum((-2, -1))
        + target.sum((-2, -1))
        - inter
    )
    both_empty = (
        (pred_prob.sum((-2, -1)) <= 1e-6)
        & (target.sum((-2, -1)) <= 1e-6)
    )
    return torch.where(
        both_empty,
        torch.ones_like(inter),
        inter / union.clamp_min(1e-5),
    )


def window_trajectory_loss(
    outputs,
    targets,
    captured,
    reference_utility,
    window_utility,
    device,
    query_choice_weight=2.0,
    positive_weight=5.0,
    synthetic_reference=False,
):
    target_mask = targets[0]["masks"].to(device)
    p1_mask = targets[0].get("p1_masks")
    if p1_mask is None and not synthetic_reference:
        return target_mask.new_zeros(()), {}
    pred_masks = outputs["pred_masks"][0]
    pred_logits = outputs["pred_logits"][0]
    pred_boxes = outputs["pred_boxes"][0]
    if synthetic_reference or p1_mask is None:
        class_score = pred_logits.reshape(
            pred_masks.shape[0],
            pred_masks.shape[1],
            -1,
        ).sigmoid().mean(dim=-1)
        reference_slot = int(
            class_score.mean(dim=0).argmax().detach()
        )
        p1_mask = (
            pred_masks[:, reference_slot] > 0.0
        ).float().detach()
        p1_valid = torch.ones(
            target_mask.shape[0], device=device
        )
    else:
        reference_slot = None
        p1_mask = p1_mask.to(device)
        p1_valid = targets[0].get(
            "p1_valid",
            torch.ones(target_mask.shape[0], device=device),
        ).to(device)
    inputs = reference_utility.build_inputs(
        captured["mask_embeds"],
        captured["mask_features"],
        pred_masks,
        pred_logits,
        pred_boxes,
        p1_mask,
        p1_valid,
    )
    pred_resized = F.interpolate(
        pred_masks.reshape(
            -1, 1,
            pred_masks.shape[-2], pred_masks.shape[-1]
        ),
        size=target_mask.shape[-2:],
        mode="bilinear",
        align_corners=False,
    ).reshape(
        pred_masks.shape[0],
        pred_masks.shape[1],
        *target_mask.shape[-2:],
    )
    query_iou = soft_iou(
        torch.sigmoid(pred_resized),
        target_mask[:, None],
    )
    if p1_mask.shape[-2:] != target_mask.shape[-2:]:
        p1_for_iou = F.interpolate(
            p1_mask[:, None].float(),
            size=target_mask.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )[:, 0]
    else:
        p1_for_iou = p1_mask
    p1_iou = soft_iou(
        p1_for_iou[:, None], target_mask[:, None]
    )[:, 0]
    valid = p1_valid > 0.5
    frame_gain = (
        query_iou - p1_iou[:, None]
    ) * valid[:, None].float()
    window_gain = frame_gain.sum(dim=0).detach()
    if reference_slot is not None:
        window_gain = window_gain.clone()
        window_gain[reference_slot] = 0.0
    features = build_trajectory_features(
        inputs, outputs, p1_mask, captured
    )
    choice, gain = window_utility(
        features[None].float()
    )
    target_gain = torch.cat(
        [window_gain.new_zeros(1), window_gain],
        dim=0,
    )
    best = int(target_gain[1:].argmax())
    target_idx = (
        best + 1
        if float(target_gain[best + 1].detach()) > 0.0
        else 0
    )
    positive = (
        target_gain > 0.05
    ).float()
    bce = F.binary_cross_entropy_with_logits(
        gain[0],
        positive,
        pos_weight=gain.new_tensor(float(positive_weight)),
    )
    # Extra weight on positive-query examples prevents P1 collapse.
    if positive.any():
        positive_error = (
            F.binary_cross_entropy_with_logits(
                gain[0],
                positive,
                pos_weight=gain.new_tensor(
                    float(positive_weight)
                ),
                reduction="none",
            )
            * positive
        ).sum() / positive.sum().clamp_min(1.0)
    else:
        positive_error = gain.sum() * 0.0
    reg = F.smooth_l1_loss(
        gain[0],
        target_gain / 50.0,
        beta=0.2,
    )
    if target_gain[1:].max() > 0.05:
        query_ce = F.cross_entropy(
            gain[:, 1:],
            target_gain[1:].argmax()[None],
        )
    else:
        query_ce = gain.sum() * 0.0
    loss = (
        bce
        + 0.25 * positive_error
        + 0.5 * reg
        + 0.25 * query_ce
    )
    selection_index = int(gain[0].argmax().detach())
    metrics = {
        "window_target_idx": int(target_idx),
        "window_oracle_gain": float(
            target_gain.max().detach()
        ),
        "window_pred_idx": selection_index,
        "window_pred_gain": float(
            gain[0, selection_index].detach()
        ),
        "window_bce": float(bce.detach()),
        "window_reg": float(reg.detach()),
    }
    return loss, metrics
