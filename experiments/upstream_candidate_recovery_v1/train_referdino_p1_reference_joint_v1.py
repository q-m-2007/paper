#!/usr/bin/env python3
"""Minimal P1-aware causal query tracker joint utility-head experiment.

The utility head receives the 15 ReferDINO query tokens plus one explicit P1
mask reference token. It is trained with GT mask quality and listwise
best-candidate loss while the existing ReferDINO LoRA/decoder remains frozen
or trainable according to the official clean checkpoint setup.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


RECOVERY = Path("/Users/Admin/samwise-research/upstream_candidate_recovery_v1")
REMOTE_RECOVERY = Path(
    "/mnt/data0/qiaomai/Documents/reports/upstream_candidate_recovery_v1"
)
sys.path.insert(0, str(REMOTE_RECOVERY))
sys.path.insert(0, str(RECOVERY))

import train_referdino_causal_finetune_v1 as base  # noqa: E402
import probe_referdino_external_v1 as ref  # noqa: E402
import pilot_referdino_gap_v1 as pilot  # noqa: E402
from window_trajectory_module_v1 import (  # noqa: E402
    WindowTrajectoryUtility,
    window_trajectory_loss,
)


PACKED = (
    REMOTE_RECOVERY.parent
    / "p1_rgle_v11/out/d17_baseline/packed.npz"
)
REPLAY = (
    REMOTE_RECOVERY.parent
    / "p1_rgle_v11/out/d17_baseline/replay_decisions.npz"
)
FROZEN_P1_ROOT = (
    REMOTE_RECOVERY.parent
    / "p2_identity_metric_v1/k8_always_train529_v1/tasks/"
    "cache249_plus_extra200_plus_v3"
)


class P1CausalClipDataset(base.CausalClipDataset):
    def __init__(
        self,
        tasks,
        meta,
        mask_dict,
        resolution,
        p1_lookup,
        clip_len=8,
    ):
        super().__init__(
            tasks, meta, mask_dict, resolution, clip_len=clip_len
        )
        self.allow_empty_clips = True
        self.p1_lookup = p1_lookup
        # Cover each task tail without changing old non-overlapping chunks.
        # For evaluation, duplicates are resolved by keeping the first result.
        self.samples = []
        for tid, task in enumerate(tasks):
            n_frames = int(task["frames"])
            starts = list(
                range(0, n_frames - clip_len + 1, clip_len)
            )
            if (
                starts
                and starts[-1] + clip_len < n_frames
            ):
                starts.append(n_frames - clip_len)
            for start in starts:
                self.samples.append((tid, start))

    def __getitem__(self, index):
        images, target = super().__getitem__(index)
        local_tid, start = self.samples[index]
        task = self.tasks[local_tid]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        masks = []
        valid = []
        for pos in range(start, start + self.clip_len):
            mask = self.p1_lookup.get((video, exp_id, pos))
            if mask is None:
                mask = np.zeros((96, 96), dtype=np.float32)
                valid.append(0.0)
            else:
                valid.append(1.0)
            masks.append(torch.from_numpy(mask.astype(np.float32)))
        p1_masks = torch.stack(masks)[:, None].float()
        target["p1_masks"] = F.interpolate(
            p1_masks,
            size=target["masks"].shape[-2:],
            mode="nearest",
        )[:, 0]
        target["p1_valid"] = torch.tensor(valid, dtype=torch.float32)
        return images, target

    def filter_empty_training_clips(self):
        """Remove all-empty GT clips without changing sample-to-label alignment."""
        frame_has_target = {}
        kept = []
        for tid, start in self.samples:
            if tid not in frame_has_target:
                task = self.tasks[tid]
                video = str(task["video"])
                exp_id = str(task["exp_id"])
                target_ids = [
                    str(value)
                    for value in self.meta[video]["expressions"][exp_id].get(
                        "anno_id", []
                    )
                ]
                valid = []
                for pos in range(int(task["frames"])):
                    present = False
                    for aid in target_ids:
                        seq = self.mask_dict.get(str(aid))
                        if (
                            isinstance(seq, list)
                            and pos < len(seq)
                            and seq[pos] is not None
                            and float(base.coco.area(seq[pos])) > 0
                        ):
                            present = True
                            break
                    valid.append(present)
                frame_has_target[tid] = valid
            if any(
                frame_has_target[tid][start : start + self.clip_len]
            ):
                kept.append((tid, start))
        removed = len(self.samples) - len(kept)
        self.samples = kept
        return removed


class MarkExternalDataset(torch.utils.data.Dataset):
    """Mark non-MeViS clips so utility training uses a synthetic reference."""

    def __init__(self, dataset, domain_id: int):
        self.dataset = dataset
        self.domain_id = int(domain_id)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        images, target = self.dataset[index]
        target["is_external"] = torch.tensor(1.0)
        target["external_domain_id"] = torch.tensor(
            self.domain_id, dtype=torch.int64
        )
        return images, target


def _frozen_p1_key_to_index():
    frozen_tasks = json.loads(
        (FROZEN_P1_ROOT / "tasks.json").read_text()
    )
    return {
        (str(task["video"]), str(task["exp_id"])): index
        for index, task in enumerate(frozen_tasks)
    }


def build_p1_action_lookup():
    import json
    import numpy as np

    tasks = json.loads(base.TASKS.read_text())
    key_to_index = _frozen_p1_key_to_index()
    lookup = {}
    for task in tasks:
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        index = key_to_index[(video, exp_id)]
        with np.load(
            FROZEN_P1_ROOT / "task_masks" / f"{index:04d}.npz",
            allow_pickle=True,
        ) as z:
            codes = z["raw_code"].astype(np.int64)
        for pos, action in enumerate(codes.tolist()):
            lookup[(video, exp_id, pos)] = int(action)
    return lookup


def build_p1_lookup():
    import json
    import numpy as np

    tasks = json.loads(base.TASKS.read_text())
    key_to_index = _frozen_p1_key_to_index()
    lookup = {}
    for task in tasks:
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        index = key_to_index[(video, exp_id)]
        with np.load(
            FROZEN_P1_ROOT / "task_masks" / f"{index:04d}.npz",
            allow_pickle=True,
        ) as z:
            packed_masks = z["p1_masks"].astype(np.uint8)
        masks = np.unpackbits(
            packed_masks, axis=-1
        )[..., :96].astype(bool)
        for pos, mask in enumerate(masks):
            lookup[(video, exp_id, pos)] = mask
    return lookup


def _normalize_mask_embed(mask_embed, t_count, q_count):
    if mask_embed.ndim != 3:
        raise RuntimeError(("unexpected mask_embed", tuple(mask_embed.shape)))
    if mask_embed.shape[0] == q_count and mask_embed.shape[1] == t_count:
        return mask_embed.permute(1, 0, 2)
    if mask_embed.shape[0] == t_count and mask_embed.shape[1] == q_count:
        return mask_embed
    if mask_embed.shape[0] == 1 and mask_embed.shape[1] == q_count:
        # B=1 training output may retain a leading batch dimension.
        return mask_embed[0]
    raise RuntimeError(
        (
            "mask_embed mismatch",
            tuple(mask_embed.shape),
            {"t_count": t_count, "q_count": q_count},
        )
    )


def _try_normalize_mask_embed(mask_embed, t_count, q_count):
    """Return aligned query tokens, or None when the decoder hook is pre-selection."""
    candidates = (
        mask_embed
        if isinstance(mask_embed, (list, tuple))
        else [mask_embed]
    )
    for candidate in reversed(candidates):
        try:
            return _normalize_mask_embed(
                candidate, t_count, q_count
            )
        except RuntimeError:
            continue
    return None


def _normalize_mask_features(mask_features, t_count, dim=256):
    if mask_features.ndim == 5:
        mask_features = mask_features[0]
    if mask_features.ndim != 4:
        raise RuntimeError(
            ("unexpected mask_features", tuple(mask_features.shape))
        )
    if mask_features.shape[0] != t_count:
        mask_features = mask_features.reshape(
            t_count,
            dim,
            *mask_features.shape[-2:],
        )
    return mask_features


class P1ReferenceUtility(nn.Module):
    def __init__(self, dim=256, hidden=128, geom_dim=29):
        super().__init__()
        self.register_buffer("query_geom_mean", torch.zeros(geom_dim))
        self.register_buffer("query_geom_std", torch.ones(geom_dim))
        self.register_buffer("p1_geom_mean", torch.zeros(3))
        self.register_buffer("p1_geom_std", torch.ones(3))
        self.query_pool_proj = nn.Linear(dim, dim, bias=False)
        self.query_geom_proj = nn.Linear(geom_dim, dim, bias=False)
        self.p1_pool_proj = nn.Linear(dim, dim, bias=False)
        self.p1_geom_proj = nn.Linear(3, dim, bias=False)
        self.query_token_proj = nn.Linear(dim, dim, bias=False)
        self.reference_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.type_embedding = nn.Parameter(torch.randn(1, 2, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=8,
            dim_feedforward=dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=1, enable_nested_tensor=False
        )
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Dropout(0.1),
            nn.Linear(dim * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def build_inputs(
        self,
        mask_embed,
        mask_features,
        pred_masks,
        pred_logits,
        pred_boxes,
        p1_masks,
        p1_valid,
    ):
        t_count, q_count = pred_masks.shape[:2]
        aligned_mask_embed = _try_normalize_mask_embed(
            mask_embed, t_count, q_count
        )
        if not getattr(self, "_logged_alignment", False):
            print(
                json.dumps(
                    {
                        "stage": "utility_alignment",
                        "t_count": int(t_count),
                        "q_count": int(q_count),
                        "raw_mask_embed_aligned": (
                            aligned_mask_embed is not None
                        ),
                    }
                ),
                flush=True,
            )
            self._logged_alignment = True
        mask_features = _normalize_mask_features(
            mask_features, t_count
        )
        feature_h, feature_w = mask_features.shape[-2:]
        query_prob = torch.sigmoid(pred_masks).reshape(
            t_count * q_count,
            1,
            pred_masks.shape[-2],
            pred_masks.shape[-1],
        )
        query_prob = F.interpolate(
            query_prob,
            size=(feature_h, feature_w),
            mode="bilinear",
            align_corners=False,
        ).reshape(t_count, q_count, feature_h, feature_w)
        query_weight = query_prob / query_prob.sum(
            dim=(-2, -1), keepdim=True
        ).clamp_min(1e-5)
        feature_nhwc = mask_features.permute(0, 2, 3, 1)
        query_pool = torch.einsum(
            "tqhw,thwd->tqd", query_weight, feature_nhwc
        )
        p1_bin = F.interpolate(
            p1_masks.float().unsqueeze(1),
            size=(feature_h, feature_w),
            mode="nearest",
        )[:, 0]
        p1_area = p1_masks.float().mean(dim=(-2, -1))
        p1_weight = p1_bin / p1_bin.sum(
            dim=(-2, -1), keepdim=True
        ).clamp_min(1e-5)
        p1_pool = torch.einsum(
            "thw,thwd->td", p1_weight, feature_nhwc
        )
        # The hook sees every decoder/intermediate call, including the final
        # 900-query interm branch. Select the raw token only when its shape is
        # proven to match the returned 15 pred_masks; pooling is the fallback.
        query_source = (
            aligned_mask_embed
            if aligned_mask_embed is not None
            else query_pool
        )
        query_area = query_prob.mean(dim=(-2, -1))
        query_binary = (query_prob > 0.5).float()
        query_hard_area = query_binary.mean(dim=(-2, -1))
        p1_hard_area = p1_bin.mean(dim=(-2, -1))
        intersection = (
            query_binary * p1_bin[:, None, :, :]
        ).sum(dim=(-2, -1))
        query_sum = query_binary.sum(dim=(-2, -1))
        p1_sum = p1_bin.sum(dim=(-2, -1))[:, None]
        union = (query_sum + p1_sum - intersection).clamp_min(1.0)
        iou_p1 = intersection / union
        both_empty = (query_sum <= 0) & (p1_sum <= 0)
        iou_p1 = torch.where(
            both_empty, torch.ones_like(iou_p1), iou_p1
        )
        contain_query = intersection / query_sum.clamp_min(1.0)
        contain_p1 = intersection / p1_sum.clamp_min(1.0)
        log_area_ratio = torch.log(
            (query_hard_area + 1e-4)
            / (p1_hard_area[:, None] + 1e-4)
        )
        pool_cosine_p1 = F.cosine_similarity(
            query_pool,
            p1_pool[:, None, :],
            dim=-1,
            eps=1e-6,
        )
        decoder_region_cosine = F.cosine_similarity(
            query_source,
            query_pool,
            dim=-1,
            eps=1e-6,
        )
        class_prob = (
            pred_logits.reshape(
                t_count, q_count, -1
            ).sigmoid().mean(dim=-1)
        )
        class_logit = pred_logits.reshape(
            t_count, q_count, -1
        ).mean(dim=-1)
        # Temporal consistency of the tracked query slots within K=8.
        flat_masks = query_binary.flatten(2)
        joint_area = flat_masks.sum(dim=-1)
        pair_inter = torch.einsum(
            "tqf,sqf->tsq", flat_masks, flat_masks
        )
        pair_union = (
            joint_area[:, None, :]
            + joint_area[None, :, :]
            - pair_inter
        ).clamp_min(1.0)
        pair_iou = pair_inter / pair_union
        if t_count > 1:
            adjacent = torch.stack(
                [
                    pair_iou[index, index + 1]
                    for index in range(t_count - 1)
                ],
                dim=0,
            )
            temporal_next = torch.cat(
                [adjacent, adjacent[-1:]], dim=0
            )
            temporal_prev = torch.cat(
                [adjacent[:1], adjacent], dim=0
            )
            temporal_clip_mean = (
                pair_iou.sum(dim=1)
                - torch.diagonal(
                    pair_iou, dim1=0, dim2=1
                ).transpose(0, 1)
            ) / float(t_count - 1)
            clip_area_mean = joint_area.mean(
                dim=0, keepdim=True
            ).clamp_min(1.0)
            temporal_area_dev = (
                (joint_area - clip_area_mean).abs()
                / clip_area_mean
            )
            temporal_area_delta = torch.cat(
                [
                    (
                        joint_area[1:] - joint_area[:-1]
                    ).abs()[:1],
                    (
                        joint_area[1:] - joint_area[:-1]
                    ).abs(),
                ],
                dim=0,
            ) / clip_area_mean
        else:
            temporal_next = torch.ones_like(joint_area)
            temporal_prev = torch.ones_like(joint_area)
            temporal_clip_mean = torch.ones_like(joint_area)
            temporal_area_dev = torch.zeros_like(joint_area)
            temporal_area_delta = torch.zeros_like(joint_area)
        p1_iou_clip_mean = iou_p1.mean(
            dim=0, keepdim=True
        ).expand_as(iou_p1)
        p1_iou_delta = iou_p1 - p1_iou_clip_mean
        prob_for_entropy = query_prob.clamp(1e-5, 1.0 - 1e-5)
        prob_entropy = -(
            prob_for_entropy * prob_for_entropy.log()
            + (1.0 - prob_for_entropy)
            * (1.0 - prob_for_entropy).log()
        ).mean(dim=(-2, -1))
        prob_std = query_prob.std(dim=(-2, -1), unbiased=False)
        mask_logit_mean = pred_masks.mean(dim=(-2, -1))
        mask_logit_abs_mean = pred_masks.abs().mean(dim=(-2, -1))
        edge = (
            (query_binary[..., 1:, :] - query_binary[..., :-1, :])
            .abs()
            .sum(dim=(-2, -1))
            + (
                query_binary[..., :, 1:]
                - query_binary[..., :, :-1]
            )
            .abs()
            .sum(dim=(-2, -1))
        )
        perimeter_area = edge / joint_area.clamp_min(1.0)
        border_pixels = (
            query_binary[..., 0, :].sum(dim=-1)
            + query_binary[..., -1, :].sum(dim=-1)
            + query_binary[..., :, 0].sum(dim=-1)
            + query_binary[..., :, -1].sum(dim=-1)
        )
        border_contact = border_pixels / joint_area.clamp_min(1.0)
        boxes = pred_boxes.float().reshape(
            t_count, q_count, 4
        )
        box_area = (boxes[..., 2] * boxes[..., 3]).clamp_min(1e-6)
        p1_area_pixels = p1_bin.sum(dim=(-2, -1)).clamp_min(1.0)
        ys = (
            torch.arange(
                feature_h, device=query_prob.device,
                dtype=query_prob.dtype
            )
            + 0.5
        ) / float(feature_h)
        xs = (
            torch.arange(
                feature_w, device=query_prob.device,
                dtype=query_prob.dtype
            )
            + 0.5
        ) / float(feature_w)
        p1_cy = (
            p1_bin * ys[None, :, None]
        ).sum(dim=(-2, -1)) / p1_area_pixels
        p1_cx = (
            p1_bin * xs[None, None, :]
        ).sum(dim=(-2, -1)) / p1_area_pixels
        row_any = p1_bin.amax(dim=-1) > 0.5
        col_any = p1_bin.amax(dim=-2) > 0.5
        row_idx = torch.arange(
            feature_h, device=query_prob.device,
            dtype=query_prob.dtype
        )
        col_idx = torch.arange(
            feature_w, device=query_prob.device,
            dtype=query_prob.dtype
        )
        p1_y0 = torch.where(
            row_any, row_idx[None, :], feature_h
        ).amin(dim=1) / float(feature_h)
        p1_y1 = (
            torch.where(
                row_any, row_idx[None, :] + 1.0, 0.0
            ).amax(dim=1)
            / float(feature_h)
        )
        p1_x0 = torch.where(
            col_any, col_idx[None, :], feature_w
        ).amin(dim=1) / float(feature_w)
        p1_x1 = (
            torch.where(
                col_any, col_idx[None, :] + 1.0, 0.0
            ).amax(dim=1)
            / float(feature_w)
        )
        p1_box_area = (
            (p1_x1 - p1_x0).clamp_min(0.0)
            * (p1_y1 - p1_y0).clamp_min(0.0)
        )
        q_x0 = boxes[..., 0] - 0.5 * boxes[..., 2]
        q_y0 = boxes[..., 1] - 0.5 * boxes[..., 3]
        q_x1 = boxes[..., 0] + 0.5 * boxes[..., 2]
        q_y1 = boxes[..., 1] + 0.5 * boxes[..., 3]
        p1_x0 = p1_x0[:, None]
        p1_y0 = p1_y0[:, None]
        p1_x1 = p1_x1[:, None]
        p1_y1 = p1_y1[:, None]
        box_inter_x = (
            torch.minimum(q_x1, p1_x1)
            - torch.maximum(q_x0, p1_x0)
        ).clamp_min(0.0)
        box_inter_y = (
            torch.minimum(q_y1, p1_y1)
            - torch.maximum(q_y0, p1_y0)
        ).clamp_min(0.0)
        box_inter = box_inter_x * box_inter_y
        box_iou_p1 = box_inter / (
            box_area + p1_box_area[:, None] - box_inter
        ).clamp_min(1e-6)
        box_center_dist = torch.sqrt(
            (boxes[..., 0] - p1_cx[:, None]) ** 2
            + (boxes[..., 1] - p1_cy[:, None]) ** 2
        )
        log_box_area_ratio_p1 = torch.log(
            (box_area + 1e-4)
            / (p1_box_area[:, None] + 1e-4)
        )
        box_mask_fill = query_hard_area / box_area
        query_geom = torch.stack(
            [
                query_hard_area,
                query_area,
                torch.log(query_hard_area.clamp_min(1e-4)),
                iou_p1,
                contain_query,
                contain_p1,
                log_area_ratio,
                pool_cosine_p1,
                decoder_region_cosine,
                class_prob,
                temporal_prev,
                temporal_next,
                temporal_clip_mean,
                temporal_area_dev,
                temporal_area_delta,
                p1_iou_clip_mean,
                p1_iou_delta,
                prob_entropy,
                prob_std,
                mask_logit_mean,
                mask_logit_abs_mean,
                perimeter_area,
                border_contact,
                box_area,
                box_iou_p1,
                box_center_dist,
                log_box_area_ratio_p1,
                box_mask_fill,
                class_logit,
            ],
            dim=-1,
        )
        p1_geom = torch.stack(
            [
                p1_area,
                torch.log(p1_area.clamp_min(1e-4)),
                (p1_area <= 1e-6).float(),
            ],
            dim=-1,
        )
        return {
            "query_source": query_source,
            "query_pool": query_pool,
            "query_geom": query_geom,
            "p1_pool": p1_pool,
            "p1_geom": p1_geom,
        }

    def forward_from_inputs(self, inputs):
        query_source = inputs["query_source"]
        query_pool = inputs["query_pool"]
        query_geom = inputs["query_geom"]
        p1_pool = inputs["p1_pool"]
        p1_geom = inputs["p1_geom"]
        q_count = query_source.shape[1]
        query_source = query_source.half().float()
        query_pool = query_pool.half().float()
        p1_pool = p1_pool.half().float()
        query_source = F.normalize(
            query_source, dim=-1, eps=1e-6
        )
        query_pool = F.normalize(
            query_pool, dim=-1, eps=1e-6
        )
        p1_pool = F.normalize(p1_pool, dim=-1, eps=1e-6)
        query_geom = (
            query_geom - self.query_geom_mean
        ) / self.query_geom_std.clamp_min(1e-4)
        p1_geom = (
            p1_geom - self.p1_geom_mean
        ) / self.p1_geom_std.clamp_min(1e-4)
        query_tokens = (
            self.query_token_proj(query_source)
            + self.query_pool_proj(query_pool)
            + self.query_geom_proj(query_geom)
            + self.type_embedding[:, 0:1, :]
        )
        p1_tokens = (
            self.p1_pool_proj(p1_pool)
            + self.p1_geom_proj(p1_geom)
            + self.reference_token[:, 0, :]
            + self.type_embedding[:, 1, :]
        )[:, None, :]
        tokens = torch.cat([query_tokens, p1_tokens], dim=1)
        encoded = self.encoder(tokens)
        encoded_queries = encoded[:, :q_count]
        encoded_p1 = encoded[:, q_count : q_count + 1]
        relative_input = torch.cat(
            [
                encoded_queries - encoded_p1,
                encoded_queries * encoded_p1,
            ],
            dim=-1,
        )
        query_scores = self.head(relative_input).squeeze(-1)
        scores = torch.cat(
            [query_scores, torch.zeros_like(query_scores[:, :1])],
            dim=1,
        )
        return scores, tokens

    def forward(
        self,
        mask_embed,
        mask_features,
        pred_masks,
        pred_logits,
        pred_boxes,
        p1_masks,
        p1_valid,
    ):
        inputs = self.build_inputs(
            mask_embed,
            mask_features,
            pred_masks,
            pred_logits,
            pred_boxes,
            p1_masks,
            p1_valid,
        )
        return self.forward_from_inputs(inputs)


class JointRunner(nn.Module):
    def __init__(self, model, utility, window_utility=None):
        super().__init__()
        self.model = model
        self.utility = utility
        self.window_utility = window_utility
        self.captured = {}

        self.model.mask_decoder[-1].register_forward_hook(
            self._mask_embed_hook
        )
        self.model.pixel_decoder.register_forward_hook(
            self._mask_features_hook
        )

    def _mask_embed_hook(self, _module, _inputs, output):
        self.captured.setdefault("mask_embeds", []).append(output)

    def _mask_features_hook(self, _module, _inputs, output):
        self.captured["mask_features"] = output

    def forward_train(self, samples, captions, targets):
        self.captured.clear()
        outputs = self.model(samples, captions, targets)
        return outputs

    def utility_scores(self, outputs, p1_masks, p1_valid):
        pred_masks = outputs["pred_masks"][0]
        pred_logits = outputs["pred_logits"][0]
        pred_boxes = outputs["pred_boxes"][0]
        embed_shapes = [
            tuple(value.shape)
            for value in self.captured.get("mask_embeds", [])
        ]
        feature_shape = tuple(self.captured["mask_features"].shape)
        if not getattr(self, "_logged_shapes", False):
            print(
                json.dumps(
                    {
                        "stage": "joint_shapes",
                        "pred_masks": list(pred_masks.shape),
                        "mask_embed_candidates": [
                            list(shape) for shape in embed_shapes
                        ],
                        "mask_features": list(feature_shape),
                    }
                ),
                flush=True,
            )
            self._logged_shapes = True
        return self.utility(
            self.captured["mask_embeds"],
            self.captured["mask_features"],
            pred_masks,
            pred_logits,
            pred_boxes,
            p1_masks,
            p1_valid,
        )


def save_unmerged_checkpoint(
    path: Path,
    model,
    utility,
    step: int,
    report: dict,
    window_utility=None,
) -> None:
    """Persist LoRA checkpoints in unmerged train form, then restore mode."""
    was_training = model.training
    model.train()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "model_state_dict": model.state_dict(),
        "utility_state_dict": utility.state_dict(),
        "report": report,
    }
    if window_utility is not None:
        payload["window_utility_state_dict"] = (
            window_utility.state_dict()
        )
    torch.save(payload, path)
    if not was_training:
        model.eval()


def soft_iou(pred_prob, target):
    inter = (pred_prob * target).sum((-2, -1))
    union = pred_prob.sum((-2, -1)) + target.sum((-2, -1)) - inter
    iou = inter / union.clamp_min(1e-5)
    both_empty = (
        (pred_prob.sum((-2, -1)) <= 1e-6)
        & (target.sum((-2, -1)) <= 1e-6)
    )
    return torch.where(
        both_empty, torch.ones_like(iou), iou
    )


def joint_utility_loss(
    outputs,
    targets,
    captured,
    utility,
    device,
    positive_weight=20.0,
    synthetic_reference=False,
):
    target_mask = targets[0]["masks"].to(device)
    pred_masks = outputs["pred_masks"][0]
    pred_logits = outputs["pred_logits"][0]
    pred_boxes = outputs["pred_boxes"][0]
    t_count = pred_masks.shape[0]
    rows = torch.arange(t_count, device=device)
    if synthetic_reference:
        class_score = (
            pred_logits.reshape(
                t_count, pred_masks.shape[1], -1
            ).sigmoid().mean(dim=-1)
        )
        reference_query = class_score.argmax(dim=1)
        reference_mask = (
            pred_masks[rows, reference_query] > 0.0
        ).float().detach()
        p1_mask = reference_mask
        p1_valid = torch.ones(t_count, device=device)
    else:
        p1_mask = targets[0].get("p1_masks")
        if p1_mask is None:
            return target_mask.new_zeros(())
        p1_mask = p1_mask.to(device)
        p1_valid = targets[0].get("p1_valid")
        if p1_valid is None:
            p1_valid = torch.ones(
                target_mask.shape[0], device=device
            )
        p1_valid = p1_valid.to(device)
        reference_query = None
    pred_masks_resized = F.interpolate(
        pred_masks.reshape(
            -1,
            1,
            pred_masks.shape[-2],
            pred_masks.shape[-1],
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
        torch.sigmoid(pred_masks_resized),
        target_mask[:, None, :, :],
    )
    if synthetic_reference:
        p1_iou = query_iou[rows, reference_query].detach()
    else:
        p1_iou = soft_iou(
            p1_mask[:, None, :, :],
            target_mask[:, None, :, :],
        )[:, 0]
    all_iou = torch.cat([query_iou, p1_iou[:, None]], dim=1)
    scores, _ = utility.forward(
        captured["mask_embeds"],
        captured["mask_features"],
        pred_masks,
        pred_logits,
        pred_boxes,
        p1_mask,
        p1_valid,
    )
    valid = p1_valid > 0.5
    if not valid.any():
        return scores.sum() * 0.0
    s = scores[valid]
    y = all_iou[valid]
    query_count = y.shape[1] - 1
    query_scores = s[:, :query_count]
    if synthetic_reference:
        p1_value = p1_iou[valid]
        target_gain = query_iou[valid] - p1_value[:, None]
        reference_one_hot = F.one_hot(
            reference_query[valid], num_classes=query_count
        ).bool()
        target_gain = target_gain.masked_fill(
            reference_one_hot, 0.0
        )
    else:
        p1_value = y[:, query_count]
        target_gain = y[:, :query_count] - p1_value[:, None]
    positive = (target_gain > 0.05).float()
    binary = F.binary_cross_entropy_with_logits(
        query_scores,
        positive,
        pos_weight=query_scores.new_tensor(
            float(positive_weight)
        ),
    )
    positive_frames = positive.any(dim=1)
    if positive_frames.any():
        listwise_scores = s[positive_frames].clone()
        if synthetic_reference:
            listwise_scores[
                torch.arange(
                    len(listwise_scores), device=device
                ),
                reference_query[valid][positive_frames],
            ] = -1e4
        query_best = target_gain[positive_frames].argmax(dim=1)
        listwise = F.cross_entropy(
            listwise_scores,
            query_best,
        )
    else:
        listwise = query_scores.new_zeros(())
    return binary + 0.25 * listwise


@torch.inference_mode()
def evaluate_joint(
    runner,
    dataset,
    indices,
    device,
):
    runner.eval()
    rows = []
    for index in indices:
        images, target = dataset[index]
        samples = base.nested_tensor_from_videos_list(
            images[None], size_divisibility=32
        ).to(device)
        height, width = samples.tensors.shape[-2:]
        runner.captured.clear()
        outputs = runner.model.infer(
            samples,
            [target["caption"]],
            [
                {
                    "size": torch.as_tensor(
                        [height, width], device=device
                    )
                }
            ],
        )
        p1_mask = target["p1_masks"].to(device)
        p1_valid = target["p1_valid"].to(device)
        scores, tokens = runner.utility_scores(
            outputs, p1_mask, p1_valid
        )
        # p1_mask is at target resolution; output masks are at infer size.
        pred = outputs["pred_masks"][0]
        pred = F.interpolate(
            pred.reshape(
                -1,
                1,
                pred.shape[-2],
                pred.shape[-1],
            ),
            size=p1_mask.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).reshape(
            pred.shape[0], pred.shape[1], *p1_mask.shape[-2:]
        )
        q_masks = (torch.sigmoid(pred) > 0.5).cpu().numpy()
        for t in range(len(target["p1_valid"])):
            if float(target["p1_valid"][t]) <= 0.5:
                continue
            selected = int(scores[t].argmax())
            chosen_mask = (
                p1_mask[t].cpu().numpy() > 0.5
                if selected == 15
                else q_masks[t, selected]
            )
            rows.append(
                {
                    "tid": int(dataset.tasks[dataset.samples[index][0]]["tid"])
                    if "tid" in dataset.tasks[dataset.samples[index][0]]
                    else int(dataset.samples[index][0]),
                    "pos": int(dataset.samples[index][1] + t),
                    "selected": selected,
                    "p1_mask": p1_mask[t].cpu().numpy() > 0.5,
                    "chosen_mask": chosen_mask,
                    "scores": scores[t].cpu().numpy(),
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--held-fold", type=int, default=0)
    parser.add_argument(
        "--exclude-fold", type=int, action="append", default=[]
    )
    parser.add_argument("--resolution", type=int, default=288)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--utility-lr", type=float, default=3e-4)
    parser.add_argument("--positive-weight", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--utility-loss-weight", type=float, default=1.0)
    parser.add_argument(
        "--window-trajectory",
        action="store_true",
    )
    parser.add_argument(
        "--window-loss-weight",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--window-feature-stats",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--window-positive-weight",
        type=float,
        default=5.0,
    )
    parser.add_argument(
        "--external-view", type=Path, action="append", default=[]
    )
    parser.add_argument(
        "--external-clips-per-domain", type=int, default=300
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.window_trajectory and args.freeze_backbone:
        raise RuntimeError(
            "window trajectory training requires trainable backbone"
        )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)
    device = torch.device("cuda")

    tasks = json.loads(base.TASKS.read_text())
    meta = json.loads(base.META.read_text())["videos"]
    mask_dict = json.loads(base.MASK_DICT_PATH.read_text())
    p1_lookup = build_p1_lookup()
    excluded_folds = {args.held_fold, *args.exclude_fold}
    train_tasks = [
        task for task in tasks
        if base.video_fold(str(task["video"]))
        not in excluded_folds
    ]
    held_tasks = [
        task for task in tasks
        if base.video_fold(str(task["video"])) == args.held_fold
    ]
    mevis_train_set = P1CausalClipDataset(
        train_tasks,
        meta,
        mask_dict,
        args.resolution,
        p1_lookup,
    )
    removed_empty_train_clips = (
        mevis_train_set.filter_empty_training_clips()
    )
    held_set = P1CausalClipDataset(
        held_tasks,
        meta,
        mask_dict,
        args.resolution,
        p1_lookup,
    )
    if args.smoke:
        mevis_train_set.samples = (
            mevis_train_set.samples[:0]
            if args.external_view
            else mevis_train_set.samples[:1]
        )
        held_set.samples = held_set.samples[:1]
    else:
        # Use the existing hard/regular curriculum.
        gaps = set()
        for path in sorted(
            (
                base.REPORTS
                / "upstream_candidate_recovery_v1/shards"
            ).glob("shard_*.json")
        ):
            for row in json.loads(path.read_text())["rows"]:
                gaps.add((int(row["tid"]), int(row["pos"])))
        hard, regular = [], []
        for sample in mevis_train_set.samples:
            local_tid, start = sample
            task = train_tasks[local_tid]
            original_tid = next(
                i
                for i, t in enumerate(tasks)
                if str(t["video"]) == str(task["video"])
                and str(t["exp_id"]) == str(task["exp_id"])
            )
            if any(
                (original_tid, pos) in gaps
                for pos in range(start, start + 8)
            ):
                hard.append(sample)
            else:
                regular.append(sample)
        random.Random(20261227).shuffle(regular)
        mevis_train_set.samples = hard + regular[: len(hard)]
    components = [mevis_train_set]
    external_counts = {}
    for domain_id, raw_view in enumerate(args.external_view):
        view = Path(raw_view).resolve()
        if "davis" in view.name:
            annotation_root = (
                base.DOC / "data/ref-davis/train/Annotations"
            )
        elif "ytvos" in view.name:
            annotation_root = (
                base.DOC
                / "data/youtube-vos-2019/train/Annotations"
            )
        else:
            raise RuntimeError(("unknown external view", view))
        external = base.ExternalClipDataset(
            view,
            annotation_root,
            resolution=args.resolution,
            split="train",
        )
        count = min(
            1 if args.smoke else args.external_clips_per_domain,
            len(external),
        )
        indices = np.linspace(
            0, len(external) - 1, count, dtype=int
        ).tolist()
        marked = MarkExternalDataset(external, domain_id + 1)
        components.append(base.Subset(marked, indices))
        external_counts[str(view)] = {
            "available": len(external),
            "selected": len(indices),
        }
    train_set = (
        base.ConcatDataset(components)
        if len(components) > 1
        else components[0]
    )
    print(
        json.dumps(
            {
                "stage": "datasets",
                "train": len(train_set),
                "held": len(held_set),
                "removed_empty_train_clips": removed_empty_train_clips,
                "external": external_counts,
            }
        ),
        flush=True,
    )

    # Build clean model and load clean ytvos/referdino checkpoint.
    cfg = ref._load_cfg()
    cfg.dataset_name = "mevis"
    cfg.binary = True
    cfg.enable_amp = False
    cfg.pretrained_weights = str(
        args.init_checkpoint
        if args.init_checkpoint is not None
        else base.REFERDINO_ROOT / "ckpt/ryt_swinb.pth"
    )
    cfg.GroundingDINO.pretrained_path = str(
        base.DOC / "weights/groundingdino_swinb_cogcoor.pth"
    )
    import transformers

    ref._install_python_only_deform_attn()
    original_from_pretrained = transformers.BertModel.from_pretrained

    def from_pretrained(cls, name_or_path, *model_args, **kwargs):
        path = Path(str(name_or_path))
        has_weights = path.is_dir() and any(
            (path / filename).exists()
            for filename in (
                "pytorch_model.bin",
                "model.safetensors",
                "tf_model.h5",
                "model.ckpt.index",
            )
        )
        if path.is_dir() and not has_weights:
            config = transformers.AutoConfig.from_pretrained(path)
            return cls(config, *model_args, **kwargs)
        return original_from_pretrained(
            name_or_path, *model_args, **kwargs
        )

    transformers.BertModel.from_pretrained = classmethod(from_pretrained)
    from models import build_model
    model, criterion, _ = build_model(cfg)
    transformers.BertModel.from_pretrained = original_from_pretrained
    checkpoint = torch.load(
        cfg.pretrained_weights, map_location="cpu", weights_only=False
    )
    load_result = model.load_state_dict(
        checkpoint["model_state_dict"]
        if "model_state_dict" in checkpoint
        else checkpoint,
        strict=False,
    )
    print(
        json.dumps(
            {
                "stage": "model_loaded",
                "checkpoint": str(cfg.pretrained_weights),
                "missing": len(load_result.missing_keys),
                "unexpected": len(load_result.unexpected_keys),
                "sample_weight_sum": float(
                    model.transformer.encoder.layers[0]
                    .self_attn.value_proj.weight.detach().sum().cpu()
                ),
            }
        ),
        flush=True,
    )
    debug_sums = {
        "loaded": float(
            model.transformer.encoder.layers[0]
            .self_attn.value_proj.weight.detach().sum().cpu()
        )
    }
    utility = P1ReferenceUtility()
    debug_sums["utility_init"] = float(
        model.transformer.encoder.layers[0]
        .self_attn.value_proj.weight.detach().sum().cpu()
    )
    window_utility = (
        WindowTrajectoryUtility()
        if args.window_trajectory
        else None
    )
    if (
        window_utility is not None
        and args.window_feature_stats is not None
    ):
        stats = np.load(args.window_feature_stats)
        window_utility.feature_mean.copy_(
            torch.from_numpy(
                stats["mean"].astype(np.float32)
            )
        )
        window_utility.feature_std.copy_(
            torch.from_numpy(
                stats["std"].astype(np.float32)
            )
        )
    runner = JointRunner(
        model, utility, window_utility
    ).to(device)
    debug_sums["runner_to"] = float(
        model.transformer.encoder.layers[0]
        .self_attn.value_proj.weight.detach().sum().cpu()
    )
    criterion.to(device)
    debug_sums["criterion_to"] = float(
        model.transformer.encoder.layers[0]
        .self_attn.value_proj.weight.detach().sum().cpu()
    )
    if args.freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.eval()
        model_trainable = []
    else:
        model_trainable = [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ]
    debug_sums["freeze"] = float(
        model.transformer.encoder.layers[0]
        .self_attn.value_proj.weight.detach().sum().cpu()
    )
    if args.window_trajectory:
        utility.requires_grad_(False)
        utility_trainable = [
            parameter
            for parameter in window_utility.parameters()
            if parameter.requires_grad
        ]
    else:
        utility_trainable = [
            parameter
            for parameter in utility.parameters()
            if parameter.requires_grad
        ]
    optimizer = torch.optim.AdamW(
        [
            {
                "params": model_trainable,
                "lr": args.lr,
                "weight_decay": 0.01,
            },
            {
                "params": utility_trainable,
                "lr": args.utility_lr,
                "weight_decay": 0.01,
            },
        ]
    )
    trainable = model_trainable + utility_trainable
    loader = base.DataLoader(
        train_set,
        batch_size=1,
        shuffle=not args.smoke,
        num_workers=0,
        collate_fn=base.Collator(),
    )
    iterator = iter(loader)
    runner.train()
    if args.freeze_backbone:
        model.eval()
    debug_sums["after_runner_train"] = float(
        model.transformer.encoder.layers[0]
        .self_attn.value_proj.weight.detach().sum().cpu()
    )
    print(
        json.dumps(
            {
                "stage": "before_loop",
                "sample_weight_sum": float(
                    model.transformer.encoder.layers[0]
                    .self_attn.value_proj.weight.detach().sum().cpu()
                ),
                "model_requires_grad": sum(
                    int(parameter.requires_grad)
                    for parameter in model.parameters()
                ),
                "debug_sums": debug_sums,
            }
        ),
        flush=True,
    )
    started = time.monotonic()
    steps = 1 if args.smoke else args.steps
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _ in range(1 if args.smoke else args.grad_accum):
            window_metrics = {}
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            samples = batch["samples"].to(device)
            targets = base.to_device(
                batch["targets"], device
            )
            external_marker = targets[0].get("is_external")
            synthetic_reference = bool(
                external_marker is not None
                and float(external_marker.reshape(-1)[0]) > 0.5
            )
            if args.freeze_backbone:
                with torch.no_grad():
                    outputs = runner.forward_train(
                        samples, batch["text_queries"], targets
                    )
                base_loss = outputs["pred_masks"].new_zeros(())
                u_loss = joint_utility_loss(
                    outputs,
                    targets,
                    runner.captured,
                    runner.utility,
                    device,
                    args.positive_weight,
                    synthetic_reference=synthetic_reference,
                )
                loss = u_loss
            else:
                outputs = runner.forward_train(
                    samples, batch["text_queries"], targets
                )
                loss_dict = criterion(outputs, targets)
                weights = criterion.weight_dict
                base_loss = sum(
                    loss_dict[key] * weights[key]
                    for key in loss_dict
                    if key in weights
                )
                if args.window_trajectory:
                    (
                        u_loss,
                        window_metrics,
                    ) = window_trajectory_loss(
                        outputs,
                        targets,
                        runner.captured,
                        runner.utility,
                        runner.window_utility,
                        device,
                        positive_weight=args.window_positive_weight,
                        synthetic_reference=synthetic_reference,
                    )
                    loss = (
                        base_loss
                        + args.window_loss_weight * u_loss
                    )
                elif args.utility_loss_weight > 0.0:
                    u_loss = joint_utility_loss(
                        outputs,
                        targets,
                        runner.captured,
                        runner.utility,
                        device,
                        args.positive_weight,
                        synthetic_reference=synthetic_reference,
                    )
                else:
                    u_loss = base_loss.new_zeros(())
                    loss = base_loss
                if not args.window_trajectory:
                    loss = (
                        base_loss
                        + args.utility_loss_weight * u_loss
                    )
            if not torch.isfinite(loss):
                raise RuntimeError(
                    ("nonfinite loss", step, float(loss))
                )
            (loss / (1 if args.smoke else args.grad_accum)).backward()
            total_loss += float(loss.detach())
        utility_grad_value = float(
            torch.sqrt(
                sum(
                    parameter.grad.detach().pow(2).sum()
                    for parameter in utility_trainable
                    if parameter.grad is not None
                )
            )
        )
        if model_trainable:
            torch.nn.utils.clip_grad_norm_(
                model_trainable, 0.1
            )
        torch.nn.utils.clip_grad_norm_(
            utility_trainable, 5.0
        )
        optimizer.step()
        if not args.smoke and step % 25 == 0:
            save_unmerged_checkpoint(
                args.output,
                model,
                utility,
                step,
                {"stage": "training_checkpoint"},
                window_utility=window_utility,
            )
        if step == 1 or step % 10 == 0 or step == steps:
            print(
                json.dumps(
                    {
                        "stage": "joint_train",
                        "step": step,
                        "loss": total_loss
                        / (1 if args.smoke else args.grad_accum),
                        "base_loss": float(base_loss.detach()),
                        "utility_loss": float(u_loss.detach()),
                        "synthetic_reference": synthetic_reference,
                        **window_metrics,
                        "utility_grad": utility_grad_value,
                        "sample_weight_sum": float(
                            model.transformer.encoder.layers[0]
                            .self_attn.value_proj.weight.detach().sum().cpu()
                        ),
                        "elapsed_s": round(
                            time.monotonic() - started, 2
                        ),
                        "gpu_gb": torch.cuda.max_memory_allocated()
                        / 1024**3,
                    }
                ),
                flush=True,
            )
        if args.smoke:
            break

    if args.skip_eval:
        if not args.smoke:
            save_unmerged_checkpoint(
                args.output,
                model,
                utility,
                steps,
                {"stage": "trained_only_skip_eval"},
                window_utility=window_utility,
            )
        print(json.dumps({"stage": "skip_eval_done"}), flush=True)
        return

    if not args.smoke:
        # Persist the trained weights before the comparatively expensive eval.
        save_unmerged_checkpoint(
            args.output,
            model,
            utility,
            steps,
            {"stage": "trained_before_eval"},
            window_utility=window_utility,
        )
        # Evaluate only the held fold's hard-gap frames, using exact96 metrics.
        held_key_to_local = {
            (str(task["video"]), str(task["exp_id"])): i
            for i, task in enumerate(held_tasks)
        }
        gap_keys = set()
        for path in sorted(
            (
                base.REPORTS
                / "upstream_candidate_recovery_v1/shards"
            ).glob("shard_*.json")
        ):
            for row in json.loads(path.read_text())["rows"]:
                task = tasks[int(row["tid"])]
                local = held_key_to_local.get(
                    (str(task["video"]), str(task["exp_id"]))
                )
                if local is not None:
                    gap_keys.add((local, int(row["pos"])))
        eval_indices = []
        for idx, (local_tid, start) in enumerate(held_set.samples):
            original_tid = next(
                i
                for i, t in enumerate(tasks)
                if str(t["video"]) == str(held_tasks[local_tid]["video"])
                and str(t["exp_id"]) == str(held_tasks[local_tid]["exp_id"])
            )
            if any(
                (local_tid, start + t) in gap_keys
                for t in range(min(8, int(held_tasks[local_tid]["frames"]) - start))
            ):
                eval_indices.append(idx)
        print(
            json.dumps(
                {
                    "stage": "eval_start",
                    "clips": len(eval_indices),
                }
            ),
            flush=True,
        )
        eval_rows = evaluate_joint(
            runner, held_set, eval_indices, device
        )
        # exact96 metrics
        from fast_patch_metrics_v1 import score_masks_fast
        gt_decoder = pilot.make_gt_decoder(mask_dict)
        gap_p1, gap_delta = [], []
        clip_p1, clip_delta = [], []
        gap_win = gap_lose = gap_tie = 0
        clip_win = clip_lose = clip_tie = 0
        gap_p1_selected = clip_p1_selected = 0
        for row in eval_rows:
            task = held_tasks[row["tid"]]
            video = str(task["video"])
            exp_id = str(task["exp_id"])
            pos = int(row["pos"])
            ids = [
                str(v)
                for v in meta[video]["expressions"][exp_id].get(
                    "anno_id", []
                )
            ]
            gtmask = np.zeros((96, 96), dtype=bool)
            for aid in ids:
                gtmask |= gt_decoder(aid, pos)
            p1m = row["p1_mask"]
            chm = row["chosen_mask"]
            if p1m.shape != (96, 96):
                p1m = np.asarray(
                    __import__("cv2").resize(
                        p1m.astype(np.uint8), (96, 96),
                        interpolation=__import__("cv2").INTER_NEAREST
                    ) > 0
                )
            if chm.shape != (96, 96):
                chm = np.asarray(
                    __import__("cv2").resize(
                        chm.astype(np.uint8), (96, 96),
                        interpolation=__import__("cv2").INTER_NEAREST
                    ) > 0
                )
            p1jf = float(score_masks_fast(gtmask, p1m[None])[2][0])
            chjf = float(score_masks_fast(gtmask, chm[None])[2][0])
            delta = chjf - p1jf
            clip_p1.append(p1jf)
            clip_delta.append(delta)
            clip_p1_selected += int(row["selected"] == 15)
            clip_win += int(delta > 1e-6)
            clip_lose += int(delta < -1e-6)
            clip_tie += int(abs(delta) <= 1e-6)
            if (int(row["tid"]), pos) in gap_keys:
                gap_p1.append(p1jf)
                gap_delta.append(delta)
                gap_p1_selected += int(row["selected"] == 15)
                gap_win += int(delta > 1e-6)
                gap_lose += int(delta < -1e-6)
                gap_tie += int(abs(delta) <= 1e-6)
        report = {
            "stage": "evaluated",
            "clips": len(eval_indices),
            "frames": len(eval_rows),
            "gap_frames": len(gap_delta),
            "gap_p1_jf": float(np.mean(gap_p1)),
            "gap_delta_jf": float(np.mean(gap_delta)),
            "gap_p1_selected": int(gap_p1_selected),
            "gap_win_lose_tie": [gap_win, gap_lose, gap_tie],
            "clip_frames": len(clip_delta),
            "clip_p1_jf": float(np.mean(clip_p1)),
            "clip_delta_jf": float(np.mean(clip_delta)),
            "clip_p1_selected": int(clip_p1_selected),
            "clip_win_lose_tie": [clip_win, clip_lose, clip_tie],
        }
        print(json.dumps(report), flush=True)
    else:
        report = {"stage": "smoke_done"}

    save_unmerged_checkpoint(
        args.output,
        model,
        utility,
        steps,
        report,
        window_utility=window_utility,
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
