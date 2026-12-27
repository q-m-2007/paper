#!/usr/bin/env python3
"""Small clip-level selector over P1, SAM3, and AMG candidate nodes."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClipSetSelector(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 128,
        text_dim: int = 768,
        input_dim: int = 256,
        aux_dim: int = 64,
        geom_dim: int = 18,
        p1_dim: int = 166,
        num_sources: int = 4,
        clip_len: int = 8,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        per_source_token: bool = False,
        use_p1_features: bool = False,
    ) -> None:
        super().__init__()
        self.clip_len = int(clip_len)
        self.per_source_token = bool(per_source_token)
        self.use_p1_features = bool(use_p1_features)
        self.mask_encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.token_proj = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(input_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                )
                for _ in range(num_sources)
            ]
        ) if self.per_source_token else nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.aux_proj = nn.Sequential(
            nn.Linear(aux_dim, hidden_dim // 4),
            nn.LayerNorm(hidden_dim // 4),
        )
        self.mask_proj = nn.Sequential(
            nn.Linear(32, hidden_dim // 4),
            nn.LayerNorm(hidden_dim // 4),
        )
        self.geom_proj = nn.Sequential(
            nn.Linear(geom_dim, hidden_dim // 4),
            nn.LayerNorm(hidden_dim // 4),
        )
        if self.use_p1_features:
            self.p1_proj = nn.Sequential(
                nn.Linear(p1_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
        self.source_embed = nn.Embedding(num_sources, hidden_dim // 8)
        self.frame_embed = nn.Embedding(clip_len, hidden_dim // 8)
        self.null_frame_embed = nn.Parameter(
            torch.randn(clip_len, hidden_dim) * 0.02
        )
        self.availability_embed = nn.Embedding(16, hidden_dim)
        self.node_fuse = nn.Sequential(
            nn.Linear(
                hidden_dim
                + 3 * (hidden_dim // 4)
                + 2 * (hidden_dim // 8),
                hidden_dim,
            ),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.type_embed = nn.Embedding(2, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.null_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def forward(
        self,
        node_token: torch.Tensor,
        node_aux: torch.Tensor,
        node_geom: torch.Tensor,
        node_mask16: torch.Tensor,
        node_frame: torch.Tensor,
        node_source: torch.Tensor,
        node_p1: torch.Tensor,
        node_valid: torch.Tensor,
        text_tokens: torch.Tensor,
        text_mask: torch.Tensor,
        motion_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # node_*: [B, N, ...], text_*: [B, L, ...]
        batch_size, n_nodes, _ = node_token.shape
        node_mask16 = node_mask16.float().unsqueeze(2)
        mask_feat = self.mask_encoder(
            node_mask16.reshape(batch_size * n_nodes, 1, 16, 16)
        ).reshape(batch_size, n_nodes, -1)
        if self.per_source_token:
            projected = torch.stack(
                [
                    module(node_token.float())
                    for module in self.token_proj
                ],
                dim=2,
            )
            source_one_hot = F.one_hot(
                node_source.long(),
                num_classes=len(self.token_proj),
            ).float()
            projected_token = torch.einsum(
                "bns,bnsh->bnh", source_one_hot, projected
            )
        else:
            projected_token = self.token_proj(node_token.float())
        is_p1_node = (
            (node_source.long() == 0)
            | (node_source.long() == 3)
        ).float()
        if self.use_p1_features:
            projected_token = projected_token + self.p1_proj(
                node_p1.float()
            ) * is_p1_node.unsqueeze(-1)
        node_feat = torch.cat(
            [
                projected_token,
                self.aux_proj(node_aux.float()),
                self.mask_proj(mask_feat),
                self.geom_proj(node_geom.float()),
                self.source_embed(node_source.long()),
                self.frame_embed(
                    node_frame.long().clamp(0, self.clip_len - 1)
                ),
            ],
            dim=-1,
        )
        node_feat = self.node_fuse(node_feat)
        node_feat = node_feat + self.type_embed.weight[1]

        text_feat = self.text_proj(text_tokens.float())
        motion_gate = motion_mask.float().unsqueeze(-1)
        text_feat = text_feat + 0.1 * text_feat * motion_gate
        text_feat = text_feat + self.type_embed.weight[0]

        sequence = torch.cat([text_feat, node_feat], dim=1)
        valid = torch.cat(
            [text_mask.bool(), node_valid.bool()], dim=1
        )
        encoded = self.final_norm(
            self.encoder(
                sequence, src_key_padding_mask=~valid
            )
        )
        text_encoded = encoded[:, : text_tokens.shape[1]]
        node_encoded = encoded[:, text_tokens.shape[1] :]

        text_weights = text_mask.float().unsqueeze(-1)
        text_summary = (
            (text_encoded * text_weights).sum(dim=1)
            / text_weights.sum(dim=1).clamp_min(1.0)
        )
        language_similarity = (
            F.normalize(node_encoded, dim=-1)
            * F.normalize(text_summary, dim=-1).unsqueeze(1)
        ).sum(dim=-1)
        logit_scale = self.logit_scale.exp().clamp(max=100.0)
        node_logits = (
            self.score_head(node_encoded).squeeze(-1)
            + logit_scale * language_similarity
        )
        node_logits = node_logits.masked_fill(~node_valid.bool(), -1e4)

        frame_null = []
        availability = torch.zeros(
            (batch_size, self.clip_len),
            dtype=torch.long,
            device=node_valid.device,
        )
        for frame_index in range(self.clip_len):
            at_frame = node_valid.bool() & (
                node_frame.long() == frame_index
            )
            has_p1_branch = (
                at_frame & (node_source.long() == 0)
            ).any(dim=1)
            has_sam3 = (
                at_frame & (node_source.long() == 1)
            ).any(dim=1)
            has_amg = (
                at_frame & (node_source.long() == 2)
            ).any(dim=1)
            has_keep = (
                at_frame & (node_source.long() == 3)
            ).any(dim=1)
            availability[:, frame_index] = (
                has_keep.long()
                + 2 * has_p1_branch.long()
                + 4 * has_sam3.long()
                + 8 * has_amg.long()
            )
        for frame_index in range(self.clip_len):
            frame_valid = node_valid.bool() & (
                node_frame.long() == frame_index
            )
            weight = frame_valid.float().unsqueeze(-1)
            pooled = (node_encoded * weight).sum(dim=1) / (
                weight.sum(dim=1).clamp_min(1.0)
            )
            frame_null.append(
                self.null_head(
                    pooled
                    + self.null_frame_embed[frame_index]
                    + self.availability_embed(
                        availability[:, frame_index]
                    )
                ).squeeze(-1)
            )
        null_logits = torch.stack(frame_null, dim=1)
        return {
            "node_logits": node_logits,
            "null_logits": null_logits,
            "node_encoded": node_encoded,
            "text_summary": text_summary,
        }
