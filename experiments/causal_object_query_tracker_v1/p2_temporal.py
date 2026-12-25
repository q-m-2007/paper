#!/usr/bin/env python3
"""CAQT-TR v2: causal K8 track-set P2 refiner.

P2 is part of the same trainable model as P1.  It receives the current P1
object queries, dense DINO visual tokens, CLIP text tokens, and a causal
K8 memory of persistent target-track slots.  Each slot carries its query,
mask-shape token, and existence state.  P2 predicts a set of complete masks
and existence logits; it has no UNDO/APPLY action head and no external rule.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from train_caqt import CausalObjectQuerySegmenter, DecoderLayer


class CausalObjectQueryP2Tracker(CausalObjectQuerySegmenter):
    def __init__(
        self,
        resolution: int = 392,
        dim: int = 256,
        num_queries: int = 32,
        num_tracks: int = 32,
        memory_len: int = 8,
    ):
        super().__init__(
            resolution=resolution,
            dim=dim,
            num_queries=num_queries,
        )
        self.num_tracks = int(num_tracks)
        self.memory_len = int(memory_len)
        self.track_embed = nn.Parameter(
            torch.randn(num_tracks, dim) * 0.02
        )
        self.track_time_embed = nn.Parameter(
            torch.zeros(memory_len, dim)
        )
        self.temporal_attn = nn.MultiheadAttention(
            dim, 8, dropout=0.1, batch_first=True
        )
        self.temporal_norm = nn.LayerNorm(dim)
        self.track_decoder = DecoderLayer(dim, 8)
        self.exist_embed = nn.Linear(1, dim)
        self.mask_token_encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, 2, 1),
            nn.GELU(),
            nn.Conv2d(16, 32, 3, 2, 1),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, dim),
        )
        self.p2_exist_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )
        self.p2_pixel_head = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.GroupNorm(8, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1),
        )
        # High-resolution RGB stem for tiny targets.  DINO patch tokens at
        # 392 input are 28x28; this branch provides a 49x49 feature map and
        # is fused only into the pixel mask decoder.
        self.highres_stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, dim, 3, stride=2, padding=1),
            nn.GELU(),
        )
        self.highres_fuse = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1),
            nn.GroupNorm(8, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.GroupNorm(8, dim),
            nn.GELU(),
        )

    def encode_visual_hr(self, pixel_values, visual):
        hr = self.highres_stem(pixel_values.float())
        base = F.interpolate(
            visual,
            size=hr.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return self.highres_fuse(torch.cat([base, hr], dim=1))

    def p1_step(self, pixel_values, input_ids, attention_mask):
        visual = self.encode_visual(pixel_values)
        visual_hr = self.encode_visual_hr(pixel_values, visual)
        bsz, _, h, w = visual.shape
        vtok = visual.flatten(2).transpose(1, 2)
        text = self.encode_text(input_ids, attention_mask)
        memory = torch.cat([vtok, text], dim=1)
        vmask = torch.ones(
            bsz,
            vtok.shape[1],
            dtype=torch.bool,
            device=visual.device,
        )
        memory_mask = torch.cat(
            [vmask, attention_mask.bool()], dim=1
        )
        q = self.query_embed[None].expand(bsz, -1, -1)
        for layer in self.layers:
            q = layer(q, memory, memory_mask)
        class_logits = self.class_head(q).squeeze(-1)
        # P1 stays on the original low-resolution visual feature path so
        # P2 high-resolution refinement does not alter P1 behavior.
        pixel_feat = self.pixel_head(visual)
        ph, pw = pixel_feat.shape[-2:]
        qmask = torch.einsum(
            "bqd,bdn->bqn",
            q,
            pixel_feat.flatten(2),
        ).reshape(bsz, -1, ph, pw)
        mask_logits = F.interpolate(
            qmask,
            size=(128, 128),
            mode="bilinear",
            align_corners=False,
        )
        return {
            "p1_class": class_logits,
            "p1_mask": mask_logits,
            "p1_query": q,
            "visual": visual,
            "visual_hr": visual_hr,
            "visual_tokens": vtok,
            "text_tokens": text,
            "visual_mask": vmask,
        }

    def p2_step(
        self,
        p1,
        attention_mask,
        prev_query=None,
        prev_mask_token=None,
        prev_exist=None,
        prev_valid=None,
        p1_dropout: float = 0.0,
    ):
        visual = p1["visual"]
        vtok = p1["visual_tokens"]
        text = p1["text_tokens"]
        p1_q = p1["p1_query"]
        bsz = visual.shape[0]
        n_tracks = self.num_tracks

        q = self.track_embed[None].expand(
            bsz, n_tracks, -1
        ).clone()
        if prev_query is not None and prev_query.shape[1] > 0:
            k_len = prev_query.shape[1]
            if prev_exist is None:
                prev_exist = torch.zeros(
                    bsz,
                    k_len,
                    n_tracks,
                    device=visual.device,
                )
            if prev_mask_token is None:
                prev_mask_token = torch.zeros_like(prev_query)
            mem = (
                prev_query
                + prev_mask_token
                + self.exist_embed(prev_exist[..., None])
                + self.track_time_embed[:k_len][
                    None, :, None, :
                ]
            )
            # Per-track temporal attention: never mix history of distinct
            # track slots.
            mem = mem.permute(0, 2, 1, 3).reshape(
                bsz * n_tracks, k_len, -1
            )
            qflat = q.reshape(bsz * n_tracks, 1, -1)
            if prev_valid is None:
                valid = torch.ones(
                    bsz,
                    k_len,
                    dtype=torch.bool,
                    device=visual.device,
                )
            else:
                valid = prev_valid
            kmask = (~valid[:, None, :]).expand(
                bsz, n_tracks, k_len
            ).reshape(bsz * n_tracks, k_len)
            temporal, _ = self.temporal_attn(
                qflat,
                mem,
                mem,
                key_padding_mask=kmask,
                need_weights=False,
            )
            q = self.temporal_norm(
                q + temporal.reshape(bsz, n_tracks, -1)
            )

        # P1 proposals are optionally dropped in training so P2 learns to
        # recover independently instead of merely copying P1.
        p1_valid = torch.ones(
            bsz,
            p1_q.shape[1],
            dtype=torch.bool,
            device=visual.device,
        )
        if self.training and p1_dropout > 0:
            keep = (
                torch.rand(bsz, 1, device=visual.device)
                >= p1_dropout
            )
            p1_valid = p1_valid & keep

        memory = torch.cat([vtok, text, p1_q], dim=1)
        vmask = torch.ones(
            bsz,
            vtok.shape[1],
            dtype=torch.bool,
            device=visual.device,
        )
        memory_mask = torch.cat(
            [vmask, attention_mask.bool(), p1_valid], dim=1
        )
        q = self.track_decoder(q, memory, memory_mask)

        exist_logits = self.p2_exist_head(q).squeeze(-1)
        pixel_feat = self.p2_pixel_head(p1["visual_hr"])
        ph, pw = pixel_feat.shape[-2:]
        low = torch.einsum(
            "bmd,bdn->bmn",
            q,
            pixel_feat.flatten(2),
        ).reshape(bsz, n_tracks, ph, pw)
        low32 = F.interpolate(
            low,
            size=(32, 32),
            mode="bilinear",
            align_corners=False,
        )
        mask_logits = F.interpolate(
            low,
            size=(128, 128),
            mode="bilinear",
            align_corners=False,
        )
        mask_token = self.mask_token_encoder(
            low32.reshape(
                bsz * n_tracks, 1, 32, 32
            )
        ).reshape(bsz, n_tracks, -1)
        return {
            "p2_exist": exist_logits,
            "p2_mask": mask_logits,
            "p2_query": q,
            "p2_mask_token": mask_token,
        }

    @staticmethod
    def update_memory(
        prev_query,
        prev_mask_token,
        prev_exist,
        prev_valid,
        new_query,
        new_mask_token,
        new_exist,
        memory_len=8,
    ):
        bsz, _, _ = new_query.shape
        nq = new_query[:, None]
        nm = new_mask_token[:, None]
        ne = new_exist[:, None]
        nv = torch.ones(
            bsz, 1, dtype=torch.bool, device=new_query.device
        )
        if prev_query is None:
            return nq[:, -memory_len:], nm[:, -memory_len:], ne[
                :, -memory_len:
            ], nv[:, -memory_len:]
        q = torch.cat([prev_query, nq], dim=1)
        m = torch.cat([prev_mask_token, nm], dim=1)
        e = torch.cat([prev_exist, ne], dim=1)
        v = torch.cat([prev_valid, nv], dim=1)
        return (
            q[:, -memory_len:],
            m[:, -memory_len:],
            e[:, -memory_len:],
            v[:, -memory_len:],
        )

    def forward_step(
        self,
        pixel_values,
        input_ids,
        attention_mask,
        prev_query=None,
        prev_mask_token=None,
        prev_exist=None,
        prev_valid=None,
        p1_dropout: float = 0.0,
    ):
        p1 = self.p1_step(
            pixel_values, input_ids, attention_mask
        )
        p2 = self.p2_step(
            p1,
            attention_mask,
            prev_query=prev_query,
            prev_mask_token=prev_mask_token,
            prev_exist=prev_exist,
            prev_valid=prev_valid,
            p1_dropout=p1_dropout,
        )
        p1.update(p2)
        return p1

    def forward(self, pixel_values, input_ids, attention_mask):
        out = self.forward_step(
            pixel_values, input_ids, attention_mask
        )
        return out["p1_class"], out["p1_mask"], out["p2_mask"]

    @staticmethod
    def final_probability(p2_mask_logits, p2_exist_logits):
        # Preserve the standard 0.5 threshold for both mask and existence:
        # at threshold 0.5, min(mask_p, exist_p) > 0.5 iff both > 0.5.
        return torch.minimum(
            p2_mask_logits.sigmoid(),
            p2_exist_logits.sigmoid()[..., None, None],
        )
