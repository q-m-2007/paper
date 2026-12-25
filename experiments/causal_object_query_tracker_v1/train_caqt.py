#!/usr/bin/env python3
"""Causal object-query referring mask tracker (Phase 1 single-frame)."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as coco_mask
from scipy.optimize import linear_sum_assignment

import timm
from transformers import CLIPModel, CLIPProcessor


DOC = Path("/mnt/data0/qiaomai/Documents")
REPORTS = DOC / "reports"
TRAIN_ROOT = DOC / "data/MeViS_v1/train"
META_PATH = TRAIN_ROOT / "meta_expressions.json"
MASK_DICT_PATH = TRAIN_ROOT / "mask_dict.json"
TASKS_PATH = REPORTS / "p1_rgle_v11/out/d17_baseline/tasks.json"
PARENT_REPORT = REPORTS / "candidate_conditioned_relation_ranker_v1"
DINO_WEIGHTS = DOC / "weights/dinov2_vits14_pretrain.pth"
OUT_DIR = REPORTS / "causal_object_query_tracker_v1"

import sys
sys.path.insert(0, str(REPORTS / "small_target_localizer_v1"))
from run_listwise_pilot import video_fold  # noqa: E402


def resize_mask(mask, size=128):
    return (
        F.interpolate(
            torch.from_numpy(mask.astype(np.float32))[None, None],
            size=(size, size),
            mode="nearest",
        )[0, 0]
        > 0.5
    )


def load_dino(resolution):
    model = timm.create_model(
        "vit_small_patch14_dinov2.lvd142m",
        pretrained=False,
        num_classes=0,
        img_size=resolution,
        dynamic_img_size=True,
    )
    state = torch.load(
        DINO_WEIGHTS, map_location="cpu", weights_only=False
    )
    if isinstance(state, dict) and "teacher" in state:
        state = state["teacher"]
    pos = state["pos_embed"]
    n = pos.shape[1] - 1
    old_grid = int(round(math.sqrt(n)))
    new_grid = resolution // 14
    grid_pos = (
        pos[:, 1:]
        .reshape(1, old_grid, old_grid, 384)
        .permute(0, 3, 1, 2)
    )
    grid_pos = F.interpolate(
        grid_pos,
        size=(new_grid, new_grid),
        mode="bicubic",
        align_corners=False,
    ).permute(0, 2, 3, 1).reshape(1, new_grid * new_grid, 384)
    state["pos_embed"] = torch.cat([pos[:, :1], grid_pos], dim=1)
    missing = model.load_state_dict(state, strict=False).missing_keys
    if missing:
        raise RuntimeError(missing[:8])
    return model


class DecoderLayer(nn.Module):
    def __init__(self, dim, heads=8):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            dim, heads, dropout=0.1, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            dim, heads, dropout=0.1, batch_first=True
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim * 2, dim),
        )
        self.drop = nn.Dropout(0.1)

    def forward(self, q, memory, memory_mask):
        q2, _ = self.self_attn(q, q, q, need_weights=False)
        q = self.norm1(q + self.drop(q2))
        q2, _ = self.cross_attn(
            q,
            memory,
            memory,
            key_padding_mask=~memory_mask,
            need_weights=False,
        )
        q = self.norm2(q + self.drop(q2))
        q = self.norm3(q + self.drop(self.ff(q)))
        return q


class CausalObjectQuerySegmenter(nn.Module):
    def __init__(self, resolution=392, dim=256, num_queries=32):
        super().__init__()
        self.resolution = resolution
        self.dim = dim
        self.num_queries = num_queries
        self.dino = load_dino(resolution)
        clip = CLIPModel.from_pretrained(
            "openai/clip-vit-base-patch32",
            local_files_only=True,
        )
        self.text_model = clip.text_model
        del clip
        self.text_proj = nn.Linear(512, dim)
        self.layer_proj = nn.ModuleList(
            [nn.Linear(384, dim) for _ in range(4)]
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(dim * 4, dim, 1),
            nn.GroupNorm(8, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.GroupNorm(8, dim),
            nn.GELU(),
        )
        self.pixel_head = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.GroupNorm(8, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1),
        )
        self.query_embed = nn.Parameter(
            torch.randn(num_queries, dim) * 0.02
        )
        self.layers = nn.ModuleList(
            [DecoderLayer(dim, 8) for _ in range(2)]
        )
        self.class_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )
        self._captured = []
        for block_idx in (2, 5, 8, 11):
            self.dino.blocks[block_idx].register_forward_hook(
                self._hook
            )

    def _hook(self, _module, _inputs, output):
        self._captured.append(
            output[0] if isinstance(output, tuple) else output
        )

    def encode_visual(self, pixel_values):
        self._captured = []
        _ = self.dino.forward_features(pixel_values)
        h = w = self.resolution // 14
        maps = []
        for i, tokens in enumerate(self._captured):
            patch = tokens[:, 1:, :]
            patch = self.layer_proj[i](patch)
            maps.append(
                patch.transpose(1, 2).reshape(
                    -1, self.dim, h, w
                )
            )
        feat = self.fuse(torch.cat(maps, dim=1))
        return feat

    def encode_text(self, input_ids, attention_mask):
        out = self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state
        return self.text_proj(out)

    def forward(self, pixel_values, input_ids, attention_mask):
        visual = self.encode_visual(pixel_values)
        bsz, _, h, w = visual.shape
        vtok = visual.flatten(2).transpose(1, 2)
        text = self.encode_text(input_ids, attention_mask)
        memory = torch.cat([vtok, text], dim=1)
        vmask = torch.ones(
            bsz, vtok.shape[1], dtype=torch.bool, device=visual.device
        )
        memory_mask = torch.cat(
            [vmask, attention_mask.bool()], dim=1
        )
        q = self.query_embed[None].expand(bsz, -1, -1)
        for layer in self.layers:
            q = layer(q, memory, memory_mask)
        class_logits = self.class_head(q).squeeze(-1)
        pixel_feat = self.pixel_head(visual)
        qmask = torch.einsum(
            "bqd,bdn->bqn",
            q,
            pixel_feat.flatten(2),
        ).reshape(bsz, -1, h, w)
        mask_logits = F.interpolate(
            qmask, size=(128, 128), mode="bilinear", align_corners=False
        )
        return class_logits, mask_logits, q


class CausalObjectQuerySegmenterHighRes(CausalObjectQuerySegmenter):
    """Phase-1b: trainable stride-4 pixel branch and 256 mask output."""

    def __init__(self, resolution=448, dim=256, num_queries=32):
        super().__init__(resolution=resolution, dim=dim, num_queries=num_queries)
        self.high_stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, dim, 3, padding=1),
            nn.GroupNorm(8, dim),
            nn.GELU(),
        )
        self.high_fuse = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1),
            nn.GroupNorm(8, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.GroupNorm(8, dim),
            nn.GELU(),
        )
        self.aux_head = nn.Conv2d(dim, 1, 1)

    def forward(self, pixel_values, input_ids, attention_mask):
        visual = self.encode_visual(pixel_values)
        high = self.high_stem(pixel_values)
        visual = F.interpolate(
            visual,
            size=high.shape[-2:],
            mode="bicubic",
            align_corners=False,
        )
        pixel_feat = self.high_fuse(torch.cat([high, visual], dim=1))
        bsz, _, h, w = pixel_feat.shape
        vtok = pixel_feat.flatten(2).transpose(1, 2)
        text = self.encode_text(input_ids, attention_mask)
        memory = torch.cat([vtok, text], dim=1)
        vmask = torch.ones(
            bsz, vtok.shape[1], dtype=torch.bool, device=vtok.device
        )
        memory_mask = torch.cat(
            [vmask, attention_mask.bool()], dim=1
        )
        q = self.query_embed[None].expand(bsz, -1, -1)
        for layer in self.layers:
            q = layer(q, memory, memory_mask)
        class_logits = self.class_head(q).squeeze(-1)
        qmask = torch.einsum(
            "bqd,bdn->bqn",
            q,
            pixel_feat.flatten(2),
        ).reshape(bsz, -1, h, w)
        mask_logits = F.interpolate(
            qmask, size=(256, 256), mode="bilinear", align_corners=False
        )
        aux_logits = F.interpolate(
            self.aux_head(pixel_feat),
            size=(256, 256),
            mode="bilinear",
            align_corners=False,
        )[:, 0]
        return class_logits, mask_logits, q, aux_logits


def build_expr_list(meta):
    rows = []
    for video, info in meta.items():
        frames = info["frames"]
        for exp_id, expr in info.get("expressions", {}).items():
            if video_fold(video) == 0:
                continue
            annos = [str(x) for x in expr.get("anno_id", [])]
            if not annos:
                continue
            rows.append((video, str(exp_id), annos, len(frames)))
    return rows


def load_sample(
    row, meta, mask_dict, resolution=392, mask_size=128
):
    video, exp_id, annos, nframes = row
    mode_draw = random.random()
    mode = (
        "small"
        if mode_draw < 0.35
        else "empty"
        if mode_draw < 0.50
        else "uniform"
    )
    chosen = None
    for _ in range(6 if mode != "uniform" else 1):
        pos = random.randrange(nframes)
        frame = meta[video]["frames"][pos]
        gt_instances = []
        native_area = 0.0
        native_total = 1.0
        for aid in annos:
            seq = mask_dict.get(aid)
            if (
                isinstance(seq, list)
                and pos < len(seq)
                and seq[pos] is not None
            ):
                mask = coco_mask.decode(seq[pos]).astype(bool)
                native_total = float(mask.size)
                if mask.any():
                    native_area += float(mask.sum())
                    gt_instances.append(
                        resize_mask(mask, mask_size)
                    )
        area = native_area / max(native_total, 1.0)
        chosen = (pos, frame, gt_instances)
        if mode == "uniform":
            break
        if mode == "small" and gt_instances and area < 0.01:
            break
        if mode == "empty" and not gt_instances:
            break
    pos, frame, gt_instances = chosen
    img = Image.open(
        TRAIN_ROOT / "JPEGImages" / video / f"{frame}.jpg"
    ).convert("RGB")
    width, height = img.size
    image_np = np.asarray(img)
    img = img.resize(
        (resolution, resolution), Image.Resampling.BICUBIC
    )
    arr = np.asarray(img).astype(np.float32) / 255.0
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    arr = np.transpose(arr, (2, 0, 1))
    return video, exp_id, pos, torch.from_numpy(arr), gt_instances


def dice_loss(logits, target):
    prob = logits.sigmoid()
    inter = (prob * target).sum()
    denom = prob.sum() + target.sum()
    return 1.0 - (2 * inter + 1.0) / (denom + 1.0)


def match_and_loss(
    class_logits,
    mask_logits,
    targets,
    aux_logits=None,
):
    bsz, qn = class_logits.shape
    cls_target = torch.zeros_like(class_logits)
    mask_loss = class_logits.new_tensor(0.0)
    n_match = 0
    for b in range(bsz):
        gts = targets[b]
        if not gts:
            continue
        gt = torch.stack(gts).to(mask_logits.device)
        with torch.no_grad():
            prob_small = F.interpolate(
                mask_logits[b].sigmoid()[None],
                size=(32, 32),
                mode="area",
            )[0]
            gt_small = F.interpolate(
                gt[:, None].float(),
                size=(32, 32),
                mode="area",
            )[:, 0]
            inter = (
                prob_small[:, None] * gt_small[None]
            ).sum((-1, -2))
            denom = prob_small[:, None].sum(
                (-1, -2)
            ) + gt_small[None].sum((-1, -2))
            dice_cost = 1.0 - (2 * inter + 1.0) / (denom + 1.0)
            cls_cost = -class_logits[b].sigmoid()[:, None]
            cost = dice_cost + 0.5 * cls_cost
        r, c = linear_sum_assignment(
            cost.detach().float().cpu().numpy()
        )
        for ri, ci in zip(r, c):
            cls_target[b, ri] = 1.0
            ml = mask_logits[b, ri]
            mg = gt[ci].float()
            mask_loss = mask_loss + (
                dice_loss(ml, mg)
                + 0.5
                * F.binary_cross_entropy_with_logits(ml, mg)
            )
            n_match += 1
    mask_loss = mask_loss / max(n_match, 1)
    cls_loss = F.binary_cross_entropy_with_logits(
        class_logits,
        cls_target,
        pos_weight=torch.tensor(5.0, device=class_logits.device),
    )
    aux_loss = class_logits.new_tensor(0.0)
    if aux_logits is not None:
        size = aux_logits.shape[-1]
        aux_values = []
        for b in range(bsz):
            if targets[b]:
                gt_union = (
                    torch.stack(targets[b])
                    .to(aux_logits.device)
                    .any(0)
                    .float()
                )
                if gt_union.shape[-1] != size:
                    gt_union = F.interpolate(
                        gt_union[None, None],
                        size=(size, size),
                        mode="nearest",
                    )[0, 0]
            else:
                gt_union = torch.zeros(
                    (size, size),
                    device=aux_logits.device,
                    dtype=torch.float32,
                )
            aux_values.append(
                dice_loss(aux_logits[b], gt_union)
                + 0.5
                * F.binary_cross_entropy_with_logits(
                    aux_logits[b], gt_union
                )
            )
        aux_loss = torch.stack(aux_values).mean()
    return cls_loss + mask_loss + 0.5 * aux_loss, cls_loss, mask_loss + 0.5 * aux_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--resolution", type=int, default=392)
    parser.add_argument("--lr-backbone", type=float, default=2e-5)
    parser.add_argument("--lr-decoder", type=float, default=5e-4)
    parser.add_argument("--eval-limit", type=int, default=40)
    parser.add_argument("--save-dir", default=str(OUT_DIR))
    parser.add_argument("--highres", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.steps = 2
        args.epochs = 1
        args.eval_limit = 4

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads(META_PATH.read_text())["videos"]
    mask_dict = json.loads(MASK_DICT_PATH.read_text())
    rows = build_expr_list(meta)
    print(json.dumps({"train_expr_rows": len(rows)}), flush=True)
    # Held-out train529 fold0 anchors, strictly video-disjoint.
    old_meta = np.load(PARENT_REPORT / "metadata.npz", allow_pickle=True)
    old_anchors = np.load(
        PARENT_REPORT / "sam2_mask_audit_v1/mask_candidates.npz"
    )
    tasks = json.loads(TASKS_PATH.read_text())
    fold = old_meta["anchor_fold"]
    group = old_meta["anchor_group"]
    eval_target = np.flatnonzero((fold == 0) & (group == 1))[: args.eval_limit]
    eval_non = np.flatnonzero((fold == 0) & (group == 0))[: args.eval_limit]

    device = torch.device("cuda")
    model = (
        CausalObjectQuerySegmenterHighRes(
            resolution=args.resolution
        ).to(device)
        if args.highres
        else CausalObjectQuerySegmenter(
            resolution=args.resolution
        ).to(device)
    )
    # Full fine-tuning: no frozen DINO or CLIP text parameters.
    backbone_params = list(model.dino.parameters()) + list(
        model.text_model.parameters()
    )
    decoder_params = [
        p
        for n, p in model.named_parameters()
        if not n.startswith("dino.") and not n.startswith("text_model.")
    ]
    opt = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr_backbone},
            {"params": decoder_params, "lr": args.lr_decoder},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(args.epochs * args.steps, 1)
    )
    processor = CLIPProcessor.from_pretrained(
        "openai/clip-vit-base-patch32",
        local_files_only=True,
    )
    text_map = {
        (str(t["video"]), str(t["exp_id"])): str(t["expression"])
        for t in tasks
    }
    start = time.monotonic()
    history = []
    best_score = -1.0
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for step in range(args.steps):
            batch = [
                load_sample(
                    random.choice(rows),
                    meta,
                    mask_dict,
                    args.resolution,
                    256 if args.highres else 128,
                )
                for _ in range(args.batch_size)
            ]
            pixels = torch.stack([x[3] for x in batch]).to(device)
            texts = [
                str(
                    meta[v]["expressions"][e]
                    .get("raw", meta[v]["expressions"][e].get("exp", ""))
                )
                for v, e, *_ in batch
            ]
            # MeViS raw expression field is stored in tasks JSON; use exp_id
            # lookup there for robustness.
            texts = [
                text_map.get((v, e), " ".join(meta[v]["expressions"][e].get("exp", ""))
                if isinstance(meta[v]["expressions"][e].get("exp", ""), list)
                else str(meta[v]["expressions"][e].get("exp", "")))
                for v, e, *_ in batch
            ]
            # Some expressions are not in tasks529; fall back to token list
            # if present in meta.
            fixed_texts = []
            for text, (v, e, *_) in zip(texts, batch):
                if not text:
                    obj = meta[v]["expressions"][e]
                    text = " ".join(obj.get("exp", [])) if isinstance(
                        obj.get("exp"), list
                    ) else str(obj.get("raw", ""))
                fixed_texts.append(text.strip() or "object")
            tok = processor(
                text=fixed_texts,
                padding=True,
                truncation=True,
                max_length=48,
                return_tensors="pt",
            ).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(
                    pixels,
                    tok["input_ids"],
                    tok["attention_mask"],
                )
                if args.highres:
                    cls_logits, mask_logits, _, aux_logits = outputs
                    loss, cls_loss, mask_loss = match_and_loss(
                        cls_logits.float(),
                        mask_logits.float(),
                        [x[4] for x in batch],
                        aux_logits.float(),
                    )
                else:
                    cls_logits, mask_logits, _ = outputs
                    loss, cls_loss, mask_loss = match_and_loss(
                        cls_logits.float(),
                        mask_logits.float(),
                        [x[4] for x in batch],
                    )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            scheduler.step()
            total += float(loss.item())
            if (step + 1) % 20 == 0:
                print(
                    json.dumps(
                        {
                            "stage": "train",
                            "epoch": epoch + 1,
                            "step": step + 1,
                            "loss": total / (step + 1),
                            "cls": float(cls_loss.item()),
                            "mask": float(mask_loss.item()),
                            "elapsed_s": time.monotonic() - start,
                        }
                    ),
                    flush=True,
                )

        # Evaluate held-out fold0 anchors by direct learned target query.
        model.eval()
        metrics = {}
        with torch.no_grad():
            for name, indices in (
                ("target", eval_target),
                ("non_target", eval_non),
            ):
                hits = 0
                union_hits = 0
                ious = []
                for idx in indices:
                    tid = int(old_anchors["anchor_tid"][idx])
                    pos = int(old_anchors["anchor_pos"][idx])
                    task = tasks[tid]
                    video = str(task["video"])
                    exp_id = str(task["exp_id"])
                    frame = meta[video]["frames"][pos]
                    img = Image.open(
                        TRAIN_ROOT
                        / "JPEGImages"
                        / video
                        / f"{frame}.jpg"
                    ).convert("RGB").resize(
                        (args.resolution, args.resolution),
                        Image.Resampling.BICUBIC,
                    )
                    mean = np.asarray(
                        [0.485, 0.456, 0.406], dtype=np.float32
                    )
                    std = np.asarray(
                        [0.229, 0.224, 0.225], dtype=np.float32
                    )
                    arr = (
                        np.asarray(img).astype(np.float32) / 255.0
                        - mean
                    ) / std
                    pix = torch.from_numpy(
                        np.transpose(arr, (2, 0, 1))
                    )[None].to(device)
                    tok = processor(
                        text=[str(task["expression"]).strip() or "object"],
                        padding=True,
                        truncation=True,
                        max_length=48,
                        return_tensors="pt",
                    ).to(device)
                    outputs = model(
                        pix, tok["input_ids"], tok["attention_mask"]
                    )
                    cls, ml = outputs[0], outputs[1]
                    top = int(cls[0].argmax())
                    pm = ml[0, top].sigmoid() > 0.5
                    # union of all predicted target queries >0.5
                    um = (ml[0].sigmoid() > 0.5).any(0)
                    aids = [
                        str(x)
                        for x in meta[video]["expressions"][exp_id].get(
                            "anno_id", []
                        )
                    ]
                    mask_size = 256 if args.highres else 128
                    gt = torch.zeros(
                        (mask_size, mask_size), dtype=torch.bool
                    )
                    for aid in aids:
                        seq = mask_dict.get(aid)
                        if isinstance(seq, list) and pos < len(seq) and seq[pos] is not None:
                            gt |= resize_mask(
                                coco_mask.decode(seq[pos]).astype(bool),
                                mask_size,
                            )
                    gt = gt.to(device)
                    inter = (pm & gt).sum().item()
                    union = (pm | gt).sum().item()
                    iou = 1.0 if union == 0 else inter / union
                    ious.append(iou)
                    hits += int(iou >= 0.5)
                    uinter = (um & gt).sum().item()
                    uunion = (um | gt).sum().item()
                    union_hits += int(
                        (1.0 if uunion == 0 else uinter / uunion) >= 0.5
                    )
                metrics[name] = {
                    "anchors": len(indices),
                    "top1_r50": hits / max(len(indices), 1),
                    "union_r50": union_hits / max(len(indices), 1),
                    "mean_iou": float(np.mean(ious)) if ious else 0.0,
                }
        row = {
            "epoch": epoch + 1,
            "train_loss": total / max(args.steps, 1),
            "metrics": metrics,
            "elapsed_s": time.monotonic() - start,
        }
        history.append(row)
        print(json.dumps({"stage": "eval", **row}), flush=True)
        torch.save(
            {
                "model": model.state_dict(),
                "args": vars(args),
                "epoch": epoch + 1,
            },
            out_dir / "caqt_phase1_last.pt",
        )
        score = (
            metrics["target"]["top1_r50"]
            + metrics["target"]["mean_iou"]
            + 0.25 * metrics["non_target"]["top1_r50"]
        )
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "model": model.state_dict(),
                    "args": vars(args),
                    "epoch": epoch + 1,
                    "metrics": metrics,
                },
                out_dir / "caqt_phase1_best.pt",
            )
        (out_dir / "history.json").write_text(
            json.dumps(history, indent=2) + "\n"
        )
    print(json.dumps({"stage": "done", "history": history}, indent=2))


if __name__ == "__main__":
    main()
