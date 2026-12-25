#!/usr/bin/env python3
"""End-to-end training for CAQT with causal K8 P2 track-set refiner."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as coco_mask
from scipy.optimize import linear_sum_assignment
from transformers import CLIPProcessor

from p2_temporal import CausalObjectQueryP2Tracker
from train_caqt import (
    MASK_DICT_PATH,
    META_PATH,
    TRAIN_ROOT,
    build_expr_list,
    dice_loss,
    match_and_loss,
    resize_mask,
    video_fold,
)


OUT_DIR = (
    Path("/mnt/data0/qiaomai/Documents/reports")
    / "causal_object_query_tracker_p2_v1"
)


def get_expression(meta, video, exp_id):
    obj = meta[video]["expressions"][exp_id]
    if obj.get("raw"):
        return str(obj["raw"])
    exp = obj.get("exp", "")
    if isinstance(exp, list):
        return " ".join(str(x) for x in exp)
    return str(exp) or "object"


def frame_targets(video, pos, annos, mask_dict):
    masks = {}
    inst = []
    area = 0.0
    for aid in annos:
        key = str(aid)
        seq = mask_dict.get(key)
        mask128 = None
        present = False
        if (
            isinstance(seq, list)
            and pos < len(seq)
            and seq[pos] is not None
        ):
            native = coco_mask.decode(seq[pos]).astype(bool)
            if native.any():
                present = True
                area += float(native.sum()) / max(float(native.size), 1.0)
                mask128 = resize_mask(native, 128)
                inst.append(mask128)
        masks[key] = (mask128, present)
    if inst:
        union = torch.stack(inst).any(dim=0)
    else:
        union = torch.zeros(128, 128, dtype=torch.bool)
    return masks, inst, union, area


def load_clip(
    row,
    meta,
    mask_dict,
    resolution,
    clip_len,
    mode=None,
    end_pos=None,
    small_prob=0.35,
    empty_prob=0.15,
):
    video, exp_id, annos, nframes = row
    if nframes < clip_len:
        return None
    if end_pos is not None:
        end_pos = int(end_pos)
        positions = list(
            range(end_pos - clip_len + 1, end_pos + 1)
        )
    elif mode == "uniform":
        end_pos = random.randrange(clip_len - 1, nframes)
        positions = list(
            range(end_pos - clip_len + 1, end_pos + 1)
        )
    else:
        if mode is None:
            draw = random.random()
            mode = (
                "small"
                if draw < small_prob
                else "empty"
                if draw < small_prob + empty_prob
                else "uniform"
            )
        tries = 6 if mode != "uniform" else 1
        best = None
        best_score = float("inf")
        for _ in range(tries):
            candidate_end = random.randrange(
                clip_len - 1, nframes
            )
            _, final_inst, _, final_area = frame_targets(
                video, candidate_end, annos, mask_dict
            )
            score = final_area if final_inst else 1e9
            if (
                mode == "small"
                and final_inst
                and final_area < 0.01
            ):
                best = candidate_end
                break
            if mode == "empty" and not final_inst:
                best = candidate_end
                break
            if score < best_score:
                best_score = score
                best = candidate_end
        end_pos = int(best)
        positions = list(
            range(end_pos - clip_len + 1, end_pos + 1)
        )

    pixels = []
    gt_instances = []
    gt_union = []
    track_masks = {str(a): [] for a in annos}
    track_present = {str(a): [] for a in annos}
    for pos in positions:
        frame = meta[video]["frames"][pos]
        img = Image.open(
            TRAIN_ROOT / "JPEGImages" / video / f"{frame}.jpg"
        ).convert("RGB").resize(
            (resolution, resolution), Image.Resampling.BICUBIC
        )
        arr = (
            np.asarray(img).astype(np.float32) / 255.0
            - np.asarray(
                [0.485, 0.456, 0.406], dtype=np.float32
            )
        ) / np.asarray(
            [0.229, 0.224, 0.225], dtype=np.float32
        )
        pixels.append(
            torch.from_numpy(np.transpose(arr, (2, 0, 1)))
        )
        masks, inst, union, _ = frame_targets(
            video, pos, annos, mask_dict
        )
        for aid in annos:
            mask128, present = masks[str(aid)]
            if present:
                track_masks[str(aid)].append(mask128)
            else:
                track_masks[str(aid)].append(
                    torch.zeros(128, 128, dtype=torch.bool)
                )
            track_present[str(aid)].append(present)
        gt_instances.append(inst)
        gt_union.append(union)
    tracks = []
    for aid in annos:
        masks = torch.stack(track_masks[str(aid)], dim=0)
        present = torch.tensor(
            track_present[str(aid)], dtype=torch.bool
        )
        if present.any():
            tracks.append(
                {"masks": masks, "present": present}
            )
    return {
        "video": video,
        "exp_id": exp_id,
        "positions": positions,
        "pixels": torch.stack(pixels, dim=0),
        "text": get_expression(meta, video, exp_id),
        "gt_instances": gt_instances,
        "gt_union": torch.stack(gt_union, dim=0),
        "tracks": tracks,
    }


def p2_frame_loss(mask_logits, exist_logits, targets):
    """Auxiliary single-frame set loss so P2 also trains the shared encoder."""
    bsz, nq = exist_logits.shape
    cls_target = torch.zeros_like(exist_logits)
    mask_loss = mask_logits.new_tensor(0.0)
    n_match = 0
    for b in range(bsz):
        gts = targets[b]
        if not gts:
            continue
        gt = torch.stack(gts).to(mask_logits.device)
        with torch.no_grad():
            prob = F.interpolate(
                mask_logits[b].sigmoid()[None],
                size=(32, 32),
                mode="area",
            )[0]
            gts_small = F.interpolate(
                gt[:, None].float(),
                size=(32, 32),
                mode="area",
            )[:, 0]
            inter = (
                prob[:, None] * gts_small[None]
            ).sum((-1, -2))
            denom = (
                prob[:, None].sum((-1, -2))
                + gts_small[None].sum((-1, -2))
            )
            dice_cost = 1.0 - (2 * inter + 1.0) / (denom + 1.0)
            cls_cost = -exist_logits[b].sigmoid()[:, None]
            cost = dice_cost + 0.5 * cls_cost
        rows, cols = linear_sum_assignment(
            cost.detach().float().cpu().numpy()
        )
        for ri, ci in zip(rows, cols):
            cls_target[b, ri] = 1.0
            mask_loss = mask_loss + (
                dice_loss(mask_logits[b, ri], gt[ci].float())
                + 0.5
                * F.binary_cross_entropy_with_logits(
                    mask_logits[b, ri], gt[ci].float()
                )
            )
            n_match += 1
    mask_loss = mask_loss / max(n_match, 1)
    cls_loss = F.binary_cross_entropy_with_logits(
        exist_logits,
        cls_target,
        pos_weight=torch.tensor(5.0, device=exist_logits.device),
    )
    return cls_loss + mask_loss


def p2_clip_track_loss(p2_masks, p2_exist, tracks):
    """Clip-level Hungarian matching preserves track identity over K8."""
    # p2_masks: list of [B,M,128,128], p2_exist: list of [B,M]
    bsz = p2_exist[0].shape[0]
    steps = len(p2_masks)
    masks = torch.stack(
        [
            F.interpolate(
                m,
                size=(64, 64),
                mode="bilinear",
                align_corners=False,
            )
            for m in p2_masks
        ],
        dim=1,
    )  # [B,T,M,64,64]
    exist = torch.stack(p2_exist, dim=1)  # [B,T,M]
    total_exist = exist.new_tensor(0.0)
    total_mask = exist.new_tensor(0.0)
    total_match = 0
    for b in range(bsz):
        b_tracks = tracks[b]
        exist_target = torch.zeros(
            steps,
            masks.shape[2],
            device=masks.device,
        )
        if not b_tracks:
            total_exist = total_exist + F.binary_cross_entropy_with_logits(
                exist[b], exist_target
            )
            continue
        prob = masks[b].sigmoid()  # [T,M,64,64]
        cost_rows = []
        for tr in b_tracks:
            gt128 = tr["masks"].to(masks.device)
            present = tr["present"].to(masks.device)
            gt64 = F.interpolate(
                gt128[:, None].float(),
                size=(64, 64),
                mode="area",
            )[:, 0]
            if present.any():
                p = prob[present]
                g = gt64[present][:, None]
                inter = (p * g).sum((-1, -2))
                denom = p.sum((-1, -2)) + g.sum((-1, -2))
                dice_cost = (
                    1.0 - (2 * inter + 1.0) / (denom + 1.0)
                ).mean(dim=0)
            else:
                dice_cost = torch.ones(
                    masks.shape[2], device=masks.device
                )
            e_cost = F.binary_cross_entropy_with_logits(
                exist[b, :, :],
                present.float()[:, None].expand_as(
                    exist[b, :, :]
                ),
                reduction="none",
            ).mean(dim=0)
            cost_rows.append(dice_cost + 0.3 * e_cost)
        cost = torch.stack(cost_rows, dim=0)
        rows, cols = linear_sum_assignment(
            cost.detach().cpu().numpy()
        )
        for k, m in zip(rows, cols):
            tr = b_tracks[k]
            present = tr["present"].to(masks.device)
            exist_target[present, m] = 1.0
            gt128 = tr["masks"].to(masks.device)
            gt64 = F.interpolate(
                gt128[:, None].float(),
                size=(64, 64),
                mode="area",
            )[:, 0]
            pred = masks[b, :, m]  # [T,64,64]
            pres_idx = torch.nonzero(
                present, as_tuple=False
            ).flatten()
            for t in pres_idx.tolist():
                total_mask = total_mask + (
                    dice_loss(pred[t], gt64[t])
                    + 0.5
                    * F.binary_cross_entropy_with_logits(
                        pred[t], gt64[t]
                    )
                )
            absent = ~present
            if absent.any():
                total_mask = total_mask + 0.5 * (
                    F.binary_cross_entropy_with_logits(
                        pred[absent],
                        torch.zeros_like(pred[absent]),
                    )
                )
            total_match += 1
        total_exist = total_exist + F.binary_cross_entropy_with_logits(
            exist[b],
            exist_target,
            pos_weight=torch.tensor(
                5.0, device=exist.device
            ),
        )
    return (
        total_exist / max(bsz, 1)
        + total_mask / max(total_match, 1)
    )


def evaluate(model, rows, meta, mask_dict, processor, device, res, clip_len):
    model.eval()
    hits_p1, hits_p2 = [], []
    ious_p1, ious_p2 = [], []
    with torch.no_grad():
        for row in rows:
            clip = load_clip(
                row,
                meta,
                mask_dict,
                res,
                min(clip_len, row[3]),
                mode="uniform",
                end_pos=row[3] - 1,
            )
            if clip is None:
                continue
            tok = processor(
                text=[clip["text"]],
                padding=True,
                truncation=True,
                max_length=48,
                return_tensors="pt",
            ).to(device)
            prev = None
            for t in range(clip["pixels"].shape[0]):
                pix = clip["pixels"][t][None].to(device)
                out = model.forward_step(
                    pix,
                    tok["input_ids"],
                    tok["attention_mask"],
                    *(
                        prev
                        if prev is not None
                        else (None, None, None, None)
                    ),
                    p1_dropout=0.0,
                )
                prev = model.update_memory(
                    *(
                        prev
                        if prev is not None
                        else (None, None, None, None)
                    ),
                    out["p2_query"].detach(),
                    out["p2_mask_token"].detach(),
                    out["p2_exist"].detach(),
                    memory_len=clip_len,
                )
            gt = clip["gt_union"][-1].to(device)
            p1_top = int(out["p1_class"][0].argmax())
            p1_mask = out["p1_mask"][0, p1_top].sigmoid() > 0.5
            p2_prob = model.final_probability(
                out["p2_mask"], out["p2_exist"]
            )[0]
            p2_mask = p2_prob.max(dim=0).values > 0.5
            for pred, hit_list, iou_list in (
                (p1_mask, hits_p1, ious_p1),
                (p2_mask, hits_p2, ious_p2),
            ):
                inter = (pred & gt).sum().item()
                union = (pred | gt).sum().item()
                iou = 1.0 if union == 0 else inter / union
                iou_list.append(iou)
                hit_list.append(int(iou >= 0.5))
    return {
        "anchors": len(hits_p1),
        "p1_r50": float(np.mean(hits_p1)) if hits_p1 else 0.0,
        "p2_r50": float(np.mean(hits_p2)) if hits_p2 else 0.0,
        "p1_mean_iou": float(np.mean(ious_p1)) if ious_p1 else 0.0,
        "p2_mean_iou": float(np.mean(ious_p2)) if ious_p2 else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--clip-len", type=int, default=8)
    parser.add_argument("--resolution", type=int, default=392)
    parser.add_argument("--num-tracks", type=int, default=32)
    parser.add_argument("--lr-backbone", type=float, default=2e-5)
    parser.add_argument("--lr-decoder", type=float, default=5e-4)
    parser.add_argument("--p2-weight", type=float, default=1.0)
    parser.add_argument("--p1-dropout", type=float, default=0.2)
    parser.add_argument("--eval-limit", type=int, default=16)
    parser.add_argument("--save-dir", default=str(OUT_DIR))
    parser.add_argument("--init-ckpt", type=Path, default=None)
    parser.add_argument("--init-highres-ckpt", type=Path, default=None)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--freeze-p1", action="store_true")
    parser.add_argument("--small-prob", type=float, default=0.35)
    parser.add_argument("--empty-prob", type=float, default=0.15)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.steps = 2
        args.epochs = 1
        args.batch_size = 1
        args.clip_len = 4
        args.resolution = 224
        args.eval_limit = 2

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads(META_PATH.read_text())["videos"]
    mask_dict = json.loads(MASK_DICT_PATH.read_text())
    rows = [
        r
        for r in build_expr_list(meta)
        if r[3] >= args.clip_len
    ]
    eval_rows = [
        (v, e, [str(x) for x in obj.get("anno_id", [])], len(info["frames"]))
        for v, info in meta.items()
        for e, obj in info.get("expressions", {}).items()
        if obj.get("anno_id")
        and len(info["frames"]) >= args.clip_len
        and video_fold(v) == 0
    ][: args.eval_limit]
    print(
        json.dumps(
            {
                "train_rows": len(rows),
                "eval_rows": len(eval_rows),
                "clip_len": args.clip_len,
            }
        ),
        flush=True,
    )

    device = torch.device("cuda")
    model = CausalObjectQueryP2Tracker(
        resolution=args.resolution,
        num_queries=32,
        num_tracks=args.num_tracks,
        memory_len=args.clip_len,
    ).to(device)
    if args.init_ckpt is not None:
        state = torch.load(
            args.init_ckpt,
            map_location="cpu",
            weights_only=False,
        )
        model_state = state["model"]
        if args.init_highres_ckpt is not None:
            hr_state = torch.load(
                args.init_highres_ckpt,
                map_location="cpu",
                weights_only=False,
            )["model"]
            for key, value in hr_state.items():
                if key.startswith("highres_"):
                    model_state[key] = value
        result = model.load_state_dict(
            model_state, strict=False
        )
        print(
            json.dumps(
                {
                    "stage": "init_ckpt",
                    "path": str(args.init_ckpt),
                    "highres_path": (
                        str(args.init_highres_ckpt)
                        if args.init_highres_ckpt is not None
                        else None
                    ),
                    "missing_keys": len(result.missing_keys),
                    "unexpected_keys": len(result.unexpected_keys),
                    "missing_sample": result.missing_keys[:8],
                }
            ),
            flush=True,
        )
    if args.freeze_p1:
        p2_trainable = (
            "highres_stem",
            "highres_fuse",
            "track_embed",
            "track_time_embed",
            "temporal_attn",
            "temporal_norm",
            "track_decoder",
            "exist_embed",
            "mask_token_encoder",
            "p2_exist_head",
            "p2_pixel_head",
        )
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith(p2_trainable)
    elif args.freeze_backbone:
        for name, param in model.named_parameters():
            if (
                name.startswith("dino.")
                or name.startswith("text_model.")
                or name.startswith("layer_proj")
                or name.startswith("text_proj")
                or name.startswith("fuse.")
            ):
                param.requires_grad = False
    backbone_params = list(model.dino.parameters()) + list(
        model.text_model.parameters()
    )
    backbone_params = [
        p for p in backbone_params if p.requires_grad
    ]
    decoder_params = [
        p
        for n, p in model.named_parameters()
        if not n.startswith("dino.")
        and not n.startswith("text_model.")
        and p.requires_grad
    ]
    groups = []
    if backbone_params:
        groups.append(
            {
                "params": backbone_params,
                "lr": args.lr_backbone,
            }
        )
    if decoder_params:
        groups.append(
            {
                "params": decoder_params,
                "lr": args.lr_decoder,
            }
        )
    opt = torch.optim.AdamW(
        groups,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(args.steps * args.epochs, 1)
    )
    processor = CLIPProcessor.from_pretrained(
        "openai/clip-vit-base-patch32",
        local_files_only=True,
    )
    start = time.monotonic()
    history = []

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        for step in range(args.steps):
            clips = []
            while len(clips) < args.batch_size:
                clip = load_clip(
                    random.choice(rows),
                    meta,
                    mask_dict,
                    args.resolution,
                    args.clip_len,
                    small_prob=args.small_prob,
                    empty_prob=args.empty_prob,
                )
                if clip is not None:
                    clips.append(clip)
            tok = processor(
                text=[c["text"] for c in clips],
                padding=True,
                truncation=True,
                max_length=48,
                return_tensors="pt",
            ).to(device)
            opt.zero_grad(set_to_none=True)
            cached = []
            prev = (None, None, None, None)
            loss_p1 = 0.0
            for t in range(args.clip_len):
                pixels = torch.stack(
                    [c["pixels"][t] for c in clips]
                ).to(device)
                with torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16
                ):
                    out = model.forward_step(
                        pixels,
                        tok["input_ids"],
                        tok["attention_mask"],
                        *prev,
                        p1_dropout=args.p1_dropout,
                    )
                    p1_l, _, _ = match_and_loss(
                        out["p1_class"].float(),
                        out["p1_mask"].float(),
                        [c["gt_instances"][t] for c in clips],
                    )
                    p2_frame_l = p2_frame_loss(
                        out["p2_mask"].float(),
                        out["p2_exist"].float(),
                        [c["gt_instances"][t] for c in clips],
                    )
                    loss = p1_l + 0.2 * p2_frame_l
                (loss / args.clip_len).backward()
                loss_p1 += float(loss.item())
                prev = model.update_memory(
                    *prev,
                    out["p2_query"].detach(),
                    out["p2_mask_token"].detach(),
                    out["p2_exist"].detach(),
                    memory_len=args.clip_len,
                )
                cached.append(
                    {
                        "visual": out["visual"].detach(),
                        "visual_hr": out["visual_hr"].detach(),
                        "visual_tokens": out["visual_tokens"].detach(),
                        "text_tokens": out["text_tokens"].detach(),
                        "p1_query": out["p1_query"].detach(),
                        "visual_mask": out["visual_mask"],
                    }
                )

            # Second pass keeps the track-query memory graph over the full
            # K8 clip while visual/text encoder activations stay detached.
            prev = (None, None, None, None)
            p2_masks, p2_exist = [], []
            for t in range(args.clip_len):
                p2 = model.p2_step(
                    cached[t],
                    tok["attention_mask"],
                    prev_query=prev[0],
                    prev_mask_token=prev[1],
                    prev_exist=prev[2],
                    prev_valid=prev[3],
                    p1_dropout=args.p1_dropout,
                )
                prev = model.update_memory(
                    *prev,
                    p2["p2_query"],
                    p2["p2_mask_token"],
                    p2["p2_exist"],
                    memory_len=args.clip_len,
                )
                p2_masks.append(p2["p2_mask"])
                p2_exist.append(p2["p2_exist"])
            clip_loss = p2_clip_track_loss(
                p2_masks,
                p2_exist,
                [c["tracks"] for c in clips],
            )
            (args.p2_weight * clip_loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            scheduler.step()
            total = loss_p1 + args.p2_weight * float(
                clip_loss.item()
            )
            epoch_loss += total
            print(
                json.dumps(
                    {
                        "stage": "train",
                        "epoch": epoch + 1,
                        "step": step + 1,
                        "loss": total,
                        "p1": loss_p1,
                        "p2_clip": float(clip_loss.item()),
                        "elapsed_s": time.monotonic() - start,
                    }
                ),
                flush=True,
            )
        ev = evaluate(
            model,
            eval_rows,
            meta,
            mask_dict,
            processor,
            device,
            args.resolution,
            args.clip_len,
        )
        history.append(
            {
                "epoch": epoch + 1,
                "loss": epoch_loss / max(args.steps, 1),
                "eval": ev,
            }
        )
        torch.save(
            {
                "model": model.state_dict(),
                "args": vars(args),
                "epoch": epoch + 1,
            },
            out_dir / "caqt_p2.pt",
        )
        (out_dir / "history.json").write_text(
            json.dumps(history, indent=2) + "\n"
        )
        print(
            json.dumps(
                {"stage": "eval", **history[-1]},
                indent=2,
            ),
            flush=True,
        )
    print(json.dumps({"stage": "done"}, indent=2))


if __name__ == "__main__":
    main()
