#!/usr/bin/env python3
"""Formal held-out fold-0 evaluation of the CAQT-TR v2 checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as coco_mask
from transformers import CLIPProcessor

from p2_temporal import CausalObjectQueryP2Tracker


DOC = Path("/mnt/data0/qiaomai/Documents")
REPORTS = DOC / "reports"
TRACKER_DIR = REPORTS / "causal_object_query_tracker_v1"
P2_OUT = REPORTS / "causal_object_query_tracker_p2_v1"
OLD_DIR = REPORTS / "candidate_conditioned_relation_ranker_v1"
TASKS = REPORTS / "p1_rgle_v11/out/d17_baseline/tasks.json"
META_PATH = DOC / "data/MeViS_v1/train/meta_expressions.json"
MASK_DICT_PATH = DOC / "data/MeViS_v1/train/mask_dict.json"


def resize_mask(mask, size=128):
    return (
        F.interpolate(
            torch.from_numpy(mask.astype(np.float32))[None, None],
            size=(size, size),
            mode="nearest",
        )[0, 0]
        > 0.5
    )


def iou_bool(pred, gt):
    inter = int((pred & gt).sum().item())
    union = int((pred | gt).sum().item())
    return 1.0 if union == 0 else inter / union


def load_image(path, resolution):
    img = Image.open(path).convert("RGB").resize(
        (resolution, resolution), Image.Resampling.BICUBIC
    )
    arr = (
        np.asarray(img).astype(np.float32) / 255.0
        - np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    ) / np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    return torch.from_numpy(np.transpose(arr, (2, 0, 1)))


def summarize(records):
    if not records:
        return {"anchors": 0}
    keys = [
        "p1_top1_r50",
        "p1_union_r50",
        "p2_top1_r50",
        "p2_union_r50",
        "p1_top1_miou",
        "p1_union_miou",
        "p2_top1_miou",
        "p2_union_miou",
    ]
    out = {"anchors": len(records)}
    for k in keys:
        out[k] = float(np.mean([r[k] for r in records]))
    out["p1_union_track_top1"] = float(
        out["p1_union_r50"] - out["p1_top1_r50"]
    )
    out["p2_union_over_p1_top1_r50"] = float(
        out["p2_union_r50"] - out["p1_top1_r50"]
    )
    out["p2_union_over_p1_union_r50"] = float(
        out["p2_union_r50"] - out["p1_union_r50"]
    )
    out["p2_top1_over_p1_top1_r50"] = float(
        out["p2_top1_r50"] - out["p1_top1_r50"]
    )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=P2_OUT / "caqt_p2.pt",
    )
    parser.add_argument("--eval-limit", type=int, default=160)
    parser.add_argument("--resolution", type=int, default=392)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda")
    ckpt = torch.load(
        args.ckpt, map_location="cpu", weights_only=False
    )
    model = CausalObjectQueryP2Tracker(
        resolution=args.resolution,
        num_queries=32,
        num_tracks=32,
        memory_len=8,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    processor = CLIPProcessor.from_pretrained(
        "openai/clip-vit-base-patch32",
        local_files_only=True,
    )
    meta_expr = json.loads(META_PATH.read_text())["videos"]
    mask_dict = json.loads(MASK_DICT_PATH.read_text())
    tasks = json.loads(TASKS.read_text())
    old_meta = np.load(OLD_DIR / "metadata.npz", allow_pickle=True)
    anchors = np.load(
        OLD_DIR / "sam2_mask_audit_v1/mask_candidates.npz"
    )
    fold = old_meta["anchor_fold"]
    group = old_meta["anchor_group"]
    target_idx = np.flatnonzero((fold == 0) & (group == 1))
    non_idx = np.flatnonzero((fold == 0) & (group == 0))
    if args.eval_limit > 0:
        target_idx = target_idx[: args.eval_limit]
        non_idx = non_idx[: args.eval_limit]

    records = {"target": [], "non_target": []}
    records_40 = {"target": [], "non_target": []}
    with torch.no_grad():
        for bucket, indices in (
            ("target", target_idx),
            ("non_target", non_idx),
        ):
            for rank, idx in enumerate(indices):
                tid = int(anchors["anchor_tid"][idx])
                pos = int(anchors["anchor_pos"][idx])
                task = tasks[tid]
                video = str(task["video"])
                exp_id = str(task["exp_id"])
                text = str(task["expression"]).strip() or "object"
                frames = meta_expr[video]["frames"]
                start = max(0, pos - 7)
                positions = list(range(start, pos + 1))
                token = processor(
                    text=[text],
                    padding=True,
                    truncation=True,
                    max_length=48,
                    return_tensors="pt",
                ).to(device)
                prev = (None, None, None, None)
                out = None
                for p in positions:
                    frame = meta_expr[video]["frames"][p]
                    pixel = load_image(
                        DOC
                        / "data/MeViS_v1/train/JPEGImages"
                        / video
                        / f"{frame}.jpg",
                        args.resolution,
                    )[None].to(device)
                    out = model.forward_step(
                        pixel,
                        token["input_ids"],
                        token["attention_mask"],
                        *prev,
                        p1_dropout=0.0,
                    )
                    prev = model.update_memory(
                        *prev,
                        out["p2_query"].detach(),
                        out["p2_mask_token"].detach(),
                        out["p2_exist"].detach(),
                        memory_len=8,
                    )
                target_ids = [
                    str(x)
                    for x in meta_expr[video]["expressions"][exp_id].get(
                        "anno_id", []
                    )
                ]
                gt = torch.zeros(128, 128, dtype=torch.bool)
                for aid in target_ids:
                    seq = mask_dict.get(aid)
                    if (
                        isinstance(seq, list)
                        and pos < len(seq)
                        and seq[pos] is not None
                    ):
                        gt |= resize_mask(
                            coco_mask.decode(seq[pos]).astype(bool),
                            128,
                        )
                gt = gt.to(device)
                p1_top = int(out["p1_class"][0].argmax())
                p1_probs = out["p1_mask"][0].sigmoid() > 0.5
                p1_top1 = p1_probs[p1_top]
                p1_union = p1_probs.any(dim=0)
                p2_probs = model.final_probability(
                    out["p2_mask"], out["p2_exist"]
                )[0]
                p2_union = p2_probs.max(dim=0).values > 0.5
                p2_top = int(out["p2_exist"][0].argmax())
                p2_top1 = (
                    out["p2_mask"][0, p2_top].sigmoid() > 0.5
                )
                row = {
                    "anchor": int(idx),
                    "task": tid,
                    "pos": pos,
                    "target_ids": target_ids,
                    "p1_top1_r50": int(iou_bool(p1_top1, gt) >= 0.5),
                    "p1_union_r50": int(iou_bool(p1_union, gt) >= 0.5),
                    "p2_top1_r50": int(iou_bool(p2_top1, gt) >= 0.5),
                    "p2_union_r50": int(iou_bool(p2_union, gt) >= 0.5),
                    "p1_top1_miou": iou_bool(p1_top1, gt),
                    "p1_union_miou": iou_bool(p1_union, gt),
                    "p2_top1_miou": iou_bool(p2_top1, gt),
                    "p2_union_miou": iou_bool(p2_union, gt),
                }
                records[bucket].append(row)
                if rank < 40:
                    records_40[bucket].append(row)

    report = {
        "checkpoint": str(args.ckpt),
        "protocol": {
            "fold": 0,
            "context": "causal up-to-K8",
            "resolution": args.resolution,
            "eval_limit_per_bucket": args.eval_limit,
        },
        "all_fold0": {
            "target": summarize(records["target"]),
            "non_target": summarize(records["non_target"]),
        },
        "phase1_40_each": {
            "target": summarize(records_40["target"]),
            "non_target": summarize(records_40["non_target"]),
        },
    }
    out_path = (
        args.out_json
        if args.out_json is not None
        else args.ckpt.parent / "formal_eval_fold0.json"
    )
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
