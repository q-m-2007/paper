#!/usr/bin/env python3
"""Read-only fold-0 failure diagnosis for CAQT-TR v2."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as coco_mask
from transformers import CLIPProcessor

from eval_caqt_p2 import (
    DOC,
    MASK_DICT_PATH,
    META_PATH,
    OLD_DIR,
    P2_OUT,
    TASKS,
    iou_bool,
    load_image,
    resize_mask,
)
from p2_temporal import CausalObjectQueryP2Tracker


def mean(vals):
    return float(np.mean(vals)) if vals else None


def run_bucket(model, processor, anchors, old_meta, tasks, mask_dict, meta_expr, indices, resolution):
    rows = []
    for idx in indices:
        tid = int(anchors["anchor_tid"][idx])
        pos = int(anchors["anchor_pos"][idx])
        task = tasks[tid]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        text = str(task["expression"]).strip() or "object"
        tok = processor(
            text=[text],
            padding=True,
            truncation=True,
            max_length=48,
            return_tensors="pt",
        ).to("cuda")
        prev = (None, None, None, None)
        out = None
        for p in range(max(0, pos - 7), pos + 1):
            frame = meta_expr[video]["frames"][p]
            pix = load_image(
                DOC
                / "data/MeViS_v1/train/JPEGImages"
                / video
                / f"{frame}.jpg",
                resolution,
            )[None].to("cuda")
            out = model.forward_step(
                pix,
                tok["input_ids"],
                tok["attention_mask"],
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
                    coco_mask.decode(seq[pos]).astype(bool), 128
                )
        gt = gt.to("cuda")
        p1_probs = out["p1_mask"][0].sigmoid() > 0.5
        p1_top = int(out["p1_class"][0].argmax())
        p1_mask = p1_probs[p1_top]
        p1_union = p1_probs.any(dim=0)
        p2_mask_prob = out["p2_mask"][0].sigmoid()
        p2_exist_prob = out["p2_exist"][0].sigmoid()
        p2_final = p2_mask_prob * p2_exist_prob[:, None, None]
        p2_union = p2_final.max(dim=0).values > 0.5
        p2_top = int(out["p2_exist"][0].argmax())
        track_ious = [
            iou_bool(p2_mask_prob[m] > 0.5, gt)
            for m in range(p2_mask_prob.shape[0])
        ]
        best_track = int(np.argmax(track_ious))
        p2_top_mask = p2_mask_prob[p2_top] > 0.5
        p2_union_final = p2_final.max(dim=0).values > 0.5
        row = {
            "anchor": int(idx),
            "task": tid,
            "pos": pos,
            "gt_area": float(gt.float().mean()),
            "p1_top": p1_top,
            "p1_class_max": float(out["p1_class"][0].max()),
            "p1_mask_area": float(p1_mask.float().mean()),
            "p1_union_area": float(p1_union.float().mean()),
            "p1_top_iou": iou_bool(p1_mask, gt),
            "p1_union_iou": iou_bool(p1_union, gt),
            "p1_empty": int(p1_mask.sum() == 0),
            "p2_exist_max": float(p2_exist_prob.max()),
            "p2_exist_mean": float(p2_exist_prob.mean()),
            "p2_exist_pos_count": int((p2_exist_prob > 0.5).sum()),
            "p2_top_track": p2_top,
            "p2_best_track": best_track,
            "p2_best_track_iou": track_ious[best_track],
            "p2_top_iou": iou_bool(p2_top_mask, gt),
            "p2_union_iou": iou_bool(p2_union_final, gt),
            "p2_top_area": float(p2_top_mask.float().mean()),
            "p2_union_area": float(p2_union_final.float().mean()),
            "p2_nonempty_tracks": int(
                sum(iou > 0.0 for iou in track_ious)
            ),
        }
        # Threshold diagnostic: exists and mask probability both continuous.
        thresholds = []
        for eth in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
            for mth in (0.1, 0.3, 0.5, 0.7, 0.9):
                um = (
                    (p2_mask_prob > mth)
                    & (p2_exist_prob[:, None, None] > eth)
                ).any(dim=0)
                thresholds.append(
                    {
                        "exist_th": eth,
                        "mask_th": mth,
                        "r50": int(iou_bool(um, gt) >= 0.5),
                        "iou": iou_bool(um, gt),
                    }
                )
        row["thresholds"] = thresholds
        rows.append(row)
    return rows


def summarize(rows):
    def avg(key):
        return mean([r[key] for r in rows])

    th = {}
    for e in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        for m in (0.1, 0.3, 0.5, 0.7, 0.9):
            vals = [
                t for r in rows for t in r["thresholds"]
                if t["exist_th"] == e and t["mask_th"] == m
            ]
            th[f"e{e}_m{m}"] = {
                "r50": mean([x["r50"] for x in vals]),
                "iou": mean([x["iou"] for x in vals]),
            }
    return {
        "anchors": len(rows),
        "gt_area": avg("gt_area"),
        "p1_class_max": avg("p1_class_max"),
        "p1_empty_rate": avg("p1_empty"),
        "p1_top_iou": avg("p1_top_iou"),
        "p1_union_iou": avg("p1_union_iou"),
        "p1_mask_area": avg("p1_mask_area"),
        "p1_union_area": avg("p1_union_area"),
        "p1_top_r50": mean([r["p1_top_iou"] >= 0.5 for r in rows]),
        "p1_union_r50": mean([r["p1_union_iou"] >= 0.5 for r in rows]),
        "p2_exist_max": avg("p2_exist_max"),
        "p2_exist_mean": avg("p2_exist_mean"),
        "p2_exist_pos_count": avg("p2_exist_pos_count"),
        "p2_top_matches_oracle_rate": mean(
            [
                int(r["p2_top_track"] == r["p2_best_track"])
                for r in rows
            ]
        ),
        "p2_oracle_track_r50": mean(
            [r["p2_best_track_iou"] >= 0.5 for r in rows]
        ),
        "p2_oracle_track_iou": avg("p2_best_track_iou"),
        "p2_top_iou": avg("p2_top_iou"),
        "p2_union_iou": avg("p2_union_iou"),
        "p2_top_r50": mean([r["p2_top_iou"] >= 0.5 for r in rows]),
        "p2_union_r50": mean([r["p2_union_iou"] >= 0.5 for r in rows]),
        "p2_top_area": avg("p2_top_area"),
        "p2_union_area": avg("p2_union_area"),
        "p2_nonempty_tracks": avg("p2_nonempty_tracks"),
        "thresholds": th,
    }


def main():
    torch.set_grad_enabled(False)
    model = CausalObjectQueryP2Tracker(
        resolution=392, num_queries=32, num_tracks=32, memory_len=8
    ).to("cuda")
    ckpt = torch.load(
        P2_OUT / "caqt_p2.pt", map_location="cpu", weights_only=False
    )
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
    target_idx = np.flatnonzero((fold == 0) & (group == 1))[:40]
    non_idx = np.flatnonzero((fold == 0) & (group == 0))[:40]
    target_rows = run_bucket(
        model,
        processor,
        anchors,
        old_meta,
        tasks,
        mask_dict,
        meta_expr,
        target_idx,
        392,
    )
    non_rows = run_bucket(
        model,
        processor,
        anchors,
        old_meta,
        tasks,
        mask_dict,
        meta_expr,
        non_idx,
        392,
    )
    report = {
        "target": summarize(target_rows),
        "non_target": summarize(non_rows),
        "target_rows": target_rows,
    }
    (P2_OUT / "diagnose_fold0.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps({"target": report["target"], "non_target": report["non_target"]}, indent=2))


if __name__ == "__main__":
    main()
