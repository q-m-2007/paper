#!/usr/bin/env python3
"""Cache frozen causal ReferDINO query/P1 evidence for utility-head training."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


REMOTE_RECOVERY = Path(
    "/mnt/data0/qiaomai/Documents/reports/upstream_candidate_recovery_v1"
)
sys.path.insert(0, str(REMOTE_RECOVERY))
sys.path.insert(
    0,
    "/mnt/data0/qiaomai/Documents/reports/"
    "p2_identity_metric_v1/code",
)

import evaluate_referdino_p1_reference_joint_v1 as ev  # noqa: E402
import pilot_referdino_gap_v1 as pilot  # noqa: E402
import train_referdino_causal_finetune_v1 as base  # noqa: E402
import train_referdino_p1_reference_joint_v1 as joint  # noqa: E402
from fast_patch_metrics_v1 import score_masks_fast  # noqa: E402


DINO_WEIGHTS = base.DOC / "weights/dinov2_vits14_pretrain.pth"
DINO_FEATURE_NAMES = [
    "dino_cos_p1",
    "dino_cos_proto_loo",
    "dino_cos_global",
    "dino_temporal_same_slot",
    "dino_proto_minus_best_other",
    "dino_p1_minus_global",
]


def load_dinov2(device: torch.device):
    import math
    import timm

    model = timm.create_model(
        "vit_small_patch14_dinov2.lvd142m",
        pretrained=False,
        num_classes=0,
        img_size=224,
    )
    state = torch.load(
        DINO_WEIGHTS, map_location="cpu", weights_only=False
    )
    if isinstance(state, dict) and "teacher" in state:
        state = state["teacher"]
    pos = state["pos_embed"]
    old_grid = int(round((pos.shape[1] - 1) ** 0.5))
    grid_pos = (
        pos[:, 1:]
        .reshape(1, old_grid, old_grid, 384)
        .permute(0, 3, 1, 2)
    )
    grid_pos = F.interpolate(
        grid_pos,
        size=(16, 16),
        mode="bicubic",
        align_corners=False,
    ).permute(0, 2, 3, 1).reshape(1, 256, 384)
    state["pos_embed"] = torch.cat(
        [pos[:, :1], grid_pos], dim=1
    )
    missing = model.load_state_dict(
        state, strict=False
    ).missing_keys
    if missing:
        raise RuntimeError(("missing DINO keys", missing[:8]))
    return model.to(device).eval()


@torch.inference_mode()
def dino_query_features(
    images: torch.Tensor,
    query_weights_96: np.ndarray,
    p1_masks_96: np.ndarray,
    model,
    device: torch.device,
) -> np.ndarray:
    t_count, q_count = query_weights_96.shape[:2]
    x = F.interpolate(
        images.float(),
        size=(224, 224),
        mode="bicubic",
        align_corners=False,
    ).to(device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        tokens = model.forward_features(x).float()
    tokens = F.normalize(
        tokens[:, 1:].reshape(t_count, 16, 16, 384),
        dim=-1,
    )
    query_weights = F.interpolate(
        torch.from_numpy(
            query_weights_96.astype(np.float32)
        )[:, :, None].reshape(-1, 1, 96, 96),
        size=(16, 16),
        mode="area",
    ).reshape(t_count, q_count, 16, 16).to(device)
    query_weights = query_weights / query_weights.sum(
        dim=(-2, -1), keepdim=True
    ).clamp_min(1e-6)
    query_feat = torch.einsum(
        "tqhw,thwd->tqd", query_weights, tokens
    )
    query_feat = F.normalize(query_feat, dim=-1, eps=1e-6)
    p1_weights = F.interpolate(
        torch.from_numpy(
            p1_masks_96.astype(np.float32)
        )[:, None, None].reshape(-1, 1, 96, 96),
        size=(16, 16),
        mode="area",
    ).reshape(t_count, 16, 16).to(device)
    p1_weights = p1_weights / p1_weights.sum(
        dim=(-2, -1), keepdim=True
    ).clamp_min(1e-6)
    p1_feat = torch.einsum(
        "thw,thwd->td", p1_weights, tokens
    )
    p1_feat = F.normalize(p1_feat, dim=-1, eps=1e-6)
    global_feat = F.normalize(
        tokens.mean(dim=(1, 2)), dim=-1, eps=1e-6
    )
    cos_p1 = F.cosine_similarity(
        query_feat, p1_feat[:, None, :], dim=-1, eps=1e-6
    )
    cos_global = F.cosine_similarity(
        query_feat, global_feat[:, None, :], dim=-1, eps=1e-6
    )
    p1_nonempty = p1_masks_96.reshape(
        t_count, -1
    ).any(axis=1)
    valid = torch.from_numpy(p1_nonempty).to(device)
    if valid.any():
        proto = F.normalize(
            p1_feat[valid].mean(dim=0, keepdim=True),
            dim=-1,
            eps=1e-6,
        )
    else:
        proto = torch.zeros(
            1, 384, device=device, dtype=p1_feat.dtype
        )
    cos_proto_all = F.cosine_similarity(
        query_feat, proto[:, None, :], dim=-1, eps=1e-6
    )
    loo = torch.zeros(
        t_count, 384, device=device, dtype=p1_feat.dtype
    )
    for t in range(t_count):
        keep = valid.clone()
        keep[t] = False
        if keep.any():
            loo[t] = F.normalize(
                p1_feat[keep].mean(dim=0), dim=-1, eps=1e-6
            )
        else:
            loo[t] = p1_feat[t]
    cos_proto_loo = F.cosine_similarity(
        query_feat, loo[:, None, :], dim=-1, eps=1e-6
    )
    pair = torch.einsum(
        "tqd,sqd->tsq", query_feat, query_feat
    )
    if t_count > 1:
        temporal = (
            pair.sum(dim=1)
            - torch.diagonal(
                pair, dim1=0, dim2=1
            ).transpose(0, 1)
        ) / float(t_count - 1)
    else:
        temporal = torch.ones_like(cos_p1)
    top2 = torch.topk(
        cos_proto_all, k=2, dim=1
    )
    query_ids = torch.arange(
        q_count, device=device
    )[None, :]
    best_other = torch.where(
        top2.indices[:, 0:1] == query_ids,
        top2.values[:, 1:2],
        top2.values[:, 0:1],
    ).expand_as(cos_proto_all)
    margin = cos_proto_all - best_other
    features = torch.stack(
        [
            cos_p1,
            cos_proto_loo,
            cos_global,
            temporal,
            margin,
            cos_p1 - cos_global,
        ],
        dim=-1,
    )
    return features.detach().float().cpu().numpy()


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=288)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--skip-dino", action="store_true")
    parser.add_argument(
        "--only-folds", type=int, nargs="*", default=None
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)
    device = torch.device("cuda")

    tasks = json.loads(base.TASKS.read_text())
    meta = json.loads(base.META.read_text())["videos"]
    mask_dict = json.loads(base.MASK_DICT_PATH.read_text())
    p1_lookup = joint.build_p1_lookup()
    action_lookup = joint.build_p1_action_lookup()
    dataset = joint.P1CausalClipDataset(
        tasks, meta, mask_dict, args.resolution, p1_lookup
    )
    selected_folds = (
        None if args.only_folds is None else set(args.only_folds)
    )
    selected = [
        index
        for index, (tid, _) in enumerate(dataset.samples)
        if tid % args.shard_count == args.shard_index
        and (
            selected_folds is None
            or base.video_fold(str(tasks[tid]["video"]))
            in selected_folds
        )
    ]
    runner = ev.build_model_and_runner(
        args.checkpoint, device, load_utility=False
    )
    dino_model = (
        None if args.skip_dino else load_dinov2(device)
    )
    gt_decoder = pilot.make_gt_decoder(mask_dict)
    rows = {
        key: []
        for key in (
            "query_source",
            "query_pool",
            "query_geom",
            "p1_pool",
            "p1_geom",
            "query_iou",
            "p1_iou",
            "query_jf",
            "p1_jf",
            "class_query_jf",
            "dino_features",
            "query_union_jf",
            "query_inter_jf",
            "union_all_query_jf",
            "union_top3_class_jf",
            "union_top3_area_jf",
            "union_top3_overlap_jf",
            "union_top1_class_jf",
            "global_tid",
            "pos",
            "fold",
            "action",
            "gt_present",
        )
    }
    seen = set()
    started = time.monotonic()
    for order, index in enumerate(selected, 1):
        images, target = dataset[index]
        tid, start = dataset.samples[index]
        task = tasks[tid]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        samples = base.nested_tensor_from_videos_list(
            images[None], size_divisibility=32
        ).to(device)
        height, width = samples.tensors.shape[-2:]
        runner.captured.clear()
        outputs = runner.model.infer(
            samples,
            [target["caption"]],
            [{"size": torch.as_tensor([height, width], device=device)}],
        )
        p1_mask = target["p1_masks"].to(device)
        p1_valid = target["p1_valid"].to(device)
        pred_masks = outputs["pred_masks"][0]
        pred_logits = outputs["pred_logits"][0]
        inputs = runner.utility.build_inputs(
            runner.captured["mask_embeds"],
            runner.captured["mask_features"],
            pred_masks,
            pred_logits,
            outputs["pred_boxes"][0],
            p1_mask,
            p1_valid,
        )
        target_mask = target["masks"].to(device)
        pred_resized = F.interpolate(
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
        query_iou = joint.soft_iou(
            torch.sigmoid(pred_resized),
            target_mask[:, None, :, :],
        )
        p1_iou = joint.soft_iou(
            p1_mask[:, None, :, :],
            target_mask[:, None, :, :],
        )[:, 0]
        pred_96 = F.interpolate(
            pred_masks.reshape(
                -1,
                1,
                pred_masks.shape[-2],
                pred_masks.shape[-1],
            ).float(),
            size=(96, 96),
            mode="bilinear",
            align_corners=False,
        ).reshape(
            pred_masks.shape[0],
            pred_masks.shape[1],
            96,
            96,
        )
        query_prob_96 = torch.sigmoid(pred_96).float().cpu().numpy()
        query_masks_96 = query_prob_96 > 0.5
        p1_masks_96 = np.stack(
            [
                p1_lookup[
                    (video, exp_id, int(start + offset))
                ]
                > 0.5
                for offset in range(8)
            ],
            axis=0,
        )
        dino_np = (
            np.zeros(
                (
                    query_prob_96.shape[0],
                    query_prob_96.shape[1],
                    len(DINO_FEATURE_NAMES),
                ),
                dtype=np.float32,
            )
            if dino_model is None
            else dino_query_features(
                images,
                query_prob_96,
                p1_masks_96,
                dino_model,
                device,
            )
        )
        class_prob = (
            pred_logits.reshape(
                pred_masks.shape[0], pred_masks.shape[1], -1
            ).sigmoid().mean(dim=-1)
        )
        ids = [
            str(value)
            for value in meta[video]["expressions"][exp_id].get(
                "anno_id", []
            )
        ]
        cached_inputs = {
            key: value.detach().half().cpu().numpy()
            for key, value in inputs.items()
            if key in {"query_source", "query_pool", "p1_pool"}
        }
        for key in ("query_geom", "p1_geom"):
            cached_inputs[key] = (
                inputs[key].detach().float().cpu().numpy()
            )
        q_iou_np = query_iou.detach().half().cpu().numpy()
        p1_iou_np = p1_iou.detach().half().cpu().numpy()
        class_np = class_prob.detach().cpu().numpy()
        for offset in range(8):
            pos = int(start + offset)
            key = (int(tid), pos)
            if key in seen:
                continue
            seen.add(key)
            gtmask = np.zeros((96, 96), dtype=bool)
            for aid in ids:
                gtmask |= gt_decoder(aid, pos)
            query_jfs = score_masks_fast(
                gtmask, query_masks_96[offset]
            )[2]
            p1_96 = p1_lookup[(video, exp_id, pos)] > 0.5
            p1_jf = float(
                score_masks_fast(gtmask, p1_96[None])[2][0]
            )
            union_jfs = score_masks_fast(
                gtmask,
                query_masks_96[offset] | p1_96[None],
            )[2]
            inter_jfs = score_masks_fast(
                gtmask,
                query_masks_96[offset] & p1_96[None],
            )[2]
            query_masks = query_masks_96[offset]
            top3_class = np.argsort(
                -class_np[offset]
            )[:3]
            query_areas = query_masks.reshape(
                query_masks.shape[0], -1
            ).sum(axis=1)
            top3_area = np.argsort(
                -query_areas
            )[:3]
            inter_p1 = (
                query_masks & p1_96[None]
            ).reshape(query_masks.shape[0], -1).sum(axis=1)
            union_p1 = (
                query_masks | p1_96[None]
            ).reshape(query_masks.shape[0], -1).sum(axis=1)
            overlap_p1 = inter_p1 / np.maximum(
                union_p1, 1
            )
            top3_overlap = np.argsort(
                -overlap_p1
            )[:3]
            aggregate_masks = np.stack(
                [
                    p1_96
                    | query_masks.any(axis=0),
                    p1_96
                    | query_masks[top3_class].any(axis=0),
                    p1_96
                    | query_masks[top3_area].any(axis=0),
                    p1_96
                    | query_masks[top3_overlap].any(axis=0),
                    p1_96
                    | query_masks[int(
                        np.argmax(class_np[offset])
                    )],
                ],
                axis=0,
            )
            aggregate_jfs = score_masks_fast(
                gtmask, aggregate_masks
            )[2]
            rows["query_source"].append(
                cached_inputs["query_source"][offset]
            )
            rows["query_pool"].append(
                cached_inputs["query_pool"][offset]
            )
            rows["query_geom"].append(
                cached_inputs["query_geom"][offset]
            )
            rows["p1_pool"].append(cached_inputs["p1_pool"][offset])
            rows["p1_geom"].append(cached_inputs["p1_geom"][offset])
            rows["query_iou"].append(q_iou_np[offset])
            rows["p1_iou"].append(p1_iou_np[offset])
            rows["query_jf"].append(query_jfs.astype(np.float16))
            rows["p1_jf"].append(np.float16(p1_jf))
            rows["class_query_jf"].append(
                np.float16(query_jfs[int(class_np[offset].argmax())])
            )
            rows["dino_features"].append(
                dino_np[offset].astype(np.float16)
            )
            rows["query_union_jf"].append(
                union_jfs.astype(np.float16)
            )
            rows["query_inter_jf"].append(
                inter_jfs.astype(np.float16)
            )
            for key, value in zip(
                (
                    "union_all_query_jf",
                    "union_top3_class_jf",
                    "union_top3_area_jf",
                    "union_top3_overlap_jf",
                    "union_top1_class_jf",
                ),
                aggregate_jfs,
            ):
                rows[key].append(np.float16(value))
            rows["global_tid"].append(tid)
            rows["pos"].append(pos)
            rows["fold"].append(
                base.video_fold(video)
            )
            rows["action"].append(
                action_lookup[(video, exp_id, pos)]
            )
            rows["gt_present"].append(bool(gtmask.any()))
        if order == 1 or order % 20 == 0 or order == len(selected):
            print(
                json.dumps(
                    {
                        "stage": "cache_shard",
                        "clips_done": order,
                        "clips_total": len(selected),
                        "frames": len(rows["pos"]),
                        "elapsed_s": round(
                            time.monotonic() - started, 1
                        ),
                    }
                ),
                flush=True,
            )
        del outputs, inputs, pred_masks, pred_logits, pred_96

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"cache_{args.shard_index:02d}.npz"
    np.savez(
        output,
        **{
            key: np.asarray(value)
            for key, value in rows.items()
        },
    )
    print(
        json.dumps(
            {
                "stage": "cache_done",
                "rows": len(rows["pos"]),
                "output": str(output),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
