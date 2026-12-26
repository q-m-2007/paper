#!/usr/bin/env python3
"""Probe the clean Ref-YTVOS ReferDINO checkpoint on train529 K=8 clips."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import types
from pathlib import Path

import numpy as np
import pycocotools.mask as mask_util
import torch
import torchvision.transforms as T
import yaml
from PIL import Image


REFERDINO_ROOT = Path(
    "/mnt/data0/qiaomai/Documents/reports/p3_ctvc_v1/third_party/referdino"
)
SOURCE_ROOT = REFERDINO_ROOT / "source"
VENDOR_ROOT = REFERDINO_ROOT / "vendor"


class AttrDict(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


def _to_attr_dict(value):
    if isinstance(value, dict):
        return AttrDict({key: _to_attr_dict(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_to_attr_dict(item) for item in value]
    return value


def _install_python_only_deform_attn() -> None:
    """Use the repository's exact PyTorch fallback on CUDA."""
    from models.GroundingDINO import ms_deform_attn as mdaf

    def _apply(
        value,
        spatial_shapes,
        level_start_index,
        sampling_locations,
        attention_weights,
        im2col_step,
    ):
        del level_start_index, im2col_step
        return mdaf.multi_scale_deformable_attn_pytorch(
            value,
            spatial_shapes,
            sampling_locations,
            attention_weights,
        )

    mdaf.MultiScaleDeformableAttnFunction.apply = staticmethod(_apply)


def _load_cfg() -> AttrDict:
    with (SOURCE_ROOT / "configs/ytvos_swinb.yaml").open() as handle:
        raw = yaml.safe_load(handle)
    cfg = {key: value["value"] for key, value in raw.items()}
    args = _to_attr_dict(cfg)
    args.dataset_name = "ref_youtube_vos"
    args.binary = True
    args.enable_amp = False
    args.device = "cuda"
    args.GroundingDINO.pretrained_path = str(
        Path("/mnt/data0/qiaomai/Documents/weights/groundingdino_swinb_cogcoor.pth")
    )
    args.GroundingDINO.text_encoder_type = str(REFERDINO_ROOT / "bert-base-uncased")
    return args


def _build_model(args: AttrDict):
    import transformers

    # The local BERT directory intentionally contains only config/tokenizer.
    # GroundingDINO and the final ReferDINO checkpoints both carry all BERT
    # tensors, so construct from config here and overwrite them below.
    original_from_pretrained = transformers.BertModel.from_pretrained

    def _from_pretrained(cls, name_or_path, *model_args, **kwargs):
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
        return original_from_pretrained(name_or_path, *model_args, **kwargs)

    transformers.BertModel.from_pretrained = classmethod(_from_pretrained)
    from models import build_model

    _install_python_only_deform_attn()
    model, _, _ = build_model(args)
    checkpoint = torch.load(
        REFERDINO_ROOT / "ckpt/ryt_swinb.pth",
        map_location="cpu",
        weights_only=False,
    )
    missing, unexpected = model.load_state_dict(
        checkpoint["model_state_dict"], strict=False
    )
    unexpected = [
        key
        for key in unexpected
        if not key.endswith(("total_params", "total_ops"))
    ]
    print(
        json.dumps(
            {
                "stage": "checkpoint_loaded",
                "missing_keys": len(missing),
                "unexpected_keys": len(unexpected),
                "missing_sample": missing[:8],
                "unexpected_sample": unexpected[:8],
            }
        ),
        flush=True,
    )
    model.to(args.device)
    model.eval()
    return model


def _load_clip(data_root: Path, video: str, frames: list[str]) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    transform = T.Compose(
        [
            T.Resize(360),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    images = []
    sizes = []
    for frame in frames:
        path = data_root / "JPEGImages" / video / f"{frame}.jpg"
        image = Image.open(path).convert("RGB")
        sizes.append(image.size)
        images.append(transform(image))
    return torch.stack(images, dim=0).cuda(), sizes


def _decode_gt(
    mask_dict: dict,
    anno_id: str,
    positions: list[int],
    width: int,
    height: int,
) -> np.ndarray:
    entries = mask_dict[anno_id]
    output = np.zeros((len(positions), height, width), dtype=np.uint8)
    for index, position in enumerate(positions):
        entry = entries[int(position)]
        if entry is None:
            continue
        rle = entry.copy()
        rle["counts"] = rle["counts"].encode("utf-8")
        decoded = mask_util.decode(rle)
        if decoded.ndim == 3:
            decoded = decoded[..., 0]
        output[index] = (decoded > 0).astype(np.uint8)
    return output


def _resize_mask(mask: torch.Tensor, height: int, width: int) -> torch.Tensor:
    return torch.nn.functional.interpolate(
        mask[None, None].float(),
        size=(height, width),
        mode="nearest",
    )[0, 0] > 0.5


def _pair_iou(masks: torch.Tensor) -> np.ndarray:
    if masks.shape[0] < 2:
        return np.asarray([np.nan], dtype=np.float32)
    flat = masks.float().reshape(masks.shape[0], -1)
    inter = flat @ flat.T
    area = flat.sum(1)
    union = area[:, None] + area[None, :] - inter
    iou = inter / union.clamp_min(1.0)
    indices = torch.triu_indices(masks.shape[0], masks.shape[0], offset=1)
    return iou[indices[0], indices[1]].cpu().numpy()


def _mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = mask_a.astype(bool).ravel()
    b = mask_b.astype(bool).ravel()
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / max(union, 1))


def _run_once(
    model,
    args: AttrDict,
    clip: torch.Tensor,
    caption: str,
    gt_masks: np.ndarray,
    sizes: list[tuple[int, int]],
    branch_masks: np.ndarray | None = None,
) -> dict:
    from misc import nested_tensor_from_videos_list

    t_count, _, height, width = clip.shape
    samples = nested_tensor_from_videos_list(clip[None], size_divisibility=1)
    target = {"size": torch.as_tensor([height, width], device=clip.device)}
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    with torch.inference_mode():
        outputs = model.infer(samples, [caption], [target])
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    logits = outputs["pred_logits"][0].detach()
    boxes = outputs["pred_boxes"][0].detach()
    mask_logits = outputs["pred_masks"][0].detach()
    print(
        json.dumps(
            {
                "stage": "output_shapes",
                "pred_logits": list(outputs["pred_logits"].shape),
                "pred_boxes": list(outputs["pred_boxes"].shape),
                "pred_masks": list(outputs["pred_masks"].shape),
                "logits_after_b0": list(logits.shape),
            }
        ),
        flush=True,
    )
    scores = logits.sigmoid().mean(dim=0).squeeze(-1)
    k = min(36, int(scores.numel()))
    top_scores, top_idx = torch.topk(scores.reshape(-1), k=k)
    frame_scores = logits.sigmoid().squeeze(-1).mean(dim=0)
    top_count = min(32, k)
    top32_mask = mask_logits[:, top_idx[:top_count]] > 0
    pair_iou = _pair_iou(top32_mask[0])
    top_boxes = boxes[:, top_idx[:top_count]]
    box_side = int(top_boxes.shape[1])
    box_duplicate = float(
        (
            torch.nn.functional.pairwise_distance(
                top_boxes[0, :, None, :].reshape(box_side, 1, 4),
                top_boxes[0, None, :, :].reshape(1, box_side, 4),
            )
            < 1e-5
        )
        .float()
        .mean()
        .cpu()
    )

    gt_per_frame = []
    if gt_masks is not None:
        for index in range(t_count):
            gt = _resize_mask(
                torch.from_numpy(gt_masks[index]), height, width
            ).cpu().numpy()
            pred = mask_logits[index].sigmoid() > 0.5
            if pred.shape[-2:] != gt.shape:
                pred = (
                    torch.nn.functional.interpolate(
                        pred.float()[None],
                        size=gt.shape,
                        mode="nearest",
                    )[0]
                    > 0.5
                ).cpu().numpy()
            ious = np.asarray(
                [_mask_iou(pred[q], gt) for q in top_idx[:k].cpu().tolist()]
            )
            best_index = int(np.argmax(ious))
            top1_mask = pred[:1]
            if isinstance(top1_mask, np.ndarray):
                top1_mask = top1_mask[0]
            else:
                top1_mask = (
                    torch.nn.functional.interpolate(
                        top1_mask.float()[None],
                        size=gt.shape,
                        mode="nearest",
                    )[0, 0]
                    > 0.5
                ).cpu().numpy()
            gt_per_frame.append(
                {
                    "top1_iou": _mask_iou(top1_mask, gt),
                    "returned_oracle_iou": float(ious[best_index]),
                    "best_query_rank": best_index + 1,
                }
            )

    result = {
        "frames": t_count,
        "elapsed_s": round(elapsed, 3),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
        "finite": bool(
            torch.isfinite(logits).all()
            and torch.isfinite(boxes).all()
            and torch.isfinite(mask_logits).all()
        ),
        "logits_shape": list(logits.shape),
        "boxes_shape": list(boxes.shape),
        "masks_shape": list(mask_logits.shape),
        "score_p10_p50_p90": [
            float(x)
            for x in torch.quantile(
                frame_scores.float(),
                torch.tensor([0.1, 0.5, 0.9], device=frame_scores.device),
            ).cpu()
        ],
        "returned_query_count": k,
        "returned_query_scores": [round(float(x), 6) for x in top_scores.cpu()],
        "returned_pair_iou_p10_p50_p90_max": [
            float(x) if np.isfinite(x) else None
            for x in np.quantile(pair_iou, [0.1, 0.5, 0.9, 1.0])
        ],
        "returned_box_duplicate_fraction": box_duplicate,
        "gt_per_frame": gt_per_frame,
    }
    if gt_per_frame:
        result.update(
            {
                "top1_iou_mean": float(
                    statistics.fmean(x["top1_iou"] for x in gt_per_frame)
                ),
                "returned_oracle_iou_mean": float(
                    statistics.fmean(
                        x["returned_oracle_iou"] for x in gt_per_frame
                    )
                ),
                "best_query_rank_median": float(
                    statistics.median(
                        x["best_query_rank"] for x in gt_per_frame
                    )
                ),
            }
        )
    if branch_masks is not None:
        top1_logits = mask_logits[:, top_idx[0], :, :]
        top1_96 = (
            torch.nn.functional.interpolate(
                top1_logits[:, None].float(),
                size=branch_masks.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )[:, 0]
            .sigmoid()
            .cpu()
            .numpy()
            > 0.5
        )
        branch_iou = np.zeros(
            (top1_96.shape[0], branch_masks.shape[1]), dtype=np.float32
        )
        for frame_index in range(top1_96.shape[0]):
            pred_flat = top1_96[frame_index].reshape(1, -1)
            branch_flat = branch_masks[frame_index].reshape(
                branch_masks.shape[1], -1
            )
            intersection = np.logical_and(
                pred_flat, branch_flat
            ).sum(axis=1)
            union = np.logical_or(pred_flat, branch_flat).sum(axis=1)
            branch_iou[frame_index] = intersection / np.maximum(union, 1)
        branch_scores = branch_iou.mean(axis=0)
        result["branch_similarity_mean_iou"] = [
            float(x) for x in branch_scores
        ]
        result["branch_similarity_per_frame"] = branch_iou.tolist()
        result["ref_selected_branch"] = int(np.argmax(branch_scores))
        result["ref_top1_pred_area_mean"] = float(top1_96.mean())

    del outputs, logits, boxes, mask_logits, scores, top32_mask, top_boxes
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path("/mnt/data0/qiaomai/Documents")
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "/mnt/data0/qiaomai/Documents/reports/p3_ctvc_v1/query_local_v1/manifest.json"
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "/mnt/data0/qiaomai/Documents/reports/p1_generalization_v2/results/referdino_external_probe_v1/probe.json"
        ),
    )
    parser.add_argument("--groups", type=int, default=3)
    parser.add_argument("--skip-k2", action="store_true")
    parser.add_argument("--skip-gt", action="store_true")
    parser.add_argument("--mixed-only", action="store_true")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--group-ids-file", type=Path, default=None)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in {"2", "3"}:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES=2 or 3")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    sys.path.insert(0, str(VENDOR_ROOT))
    sys.path.insert(0, str(SOURCE_ROOT))

    manifest = json.loads(args.manifest.read_text())["groups"]
    if args.mixed_only:
        manifest = [
            item
            for item in manifest
            if any(item["positive_mask"]) and not all(item["positive_mask"])
        ]
    if args.group_ids_file is not None:
        selected_ids = {
            int(value)
            for value in json.loads(args.group_ids_file.read_text())
        }
        manifest = [
            item for item in manifest if int(item["group_id"]) in selected_ids
        ]
    selected = manifest if args.groups <= 0 else manifest[: args.groups]
    if args.shard_count > 1:
        selected = selected[args.shard_index :: args.shard_count]
    if not selected:
        raise RuntimeError("No manifest groups selected")
    data_root = args.root / "data/MeViS_v1/train"
    meta = json.loads((data_root / "meta_expressions.json").read_text())["videos"]
    mask_dict = json.loads((data_root / "mask_dict.json").read_text())
    cfg = _load_cfg()
    started = time.monotonic()
    model = _build_model(cfg)
    print(
        json.dumps(
            {
                "stage": "model_ready",
                "elapsed_s": round(time.monotonic() - started, 2),
                "gpu_allocated_gb": round(
                    torch.cuda.memory_allocated() / 1024**3, 3
                ),
            }
        ),
        flush=True,
    )

    records = []
    for group in selected:
        video = str(group["video"])
        frames = meta[video]["frames"]
        selected_frames = [frames[int(pos)] for pos in group["positions"]]
        clip, sizes = _load_clip(data_root, video, selected_frames)
        gt = None
        if not args.skip_gt:
            gt = _decode_gt(
                mask_dict,
                str(group["anno"]),
                [int(pos) for pos in group["positions"]],
                sizes[0][0],
                sizes[0][1],
            )
        with np.load(group["feature_path"], allow_pickle=True) as feature_data:
            packed = feature_data["masks"].astype(np.uint8)[
                [int(pos) for pos in group["positions"]]
            ]
        branch_masks = np.unpackbits(packed, axis=-1)[..., :96].astype(bool)
        record = {
            "group_id": int(group["group_id"]),
            "video": video,
            "caption": str(group["caption"]),
            "p1_best_ious": group["best_ious"],
            "positive_mask": group["positive_mask"],
            "quality_scores": group["quality_scores"],
            "split": group["split"],
            "fold": int(group["fold"]),
        }
        record["k8"] = _run_once(
            model,
            cfg,
            clip,
            str(group["caption"]),
            gt,
            sizes,
            branch_masks=branch_masks,
        )
        positive = np.asarray(group["positive_mask"], dtype=bool)
        quality = np.asarray(group["quality_scores"], dtype=np.float32)
        ref_branch = int(record["k8"]["ref_selected_branch"])
        quality_branch = int(np.argmax(quality))
        record["branch_selection"] = {
            "positive_any": bool(positive.any()),
            "ref_selected_positive": bool(positive[ref_branch]),
            "quality_selected_positive": bool(positive[quality_branch]),
            "ref_selected_branch": ref_branch,
            "quality_selected_branch": quality_branch,
        }
        if not args.skip_k2:
            record["k2"] = _run_once(
                model,
                cfg,
                clip[:2],
                str(group["caption"]),
                gt[:2],
                sizes[:2],
            )
        records.append(record)
        print(
            json.dumps(
                {
                    "stage": "group_done",
                    "group_id": record["group_id"],
                    "video": video,
                    "elapsed_s": record["k8"]["elapsed_s"],
                    "top1_iou_mean": record["k8"].get("top1_iou_mean"),
                    "returned_oracle_iou_mean": record["k8"].get(
                        "returned_oracle_iou_mean"
                    ),
                }
            ),
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    branch_rows = [x["branch_selection"] for x in records]
    summary = {
                "checkpoint": "ckpt/ryt_swinb.pth",
                "checkpoint_training_data": ["COCO", "Ref-YouTube-VOS 2019"],
                "mevis_checkpoint_used": False,
                "mixed_only": bool(args.mixed_only),
                "shard_index": int(args.shard_index),
                "shard_count": int(args.shard_count),
                "skip_gt": bool(args.skip_gt),
                "summary": {
                    "n_groups": len(records),
                    "elapsed_s_mean": float(
                        statistics.fmean(x["k8"]["elapsed_s"] for x in records)
                    ),
                    "peak_gpu_gb_max": max(
                        x["k8"]["peak_gpu_gb"] for x in records
                    ),
                    "ref_branch_top1_positive": float(
                        np.mean([x["ref_selected_positive"] for x in branch_rows])
                    ),
                    "quality_branch_top1_positive": float(
                        np.mean(
                            [x["quality_selected_positive"] for x in branch_rows]
                        )
                    ),
                },
                "groups": records,
            }
    if not args.skip_gt:
        summary["summary"].update(
            {
                "top1_iou_mean": float(
                    statistics.fmean(
                        x["k8"]["top1_iou_mean"] for x in records
                    )
                ),
                "returned_oracle_iou_mean": float(
                    statistics.fmean(
                        x["k8"]["returned_oracle_iou_mean"] for x in records
                    )
                ),
                "top1_iou_median": float(
                    statistics.median(
                        x["k8"]["top1_iou_mean"] for x in records
                    )
                ),
            }
        )
    args.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps({"stage": "complete", "output": str(args.out)}), flush=True)


if __name__ == "__main__":
    main()
