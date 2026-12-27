#!/usr/bin/env python3
"""Causal K=8 LoRA fine-tuning smoke/run for clean ReferDINO."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import numpy as np
import torch
from PIL import Image
from pycocotools import mask as coco
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset


DOC = Path("/mnt/data0/qiaomai/Documents")
REPORTS = DOC / "reports"
TASKS = REPORTS / "p1_rgle_v11/out/d17_baseline/tasks.json"
META = DOC / "data/MeViS_v1/train/meta_expressions.json"
MASK_DICT_PATH = DOC / "data/MeViS_v1/train/mask_dict.json"
IMAGE_ROOT = DOC / "data/MeViS_v1/train/JPEGImages"
REFERDINO_ROOT = REPORTS / "p3_ctvc_v1/third_party/referdino"
SOURCE_ROOT = REFERDINO_ROOT / "source"
VENDOR_ROOT = REFERDINO_ROOT / "vendor"
REF_CODE = REPORTS / "p1_generalization_v2/code"

sys.path.insert(0, str(VENDOR_ROOT))
sys.path.insert(0, str(SOURCE_ROOT))
sys.path.insert(0, str(REF_CODE))

import probe_referdino_external_v1 as ref  # noqa: E402
from misc import nested_tensor_from_videos_list  # noqa: E402
from models import build_model  # noqa: E402

sys.path.insert(0, str(SOURCE_ROOT / "datasets"))
import transform_video as TV  # noqa: E402


class Collator:
    def __call__(self, batch):
        samples, targets = list(zip(*batch))
        samples = nested_tensor_from_videos_list(
            samples, size_divisibility=32
        )
        captions = [target.pop("caption") for target in targets]
        return {
            "samples": samples,
            "targets": targets,
            "text_queries": captions,
        }


def video_fold(video: str) -> int:
    return int(
        hashlib.sha1(video.encode("utf-8")).hexdigest()[:8], 16
    ) % 5


def to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_device(item, device) for item in value]
    return value


class CausalClipDataset(Dataset):
    def __init__(
        self,
        tasks: list[dict],
        meta: dict,
        mask_dict: dict,
        resolution: int,
        clip_len: int = 8,
    ):
        self.tasks = tasks
        self.meta = meta
        self.mask_dict = mask_dict
        self.clip_len = clip_len
        self.transform = TV.Compose(
            [
                TV.RandomResize([resolution], max_size=resolution * 2),
                TV.ToTensor(),
                TV.Normalize(
                    [0.485, 0.456, 0.406],
                    [0.229, 0.224, 0.225],
                ),
            ]
        )
        self.samples = []
        for tid, task in enumerate(tasks):
            n = int(task["frames"])
            for start in range(
                0, n - clip_len + 1, clip_len
            ):
                self.samples.append((tid, start))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        tid, start = self.samples[index]
        task = self.tasks[tid]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        video_meta = self.meta[video]
        frames = video_meta["frames"]
        target_ids = [
            str(value)
            for value in video_meta["expressions"][exp_id].get(
                "anno_id", []
            )
        ]
        images = []
        masks = []
        boxes = []
        valid = []
        for pos in range(start, start + self.clip_len):
            image = Image.open(
                IMAGE_ROOT / video / f"{frames[pos]}.jpg"
            ).convert("RGB")
            width, height = image.size
            mask = np.zeros((height, width), dtype=np.uint8)
            for aid in target_ids:
                seq = self.mask_dict.get(str(aid))
                if (
                    isinstance(seq, list)
                    and pos < len(seq)
                    and seq[pos] is not None
                    and float(coco.area(seq[pos])) > 0
                ):
                    mask |= coco.decode(seq[pos]).astype(np.uint8)
            if mask.any():
                ys, xs = np.nonzero(mask)
                box = torch.tensor(
                    [
                        xs.min(),
                        ys.min(),
                        xs.max() + 1,
                        ys.max() + 1,
                    ],
                    dtype=torch.float32,
                )
                valid.append(1)
            else:
                box = torch.zeros(4, dtype=torch.float32)
                valid.append(0)
            images.append(image)
            masks.append(torch.from_numpy(mask.astype(np.float32)))
            boxes.append(box)
        caption = " ".join(str(task["expression"]).lower().split())
        width, height = images[0].size
        target = {
            "frames_idx": torch.arange(
                start, start + self.clip_len, dtype=torch.int64
            ),
            "labels": torch.zeros(self.clip_len, dtype=torch.int64),
            "boxes": torch.stack(boxes),
            "masks": torch.stack(masks),
            "valid": torch.tensor(valid, dtype=torch.int64),
            "caption": caption,
            "orig_size": torch.as_tensor([height, width]),
            "size": torch.as_tensor([height, width]),
        }
        images, target = self.transform(images, target)
        images = torch.stack(images)
        target["valid"] = (
            target["masks"].flatten(1).any(1).to(torch.int64)
        )
        if not target["valid"].any():
            # Training objective needs at least one visible frame. Replace with
            # the first valid sample from this fixed corpus.
            if getattr(self, "allow_empty_clips", False):
                return images, target
            return self.__getitem__((index + 1) % len(self))
        return images, target


class ExternalClipDataset(Dataset):
    def __init__(
        self,
        view_root: Path,
        annotation_root: Path,
        resolution: int,
        clip_len: int = 8,
        split: str = "train",
    ):
        self.view_root = view_root
        self.annotation_root = annotation_root
        self.clip_len = clip_len
        meta = json.loads(
            (view_root / "meta_expressions.json").read_text()
        )["videos"]
        tasks = [
            task
            for task in json.loads(
                (view_root / "tasks.json").read_text()
            )
            if str(task.get("split", "train")) == split
        ]
        self.transform = TV.Compose(
            [
                TV.RandomResize([resolution], max_size=resolution * 2),
                TV.ToTensor(),
                TV.Normalize(
                    [0.485, 0.456, 0.406],
                    [0.229, 0.224, 0.225],
                ),
            ]
        )
        self.samples = []
        self.records = []
        for task in tasks:
            video = str(task["video"])
            exp_id = str(task["exp_id"])
            frames = list(meta[video]["frames"])
            if len(frames) < clip_len:
                continue
            record = {
                "video": video,
                "frames": frames,
                "expression": str(task["expression"]),
                "mask_value": int(task.get("mask_value", -1)),
                "anno_id": str(task.get("anno_id", "")),
            }
            record_index = len(self.records)
            self.records.append(record)
            for start in range(0, len(frames) - clip_len + 1, clip_len):
                self.samples.append((record_index, start))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        record_index, start = self.samples[index]
        record = self.records[record_index]
        video = record["video"]
        frames = record["frames"]
        images = []
        masks = []
        boxes = []
        valid = []
        for pos in range(start, start + self.clip_len):
            frame = frames[pos]
            image = Image.open(
                self.view_root
                / "JPEGImages"
                / video
                / f"{frame}.jpg"
            ).convert("RGB")
            annotation = Image.open(
                self.annotation_root / video / f"{frame}.png"
            )
            raw = np.asarray(annotation)
            mask = raw == record["mask_value"]
            if mask.ndim != 2:
                raise RuntimeError(
                    ("non-indexed mask", video, frame, raw.shape)
                )
            if mask.any():
                ys, xs = np.nonzero(mask)
                box = torch.tensor(
                    [
                        xs.min(),
                        ys.min(),
                        xs.max() + 1,
                        ys.max() + 1,
                    ],
                    dtype=torch.float32,
                )
                valid.append(1)
            else:
                box = torch.zeros(4, dtype=torch.float32)
                valid.append(0)
            images.append(image)
            masks.append(torch.from_numpy(mask.astype(np.float32)))
            boxes.append(box)
        width, height = images[0].size
        target = {
            "frames_idx": torch.arange(
                start, start + self.clip_len, dtype=torch.int64
            ),
            "labels": torch.zeros(self.clip_len, dtype=torch.int64),
            "boxes": torch.stack(boxes),
            "masks": torch.stack(masks),
            "valid": torch.tensor(valid, dtype=torch.int64),
            "caption": record["expression"],
            "orig_size": torch.as_tensor([height, width]),
            "size": torch.as_tensor([height, width]),
        }
        images, target = self.transform(images, target)
        images = torch.stack(images)
        target["valid"] = (
            target["masks"].flatten(1).any(1).to(torch.int64)
        )
        if not target["valid"].any():
            if getattr(self, "allow_empty_clips", False):
                return images, target
            return self.__getitem__((index + 1) % len(self))
        return images, target


@torch.inference_mode()
def evaluate_clips(
    model,
    dataset: CausalClipDataset,
    indices: list[int],
    device: torch.device,
) -> dict:
    model.eval()
    top1_ious = []
    oracle_ious = []
    for index in indices:
        images, target = dataset[index]
        samples = nested_tensor_from_videos_list(
            images[None], size_divisibility=32
        ).to(device)
        height, width = images.shape[-2:]
        output = model.infer(
            samples,
            [target["caption"]],
            [{"size": torch.as_tensor([height, width], device=device)}],
        )
        logits = output["pred_logits"][0].detach()
        scores = logits.sigmoid().mean(0).squeeze(-1)
        top_query = int(scores.argmax())
        masks = (
            torch.nn.functional.interpolate(
                output["pred_masks"][0][:, :, None].flatten(0, 1),
                size=target["masks"].shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            .reshape(
                logits.shape[0],
                logits.shape[1],
                *target["masks"].shape[-2:],
            )
            .sigmoid()
            > 0.5
        ).cpu().numpy()
        gt = target["masks"].numpy() > 0.5
        valid = target["valid"].numpy() > 0
        ious = np.zeros((masks.shape[0], masks.shape[1]), dtype=np.float32)
        for t in np.flatnonzero(valid):
            for q in range(masks.shape[1]):
                inter = int((masks[t, q] & gt[t]).sum())
                union = int((masks[t, q] | gt[t]).sum())
                ious[t, q] = 1.0 if union == 0 else inter / union
        top1_ious.extend(ious[valid, top_query].tolist())
        oracle_ious.extend(ious[valid].max(axis=1).tolist())
        del output
    return {
        "clips": len(indices),
        "frames": len(top1_ious),
        "top1_iou_mean": float(np.mean(top1_ious)),
        "oracle_iou_mean": float(np.mean(oracle_ious)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--held-fold", type=int, default=0)
    parser.add_argument("--resolution", type=int, default=288)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-clips", type=int, default=20)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--hard-clips", action="store_true")
    parser.add_argument(
        "--gap-json-dir",
        type=Path,
        default=REPORTS
        / "upstream_candidate_recovery_v1/shards",
    )
    parser.add_argument(
        "--external-views",
        type=Path,
        nargs="*",
        default=[],
    )
    parser.add_argument(
        "--external-clips-per-domain", type=int, default=600
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)
    device = torch.device("cuda")

    sys.path.insert(0, str(VENDOR_ROOT))
    sys.path.insert(0, str(SOURCE_ROOT))

    cfg = ref._load_cfg()
    cfg.dataset_name = "mevis"
    cfg.binary = True
    cfg.enable_amp = False
    cfg.pretrained_weights = str(
        args.init_checkpoint
        if args.init_checkpoint is not None
        else REFERDINO_ROOT / "ckpt/ryt_swinb.pth"
    )
    cfg.GroundingDINO.pretrained_path = str(
        DOC / "weights/groundingdino_swinb_cogcoor.pth"
    )
    import transformers

    ref._install_python_only_deform_attn()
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
        return original_from_pretrained(
            name_or_path, *model_args, **kwargs
        )

    transformers.BertModel.from_pretrained = classmethod(
        _from_pretrained
    )
    model, criterion, _ = build_model(cfg)
    transformers.BertModel.from_pretrained = original_from_pretrained
    checkpoint = torch.load(
        cfg.pretrained_weights, map_location="cpu", weights_only=False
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
                "stage": "loaded",
                "missing": len(missing),
                "unexpected": len(unexpected),
            }
        ),
        flush=True,
    )
    model.to(device)
    criterion.to(device)
    trainable = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]
    print(
        json.dumps(
            {
                "stage": "trainable",
                "params": sum(p.numel() for p in trainable),
                "tensors": len(trainable),
            }
        ),
        flush=True,
    )

    tasks = json.loads(TASKS.read_text())
    meta = json.loads(META.read_text())["videos"]
    mask_dict = json.loads(MASK_DICT_PATH.read_text())
    train_tasks = [
        task
        for task in tasks
        if video_fold(str(task["video"])) != args.held_fold
    ]
    held_tasks = [
        task
        for task in tasks
        if video_fold(str(task["video"])) == args.held_fold
    ]
    train_set = CausalClipDataset(
        train_tasks, meta, mask_dict, args.resolution
    )
    held_set = CausalClipDataset(
        held_tasks, meta, mask_dict, args.resolution
    )
    if args.smoke:
        train_set.samples = train_set.samples[:1]
        held_set.samples = held_set.samples[:1]
    elif args.hard_clips:
        gaps = set()
        for path in sorted(args.gap_json_dir.glob("shard_*.json")):
            for row in json.loads(path.read_text())["rows"]:
                gaps.add((int(row["tid"]), int(row["pos"])))
        # train_tasks preserves the original task order as a subsequence; map
        # by (video, exp_id) to avoid index ambiguity.
        task_keys = [
            (str(task["video"]), str(task["exp_id"]))
            for task in tasks
        ]
        key_to_original_tid = {
            key: tid for tid, key in enumerate(task_keys)
        }
        hard = []
        regular = []
        for sample in train_set.samples:
            local_tid, start = sample
            task = train_tasks[local_tid]
            original_tid = key_to_original_tid[
                (str(task["video"]), str(task["exp_id"]))
            ]
            is_hard = any(
                (original_tid, pos) in gaps
                for pos in range(start, start + 8)
            )
            (hard if is_hard else regular).append(sample)
        random.Random(20261227).shuffle(regular)
        train_set.samples = hard + regular[: len(hard)]
    components = [train_set]
    external_counts = {}
    for view in args.external_views:
        view = view.resolve()
        if "davis" in view.name:
            annotation_root = DOC / "data/ref-davis/train/Annotations"
        elif "ytvos" in view.name:
            annotation_root = (
                DOC / "data/youtube-vos-2019/train/Annotations"
            )
        else:
            raise RuntimeError(("unknown external view", view))
        external = ExternalClipDataset(
            view,
            annotation_root,
            resolution=args.resolution,
            split="train",
        )
        count = min(args.external_clips_per_domain, len(external))
        indices = np.linspace(
            0, len(external) - 1, count, dtype=int
        ).tolist()
        components.append(Subset(external, indices))
        external_counts[view.name] = {
            "available": len(external),
            "selected": len(indices),
        }
    if len(components) > 1:
        train_set = ConcatDataset(components)
    print(
        json.dumps(
            {
                "stage": "datasets",
                "train_clips": len(train_set),
                "held_clips": len(held_set),
                "res": args.resolution,
                "external": external_counts,
            }
        ),
        flush=True,
    )
    loader = DataLoader(
        train_set,
        batch_size=1,
        shuffle=not args.smoke,
        num_workers=0,
        collate_fn=Collator(),
    )
    optimizer = torch.optim.AdamW(
        trainable, lr=args.lr, weight_decay=0.01
    )
    steps = 1 if args.smoke else args.steps
    eval_indices = list(
        range(min(args.eval_clips, len(held_set)))
    )
    history = []
    if not args.smoke and args.eval_every > 0:
        history.append(
            {
                "step": 0,
                **evaluate_clips(
                    model, held_set, eval_indices, device
                ),
            }
        )
        print(json.dumps({"stage": "eval", **history[-1]}), flush=True)

    iterator = iter(loader)
    model.train()
    criterion.train()
    optimizer.zero_grad(set_to_none=True)
    started = time.monotonic()
    loss_parts = {}
    for step in range(1, steps + 1):
        loss_total = 0.0
        for _ in range(1 if args.smoke else args.grad_accum):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            samples = batch["samples"].to(device)
            targets = to_device(batch["targets"], device)
            captions = batch["text_queries"]
            outputs = model(samples, captions, targets)
            loss_dict = criterion(outputs, targets)
            weights = criterion.weight_dict
            loss = sum(
                loss_dict[key] * weights[key]
                for key in loss_dict
                if key in weights
            )
            if not torch.isfinite(loss):
                raise RuntimeError(
                    ("nonfinite loss", step, float(loss))
                )
            (loss / (1 if args.smoke else args.grad_accum)).backward()
            loss_total += float(loss.detach())
        if args.smoke:
            loss_parts = {
                key: float(value.detach())
                for key, value in loss_dict.items()
                if key in weights
            }
        else:
            loss_parts = {}
        torch.nn.utils.clip_grad_norm_(trainable, 0.1)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step == 1 or step % 10 == 0 or step == steps:
            record = {
                "stage": "train",
                "step": step,
                "loss": loss_total
                / (1 if args.smoke else args.grad_accum),
                "elapsed_s": time.monotonic() - started,
                "gpu_gb": torch.cuda.max_memory_allocated() / 1024**3,
            }
            print(json.dumps(record), flush=True)
        if args.smoke:
            break
        if args.eval_every > 0 and step % args.eval_every == 0:
            metric = evaluate_clips(
                model, held_set, eval_indices, device
            )
            history.append({"step": step, **metric})
            print(
                json.dumps(
                    {"stage": "eval", "step": step, **metric}
                ),
                flush=True,
            )
            model.train()
            criterion.train()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": steps,
            "held_fold": args.held_fold,
            "resolution": args.resolution,
            "model_state_dict": model.state_dict(),
        },
        args.output,
    )
    report = {
        "smoke": bool(args.smoke),
        "steps": steps,
        "held_fold": args.held_fold,
        "resolution": args.resolution,
        "train_clips": len(train_set),
        "held_clips": len(held_set),
        "trainable_params": sum(p.numel() for p in trainable),
        "history": history,
        "loss_parts": loss_parts,
        "checkpoint": str(args.output),
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
