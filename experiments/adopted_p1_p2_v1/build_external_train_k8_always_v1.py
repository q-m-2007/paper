#!/usr/bin/env python3
"""Generate frozen SAMWISE K8-always 96x96 masks for DAVIS/YTVOS train views."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SAMWISE_DUMP_OBJSCORE", "1")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import requests
import torch
import torch.nn.functional as F

requests.head = lambda *_a, **_k: (_ for _ in ()).throw(
    RuntimeError("offline cache")
)

DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
P2_ROOT = DOC_ROOT / "reports/p2_identity_metric_v1"
SAMWISE = DOC_ROOT / "code/SAMWISE"
VIEW_ROOT = DOC_ROOT / "reports/p1_candidate_selector_v1/external_train_views_v1"
os.environ.setdefault("HF_HOME", str(DOC_ROOT / "cache/hf"))
os.environ.setdefault("TORCH_HOME", str(DOC_ROOT / "cache/torch"))
os.environ.setdefault(
    "PYTORCH_FAIRSEQ_CACHE", str(DOC_ROOT / "cache/fairseq_offline")
)
for path in (SAMWISE, P2_ROOT, P2_ROOT / "code"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from datasets.transform_utils import VideoEvalDataset  # noqa: E402
from models.samwise import pop_objscore  # noqa: E402
from pilot_k8_always_vs_p1_v1 import _load_model  # noqa: E402


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("davis", "ytvos", "both"), default="both")
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument(
        "--weights", type=Path, default=DOC_ROOT / "weights/samwise_ytvos.pth"
    )
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-size", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("bad shard")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.set_num_threads(3)
    torch.cuda.set_device(0)

    names = ("davis", "ytvos") if args.dataset == "both" else (args.dataset,)
    contexts = []
    for name in names:
        view = VIEW_ROOT / f"{name}_train_view"
        tasks = json.loads((view / "tasks.json").read_text())
        meta = json.loads((view / "meta_expressions.json").read_text())["videos"]
        for ti, task in enumerate(tasks):
            if str(task.get("split", "train")) != "train":
                continue
            contexts.append(
                {
                    "dataset": name,
                    "task_idx": ti,
                    "task": task,
                    "meta": meta,
                    "jpeg": view / "JPEGImages",
                    "out_dir": args.out_root / name / "task_masks",
                }
            )
    if args.limit:
        contexts = contexts[: args.limit]
    contexts = [
        c
        for c in contexts
        if c["task_idx"] % args.num_shards == args.shard_index
    ]
    pending = [
        c
        for c in contexts
        if not (
            c["out_dir"] / f"{c['task_idx']:04d}.npz"
        ).exists()
    ]
    print(
        f"[external-k8] dataset={args.dataset} shard={args.shard_index}/{args.num_shards} "
        f"tasks={len(contexts)} pending={len(pending)}",
        flush=True,
    )
    if not pending:
        return
    with torch.serialization.safe_globals([argparse.Namespace]):
        model, _ = _load_model(args.weights)
    started = time.monotonic()
    for ordinal, ctx in enumerate(pending, start=1):
        task = ctx["task"]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        n_frames = int(task["frames"])
        frames = list(ctx["meta"][video]["frames"][:n_frames])
        if len(frames) != n_frames:
            raise RuntimeError(
                ("frame count mismatch", ctx["dataset"], video, len(frames), n_frames)
            )
        dataset = VideoEvalDataset(
            str(ctx["jpeg"] / video),
            frames,
            max_size=args.max_size,
        )
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=args.batch_size,
            num_workers=0,
            shuffle=False,
        )
        masks96 = [None] * n_frames
        qualities = np.zeros(n_frames, dtype=np.float32)
        objects = np.zeros(n_frames, dtype=np.float32)
        for imgs, fid in loader:
            fid_list = [int(x) for x in fid.tolist()]
            imgs = imgs.cuda()
            size = torch.as_tensor(
                [int(imgs.shape[-2]), int(imgs.shape[-1])],
                device=imgs.device,
            )
            target = {
                "size": size,
                "frame_ids": fid_list,
                "vid": video,
                "eid": exp_id,
            }
            out = model([imgs], [str(task["expression"])], [target])
            masks = out["pred_masks"]
            if masks.dim() == 4:
                masks = masks.squeeze(1)
            small = (
                F.interpolate(
                    masks.float()[:, None],
                    size=(96, 96),
                    mode="bilinear",
                    align_corners=False,
                )[:, 0]
                .sigmoid()
                .cpu()
                .numpy()
                > 0.5
            )
            quality = out.get("conf", None)
            if quality is None:
                quality = torch.zeros(len(fid_list), device=imgs.device)
            quality = (
                quality.detach()
                .float()
                .reshape(len(fid_list), -1)
                .mean(1)
                .cpu()
                .numpy()
            )
            obj = pop_objscore()
            for local, frame_id in enumerate(fid_list):
                masks96[frame_id] = small[local]
                qualities[frame_id] = float(quality[local])
                objects[frame_id] = float(
                    obj[local] if local < len(obj) else 0.0
                )
        if any(m is None for m in masks96):
            raise RuntimeError(("missing frames", ctx["dataset"], video))
        arr = np.stack(masks96, axis=0)
        ctx["out_dir"].mkdir(parents=True, exist_ok=True)
        tmp = ctx["out_dir"] / f"{ctx['task_idx']:04d}.tmp.npz"
        np.savez_compressed(
            tmp,
            always_masks=np.packbits(arr, axis=-1).reshape(n_frames, 96, 12),
            always_quality=qualities,
            always_object_score=objects,
            frame_pos=np.arange(n_frames, dtype=np.int16),
        )
        tmp.replace(ctx["out_dir"] / f"{ctx['task_idx']:04d}.npz")
        print(
            f"[external-k8] {ordinal}/{len(pending)} "
            f"dataset={ctx['dataset']} task={ctx['task_idx']} "
            f"frames={n_frames} elapsed={time.monotonic()-started:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
