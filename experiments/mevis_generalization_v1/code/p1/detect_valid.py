#!/usr/bin/env python3
"""Run Grounding DINO proposal extraction for official MeViS valid."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common.gpu2 import assert_not_valid_u_or_train, require_gpu2
from common.paths import DATA_ROOT, P1_D16_ROOT, add_frozen_paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--detector", type=Path, default=P1_D16_ROOT / "detector"
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    assert_not_valid_u_or_train(args.data_root)
    require_gpu2()
    add_frozen_paths()
    from transformers import (
        AutoModelForZeroShotObjectDetection,
        AutoProcessor,
    )

    tasks = json.loads(args.tasks.read_text())[
        : args.limit or None
    ]
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError((args.shard_index, args.num_shards))
    tasks = [
        (i, task)
        for i, task in enumerate(tasks)
        if i % args.num_shards == args.shard_index
    ]
    meta = json.loads(
        (args.data_root / "meta_expressions.json").read_text()
    )["videos"]
    args.out.mkdir(parents=True, exist_ok=True)

    device = "cuda"
    processor = AutoProcessor.from_pretrained(
        args.detector, local_files_only=True
    )
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        args.detector,
        local_files_only=True,
        disable_custom_kernels=True,
    ).to(device).eval()

    @torch.inference_mode()
    def forward(images, caption):
        batch = processor(
            images=images,
            text=[caption] * len(images),
            return_tensors="pt",
        ).to(device)
        out = model(**batch)
        scores, idx = out.logits.sigmoid().amax(-1).topk(5)
        boxes = out.pred_boxes.gather(
            1, idx[..., None].expand(-1, -1, 4)
        )
        rows = torch.cat([boxes, scores[..., None]], -1).cpu().tolist()
        return [[b for b in row if b[4] > 0.15] for row in rows]

    def image(video, frame):
        path = (
            args.data_root / "JPEGImages" / video / f"{frame}.jpg"
        )
        with Image.open(path) as im:
            return im.convert("RGB")

    cache = {}
    started = time.monotonic()
    for count, (original_index, task) in enumerate(tasks, start=1):
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        dest = args.out / f"{video}_{exp_id}.json"
        caption = (
            str(task["target_prompt"]).strip().lower().rstrip(".") + "."
        )
        trusted = (
            task["target_source"] == "parsed_target"
            and bool(task["parser_ok"])
        )
        frames = meta[video]["frames"]
        key = (video, caption, trusted)
        if args.resume and dest.exists():
            continue
        if key not in cache:
            rows = []
            if trusted:
                for a in range(0, len(frames), 4):
                    rows.extend(
                        forward(
                            [
                                image(video, frame)
                                for frame in frames[a : a + 4]
                            ],
                            caption,
                        )
                    )
            else:
                rows = [[] for _ in frames]
            cache[key] = rows
        payload = {
            "video": video,
            "exp_id": exp_id,
            "prompt": caption,
            "trusted": trusted,
            "frames": frames,
            "boxes": cache[key],
        }
        if len(payload["boxes"]) != len(frames):
            raise ValueError(
                ("detector frame mismatch", video, exp_id)
            )
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, allow_nan=False))
        tmp.replace(dest)
        if count % 20 == 0 or count == len(tasks):
            print(
                count,
                len(tasks),
                original_index,
                video,
                exp_id,
                round(time.monotonic() - started, 1),
                flush=True,
            )


if __name__ == "__main__":
    main()

