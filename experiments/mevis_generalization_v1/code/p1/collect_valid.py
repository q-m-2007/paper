#!/usr/bin/env python3
"""Run SAMWISE K8 four-branch collection for official MeViS valid."""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common.gpu2 import assert_not_valid_u_or_train, require_gpu2
from common.paths import DATA_ROOT, WEIGHTS, add_frozen_paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--boxes", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, default=WEIGHTS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    assert_not_valid_u_or_train(args.data_root)
    require_gpu2()
    add_frozen_paths()
    import collect as frozen_collect
    from collect_p1_lite_v2 import PatchMatcher, load_model
    from datasets.transform_utils import VideoEvalDataset

    cv2 = __import__("cv2")
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    torch.manual_seed(0)
    args.out.mkdir(parents=True, exist_ok=True)

    tasks = json.loads(args.tasks.read_text())[
        : args.limit or None
    ]
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError((args.shard_index, args.num_shards))
    selected_indices = [
        i
        for i in range(len(tasks))
        if i % args.num_shards == args.shard_index
    ]
    meta = json.loads(
        (args.data_root / "meta_expressions.json").read_text()
    )["videos"]

    with torch.serialization.safe_globals([argparse.Namespace]):
        model = load_model(args.ckpt, "cuda")
    matcher = PatchMatcher("cuda")
    started = time.monotonic()
    previous_video = None

    with ThreadPoolExecutor(max_workers=3) as pool:
        for order_idx, task_index in enumerate(selected_indices):
            task = tasks[task_index]
            video = str(task["video"])
            exp_id = str(task["exp_id"])
            dest = args.out / f"{video}_{exp_id}.npz"
            if args.resume and dest.exists():
                continue
            source = args.boxes / f"{video}_{exp_id}.json"
            if not source.exists():
                raise FileNotFoundError(source)
            frames = meta[video]["frames"]
            item = meta[video]["expressions"][exp_id]
            if item["exp"] != task["expression"]:
                raise ValueError(("task mismatch", video, exp_id))
            boxes = frozen_collect.check_boxes(
                json.loads(source.read_text()), task, frames
            )

            if video != previous_video:
                image_dir = args.data_root / "JPEGImages" / video
                dataset = VideoEvalDataset(
                    str(image_dir), frames, max_size=1024
                )
                shape = dataset.origin_h, dataset.origin_w
                loader = torch.utils.data.DataLoader(
                    dataset, batch_size=frozen_collect.K, num_workers=2
                )
                clips = [x for x, _ in loader]
                patches = []
                for start in range(0, len(frames), frozen_collect.K):
                    images = [
                        Image.open(
                            image_dir / f"{frame}.jpg"
                        ).convert("RGB")
                        for frame in frames[
                            start : start + frozen_collect.K
                        ]
                    ]
                    patches.append(matcher.patches(images))
                previous_video = video

            similarities = matcher.match(torch.cat(patches), task)
            evidence, futures, timing = [], [], []
            for clip_index, clip in enumerate(clips):
                start = clip_index * frozen_collect.K
                logits, window, costs = frozen_collect.decode_window(
                    model,
                    clip.cuda(),
                    task,
                    start,
                    boxes[start : start + frozen_collect.K],
                    similarities[start : start + frozen_collect.K],
                )
                predictions = frozen_collect.resize_masks(logits, shape)
                if len(futures) >= 4:
                    futures[-4].result()
                futures.append(
                    pool.submit(
                        frozen_collect.score_window,
                        predictions,
                        None,
                        None,
                        start,
                        window["boxes"],
                    )
                )
                evidence.append(window)
                timing.append(costs)
                del logits
            frozen_collect.save(
                dest, evidence, futures, timing, len(frames)
            )
            print(
                order_idx + 1,
                len(selected_indices),
                task_index,
                video,
                exp_id,
                len(frames),
                round(time.monotonic() - started, 1),
                flush=True,
            )


if __name__ == "__main__":
    main()

