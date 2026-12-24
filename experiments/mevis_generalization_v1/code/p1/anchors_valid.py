#!/usr/bin/env python3
"""Run Qwen keyframe anchor extraction for official MeViS valid."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common.gpu2 import require_gpu2, assert_not_valid_u_or_train
from common.paths import DATA_ROOT, add_frozen_paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    assert_not_valid_u_or_train(args.data_root)
    require_gpu2()
    add_frozen_paths()
    from ground_p1_multi import HEIGHT, PROMPT, WIDTH, parse_box

    tasks = json.loads((args.work_dir / "tasks.json").read_text())
    meta = json.loads(
        (args.data_root / "meta_expressions.json").read_text()
    )["videos"]
    out = args.work_dir / "anchors"
    out.mkdir(parents=True, exist_ok=True)

    jobs = []
    for task in tasks:
        vid, eid = str(task["video"]), str(task["exp_id"])
        frames = meta[vid]["frames"]
        if meta[vid]["expressions"][eid]["exp"] != task["expression"]:
            raise ValueError(("mismatched expression", vid, eid))
        for start in range(0, len(frames), 8):
            n = min(8, len(frames) - start)
            for t in sorted({start, start + n - 1, start + n // 2}):
                path = out / f"{vid}_{eid}_{t}.json"
                if args.resume and path.exists():
                    continue
                jobs.append((task, t, frames[t], path))

    if args.limit:
        jobs = jobs[: args.limit]
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError((args.shard_index, args.num_shards))
    jobs = [
        job
        for index, job in enumerate(jobs)
        if index % args.num_shards == args.shard_index
    ]

    from transformers import (
        AutoProcessor,
        Qwen2_5_VLForConditionalGeneration,
    )

    name = "Qwen/Qwen2.5-VL-3B-Instruct"
    processor = AutoProcessor.from_pretrained(
        name, local_files_only=True
    )
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        name,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="sdpa",
    ).to("cuda").eval()

    started = time.monotonic()
    valid = 0
    for i in range(0, len(jobs), args.batch):
        batch = jobs[i : i + args.batch]
        images, texts = [], []
        for task, _t, frame, _path in batch:
            path = (
                args.data_root
                / "JPEGImages"
                / str(task["video"])
                / f"{frame}.jpg"
            )
            with Image.open(path) as image:
                images.append(
                    image.convert("RGB").resize((WIDTH, HEIGHT))
                )
            content = [
                {"type": "image"},
                {
                    "type": "text",
                    "text": PROMPT.format(query=task["expression"]),
                },
            ]
            texts.append(
                processor.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        inputs = processor(
            images=images,
            text=texts,
            padding=True,
            return_tensors="pt",
        ).to("cuda")
        with torch.inference_mode():
            result = model.generate(
                **inputs, do_sample=False, max_new_tokens=36
            )
        answers = processor.batch_decode(
            result[:, inputs.input_ids.shape[1] :],
            skip_special_tokens=True,
        )
        for (task, t, frame, path), answer in zip(batch, answers):
            box = parse_box(answer)
            valid += int(box is not None)
            record = {
                "video": str(task["video"]),
                "exp_id": str(task["exp_id"]),
                "expression": str(task["expression"]),
                "t": int(t),
                "frame": str(frame),
                "box": box,
                "answer": answer,
            }
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record))
            tmp.replace(path)
        print(
            i + len(batch),
            len(jobs),
            valid,
            round(time.monotonic() - started, 1),
            flush=True,
        )


if __name__ == "__main__":
    main()

