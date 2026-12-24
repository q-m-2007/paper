#!/usr/bin/env python3
"""Run Qwen instance-marking logits for official MeViS valid."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from common.gpu2 import assert_not_valid_u_or_train, require_gpu2
from common.paths import DATA_ROOT, add_frozen_paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--turn", type=int, choices=(0, 1), required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    assert_not_valid_u_or_train(args.data_root)
    require_gpu2()
    add_frozen_paths()
    import mark as frozen_mark
    from transformers import (
        AutoProcessor,
        Qwen2_5_VLForConditionalGeneration,
    )

    cv2.setNumThreads(1)
    D = args.work_dir
    jobs = json.loads((D / "jobs.json").read_text())
    reps = dict(np.load(D / "reps.npz"))
    features = np.load(D / "features.npz")
    masks = {
        "new": np.split(
            features["masks"],
            np.cumsum(features["meta"][:, 2])[:-1],
        )
    }
    info = json.loads(
        (args.data_root / "meta_expressions.json").read_text()
    )["videos"]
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
    letters = "ABCDEFGH"
    tokens = [
        processor.tokenizer.encode(value, add_special_tokens=False)
        for value in letters
    ]
    if not all(len(value) == 1 for value in tokens):
        raise ValueError("letter tokenization changed")
    token_ids = [value[0] for value in tokens]
    result = np.zeros((len(jobs), 2, 8), dtype=np.float32)
    progress = D / f"partial{args.turn}.npz"
    start = 0
    if args.resume and progress.exists():
        with np.load(progress) as cache:
            start = int(cache["start"])
            result[:start] = cache["result"]
    queue = []
    started = time.monotonic()

    def flush():
        if not queue:
            return
        inp = processor(
            images=[item[0] for item in queue],
            text=[item[1] for item in queue],
            return_tensors="pt",
            padding=True,
        ).to("cuda")
        with torch.inference_mode():
            values = model(
                **inp, use_cache=False
            ).logits[:, -1, token_ids].float().cpu().numpy()
        for (_, _, index, turn, valid), logits in zip(queue, values):
            result[index, turn, valid] = logits[: len(valid)]
        queue.clear()

    for job_index, job in enumerate(jobs):
        if job_index < start:
            continue
        key, index, video, n = (
            job["key"],
            job["i"],
            job["video"],
            job["n"],
        )
        rep = reps[key][index, :n]
        valid = np.flatnonzero((rep >= 0).any(0))
        permutation = np.roll(valid, args.turn)
        current_masks = np.unpackbits(
            masks[key][index][:n], axis=-1
        )
        frames = info[video]["frames"]
        panels = []
        for part in np.array_split(
            np.arange(n)
            if n >= 3
            else np.linspace(0, n - 1, 3).round().astype(int),
            3,
        ):
            local = part[np.argmax((rep[part] >= 0).sum(1))]
            path = (
                args.data_root
                / "JPEGImages"
                / video
                / f"{frames[job['block'] * 8 + local]}.jpg"
            )
            panels.append(
                frozen_mark.panel(
                    cv2.imread(str(path)),
                    current_masks[local],
                    rep[local],
                    permutation,
                )
            )
        image = Image.fromarray(
            cv2.cvtColor(
                np.concatenate(panels, 1), cv2.COLOR_BGR2RGB
            )
        )
        for text_index, text in enumerate(job["texts"]):
            question = (
                "Three chronological views of the same scene, left to "
                "right. Each outlined object keeps its letter across "
                'time. Which marked object is the subject described by '
                f'"{text.strip()}"? Consider motion and who performs '
                "the action. Answer with only one letter from "
                f'{", ".join(letters[: len(permutation)])}.'
            )
            prompt = processor.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": question},
                        ],
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            queue.append(
                (
                    image,
                    prompt,
                    job_index,
                    text_index,
                    permutation,
                )
            )
            if len(queue) == 3:
                flush()
        if (job_index + 1) % 100 == 0:
            flush()
            tmp = progress.with_suffix(".tmp")
            with tmp.open("wb") as handle:
                np.savez(
                    handle,
                    start=job_index + 1,
                    result=result[: job_index + 1],
                )
            tmp.replace(progress)
            print(
                job_index + 1,
                len(jobs),
                round(time.monotonic() - started, 1),
                flush=True,
            )
    flush()
    if not np.isfinite(result).all():
        raise ValueError("non-finite Qwen mark logits")
    np.save(D / f"logits{args.turn}.npy", result)
    print(
        "complete",
        args.turn,
        len(jobs),
        round(time.monotonic() - started, 1),
        flush=True,
    )


if __name__ == "__main__":
    main()

