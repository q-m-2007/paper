#!/usr/bin/env python3
"""Cache frozen CLIP ViT-B/32 text tokens and VERB/ADV motion masks."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch


os.environ.setdefault(
    "HF_HOME", "/mnt/data0/qiaomai/Documents/cache/hf"
)
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from transformers import (  # noqa: E402
    CLIPTextModel,
    CLIPTokenizerFast,
)
import spacy  # noqa: E402


TASKS = Path(
    "/mnt/data0/qiaomai/Documents/reports/"
    "p1_rgle_v11/out/d17_baseline/tasks.json"
)
OUTPUT = Path(
    "/mnt/data0/qiaomai/Documents/reports/"
    "upstream_candidate_recovery_v1/text_tokens_clip_v1.npz"
)
MAX_TOKENS = 32


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)
    device = torch.device("cuda")
    tasks = json.loads(TASKS.read_text())
    tokenizer = CLIPTokenizerFast.from_pretrained(
        "openai/clip-vit-base-patch32",
        local_files_only=True,
    )
    model = CLIPTextModel.from_pretrained(
        "openai/clip-vit-base-patch32",
        local_files_only=True,
    ).to(device).eval()
    nlp = spacy.load("en_core_web_sm")
    selected = [
        index
        for index, task in enumerate(tasks)
        if task.get("fold") in {1, 2, 3, 4}
    ]
    captions = [str(tasks[index]["expression"]) for index in selected]
    encoded = tokenizer(
        captions,
        padding="max_length",
        truncation=True,
        max_length=MAX_TOKENS,
        return_tensors="pt",
        return_offsets_mapping=True,
    )
    offsets = encoded.pop("offset_mapping").numpy()
    input_ids = encoded["input_ids"].to(device)
    attention = encoded["attention_mask"].to(device)
    with torch.inference_mode():
        hidden = model(
            input_ids=input_ids,
            attention_mask=attention,
        ).last_hidden_state
    hidden = hidden.detach().cpu().numpy().astype(np.float16)
    attention_np = attention.cpu().numpy().astype(bool)
    motion = np.zeros_like(attention_np, dtype=bool)
    for row_index, caption in enumerate(captions):
        doc = nlp(caption)
        spans = [
            (int(token.idx), int(token.idx + len(token.text)))
            for token in doc
            if token.pos_ in {"VERB", "ADV"}
        ]
        for token_index, (start, end) in enumerate(
            offsets[row_index]
        ):
            if end <= start:
                continue
            for low, high in spans:
                if max(int(start), low) < min(int(end), high):
                    motion[row_index, token_index] = True
                    break
    all_tokens = np.zeros(
        (len(tasks), MAX_TOKENS, hidden.shape[-1]),
        dtype=np.float16,
    )
    all_attention = np.zeros(
        (len(tasks), MAX_TOKENS), dtype=bool
    )
    all_motion = np.zeros(
        (len(tasks), MAX_TOKENS), dtype=bool
    )
    all_tokens[selected] = hidden
    all_attention[selected] = attention_np
    all_motion[selected] = motion
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT,
        tokens=all_tokens,
        attention_mask=all_attention,
        motion_mask=all_motion,
        task_indices=np.asarray(selected, dtype=np.int64),
    )
    print(
        json.dumps(
            {
                "output": str(OUTPUT),
                "tasks": len(selected),
                "shape": list(all_tokens.shape),
                "motion_tokens": int(motion.sum()),
            }
        )
    )


if __name__ == "__main__":
    main()
