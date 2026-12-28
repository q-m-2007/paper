#!/usr/bin/env python3
"""Fill fold0 text tokens while preserving the frozen 409-task cache."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch


os.environ.setdefault("HF_HOME", "/mnt/data0/qiaomai/Documents/cache/hf")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from transformers import AutoModel, AutoTokenizer  # noqa: E402
import spacy  # noqa: E402


ROOT = Path("/mnt/data0/qiaomai/Documents/reports/upstream_candidate_recovery_v1")
SRC = ROOT / "text_tokens_roberta_v1.npz"
TASKS = Path(
    "/mnt/data0/qiaomai/Documents/reports/"
    "p1_rgle_v11/out/d17_baseline/tasks.json"
)
OUT = ROOT / "text_tokens_roberta_full529_v1.npz"
MAX_TOKENS = 32


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)
    device = torch.device("cuda")
    with np.load(SRC, allow_pickle=False) as src:
        tokens = src["tokens"].copy()
        attention = src["attention_mask"].copy()
        motion = src["motion_mask"].copy()
    tasks = json.loads(TASKS.read_text())
    existing = set(
        int(index) for index in np.unique(
            np.flatnonzero(attention.any(axis=1))
        )
    )
    missing = [
        index for index, task in enumerate(tasks)
        if index not in existing
    ]
    if not missing:
        np.savez_compressed(
            OUT,
            tokens=tokens,
            attention_mask=attention,
            motion_mask=motion,
            task_indices=np.arange(len(tasks), dtype=np.int64),
        )
        return

    tokenizer = AutoTokenizer.from_pretrained(
        "roberta-base", local_files_only=True
    )
    model = AutoModel.from_pretrained(
        "roberta-base", local_files_only=True
    ).to(device).eval()
    nlp = spacy.load("en_core_web_sm")
    captions = [str(tasks[index]["expression"]) for index in missing]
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
    attn = encoded["attention_mask"].to(device)
    with torch.inference_mode():
        hidden = model(
            input_ids=input_ids, attention_mask=attn
        ).last_hidden_state
    hidden_np = hidden.cpu().numpy().astype(np.float16)
    attn_np = attn.cpu().numpy().astype(bool)
    motion_np = np.zeros_like(attn_np, dtype=bool)
    for row_index, caption in enumerate(captions):
        doc = nlp(caption)
        spans = [
            (int(token.idx), int(token.idx + len(token.text)))
            for token in doc
            if token.pos_ in {"VERB", "ADV"}
        ]
        for token_index, (start, end) in enumerate(offsets[row_index]):
            if end <= start:
                continue
            for low, high in spans:
                if max(int(start), low) < min(int(end), high):
                    motion_np[row_index, token_index] = True
                    break
    tokens[missing] = hidden_np
    attention[missing] = attn_np
    motion[missing] = motion_np
    np.savez_compressed(
        OUT,
        tokens=tokens,
        attention_mask=attention,
        motion_mask=motion,
        task_indices=np.arange(len(tasks), dtype=np.int64),
    )
    print(
        json.dumps(
            {
                "out": str(OUT),
                "tasks": len(tasks),
                "filled": len(missing),
            }
        )
    )


if __name__ == "__main__":
    main()
