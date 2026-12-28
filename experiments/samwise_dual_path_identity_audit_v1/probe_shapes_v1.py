#!/usr/bin/env python3
"""One-pair shape probe for SAMWISE memory/no-memory decoder outputs."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("SAMWISE_ANCHOR_MODE", "clip")
os.environ.setdefault("SAMWISE_CAUSAL_HSA", "0")
os.environ.setdefault("SAMWISE_TEXT_AGG", "mean")
os.environ.setdefault("SAMWISE_TEXT_TOKENS", "1")
os.environ.setdefault("SAMWISE_TEXT_SKIP_CLS", "0")
os.environ.setdefault("SAMWISE_TEXT_POOL", "0")
os.environ.setdefault("HF_HOME", str(Path("/mnt/data0/qiaomai/Documents/cache/hf")))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault(
    "GPT2_BPE_DIR",
    str(Path("/mnt/data0/qiaomai/Documents/assets/gpt2_bpe")),
)

import torch


ROOT = Path("/mnt/data0/qiaomai/Documents")
REPORTS = ROOT / "reports/upstream_candidate_recovery_v1"
EXP = REPORTS / "samwise_multisem_prompt_v1"
sys.path.insert(0, str(EXP))

import run_m0_multisem_prompt_probe_v1 as m0  # noqa: E402


def main() -> None:
    os.chdir(str(ROOT / "code/SAMWISE"))
    sys.path.insert(0, str(ROOT / "code/SAMWISE"))
    from datasets.transform_utils import VideoEvalDataset

    manifest = json.loads(
        (REPORTS / "text_counterfactual_pair_mvp_v1/pair_manifest.json").read_text()
    )
    pair = manifest["pairs"][0]
    meta = json.loads(m0.META.read_text())["videos"]
    video = str(pair["video"])
    info = meta[video]
    clip = pair["clip"]
    start, end = int(clip["start"]), int(clip["end"])
    dataset = VideoEvalDataset(
        str(m0.DATA_ROOT / "JPEGImages" / video),
        info["frames"],
        max_size=1024,
    )
    images = torch.stack(
        [dataset[pos][0] for pos in range(start, end)]
    ).cuda()
    target = {
        "vid": video,
        "eid": str(pair["primary"]["exp_id"]),
        "frame_ids": list(range(start, end)),
        "size": torch.as_tensor(images.shape[-2:], device=images.device),
    }
    model = m0.load_samwise(m0.DEFAULT_CKPT, "cuda")
    model.use_cme_head = False
    captured = []
    original_w = model.compute_decoder_out_w_mem
    original_n = model.compute_decoder_out_no_mem

    def wrapper(backbone_out, idx, memory_idx, memory_bank, motion=None):
        mem = original_w(
            backbone_out, idx, memory_idx, memory_bank, motion=motion
        )
        no_mem = original_n(backbone_out, idx, motion=motion)
        captured.append(
            {
                "idx": int(idx),
                "memory_idx": int(memory_idx),
                "mem": {
                    k: (
                        None
                        if getattr(mem, k) is None
                        else tuple(getattr(mem, k).shape)
                    )
                    for k in (
                        "ious",
                        "low_res_masks",
                        "high_res_masks",
                        "obj_ptr",
                        "early_obj_ptr",
                        "object_score_logits",
                        "pix_feat_with_mem",
                        "masks",
                    )
                },
                "nomem": {
                    k: (
                        None
                        if getattr(no_mem, k) is None
                        else tuple(getattr(no_mem, k).shape)
                    )
                    for k in (
                        "ious",
                        "low_res_masks",
                        "high_res_masks",
                        "obj_ptr",
                        "early_obj_ptr",
                        "object_score_logits",
                        "pix_feat_with_mem",
                        "masks",
                    )
                },
            }
        )
        return mem

    model.compute_decoder_out_w_mem = wrapper
    m0.reset_state(model)
    with torch.inference_mode():
        output = model(
            [images],
            [str(pair["primary"]["expression"])],
            [target],
        )
    print(
        json.dumps(
            {
                "pair": pair["pair_id"],
                "clip": [start, end],
                "captured": captured,
                "output_shapes": {
                    k: (
                        None
                        if not torch.is_tensor(v)
                        else tuple(v.shape)
                    )
                    for k, v in output.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
