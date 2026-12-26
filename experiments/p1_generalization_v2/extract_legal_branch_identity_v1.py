#!/usr/bin/env python3
"""Extract CMT identity features for legal P1 four-branch hard conflicts."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch


def _mean_tokens(text: torch.Tensor) -> torch.Tensor:
    if text.dim() == 3:
        if text.shape[1] == 1:
            x = text[:, 0]
        elif text.shape[0] == 1:
            x = text[0]
        else:
            x = text.reshape(-1, text.shape[-1])
    elif text.dim() == 2:
        x = text
    else:
        raise RuntimeError(tuple(text.shape))
    valid = x.float().norm(dim=-1) > 1e-8
    return x.float()[valid].mean(dim=0) if valid.any() else x.new_zeros((x.shape[-1],))


def _pool_views(cmt: torch.Tensor, weights: torch.Tensor) -> np.ndarray:
    c_count, t_count = weights.shape[:2]
    cmt_flat = cmt.float().reshape(t_count, cmt.shape[1], 32 * 32)
    w = weights.float().reshape(c_count, t_count, 32 * 32)
    sums = w.sum(dim=-1, keepdim=True)
    pooled = torch.empty((c_count, t_count, cmt.shape[1]), device=cmt.device)
    for t in range(t_count):
        pooled[:, t] = torch.matmul(w[:, t], cmt_flat[t].transpose(0, 1))
    pooled = pooled / sums.clamp_min(1e-8)
    pooled = torch.where(sums > 1e-8, pooled, torch.zeros_like(pooled))
    valid = weights.sum(dim=(2, 3)) > 1e-8
    count = valid.float().sum(1, keepdim=True).clamp_min(1.0)
    mean = (pooled * valid[..., None].float()).sum(1) / count
    var = (((pooled - mean[:, None]) ** 2) * valid[..., None].float()).sum(1) / count
    std = var.clamp_min(0.0).sqrt()
    std = torch.where(valid.sum(1, keepdim=True) >= 2, std, torch.zeros_like(std))
    return torch.cat([mean, std], dim=1).cpu().numpy().astype(np.float16)


def _overlap(n_mask: int, n_feat: int, resized: int, padded: int, device) -> torch.Tensor:
    m = torch.arange(n_mask, dtype=torch.float32, device=device)
    ml, mh = m * resized / n_mask, (m + 1) * resized / n_mask
    f = torch.arange(n_feat, dtype=torch.float32, device=device)
    fl, fh = f * padded / n_feat, (f + 1) * padded / n_feat
    return (
        torch.minimum(mh[None], fh[:, None])
        - torch.maximum(ml[None], fl[:, None])
    ).clamp_min(0) / (padded / n_feat)


def _unpack_branches(feature_path: Path, positions: list[int]) -> np.ndarray:
    with np.load(feature_path, allow_pickle=True) as data:
        packed = data["masks"].astype(np.uint8)[positions]
    return np.unpackbits(packed, axis=-1)[..., :96].astype(bool)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/mnt/data0/qiaomai/Documents"))
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("/mnt/data0/qiaomai/Documents/reports/p3_ctvc_v1/query_local_v1/manifest.json"),
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in {"2", "3"}:
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be 2 or 3")
    os.environ["SAMWISE_ANCHOR_MODE"] = "clip"
    os.environ["SAMWISE_CAUSAL_HSA"] = "0"
    os.environ.setdefault("SAMWISE_TEXT_AGG", "mean")
    os.environ.setdefault("GPT2_BPE_DIR", str(args.root / "assets/gpt2_bpe"))
    os.environ.setdefault("HF_HOME", str(args.root / "cache/hf"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    torch.set_num_threads(3)
    sys.path.insert(0, str(args.root / "reports/p3_ctvc_v1/code"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from export_lgta_cmt_regions import _load_samwise
    from extract_external_identity_features_v1 import _kinematics

    manifest = json.loads(args.manifest.read_text())["groups"]
    mixed = [
        g for g in manifest
        if any(g["positive_mask"]) and not all(g["positive_mask"])
    ]
    # Deterministic rounding across splits.
    if args.limit > 0:
        take = np.linspace(0, len(mixed) - 1, args.limit, dtype=int)
        mixed = [mixed[int(i)] for i in take]
    data_root = args.root / "data/MeViS_v1/train"
    meta = json.loads((data_root / "meta_expressions.json").read_text())["videos"]
    if str(args.root / "code/SAMWISE") not in sys.path:
        sys.path.insert(0, str(args.root / "code/SAMWISE"))
    from datasets.transform_utils import VideoEvalDataset

    model = _load_samwise(args.ckpt, "cuda")
    model.eval()
    captured = {}

    def pre_hook(_module, inputs):
        captured["vis"] = inputs[0].detach()
        captured["text"] = inputs[2].detach()

    hook = model.cmt_adapters[-1].register_forward_pre_hook(pre_hook)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    n = len(mixed)
    traj = np.zeros((n, 1, 4, 1792), dtype=np.float16)
    text = np.zeros((n, 1, 768), dtype=np.float16)
    labels = np.zeros((n, 1, 4), dtype=np.uint8)
    valid = np.ones((n, 4), dtype=np.uint8)
    kin = np.zeros((n, 4, 24), dtype=np.float32)
    best_ious = np.zeros((n, 4), dtype=np.float32)
    quality = np.zeros((n, 4), dtype=np.float32)
    video = []
    split = []
    fold = []
    group_id = []
    started = time.monotonic()
    video_cache = {}
    for index, group in enumerate(mixed):
        video_name = str(group["video"])
        if video_name not in video_cache:
            video_cache[video_name] = VideoEvalDataset(
                str(data_root / "JPEGImages" / video_name),
                meta[video_name]["frames"],
                max_size=1024,
            )
        dataset = video_cache[video_name]
        positions = [int(x) for x in group["positions"]]
        clip = torch.stack([dataset[p][0] for p in positions], dim=0).cuda()
        resized_hw = (int(clip.shape[-2]), int(clip.shape[-1]))
        ay = _overlap(96, 32, resized_hw[0], 1024, torch.device("cuda"))
        ax = _overlap(96, 32, resized_hw[1], 1024, torch.device("cuda"))
        masks = _unpack_branches(Path(group["feature_path"]), positions)  # [T,4,96,96]
        mask_t = torch.from_numpy(masks.astype(np.float32)).cuda()
        weights = torch.einsum("hi,tkij,wj->kthw", ay, mask_t, ax).clamp_min(0.0)
        model.memory_bank = {}
        captured.clear()
        with torch.inference_mode():
            model.compute_backbone_output([clip], [str(group["caption"])])
        traj[index, 0] = _pool_views(captured["vis"].float(), weights)
        text[index, 0] = _mean_tokens(captured["text"]).cpu().numpy().astype(np.float16)
        labels[index, 0] = np.asarray(group["positive_mask"], dtype=np.uint8)
        best_ious[index] = np.asarray(group["best_ious"], dtype=np.float32)
        quality[index] = np.asarray(group["quality_scores"], dtype=np.float32)
        kin[index] = _kinematics(masks.transpose(1, 0, 2, 3))
        video.append(video_name)
        split.append(str(group["split"]))
        fold.append(int(group["fold"]))
        group_id.append(int(group["group_id"]))
        if (index + 1) % 20 == 0 or index + 1 == n:
            print(
                json.dumps(
                    {
                        "stage": "extract_legal",
                        "done": index + 1,
                        "total": n,
                        "elapsed_s": round(time.monotonic() - started, 1),
                    }
                ),
                flush=True,
            )
    hook.remove()
    np.savez_compressed(
        args.out_dir / "features.npz",
        traj=traj,
        text=text,
        labels=labels,
        traj_valid=valid,
        text_valid=np.ones((n, 1), dtype=np.uint8),
        kin=kin,
        best_ious=best_ious,
        quality_scores=quality,
        video=np.asarray(video),
        split=np.asarray(split),
        fold=np.asarray(fold, dtype=np.int16),
        group_id=np.asarray(group_id, dtype=np.int32),
    )
    print(
        json.dumps(
            {
                "groups": n,
                "elapsed_seconds": round(time.monotonic() - started, 2),
                "output": str(args.out_dir / "features.npz"),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
