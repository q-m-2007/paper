#!/usr/bin/env python3
"""Extract frozen SAMWISE-CMT candidate-trajectory identity features."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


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
        raise RuntimeError(f"unexpected text tensor shape: {tuple(text.shape)}")
    valid = x.float().norm(dim=-1) > 1e-8
    if not valid.any():
        return x.new_zeros((x.shape[-1],))
    return x.float()[valid].mean(dim=0)


def _pool_views(
    cmt: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """cmt [T,896,32,32], weights [C,T,32,32] -> [C,1792]."""
    c_count, t_count = weights.shape[:2]
    cmt_flat = cmt.float().reshape(t_count, cmt.shape[1], 32 * 32)
    flat_weights = weights.float().reshape(c_count, t_count, 32 * 32)
    sums = flat_weights.sum(dim=-1, keepdim=True)
    pooled = torch.empty(
        (c_count, t_count, cmt.shape[1]),
        dtype=torch.float32,
        device=cmt.device,
    )
    for t in range(t_count):
        pooled[:, t] = torch.matmul(
            flat_weights[:, t], cmt_flat[t].transpose(0, 1)
        )
    pooled = pooled / sums.clamp_min(1e-8)
    pooled = torch.where(sums > 1e-8, pooled, torch.zeros_like(pooled))
    valid = weights.sum(dim=(2, 3)) > 1e-8  # [C,T]
    count = valid.float().sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (pooled * valid[..., None].float()).sum(dim=1) / count
    var = (
        ((pooled - mean[:, None]) ** 2) * valid[..., None].float()
    ).sum(dim=1) / count
    std = var.clamp_min(0.0).sqrt()
    std = torch.where(valid.sum(dim=1, keepdim=True) >= 2, std, torch.zeros_like(std))
    return torch.cat([mean, std], dim=1).cpu().numpy().astype(np.float16)


def _kinematics(mask_t: np.ndarray) -> np.ndarray:
    """Compute compact causal motion/geometry descriptors.

    mask_t: [C,T,96,96] bool. The descriptor is independent of text and uses
    only within-window history.
    """
    c_count, t_count, h, w = mask_t.shape
    yy, xx = np.mgrid[0:h, 0:w]
    xx = (xx + 0.5) / w * 2.0 - 1.0
    yy = (yy + 0.5) / h * 2.0 - 1.0
    out = np.zeros((c_count, 24), dtype=np.float32)
    for c in range(c_count):
        masks = mask_t[c].astype(bool)
        areas = masks.mean(axis=(1, 2)).astype(np.float32)
        present = areas > 1e-8
        if not present.any():
            continue
        cx = np.zeros(t_count, np.float32)
        cy = np.zeros(t_count, np.float32)
        bw = np.zeros(t_count, np.float32)
        bh = np.zeros(t_count, np.float32)
        fill = np.zeros(t_count, np.float32)
        border = np.zeros(t_count, np.float32)
        for t in np.flatnonzero(present):
            ys, xs = np.nonzero(masks[t])
            cx[t] = xx[ys, xs].mean()
            cy[t] = yy[ys, xs].mean()
            bw[t] = (xs.max() - xs.min() + 1) / w
            bh[t] = (ys.max() - ys.min() + 1) / h
            fill[t] = areas[t] / max(bw[t] * bh[t], 1e-8)
            region = masks[t]
            border[t] = (
                region[0].any()
                or region[-1].any()
                or region[:, 0].any()
                or region[:, -1].any()
            )
        ious = []
        for t in range(1, t_count):
            if present[t - 1] and present[t]:
                inter = np.logical_and(masks[t - 1], masks[t]).sum()
                union = np.logical_or(masks[t - 1], masks[t]).sum()
                ious.append(float(inter) / max(float(union), 1.0))
        idx = np.flatnonzero(present)
        x = cx[idx]
        y = cy[idx]
        dt = np.diff(idx).astype(np.float32) if len(idx) > 1 else np.zeros(0, np.float32)
        if len(idx) > 1:
            vx = np.diff(x) / np.maximum(dt, 1.0)
            vy = np.diff(y) / np.maximum(dt, 1.0)
            speed = np.sqrt(vx * vx + vy * vy)
            accel = np.diff(speed) / np.maximum(dt[1:], 1.0) if len(speed) > 1 else np.zeros(1)
            path = float(speed.sum())
            net = float(np.linalg.norm([x[-1] - x[0], y[-1] - y[0]]))
        else:
            vx = vy = speed = accel = np.zeros(1, np.float32)
            path = net = 0.0
        out[c] = np.asarray(
            [
                float(present.mean()),
                float(areas[present].mean()),
                float(np.log1p(areas[present] * 100.0).mean()),
                float(areas[present].std()),
                float(areas[idx[-1]] - areas[idx[0]]),
                float(x.mean()),
                float(y.mean()),
                float(x.std()),
                float(y.std()),
                float(x[-1] - x[0]),
                float(y[-1] - y[0]),
                float(vx.mean()),
                float(vy.mean()),
                float(speed.mean()),
                float(speed.std()),
                float(accel.mean()),
                float(bw[present].mean()),
                float(bh[present].mean()),
                float(fill[present].mean()),
                float(border[present].mean()),
                float(np.mean(ious)) if ious else 0.0,
                path,
                net,
                path / max(net + 1.0, 1.0),
            ],
            dtype=np.float32,
        )
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out.astype(np.float32)


def _read_masks(
    item: dict,
    candidate: dict,
    size: int = 96,
) -> np.ndarray:
    frames = item["window_frames"]
    anno_dir = Path(item["anno_dir"])
    value = int(candidate["mask_value"])
    masks = []
    for frame in frames:
        path = anno_dir / f"{frame}.png"
        arr = np.asarray(Image.open(path))
        mask = arr == value
        mask = cv2.resize(
            mask.astype(np.uint8),
            (size, size),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        masks.append(mask)
    return np.stack(masks, axis=0)


def _overlap_matrix(
    n_mask: int,
    n_feat: int,
    resized_size: int,
    padded_size: int,
    device: torch.device,
) -> torch.Tensor:
    mask_pos = torch.arange(n_mask, dtype=torch.float32, device=device)
    mask_lo = mask_pos * (float(resized_size) / n_mask)
    mask_hi = (mask_pos + 1.0) * (float(resized_size) / n_mask)
    cell_pos = torch.arange(n_feat, dtype=torch.float32, device=device)
    cell_lo = cell_pos * (float(padded_size) / n_feat)
    cell_hi = (cell_pos + 1.0) * (float(padded_size) / n_feat)
    overlap = (
        torch.minimum(mask_hi[None, :], cell_hi[:, None])
        - torch.maximum(mask_lo[None, :], cell_lo[:, None])
    ).clamp_min(0.0)
    return overlap / (float(padded_size) / n_feat)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/mnt/data0/qiaomai/Documents"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--max-size", type=int, default=1024)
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
    from export_lgta_cmt_regions import _load_samwise

    manifest = json.loads(args.manifest.read_text())
    items = manifest["items"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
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
    max_c = max(len(x["candidates"]) for x in items)
    max_e = max(len(x["captions"]) for x in items)
    traj = np.zeros((len(items), max_e, max_c, 1792), dtype=np.float16)
    text = np.zeros((len(items), max_e, 768), dtype=np.float16)
    labels = np.zeros((len(items), max_e, max_c), dtype=np.uint8)
    traj_valid = np.zeros((len(items), max_c), dtype=np.uint8)
    text_valid = np.zeros((len(items), max_e), dtype=np.uint8)
    kin = np.zeros((len(items), max_c, 24), dtype=np.float32)
    started = time.time()
    for index, item in enumerate(items):
        model.memory_bank = {}
        dataset = VideoEvalDataset(
            item["image_dir"],
            item["window_frames"],
            max_size=args.max_size,
        )
        clip = torch.stack([dataset[pos][0] for pos in range(len(item["window_frames"]))], dim=0)
        resized_hw = (int(clip.shape[-2]), int(clip.shape[-1]))
        ay = _overlap_matrix(96, 32, resized_hw[0], args.max_size, torch.device("cuda"))
        ax = _overlap_matrix(96, 32, resized_hw[1], args.max_size, torch.device("cuda"))
        masks = np.stack(
            [_read_masks(item, cand) for cand in item["candidates"]],
            axis=0,
        )
        mask_t = torch.from_numpy(masks.astype(np.float32)).cuda()
        weights = torch.einsum("hi,ctij,wj->cthw", ay, mask_t, ax).clamp_min(0.0)
        kin[index, : len(item["candidates"])] = _kinematics(masks)
        traj_valid[index, : len(item["candidates"])] = 1
        clip_gpu = clip.cuda()
        for caption_index, caption in enumerate(item["captions"]):
            captured.clear()
            with torch.inference_mode():
                model.compute_backbone_output([clip_gpu], [str(caption["text"])])
            vis = captured["vis"].float()
            text[index, caption_index] = (
                _mean_tokens(captured["text"]).cpu().numpy().astype(np.float16)
            )
            traj[index, caption_index, : len(item["candidates"])] = _pool_views(
                vis, weights
            )
            pos = int(caption["positive_candidate"])
            if 0 <= pos < len(item["candidates"]):
                labels[index, caption_index, pos] = 1
            text_valid[index, caption_index] = 1
        if (index + 1) % 10 == 0 or index + 1 == len(items):
            print(
                json.dumps(
                    {
                        "stage": "extract",
                        "done": index + 1,
                        "total": len(items),
                        "elapsed_s": round(time.time() - started, 1),
                        "peak_gpu_mb": round(
                            torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1
                        ),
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
        traj_valid=traj_valid,
        text_valid=text_valid,
        kin=kin,
        video=np.asarray([x["video"] for x in items]),
        domain=np.asarray([x["domain"] for x in items]),
        split=np.asarray([x["split"] for x in items]),
        fold=np.asarray([x["fold"] for x in items], dtype=np.int16),
        window_index=np.asarray([x.get("window_index", 0) for x in items], dtype=np.int16),
    )
    report = {
        "version": "p1_generalization_v2_external_identity_features",
        "manifest": str(args.manifest),
        "checkpoint": str(args.ckpt),
        "items": len(items),
        "max_candidates": max_c,
        "max_captions": max_e,
        "feature_dim": 1792,
        "kinematic_dim": 24,
        "elapsed_seconds": round(time.time() - started, 2),
        "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2),
    }
    (args.out_dir / "extract_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
