#!/usr/bin/env python3
"""Evaluate a frozen identity verifier on extracted legal hard-conflict branches."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def _prepare(z, stats: dict, use_kin: bool):
    traj = np.clip(
        (z["traj"].astype(np.float32) - stats["traj_mean"]) / stats["traj_std"],
        -5,
        5,
    )
    text = np.clip(
        (z["text"].astype(np.float32) - stats["text_mean"]) / stats["text_std"],
        -5,
        5,
    )
    if use_kin:
        kin = np.clip(
            (z["kin"].astype(np.float32) - stats["kin_mean"]) / stats["kin_std"],
            -5,
            5,
        )
        x = np.concatenate([traj, kin], axis=-1).astype(np.float16)
    else:
        x = traj.astype(np.float16)
    return x, text.astype(np.float16)


@torch.no_grad()
def _logits(model, x, text):
    device = next(model.parameters()).device
    out = []
    for start in range(0, len(x), 32):
        end = min(len(x), start + 32)
        xb = torch.from_numpy(x[start:end].astype(np.float32)).to(device)
        tb = torch.from_numpy(text[start:end].astype(np.float32)).to(device)
        out.append(model(xb, tb).cpu().numpy())
    return np.concatenate(out, axis=0)


def _metrics(logits, labels, quality, best_ious):
    labels = labels[:, 0].astype(bool)
    pred = logits[:, 0].argmax(-1)
    top1 = labels[np.arange(len(labels)), pred].astype(float)
    qpred = quality.argmax(1)
    qtop1 = labels[np.arange(len(labels)), qpred].astype(float)
    # Pairwise AUROC over all positive/negative branch pairs.
    y, s = [], []
    for i in range(len(labels)):
        pos = np.flatnonzero(labels[i])
        neg = np.flatnonzero(~labels[i])
        for p in pos:
            for n in neg:
                y.extend([1, 0])
                s.extend([float(logits[i, 0, p]), float(logits[i, 0, n])])
    auc = float(roc_auc_score(y, s)) if y else None
    hard = (labels.any(1)) & ((best_ious < 0.1).any(1))
    return {
        "rows": int(len(labels)),
        "positive_branch_base_rate": float(labels.mean()),
        "top1_identity": float(top1.mean()),
        "top1_quality": float(qtop1.mean()),
        "pairwise_positive_margin_rate": auc,
        "hard_rows": int(hard.sum()),
        "hard_top1_identity": float(top1[hard].mean()) if hard.any() else None,
        "hard_top1_quality": float(qtop1[hard].mean()) if hard.any() else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train_identity_verifier_v1 import IdentityScorer

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    stats = ckpt["stats"]
    z = np.load(args.features, allow_pickle=True)
    x, text = _prepare(z, stats, cfg["use_kin"])
    model = IdentityScorer(
        x.shape[-1], text.shape[-1], cfg["d"], cfg["drop"]
    ).cuda()
    model.load_state_dict(ckpt["model"])
    model.eval()
    logits = _logits(model, x, text)
    labels = z["labels"]
    quality = z["quality_scores"].astype(float)
    best_ious = z["best_ious"].astype(float)
    split = z["split"].astype(str)
    rng = np.random.default_rng(20261225)
    shuffled = text.copy()
    shuffled[:, 0] = text[rng.permutation(len(text)), 0]
    slogits = _logits(model, x, shuffled)
    report = {
        "version": "p1_generalization_v2_legal_branch_frozen_eval",
        "checkpoint": str(args.checkpoint),
        "config": cfg,
        "overall": _metrics(logits, labels, quality, best_ious),
        "text_shuffle_top1": float(
            labels[np.arange(len(labels)), 0, slogits[:, 0].argmax(-1)].mean()
        ),
        "by_split": {},
    }
    for name in sorted(set(split.tolist())):
        m = split == name
        report["by_split"][name] = _metrics(
            logits[m], labels[m], quality[m], best_ious[m]
        )
        report["by_split"][name]["text_shuffle_top1"] = float(
            labels[m, 0, slogits[m, 0].argmax(-1)].mean()
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
