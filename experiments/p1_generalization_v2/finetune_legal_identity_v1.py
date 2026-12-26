#!/usr/bin/env python3
"""Nested video-isolated fine-tuning of the legal P1 branch identity verifier."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def _raw_with_base_stats(z, stats):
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
    traj *= z["traj_valid"].astype(bool)[:, None, :, None]
    text *= z["text_valid"].astype(bool)[:, :, None]
    return traj.astype(np.float16), text.astype(np.float16)


def _pad_base(raw, stats):
    x, t = _raw_with_base_stats(raw, stats)
    n, e, c, d = x.shape
    xp = np.zeros((n, e, 4, d), dtype=np.float16)
    tp = t
    lp = np.zeros((n, e, 4), dtype=np.uint8)
    xp[:, :, :c] = x
    lp[:, :, :c] = raw["labels"]
    vp = np.zeros((n, 4), dtype=np.uint8)
    vp[:, :c] = raw["traj_valid"]
    return {
        "traj": xp,
        "text": tp,
        "labels": lp,
        "traj_valid": vp,
        "text_valid": raw["text_valid"].astype(np.uint8),
        "domain": raw["domain"].astype(str),
        "split": raw["split"].astype(str),
        "fold": raw["fold"].astype(np.int16),
        "kin": None,
        "quality": np.zeros((n, 4), dtype=np.float32),
        "best_ious": np.zeros((n, 4), dtype=np.float32),
    }


def _pad_legal(legal, stats):
    x, t = _raw_with_base_stats(legal, stats)
    n, _, c, d = x.shape
    e_max = 6
    xp = np.zeros((n, e_max, 4, d), dtype=np.float16)
    tp = np.zeros((n, e_max, t.shape[-1]), dtype=np.float16)
    lp = np.zeros((n, e_max, 4), dtype=np.uint8)
    tv = np.zeros((n, e_max), dtype=np.uint8)
    vp = np.zeros((n, 4), dtype=np.uint8)
    xp[:, :1, :, :] = x
    tp[:, :1] = t
    lp[:, :1] = legal["labels"]
    tv[:, :1] = 1
    vp[:] = legal["traj_valid"]
    split = legal["split"].astype("<U16")
    split[split == "val"] = "inner_val"
    split[split == "test"] = "outer"
    return {
        "traj": xp,
        "text": tp,
        "labels": lp,
        "traj_valid": vp,
        "text_valid": tv,
        "domain": np.full(n, "legal_p1_branches"),
        "split": split,
        "fold": legal["fold"].astype(np.int16),
        "kin": None,
        "quality": legal["quality_scores"].astype(np.float32),
        "best_ious": legal["best_ious"].astype(np.float32),
    }


def _concat(parts):
    out = {}
    for key in ("traj", "text", "labels", "traj_valid", "text_valid", "split", "fold", "quality", "best_ious"):
        out[key] = np.concatenate([p[key] for p in parts], axis=0)
    out["domain"] = np.concatenate([p["domain"] for p in parts], axis=0).astype(str)
    out["split"] = out["split"].astype(str)
    return out


@torch.no_grad()
def _legal_metrics(model, x, text, labels, quality, best_ious, idx):
    device = next(model.parameters()).device
    model.eval()
    idx = np.asarray(idx)
    xx = x[idx]
    tt = text[idx]
    yy = labels[idx]
    qq = quality[idx]
    io = best_ious[idx]
    logits = np.full((len(idx), 4), -1e4, dtype=np.float32)
    for start in range(0, len(idx), 32):
        end = min(len(idx), start + 32)
        xb = torch.from_numpy(xx[start:end].astype(np.float32)).to(device)
        tb = torch.from_numpy(tt[start:end].astype(np.float32)).to(device)
        logits[start:end] = model(xb, tb)[:, 0].cpu().numpy()
    labels_b = yy[:, 0].astype(bool)
    pred = logits.argmax(-1)
    top1 = float(labels_b[np.arange(len(idx)), pred].mean())
    qpred = qq.argmax(1)
    qtop1 = float(labels_b[np.arange(len(idx)), qpred].mean())
    hard = labels_b.any(1) & (io < 0.1).any(1)
    # Pairwise ranking over positive/negative branch pairs.
    scores, ys = [], []
    for i in range(len(idx)):
        pos = np.flatnonzero(labels_b[i])
        neg = np.flatnonzero(~labels_b[i])
        for p in pos:
            for n in neg:
                scores.extend([float(logits[i, p]), float(logits[i, n])])
                ys.extend([1, 0])
    auc = float(roc_auc_score(ys, scores)) if ys else None
    # Text shuffle control.
    rng = np.random.default_rng(20261225)
    sh = np.zeros_like(logits)
    sh_text = tt.copy()
    sh_text[:, 0] = tt[rng.permutation(len(idx)), 0]
    for start in range(0, len(idx), 32):
        end = min(len(idx), start + 32)
        xb = torch.from_numpy(xx[start:end].astype(np.float32)).to(device)
        tb = torch.from_numpy(sh_text[start:end].astype(np.float32)).to(device)
        sh[start:end] = model(xb, tb)[:, 0].cpu().numpy()
    spred = sh.argmax(-1)
    shuffle_top1 = float(labels_b[np.arange(len(idx)), spred].mean())
    return {
        "rows": int(len(idx)),
        "positive_branch_base_rate": float(labels_b.mean()),
        "identity_top1": top1,
        "quality_top1": qtop1,
        "identity_minus_quality": top1 - qtop1,
        "random_text_shuffle_top1": shuffle_top1,
        "text_dependence_delta": top1 - shuffle_top1,
        "pairwise_auroc": auc,
        "hard_rows": int(hard.sum()),
        "hard_identity_top1": float(
            labels_b[np.arange(len(idx)), pred][hard].mean()
        ) if hard.any() else None,
        "hard_quality_top1": float(
            labels_b[np.arange(len(idx)), qpred][hard].mean()
        ) if hard.any() else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-features",
        type=Path,
        default=Path("/mnt/data0/qiaomai/Documents/reports/p1_generalization_v2/results/identity_verifier_visual_only/combined_raw_features.npz"),
    )
    parser.add_argument(
        "--base-checkpoint",
        type=Path,
        default=Path("/mnt/data0/qiaomai/Documents/reports/p1_generalization_v2/results/identity_verifier_visual_only/identity_scorer.pt"),
    )
    parser.add_argument(
        "--legal-features",
        type=Path,
        default=Path("/mnt/data0/qiaomai/Documents/reports/p1_generalization_v2/features/legal_branches_v1/features.npz"),
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--patience", type=int, default=3)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train_identity_verifier_v1 import IdentityScorer, evaluate, train_model

    ckpt = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
    base_stats = ckpt["stats"]
    base_cfg = ckpt["config"]
    if base_cfg.get("use_kin"):
        raise RuntimeError("base checkpoint must be visual-only for this script")
    base_raw = np.load(args.base_features, allow_pickle=True)
    legal = np.load(args.legal_features, allow_pickle=True)
    base = _pad_base(base_raw, base_stats)
    legal_p = _pad_legal(legal, base_stats)
    data = _concat([base, legal_p])
    domain = data["domain"]
    split = data["split"]
    fold = data["fold"]
    train_all = np.flatnonzero(split == "train")
    inner_all = np.flatnonzero(split == "inner_val")
    outer_all = np.flatnonzero(split == "outer")
    legal_all = np.flatnonzero(domain == "legal_p1_branches")
    base_domains = [d for d in sorted(set(domain.tolist())) if d != "legal_p1_branches"]
    # Only treat the held-out visual-only model as the starting point.
    def init_model():
        m = IdentityScorer(
            data["traj"].shape[-1],
            data["text"].shape[-1],
            base_cfg["d"],
            base_cfg["drop"],
        ).cuda()
        m.load_state_dict(ckpt["model"])
        return m

    configs = [
        {"lr": 1e-4, "wd": 0.05, "drop": base_cfg["drop"]},
        {"lr": 3e-4, "wd": 0.05, "drop": base_cfg["drop"]},
        {"lr": 1e-3, "wd": 0.05, "drop": base_cfg["drop"]},
    ]
    grid_results = []
    for cfg_id, cfg in enumerate(configs):
        folds = []
        for held_fold in range(5):
            inner_fold = (held_fold + 1) % 5
            tr_idx = train_all[
                (fold[train_all] != held_fold)
                & (fold[train_all] != inner_fold)
            ]
            inner_idx = np.concatenate(
                [inner_all, train_all[fold[train_all] == inner_fold]]
            )
            va_idx = train_all[fold[train_all] == held_fold]
            model = init_model()
            model, info = train_model(
                model,
                data["traj"],
                data["text"],
                data["labels"],
                data["traj_valid"],
                data["text_valid"],
                domain,
                tr_idx,
                inner_idx,
                steps=args.steps,
                batch_size=args.batch_size,
                lr=cfg["lr"],
                weight_decay=cfg["wd"],
                eval_every=args.eval_every,
                patience=args.patience,
                seed=707070 + cfg_id * 100 + held_fold,
                domain_weights={
                    "legal_p1_branches": 0.50,
                    "mevis_train529_clean": 0.20,
                    "ref_davis17": 0.10,
                    "youtube_vos": 0.20,
                },
            )
            legal_va = va_idx[domain[va_idx] == "legal_p1_branches"]
            base_va = va_idx[domain[va_idx] != "legal_p1_branches"]
            metric = {
                "fold": held_fold,
                "best_step": info["best_step"],
                "legal": _legal_metrics(
                    model,
                    data["traj"],
                    data["text"],
                    data["labels"],
                    data["quality"],
                    data["best_ious"],
                    legal_va,
                ),
                "base_domains": evaluate(
                    model,
                    data["traj"][base_va],
                    data["text"][base_va],
                    data["labels"][base_va],
                    data["traj_valid"][base_va],
                    data["text_valid"][base_va],
                    domain[base_va],
                ),
            }
            folds.append(metric)
            print(json.dumps({"config": cfg, **metric}), flush=True)
        mean_legal = float(np.mean([f["legal"]["identity_top1"] for f in folds]))
        mean_quality = float(np.mean([f["legal"]["quality_top1"] for f in folds]))
        worst_base = float(
            np.min(
                [
                    min(v["row_accuracy"] for v in f["base_domains"]["by_domain"].values())
                    for f in folds
                ]
            )
        )
        grid_results.append(
            {
                "config_id": cfg_id,
                "config": cfg,
                "legal_cv_identity_top1": mean_legal,
                "legal_cv_quality_top1": mean_quality,
                "legal_cv_gain_over_quality": mean_legal - mean_quality,
                "worst_external_fold_domain_row": worst_base,
                "folds": folds,
            }
        )
    best = max(
        grid_results,
        key=lambda r: (
            r["legal_cv_gain_over_quality"],
            r["worst_external_fold_domain_row"],
        ),
    )
    model = init_model()
    model, info = train_model(
        model,
        data["traj"],
        data["text"],
        data["labels"],
        data["traj_valid"],
        data["text_valid"],
        domain,
        train_all,
        inner_all,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=best["config"]["lr"],
        weight_decay=best["config"]["wd"],
        eval_every=args.eval_every,
        patience=args.patience,
        seed=808080,
        domain_weights={
            "legal_p1_branches": 0.50,
            "mevis_train529_clean": 0.20,
            "ref_davis17": 0.10,
            "youtube_vos": 0.20,
        },
    )
    legal_inner = inner_all[domain[inner_all] == "legal_p1_branches"]
    legal_outer = outer_all[domain[outer_all] == "legal_p1_branches"]
    base_outer = outer_all[domain[outer_all] != "legal_p1_branches"]
    metrics = {
        "legal_inner": _legal_metrics(
            model, data["traj"], data["text"], data["labels"],
            data["quality"], data["best_ious"], legal_inner
        ),
        "legal_outer": _legal_metrics(
            model, data["traj"], data["text"], data["labels"],
            data["quality"], data["best_ious"], legal_outer
        ),
        "base_outer": evaluate(
            model,
            data["traj"][base_outer],
            data["text"][base_outer],
            data["labels"][base_outer],
            data["traj_valid"][base_outer],
            data["text_valid"][base_outer],
            domain[base_outer],
        ),
        "base_inner": evaluate(
            model,
            data["traj"][inner_all[domain[inner_all] != "legal_p1_branches"]],
            data["text"][inner_all[domain[inner_all] != "legal_p1_branches"]],
            data["labels"][inner_all[domain[inner_all] != "legal_p1_branches"]],
            data["traj_valid"][inner_all[domain[inner_all] != "legal_p1_branches"]],
            data["text_valid"][inner_all[domain[inner_all] != "legal_p1_branches"]],
            domain[inner_all[domain[inner_all] != "legal_p1_branches"]],
        ),
    }
    torch.save(
        {"model": model.state_dict(), "config": best["config"], "stats": base_stats},
        args.out_dir / "legal_identity_scorer.pt",
    )
    report = {
        "version": "p1_generalization_v2_legal_identity_finetune",
        "protocol": {
            "base_checkpoint": str(args.base_checkpoint),
            "legal_features": str(args.legal_features),
            "train_rows": int(len(train_all)),
            "legal_train_rows": int(np.sum(domain[train_all] == "legal_p1_branches")),
            "inner_rows": int(len(inner_all)),
            "outer_rows": int(len(outer_all)),
            "selection": "strict video-isolated nested folds; outer untouched",
        },
        "grid": grid_results,
        "selected": best,
        "final_best_step": info["best_step"],
        "metrics": metrics,
        "gates": {
            "legal_outer_gain_over_quality_ge_0.05": (
                metrics["legal_outer"]["identity_minus_quality"] >= 0.05
            ),
            "legal_outer_beats_shuffle_ge_0.05": (
                metrics["legal_outer"]["text_dependence_delta"] >= 0.05
            ),
            "legal_outer_pairwise_auroc_ge_0.65": (
                metrics["legal_outer"]["pairwise_auroc"] is not None
                and metrics["legal_outer"]["pairwise_auroc"] >= 0.65
            ),
            "external_worst_outer_row_ge_0.60": min(
                v["row_accuracy"] for v in metrics["base_outer"]["by_domain"].values()
            ) >= 0.60,
        },
    }
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
