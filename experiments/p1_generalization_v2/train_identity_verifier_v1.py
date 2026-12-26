#!/usr/bin/env python3
"""Strict multi-domain training/evaluation for the lightweight identity verifier."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pycocotools import mask as coco_mask


def _load_json(path: Path):
    return json.loads(path.read_text())


def _resize_mask(mask: np.ndarray, size: int = 96) -> np.ndarray:
    return cv2.resize(
        mask.astype(np.uint8),
        (size, size),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)


def _mask_for_anno(mask_dict: dict, anno: str, pos: int) -> np.ndarray:
    seq = mask_dict.get(str(anno))
    if not isinstance(seq, list) or pos >= len(seq) or seq[pos] is None:
        return np.zeros((96, 96), dtype=bool)
    return _resize_mask(coco_mask.decode(seq[pos]).astype(bool), 96)


def _mevis_kinematics(
    manifest: list[dict],
    meta: dict,
    mask_dict: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from extract_external_identity_features_v1 import _kinematics

    n = len(manifest)
    kin = np.zeros((n, 2, 24), dtype=np.float32)
    valid = np.zeros((n, 2), dtype=np.uint8)
    for i, item in enumerate(manifest):
        video = str(item["video"])
        frames = meta[video]["frames"]
        positions = list(range(int(item["start"]), min(int(item["end"]), len(frames))))
        for c, key in enumerate(("anno_a", "anno_b")):
            anno = str(item[key])
            masks = np.stack(
                [_mask_for_anno(mask_dict, anno, p) for p in positions],
                axis=0,
            )
            valid[i, c] = int(masks.any(axis=(1, 2)).any())
            kin[i, c] = _kinematics(masks[None])[0]
    return kin, valid


def _pad_domain(
    path: Path,
    domain: str,
    max_c: int,
    max_e: int,
    kind: str,
) -> dict:
    z = np.load(path, allow_pickle=True)
    n = len(z["traj"])
    c_count = z["traj"].shape[2]
    e_count = z["traj"].shape[1]
    traj = np.zeros((n, max_e, max_c, z["traj"].shape[-1]), dtype=np.float16)
    text = np.zeros((n, max_e, z["text"].shape[-1]), dtype=np.float16)
    labels = np.zeros((n, max_e, max_c), dtype=np.uint8)
    traj_valid = np.zeros((n, max_c), dtype=np.uint8)
    text_valid = np.zeros((n, max_e), dtype=np.uint8)
    kin = np.zeros((n, max_c, 24), dtype=np.float32)
    traj[:, :e_count, :c_count] = z["traj"]
    text[:, :e_count] = z["text"]
    labels[:, :e_count, :c_count] = z["labels"]
    if "traj_valid" in z.files:
        traj_valid[:, :c_count] = z["traj_valid"]
    else:
        traj_valid[:, :c_count] = 1
    if "text_valid" in z.files:
        text_valid[:, :e_count] = z["text_valid"]
    else:
        text_valid[:, :e_count] = 1
    if "kin" in z.files:
        kin[:, :c_count] = z["kin"].astype(np.float32)
    split = z["split"].astype(str)
    if kind == "mevis":
        split = np.where(split == "val", "outer", split)
    return {
        "domain": np.full(n, domain),
        "video": z["video"].astype(str),
        "split": split,
        "fold": z["fold"].astype(np.int16) if "fold" in z.files else np.full(n, -1, dtype=np.int16),
        "traj": traj,
        "text": text,
        "labels": labels,
        "traj_valid": traj_valid,
        "text_valid": text_valid,
        "kin": kin,
    }


def load_combined(
    root: Path,
    mevis_features: Path,
    mevis_manifest: Path,
    external_features: list[tuple[str, Path]],
    out_path: Path,
) -> dict:
    datasets = []
    z = np.load(mevis_features, allow_pickle=True)
    manifest = _load_json(mevis_manifest)
    meta = _load_json(root / "data/MeViS_v1/train/meta_expressions.json")["videos"]
    mask_dict = _load_json(root / "data/MeViS_v1/train/mask_dict.json")
    kin, kin_valid = _mevis_kinematics(manifest, meta, mask_dict)
    n = len(manifest)
    datasets.append(
        {
            "domain": np.full(n, "mevis_train529_clean"),
            "video": z["video"].astype(str),
            "split": np.where(z["split"].astype(str) == "val", "outer", z["split"].astype(str)),
            "fold": z["fold"].astype(np.int16),
            "traj": z["traj"].astype(np.float16),
            "text": z["text"].astype(np.float16),
            "labels": z["labels"].astype(np.uint8),
            "traj_valid": kin_valid,
            "text_valid": np.ones((n, 2), dtype=np.uint8),
            "kin": kin,
        }
    )
    max_c = max(2, *[np.load(p, allow_pickle=True)["traj"].shape[2] for _, p in external_features])
    max_e = max(2, *[np.load(p, allow_pickle=True)["traj"].shape[1] for _, p in external_features])
    padded = []
    base = datasets[0]
    # Pad the MeViS block as well.
    m_traj = np.zeros((n, max_e, max_c, 1792), dtype=np.float16)
    m_text = np.zeros((n, max_e, 768), dtype=np.float16)
    m_labels = np.zeros((n, max_e, max_c), dtype=np.uint8)
    m_tv = np.zeros((n, max_c), dtype=np.uint8)
    m_xv = np.zeros((n, max_e), dtype=np.uint8)
    m_kin = np.zeros((n, max_c, 24), dtype=np.float32)
    m_traj[:, :2, :2] = base["traj"]
    m_text[:, :2] = base["text"]
    m_labels[:, :2, :2] = base["labels"]
    m_tv[:, :2] = base["traj_valid"]
    m_xv[:, :2] = base["text_valid"]
    m_kin[:, :2] = base["kin"]
    padded.append(
        {
            **{k: base[k] for k in ("domain", "video", "split", "fold")},
            "traj": m_traj,
            "text": m_text,
            "labels": m_labels,
            "traj_valid": m_tv,
            "text_valid": m_xv,
            "kin": m_kin,
        }
    )
    for domain, path in external_features:
        padded.append(_pad_domain(path, domain, max_c, max_e, "external"))
    combined = {}
    for key in (
        "domain",
        "video",
        "split",
        "fold",
        "traj",
        "text",
        "labels",
        "traj_valid",
        "text_valid",
        "kin",
    ):
        values = [d[key] for d in padded]
        if values[0].ndim == 0:
            combined[key] = np.concatenate(values)
        elif values[0].dtype.kind in ("U", "O"):
            combined[key] = np.concatenate(values).astype(str)
        else:
            combined[key] = np.concatenate(values, axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **combined)
    return combined


class IdentityScorer(nn.Module):
    def __init__(self, visual_dim: int, text_dim: int, d: int = 32, drop: float = 0.3):
        super().__init__()
        self.v_proj = nn.Linear(visual_dim, d, bias=False)
        self.t_proj = nn.Linear(text_dim, d, bias=False)
        self.drop = nn.Dropout(drop)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def forward(self, candidates: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        v = F.normalize(self.v_proj(self.drop(candidates)), dim=-1)
        t = F.normalize(self.t_proj(self.drop(text)), dim=-1)
        logits = torch.einsum("necd,ned->nec", v, t)
        return logits * self.logit_scale.exp().clamp(max=100.0)


def _standardize(combined: dict, indices: np.ndarray):
    traj = combined["traj"].astype(np.float32)
    text = combined["text"].astype(np.float32)
    kin = combined["kin"].astype(np.float32)
    traj_valid = combined["traj_valid"].astype(bool)
    text_valid = combined["text_valid"].astype(bool)
    idx = np.asarray(indices)
    vm = traj_valid[idx][:, None, :]
    tm = text_valid[idx]
    valid_traj = traj[idx][
        np.broadcast_to(vm[:, :, :, None], traj[idx].shape)
    ]
    valid_text = text[idx][tm]
    valid_kin = kin[idx][traj_valid[idx]]
    t_mean = valid_traj.mean(0)
    t_std = valid_traj.std(0) + 1e-6
    x_mean = valid_text.mean(0)
    x_std = valid_text.std(0) + 1e-6
    k_mean = valid_kin.mean(0)
    k_std = valid_kin.std(0) + 1e-6
    traj = np.clip((traj - t_mean) / t_std, -5, 5)
    text = np.clip((text - x_mean) / x_std, -5, 5)
    kin = np.clip((kin - k_mean) / k_std, -5, 5)
    return traj, text, kin, {
        "traj_mean": t_mean.astype(np.float32),
        "traj_std": t_std.astype(np.float32),
        "text_mean": x_mean.astype(np.float32),
        "text_std": x_std.astype(np.float32),
        "kin_mean": k_mean.astype(np.float32),
        "kin_std": k_std.astype(np.float32),
    }


def _assemble_inputs(traj, text, kin, use_kin: bool) -> np.ndarray:
    if not use_kin:
        return traj.astype(np.float16)
    # [N,E,C,1792] + [N,1,C,24] -> [N,E,C,1816]
    expanded = np.broadcast_to(
        kin[:, None, :, :], traj.shape[:3] + (kin.shape[-1],)
    )
    return np.concatenate([traj, expanded], axis=-1).astype(np.float16)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    x: np.ndarray,
    text: np.ndarray,
    labels: np.ndarray,
    traj_valid: np.ndarray,
    text_valid: np.ndarray,
    domain: np.ndarray,
) -> dict:
    device = next(model.parameters()).device
    model.eval()
    n = len(x)
    logits = np.full((n, x.shape[1], x.shape[2]), -1e4, dtype=np.float32)
    for start in range(0, n, 32):
        end = min(n, start + 32)
        xb = torch.from_numpy(x[start:end].astype(np.float32)).to(device)
        tb = torch.from_numpy(text[start:end].astype(np.float32)).to(device)
        logits[start:end] = model(xb, tb).cpu().numpy()
    candidate_ok = traj_valid.astype(bool)
    row_ok = text_valid.astype(bool) & (labels.sum(-1) > 0)
    logits = np.where(candidate_ok[:, None, :], logits, -1e4)
    pred = logits.argmax(-1)
    hit = np.take_along_axis(labels, pred[..., None], axis=-1)[..., 0] > 0
    hit = hit & row_ok
    row_acc = float(hit[row_ok].mean()) if row_ok.any() else 0.0
    # Two-by-two pair accuracy, for direct comparison with T1.
    pair_mask = []
    for i in range(n):
        e = int(text_valid[i].sum())
        c = int(traj_valid[i].sum())
        pair_mask.append(e == 2 and c == 2 and int(row_ok[i].sum()) == 2)
    pair_mask = np.asarray(pair_mask, bool)
    pair_acc = (
        float(np.all(hit[pair_mask][:, :2], axis=1).mean())
        if pair_mask.any()
        else None
    )
    valid_windows = row_ok.any(axis=1)
    all_correct = (
        float(np.all(np.where(row_ok, hit, True), axis=1)[valid_windows].mean())
        if valid_windows.any()
        else 0.0
    )
    # Per-domain break-down.
    by_domain = {}
    for d in sorted(set(domain.tolist())):
        m = domain == d
        r = m[:, None] & row_ok
        p = m & pair_mask
        by_domain[d] = {
            "rows": int(r.sum()),
            "row_accuracy": float(hit[r].mean()) if r.any() else 0.0,
            "pair_accuracy": (
                float(np.all(hit[p][:, :2], axis=1).mean()) if p.any() else None
            ),
            "windows": int(m.sum()),
        }
    # Text shuffle within each domain.
    rng = np.random.default_rng(20261225)
    shuffles = []
    domain_names = sorted(set(domain.tolist()))
    domain_shuffles = {d: [] for d in domain_names}
    for _ in range(10):
        shuffled = text.copy()
        for d in domain_names:
            inds = np.flatnonzero(domain == d)
            shuffled[inds] = text[inds[rng.permutation(len(inds))]]
        slog = np.full_like(logits, -1e4)
        for start in range(0, n, 32):
            end = min(n, start + 32)
            xb = torch.from_numpy(x[start:end].astype(np.float32)).to(device)
            tb = torch.from_numpy(shuffled[start:end].astype(np.float32)).to(device)
            slog[start:end] = model(xb, tb).cpu().numpy()
        spred = np.where(candidate_ok[:, None, :], slog, -1e4).argmax(-1)
        shit = np.take_along_axis(labels, spred[..., None], axis=-1)[..., 0] > 0
        shuffles.append(float(shit[row_ok].mean()) if row_ok.any() else 0.0)
        for d in domain_names:
            r = (domain == d)[:, None] & row_ok
            domain_shuffles[d].append(
                float(shit[r].mean()) if r.any() else 0.0
            )
    # Candidate swap equivariance.
    xb = torch.from_numpy(x[: min(n, 16)].astype(np.float32)).to(device)
    tb = torch.from_numpy(text[: min(n, 16)].astype(np.float32)).to(device)
    perm = torch.arange(xb.shape[2] - 1, -1, -1, device=device)
    swap_error = float(
        (model(xb[:, :, perm], tb) - model(xb, tb)[:, :, perm]).abs().max().item()
    )
    shuffle_mean = float(np.mean(shuffles))
    shuffle_by_domain = {
        d: float(np.mean(values)) for d, values in domain_shuffles.items()
    }
    for d in domain_names:
        by_domain[d]["random_text_shuffle_row_accuracy"] = shuffle_by_domain[d]
        by_domain[d]["text_dependence_delta"] = (
            by_domain[d]["row_accuracy"] - shuffle_by_domain[d]
        )
    return {
        "windows": int(n),
        "rows": int(row_ok.sum()),
        "row_accuracy": row_acc,
        "pair_accuracy": pair_acc,
        "all_correct": all_correct,
        "random_text_shuffle_row_accuracy": shuffle_mean,
        "text_dependence_delta": row_acc - shuffle_mean,
        "random_text_shuffle_by_domain": shuffle_by_domain,
        "candidate_swap_error": swap_error,
        "by_domain": by_domain,
    }


def train_model(
    model: nn.Module,
    x: np.ndarray,
    text: np.ndarray,
    labels: np.ndarray,
    traj_valid: np.ndarray,
    text_valid: np.ndarray,
    domain: np.ndarray,
    train_idx: np.ndarray,
    inner_idx: np.ndarray,
    *,
    steps: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    eval_every: int,
    patience: int,
    seed: int,
    domain_weights: dict[str, float] | None = None,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = next(model.parameters()).device
    x_t = torch.from_numpy(x).float()
    t_t = torch.from_numpy(text).float()
    y_t = torch.from_numpy(labels).float()
    cv_t = torch.from_numpy(traj_valid.astype(bool))
    tv_t = torch.from_numpy(text_valid.astype(bool))
    # Equal total sampling mass per training domain.
    domains = sorted(set(domain[train_idx].tolist()))
    if domain_weights is None:
        domain_weights = {d: 1.0 / len(domains) for d in domains}
    probs = np.asarray(
        [
            max(domain_weights.get(str(d), 0.0), 0.0)
            / max(1, np.sum(domain[train_idx] == d))
            for d in domain[train_idx]
        ],
        dtype=np.float64,
    )
    probs = probs / max(float(probs.sum()), 1e-12)
    probs = probs / probs.sum()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_metric = -1.0
    best_state = None
    best_step = 0
    bad_checks = 0
    history = []
    for step in range(1, steps + 1):
        model.train()
        chosen = np.random.choice(train_idx, size=batch_size, replace=True, p=probs)
        xb = x_t[chosen].to(device)
        tb = t_t[chosen].to(device)
        yb = y_t[chosen].to(device)
        cvb = cv_t[chosen].to(device)
        tvb = tv_t[chosen].to(device)
        logits = model(xb, tb)
        logits = logits.masked_fill(~cvb[:, None, :], -1e4)
        target = yb / yb.sum(-1, keepdim=True).clamp_min(1.0)
        valid_rows = tvb & (yb.sum(-1) > 0)
        loss = -(
            target * F.log_softmax(logits, dim=-1)
        ).sum(-1)[valid_rows].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % eval_every == 0:
            metric = evaluate(
                model,
                x[inner_idx],
                text[inner_idx],
                labels[inner_idx],
                traj_valid[inner_idx],
                text_valid[inner_idx],
                domain[inner_idx],
            )
            score = metric["row_accuracy"]
            history.append(
                {
                    "step": step,
                    "train_loss": float(loss.item()),
                    "inner_row_accuracy": score,
                    "inner_text_shuffle": metric["random_text_shuffle_row_accuracy"],
                }
            )
            if score > best_metric:
                best_metric = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_step = step
                bad_checks = 0
            else:
                bad_checks += 1
                if bad_checks >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"best_step": best_step, "best_inner_metric": best_metric, "history": history}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/mnt/data0/qiaomai/Documents"))
    parser.add_argument(
        "--mevis-features",
        type=Path,
        default=Path("/mnt/data0/qiaomai/Documents/reports/p3_ctvc_v1/out/t1_visual_pilot_v2/features.npz"),
    )
    parser.add_argument(
        "--mevis-manifest",
        type=Path,
        default=Path("/mnt/data0/qiaomai/Documents/reports/p3_ctvc_v1/out/t1_visual_pilot_v2/manifest.json"),
    )
    parser.add_argument("--external", action="append", nargs=2, metavar=("NAME", "FEATURES"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--single-visual", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    external = [(name, Path(path)) for name, path in (args.external or [])]
    combined = load_combined(
        args.root,
        args.mevis_features,
        args.mevis_manifest,
        external,
        args.out_dir / "combined_raw_features.npz",
    )
    domain = combined["domain"]
    split = combined["split"]
    fold = combined["fold"]
    train_all = np.flatnonzero(split == "train")
    inner = np.flatnonzero(split == "inner_val")
    outer = np.flatnonzero(split == "outer")
    if len(train_all) == 0 or len(inner) == 0 or len(outer) == 0:
        raise RuntimeError((len(train_all), len(inner), len(outer)))
    grid = (
        [
            {"d": 32, "drop": 0.2, "wd": 0.01, "use_kin": False},
            {"d": 32, "drop": 0.4, "wd": 0.05, "use_kin": False},
            {"d": 32, "drop": 0.2, "wd": 0.01, "use_kin": True},
            {"d": 64, "drop": 0.35, "wd": 0.05, "use_kin": True},
        ]
        if args.grid
        else (
            [{"d": 32, "drop": 0.4, "wd": 0.05, "use_kin": False}]
            if args.single_visual
            else [{"d": 32, "drop": 0.3, "wd": 0.03, "use_kin": True}]
        )
    )
    results = []
    for config_id, config in enumerate(grid):
        fold_metrics = []
        best_steps = []
        config_dir = args.out_dir / f"config_{config_id:02d}"
        config_dir.mkdir(parents=True, exist_ok=True)
        for held_fold in range(5):
            inner_fold = (held_fold + 1) % 5
            tr_idx = train_all[
                (fold[train_all] != held_fold)
                & (fold[train_all] != inner_fold)
            ]
            inner_eval_idx = np.concatenate(
                [train_all[fold[train_all] == inner_fold], inner]
            )
            va_idx = train_all[fold[train_all] == held_fold]
            traj, text, kin, stats = _standardize(combined, tr_idx)
            x = _assemble_inputs(traj, text, kin, config["use_kin"])
            model = IdentityScorer(
                x.shape[-1], text.shape[-1], config["d"], config["drop"]
            ).cuda()
            model, opt_info = train_model(
                model,
                x,
                text,
                combined["labels"],
                combined["traj_valid"],
                combined["text_valid"],
                domain,
                tr_idx,
                inner_eval_idx,
                steps=args.steps,
                batch_size=args.batch_size,
                lr=1e-3,
                weight_decay=config["wd"],
                eval_every=args.eval_every,
                patience=args.patience,
                seed=20261225 + 100 * config_id + held_fold,
            )
            metric = evaluate(
                model,
                x[va_idx],
                text[va_idx],
                combined["labels"][va_idx],
                combined["traj_valid"][va_idx],
                combined["text_valid"][va_idx],
                domain[va_idx],
            )
            metric["fold"] = held_fold
            metric["best_step"] = opt_info["best_step"]
            fold_metrics.append(metric)
            best_steps.append(opt_info["best_step"])
            print(json.dumps({"config": config, "fold": held_fold, **metric}), flush=True)
        mean_row = float(np.mean([m["row_accuracy"] for m in fold_metrics]))
        mean_shuffle = float(
            np.mean([m["random_text_shuffle_row_accuracy"] for m in fold_metrics])
        )
        worst_row = float(np.min([m["row_accuracy"] for m in fold_metrics]))
        results.append(
            {
                "config_id": config_id,
                "config": config,
                "cv_mean_row_accuracy": mean_row,
                "cv_worst_fold_row_accuracy": worst_row,
                "cv_mean_text_shuffle": mean_shuffle,
                "cv_text_dependence_delta": mean_row - mean_shuffle,
                "folds": fold_metrics,
                "median_best_step": int(np.median(best_steps)),
            }
        )
        (config_dir / "cv.json").write_text(json.dumps(results[-1], indent=2) + "\n")
    best = max(
        results,
        key=lambda r: (
            r["cv_worst_fold_row_accuracy"],
            r["cv_text_dependence_delta"],
        ),
    )
    # Retrain the selected configuration on all training windows.
    traj, text, kin, stats = _standardize(combined, train_all)
    x = _assemble_inputs(traj, text, kin, best["config"]["use_kin"])
    model = IdentityScorer(
        x.shape[-1], text.shape[-1], best["config"]["d"], best["config"]["drop"]
    ).cuda()
    model, opt_info = train_model(
        model,
        x,
        text,
        combined["labels"],
        combined["traj_valid"],
        combined["text_valid"],
        domain,
        train_all,
        inner,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=1e-3,
        weight_decay=best["config"]["wd"],
        eval_every=args.eval_every,
        patience=args.patience,
        seed=404040,
    )
    train_metric = evaluate(
        model,
        x[train_all],
        text[train_all],
        combined["labels"][train_all],
        combined["traj_valid"][train_all],
        combined["text_valid"][train_all],
        domain[train_all],
    )
    inner_metric = evaluate(
        model,
        x[inner],
        text[inner],
        combined["labels"][inner],
        combined["traj_valid"][inner],
        combined["text_valid"][inner],
        domain[inner],
    )
    outer_metric = evaluate(
        model,
        x[outer],
        text[outer],
        combined["labels"][outer],
        combined["traj_valid"][outer],
        combined["text_valid"][outer],
        domain[outer],
    )
    torch.save(
        {
            "model": model.state_dict(),
            "config": best["config"],
            "stats": stats,
            "best_step": opt_info["best_step"],
        },
        args.out_dir / "identity_scorer.pt",
    )
    outer_by_domain = outer_metric["by_domain"]
    worst_outer_domain_row = min(
        v["row_accuracy"] for v in outer_by_domain.values()
    )
    worst_outer_domain_text_delta = min(
        v["text_dependence_delta"] for v in outer_by_domain.values()
    )
    report = {
        "version": "p1_generalization_v2_identity_verifier",
        "protocol": {
            "domains": sorted(set(domain.tolist())),
            "train_windows": int(len(train_all)),
            "inner_val_windows": int(len(inner)),
            "outer_windows": int(len(outer)),
            "fold": "strict video-isolated within each training domain",
            "nested_early_stopping": "inner fold plus external inner_val; untouched outer release",
            "outer": "untouched videos from each domain; no threshold tuning",
            "candidate_source": "GT instance trajectories for identity representation only",
            "text": "expressions for MeViS/Ref-DAVIS and category phrases for YouTube-VOS",
        },
        "grid_results": results,
        "selected": best,
        "final_best_step": opt_info["best_step"],
        "final_train": train_metric,
        "final_inner_val": inner_metric,
        "final_outer": outer_metric,
        "train_minus_outer_row": train_metric["row_accuracy"] - outer_metric["row_accuracy"],
        "worst_outer_domain_row_accuracy": worst_outer_domain_row,
        "worst_outer_domain_text_dependence_delta": worst_outer_domain_text_delta,
        "gates": {
            "outer_row_ge_0.70": outer_metric["row_accuracy"] >= 0.70,
            "text_swap_drop_ge_0.10": outer_metric["text_dependence_delta"] >= 0.10,
            "pair_accuracy_ge_0.45": (
                outer_metric["pair_accuracy"] is not None
                and outer_metric["pair_accuracy"] >= 0.45
            ),
            "mini_overfit_gap_le_0.20": (
                train_metric["row_accuracy"] - outer_metric["row_accuracy"] <= 0.20
            ),
            "candidate_swap_error_le_1e-5": (
                outer_metric["candidate_swap_error"] <= 1e-5
            ),
            "worst_domain_row_ge_0.60": worst_outer_domain_row >= 0.60,
            "worst_domain_text_delta_ge_0.05": (
                worst_outer_domain_text_delta >= 0.05
            ),
        },
    }
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
