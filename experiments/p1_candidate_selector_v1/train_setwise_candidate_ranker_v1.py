#!/usr/bin/env python3
"""Train a permutation-equivariant setwise candidate ranker on causal K=8 data."""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


class CandidateSetRanker(nn.Module):
    def __init__(
        self,
        identity_dim: int,
        shape_dim: int,
        scalar_dim: int,
        roi_dim: int = 0,
        hidden: int = 64,
        layers: int = 2,
        heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.identity_proj = nn.Sequential(
            nn.LayerNorm(identity_dim),
            nn.Linear(identity_dim, hidden, bias=False),
        )
        self.shape_proj = nn.Linear(shape_dim, hidden, bias=False)
        self.scalar_proj = nn.Sequential(
            nn.LayerNorm(scalar_dim),
            nn.Linear(scalar_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.roi_dim = roi_dim
        if roi_dim > 0:
            self.roi_proj = nn.Sequential(
                nn.LayerNorm(roi_dim),
                nn.Linear(roi_dim, hidden, bias=False),
            )
            self.roi_gate = nn.Linear(1, hidden)
        else:
            self.roi_proj = None
            self.roi_gate = None
        self.token_norm = nn.LayerNorm(hidden)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=hidden * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=layers, enable_nested_tensor=False
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.utility_head = nn.Linear(hidden, 1)
        self.quality_head = nn.Linear(hidden, 1)
        self.identity_head = nn.Linear(hidden, 1)
        self.presence_head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def encode(
        self,
        identity: torch.Tensor,
        shape: torch.Tensor,
        scalar: torch.Tensor,
        roi: torch.Tensor | None = None,
        roi_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tokens = (
            self.identity_proj(identity)
            + self.shape_proj(shape)
            + self.scalar_proj(scalar)
        )
        if self.roi_proj is not None:
            if roi is None or roi_valid is None:
                raise ValueError("ROI model requires roi and roi_valid")
            tokens = tokens + self.roi_gate(
                roi_valid[..., None].float()
            ) + self.roi_proj(roi) * roi_valid[..., None].float()
        tokens = self.token_norm(tokens)
        return self.encoder(tokens)

    def forward(
        self,
        identity: torch.Tensor,
        shape: torch.Tensor,
        scalar: torch.Tensor,
        roi: torch.Tensor | None = None,
        roi_valid: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        tokens = self.encode(identity, shape, scalar, roi, roi_valid)
        out = self.head(tokens)
        presence = self.presence_head(
            out.detach()
        ).squeeze(-1).amax(dim=1)
        return (
            self.utility_head(out).squeeze(-1),
            self.quality_head(out).squeeze(-1),
            self.identity_head(out).squeeze(-1),
            presence,
        )


def _standardize_scalars(
    static: np.ndarray,
    temporal: np.ndarray,
    clip: np.ndarray,
    fit_rows: np.ndarray,
) -> tuple[np.ndarray, dict]:
    scalars = np.concatenate([static, temporal, clip], axis=-1).astype(
        np.float32
    )
    values = scalars[fit_rows].reshape(-1, scalars.shape[-1])
    mean = values.mean(0)
    std = values.std(0) + 1e-5
    scalars = np.clip((scalars - mean) / std, -5.0, 5.0)
    return scalars.astype(np.float32), {
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
    }


def _candidate_permutations(
    batch_size: int,
    device: torch.device,
    generator: torch.Generator,
) -> torch.Tensor:
    perms = []
    for _ in range(batch_size):
        tail = torch.randperm(3, generator=generator, device=device) + 1
        perms.append(torch.cat([torch.zeros(1, dtype=torch.long, device=device), tail]))
    return torch.stack(perms)


def _gather_candidates(tensor: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    index = perm.reshape(perm.shape[0], 4, *([1] * (tensor.ndim - 2)))
    if tensor.ndim == 2:
        index = perm
    return torch.gather(tensor, 1, index.expand_as(tensor))


def _pairwise_loss(
    scores: torch.Tensor,
    jf: torch.Tensor,
    margin: float = 0.5,
) -> torch.Tensor:
    losses = []
    for i in range(4):
        for j in range(i + 1, 4):
            diff = jf[:, i] - jf[:, j]
            keep = diff.abs() > margin
            if not keep.any():
                continue
            sign = torch.sign(diff[keep])
            losses.append(F.softplus(-sign * (scores[keep, i] - scores[keep, j])).mean())
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def _task_macro(
    values: np.ndarray,
    frame_task: np.ndarray,
    selected_task: np.ndarray | None = None,
) -> float:
    if selected_task is None:
        selected_task = frame_task
    task_ids = sorted(set(selected_task.tolist()))
    out = []
    for task in task_ids:
        mask = selected_task == task
        out.append(float(values[mask].mean()))
    return float(np.mean(out)) if out else 0.0


def _evaluate_arrays(
    scores: np.ndarray,
    jf: np.ndarray,
    gt_present: np.ndarray,
    nonempty: np.ndarray,
    frame_task: np.ndarray,
    frame_pos: np.ndarray,
    task_ids: np.ndarray,
    threshold: float,
) -> dict:
    relative = scores[:, 1:] - scores[:, 0:1]
    best = relative.argmax(1)
    best_score = relative[np.arange(len(relative)), best]
    chosen = np.where(best_score > threshold, best + 1, 0)
    selected_jf = jf[np.arange(len(jf)), chosen]
    base = _task_macro(jf[:, 0], frame_task)
    policy = _task_macro(selected_jf, frame_task)
    labels = []
    values = []
    for c in range(3):
        usable = np.abs(jf[:, c + 1] - jf[:, 0]) > 0.5
        labels.append((jf[usable, c + 1] > jf[usable, 0]).astype(int))
        values.append(relative[usable, c])
    y = np.concatenate(labels) if labels else np.zeros(0, dtype=int)
    s = np.concatenate(values) if values else np.zeros(0)
    auc = (
        float(roc_auc_score(y, s))
        if len(y) and np.unique(y).size == 2
        else float("nan")
    )
    triggered = chosen != 0
    gain = selected_jf[triggered] - jf[triggered, 0]
    return {
        "frames": int(len(jf)),
        "tasks": int(len(set(frame_task.tolist()))),
        "base_task_macro_jf": base,
        "policy_task_macro_jf": policy,
        "delta_task_macro_jf": policy - base,
        "trigger_rate": float(triggered.mean()) if len(triggered) else 0.0,
        "triggered_mean_delta": float(gain.mean()) if len(gain) else 0.0,
        "wins_gt_0_5": int(np.sum(gain > 0.5)),
        "losses_lt_minus_0_5": int(np.sum(gain < -0.5)),
        "candidate_relative_auroc": auc,
        "threshold": float(threshold),
    }


def _choose_threshold(
    scores: np.ndarray,
    jf: np.ndarray,
    gt_present: np.ndarray,
    nonempty: np.ndarray,
    frame_task: np.ndarray,
    frame_pos: np.ndarray,
    frame_domain: np.ndarray,
) -> tuple[float, dict]:
    relative = scores[:, 1:] - scores[:, 0:1]
    best = relative.max(1)
    values = np.unique(
        np.r_[
            np.quantile(
                best,
                np.linspace(0.50, 0.995, 32),
            ),
            np.inf,
        ]
    )
    best_candidate = None
    best_key = None
    per_domain = {}
    domains = sorted(set(frame_domain.tolist()))
    for threshold in values:
        deltas = {}
        for domain in domains:
            mask = frame_domain == domain
            metric = _evaluate_arrays(
                scores[mask],
                jf[mask],
                gt_present[mask],
                nonempty[mask],
                frame_task[mask],
                frame_pos[mask],
                np.asarray([domain]),
                float(threshold),
            )
            deltas[domain] = metric["delta_task_macro_jf"]
        min_delta = min(deltas.values()) if deltas else -1e9
        mean_delta = float(np.mean(list(deltas.values()))) if deltas else -1e9
        key = (min_delta, mean_delta, -float(threshold))
        if best_key is None or key > best_key:
            best_key = key
            best_candidate = float(threshold)
            per_domain = deltas
    return best_candidate, per_domain


def _load_dataset(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as z:
        return {key: z[key] for key in z.files}


def _load_roi(
    path: Path,
    frame_count: int,
    roi: np.ndarray | None = None,
    valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=True) as z:
        rows = z["row"].astype(np.int64)
        candidates = z["candidate"].astype(np.int64)
        cls = z["cls"].astype(np.float32)
        masked = z["masked"].astype(np.float32)
    if cls.shape != masked.shape or len(rows) != len(cls):
        raise RuntimeError("ROI feature shape mismatch")
    dim = cls.shape[-1]
    if roi is None:
        roi = np.zeros((frame_count, 4, dim * 2), dtype=np.float32)
    if valid is None:
        valid = np.zeros((frame_count, 4), dtype=bool)
    if roi.shape[-1] != dim * 2:
        raise RuntimeError(("ROI dim mismatch", path, roi.shape[-1], dim * 2))
    roi[rows, candidates, :dim] = cls
    roi[rows, candidates, dim:] = masked
    valid[rows, candidates] = True
    return roi, valid


def _load_history_candidate(
    path: Path,
    frame_count: int,
) -> np.ndarray:
    with np.load(path, allow_pickle=True) as z:
        values = z["features"].astype(np.float32)
    if values.shape != (frame_count, 16):
        raise RuntimeError(("history feature shape mismatch", values.shape))
    out = np.zeros((frame_count, 4, 8), dtype=np.float32)
    out[:, :, 0] = values[:, 0:1]
    out[:, :, 1] = values[:, 1:2]
    out[:, :, 2] = values[:, 2:3]
    out[:, 0, 3] = values[:, 0]
    out[:, 0, 4] = values[:, 0]
    for candidate in range(1, 4):
        out[:, candidate, 3] = values[:, 2 + candidate]
        out[:, candidate, 4] = values[:, 5 + candidate]
        out[:, candidate, 5] = values[:, 11 + candidate]
    out[:, :, 6] = values[:, 11:12]
    out[:, :, 7] = values[:, 15:16]
    return out


def _make_weights(
    frame_rows: np.ndarray,
    frame_task: np.ndarray,
    task_domain: np.ndarray,
    task_frames: np.ndarray,
) -> np.ndarray:
    domains = task_domain[frame_task[frame_rows]]
    unique_domains = sorted(set(domains.tolist()))
    domain_tasks = {
        domain: set(
            task_id
            for task_id in frame_task[frame_rows][domains == domain].tolist()
        )
        for domain in unique_domains
    }
    weights = []
    for row, task in zip(frame_rows.tolist(), frame_task[frame_rows].tolist()):
        domain = str(task_domain[task])
        weights.append(
            1.0
            / max(len(unique_domains), 1)
            / max(len(domain_tasks[domain]), 1)
            / max(int(task_frames[task]), 1)
        )
    weights = np.asarray(weights, dtype=np.float64)
    return weights / max(float(weights.sum()), 1e-12)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--roi-features", type=Path, action="append", default=None
    )
    parser.add_argument("--history-features", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--steps-per-epoch", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--action-loss-weight", type=float, default=0.0)
    parser.add_argument("--action-batch-size", type=int, default=32)
    parser.add_argument(
        "--action-negative-weight", type=float, default=1.5
    )
    parser.add_argument("--presence-loss-weight", type=float, default=0.0)
    parser.add_argument(
        "--presence-base-empty-weight", type=float, default=4.0
    )
    parser.add_argument(
        "--drop-static-name", action="append", default=None
    )
    parser.add_argument("--drop-clip", action="store_true")
    parser.add_argument("--drop-clip-diff", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--save-fold-models", action="store_true")
    parser.add_argument(
        "--train-domain", action="append", default=None
    )
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.smoke_test:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = CandidateSetRanker(
            16,
            8,
            12,
            roi_dim=8,
            hidden=32,
            layers=1,
            heads=4,
            dropout=0.0,
        ).to(device).eval()
        identity = F.normalize(torch.randn(2, 4, 16, device=device), dim=-1)
        shape = torch.randn(2, 4, 8, device=device)
        scalar = torch.randn(2, 4, 12, device=device)
        roi = torch.randn(2, 4, 8, device=device)
        roi_valid = torch.ones(2, 4, dtype=torch.bool, device=device)
        with torch.no_grad():
            base = model(identity, shape, scalar, roi, roi_valid)[0]
            perm = torch.tensor([[0, 3, 1, 2], [0, 2, 3, 1]], device=device)
            permuted = model(
                _gather_candidates(identity, perm),
                _gather_candidates(shape, perm),
                _gather_candidates(scalar, perm),
                _gather_candidates(roi, perm),
                _gather_candidates(roi_valid, perm),
            )[0]
            expected = _gather_candidates(base, perm)
            error = float((permuted - expected).abs().max())
        print(json.dumps({"smoke_permutation_error": error}))
        if error > 1e-5:
            raise RuntimeError(("permutation equivariance failed", error))
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training")
    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = _load_dataset(args.dataset)
    frame_task = data["frame_task"].astype(np.int64)
    frame_pos = data["frame_pos"].astype(np.int64)
    task_domain = data["task_domain"].astype(str)
    task_split = data["task_split"].astype(str)
    task_fold = data["task_fold"].astype(np.int64)
    task_frames = data["task_frames"].astype(np.int64)
    frame_domain = task_domain[frame_task]
    frame_fold = task_fold[frame_task]
    frame_split = task_split[frame_task]
    is_train_pool = (
        ((frame_domain == "mevis_train529") & (frame_split == "oof"))
        | ((frame_domain != "mevis_train529") & (frame_split == "train"))
    ) & (frame_fold >= 0)
    if args.train_domain:
        is_train_pool &= np.isin(
            frame_domain, np.asarray(args.train_domain)
        )
    all_rows = np.flatnonzero(is_train_pool)
    if len(all_rows) == 0:
        raise RuntimeError("no training rows")
    if set(frame_fold[all_rows].tolist()) != set(range(5)):
        raise RuntimeError(("expected folds 0..4", np.unique(frame_fold[all_rows])))

    identity = data["identity"].astype(np.float32)
    identity = identity - identity.mean(axis=1, keepdims=True)
    identity = identity / np.maximum(
        np.linalg.norm(identity, axis=-1, keepdims=True), 1e-8
    )
    shape = data["shape"].astype(np.float32)
    static = data["static"].astype(np.float32)
    static_names = data["static_names"].astype(str).tolist()
    dropped = set(args.drop_static_name or [])
    static_keep_indices = np.asarray(
        [
            index
            for index, name in enumerate(static_names)
            if name not in dropped
        ],
        dtype=np.int64,
    )
    if len(static_keep_indices) == 0:
        raise RuntimeError("all static features dropped")
    static = static[:, :, static_keep_indices]
    temporal = data["temporal"].astype(np.float32)
    clip = data["clip"].astype(np.float32)
    clip_mode = "raw_plus_center"
    if args.drop_clip:
        clip = np.zeros(
            (len(clip), 4, 0), dtype=np.float32
        )
        clip_mode = "none"
    elif args.drop_clip_diff:
        clip_mode = "raw"
    else:
        clip = np.concatenate(
            [clip, clip - clip.mean(axis=1, keepdims=True)], axis=-1
        )
    if args.history_features is not None:
        static = np.concatenate(
            [
                static,
                _load_history_candidate(
                    args.history_features, len(static)
                ),
            ],
            axis=-1,
        )
    jf = data["branch_jf"].astype(np.float32)
    gt_present = data["gt_present"].astype(bool)
    nonempty = static[:, :, 0] > 0.5
    roi = None
    roi_valid = None
    roi_dim = 0
    for roi_path in args.roi_features or []:
        roi, roi_valid = _load_roi(
            roi_path, len(jf), roi=roi, valid=roi_valid
        )
        roi_dim = roi.shape[-1]

    oof_scores = np.full((len(jf), 4), np.nan, dtype=np.float32)
    oof_presence = np.full(len(jf), np.nan, dtype=np.float32)
    oof_choose = np.full(len(jf), -1, dtype=np.int16)
    fold_reports = []
    thresholds = []
    inner_score_parts = []
    inner_row_parts = []
    for held_fold in range(5):
        inner_fold = (held_fold + 1) % 5
        fit_rows = all_rows[
            (frame_fold[all_rows] != held_fold)
            & (frame_fold[all_rows] != inner_fold)
        ]
        inner_rows = all_rows[frame_fold[all_rows] == inner_fold]
        val_rows = all_rows[frame_fold[all_rows] == held_fold]
        scalar, stats = _standardize_scalars(
            static, temporal, clip, fit_rows
        )
        scalars = np.concatenate(
            [scalar, np.eye(4, dtype=np.float32)[None, :, :].repeat(len(jf), axis=0)],
            axis=-1,
        )
        args_dims = {
            "identity_dim": identity.shape[-1],
            "shape_dim": shape.shape[-1],
            "scalar_dim": scalars.shape[-1],
        }
        model = CandidateSetRanker(
            **args_dims,
            roi_dim=roi_dim,
            hidden=args.hidden,
            layers=args.layers,
            heads=args.heads,
            dropout=args.dropout,
        ).to(device)
        opt = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        probabilities = _make_weights(
            fit_rows, frame_task, task_domain, task_frames
        )
        action_fit_rows = fit_rows[
            nonempty[fit_rows, 0] == False  # noqa: E712
        ]
        action_probabilities = (
            _make_weights(
                action_fit_rows, frame_task, task_domain, task_frames
            )
            if len(action_fit_rows)
            else None
        )
        rng = np.random.default_rng(args.seed + held_fold)
        generator = torch.Generator(device=device)
        generator.manual_seed(args.seed + held_fold)
        best_state = None
        best_inner = None
        best_key = None
        history = []
        for epoch in range(args.epochs):
            model.train()
            losses = []
            for _ in range(args.steps_per_epoch):
                selected = rng.choice(
                    fit_rows, size=args.batch_size, replace=True, p=probabilities
                )
                x_id = torch.from_numpy(identity[selected]).to(device)
                x_shape = torch.from_numpy(shape[selected]).to(device)
                x_scalar = torch.from_numpy(scalars[selected]).to(device)
                y_jf = torch.from_numpy(jf[selected] / 100.0).to(device)
                y_gt = torch.from_numpy(gt_present[selected]).to(device)
                x_nonempty = torch.from_numpy(nonempty[selected]).to(device)
                perm = _candidate_permutations(
                    args.batch_size, device, generator
                )
                x_id = _gather_candidates(x_id, perm)
                x_shape = _gather_candidates(x_shape, perm)
                x_scalar = _gather_candidates(x_scalar, perm)
                y_jf = _gather_candidates(y_jf, perm)
                x_nonempty = _gather_candidates(x_nonempty, perm)
                scores, quality, identity_logit, presence_logit = model(
                    x_id,
                    x_shape,
                    x_scalar,
                    _gather_candidates(
                        torch.from_numpy(roi[selected]).to(device), perm
                    )
                    if roi is not None
                    else None,
                    _gather_candidates(
                        torch.from_numpy(roi_valid[selected]).to(device), perm
                    )
                    if roi_valid is not None
                    else None,
                )
                rank_loss = _pairwise_loss(scores, y_jf * 100.0)
                delta_target = torch.clamp(
                    y_jf[:, 1:] - y_jf[:, 0:1], -0.5, 0.5
                )
                delta_pred = scores[:, 1:] - scores[:, 0:1]
                delta_loss = F.smooth_l1_loss(delta_pred, delta_target)
                quality_loss = F.smooth_l1_loss(quality, y_jf)
                good = (
                    (y_gt[:, None] & x_nonempty & (y_jf >= 0.5))
                    | (~y_gt[:, None] & ~x_nonempty)
                ).float()
                identity_loss = F.binary_cross_entropy_with_logits(
                    identity_logit, good
                )
                presence_weight = torch.where(
                    ~x_nonempty[:, 0],
                    torch.full_like(y_gt.float(), 1.0 + args.presence_base_empty_weight),
                    torch.ones_like(y_gt.float()),
                )
                presence_each = F.binary_cross_entropy_with_logits(
                    presence_logit,
                    y_gt.float(),
                    reduction="none",
                )
                presence_loss = (
                    presence_each * presence_weight
                ).sum() / presence_weight.sum()
                loss = (
                    rank_loss
                    + 0.6 * delta_loss
                    + 0.2 * quality_loss
                    + 0.2 * identity_loss
                    + args.presence_loss_weight * presence_loss
                )
                if (
                    args.action_loss_weight > 0.0
                    and len(action_fit_rows)
                ):
                    action_selected = rng.choice(
                        action_fit_rows,
                        size=min(
                            args.action_batch_size,
                            len(action_fit_rows),
                        ),
                        replace=True,
                        p=action_probabilities,
                    )
                    action_jf = torch.from_numpy(
                        jf[action_selected] / 100.0
                    ).to(device)
                    action_scores, _, _, _ = model(
                        torch.from_numpy(
                            identity[action_selected]
                        ).to(device),
                        torch.from_numpy(
                            shape[action_selected]
                        ).to(device),
                        torch.from_numpy(
                            scalars[action_selected]
                        ).to(device),
                        torch.from_numpy(
                            roi[action_selected]
                        ).to(device)
                        if roi is not None
                        else None,
                        torch.from_numpy(
                            roi_valid[action_selected]
                        ).to(device)
                        if roi_valid is not None
                        else None,
                    )
                    best_relative = (
                        action_scores[:, 1:]
                        - action_scores[:, 0:1]
                    ).amax(dim=1)
                    best_gain_jf = (
                        action_jf[:, 1:]
                        - action_jf[:, 0:1]
                    ).amax(dim=1) * 100.0
                    action_target = (
                        best_gain_jf > 0.5
                    ).float()
                    negative_weight = torch.where(
                        action_target > 0.5,
                        torch.ones_like(action_target),
                        torch.full_like(
                            action_target,
                            args.action_negative_weight,
                        ),
                    )
                    action_loss = F.binary_cross_entropy_with_logits(
                        best_relative,
                        action_target,
                        reduction="none",
                    )
                    action_loss = (
                        action_loss * negative_weight
                    ).mean()
                    loss = loss + args.action_loss_weight * action_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                losses.append(float(loss.item()))

            model.eval()
            with torch.no_grad():
                inner_scores = []
                inner_presence = []
                for start in range(0, len(inner_rows), 128):
                    batch_rows = inner_rows[start : start + 128]
                    scores, _, _, presence = model(
                        torch.from_numpy(identity[batch_rows]).to(device),
                        torch.from_numpy(shape[batch_rows]).to(device),
                        torch.from_numpy(scalars[batch_rows]).to(device),
                        torch.from_numpy(roi[batch_rows]).to(device)
                        if roi is not None
                        else None,
                        torch.from_numpy(roi_valid[batch_rows]).to(device)
                        if roi_valid is not None
                        else None,
                    )
                    inner_scores.append(scores.cpu().numpy())
                    inner_presence.append(presence.cpu().numpy())
                inner_scores = np.concatenate(inner_scores, axis=0)
                inner_presence = np.concatenate(
                    inner_presence, axis=0
                )
                inner_jf = jf[inner_rows]
                inner_y = inner_jf / 100.0
                inner_jt = torch.from_numpy(inner_y).to(device)
                inner_st = torch.from_numpy(inner_scores).to(device)
                inner_loss = float(
                    (
                        _pairwise_loss(inner_st, inner_jt * 100.0)
                        + 0.6
                        * F.smooth_l1_loss(
                            inner_st[:, 1:] - inner_st[:, 0:1],
                            torch.clamp(
                                inner_jt[:, 1:] - inner_jt[:, 0:1],
                                -0.5,
                                0.5,
                            ),
                        )
                    ).item()
                )
                if args.presence_loss_weight > 0.0:
                    inner_presence_weight = torch.where(
                        torch.from_numpy(
                            nonempty[inner_rows, 0]
                        ).to(device),
                        torch.ones(len(inner_rows), device=device),
                        torch.full(
                            (len(inner_rows),),
                            1.0 + args.presence_base_empty_weight,
                            device=device,
                        ),
                    )
                    inner_presence_each = (
                        F.binary_cross_entropy_with_logits(
                            torch.from_numpy(
                                inner_presence
                            ).to(device),
                            torch.from_numpy(
                                gt_present[inner_rows].astype(
                                    np.float32
                                )
                            ).to(device),
                            reduction="none",
                        )
                    )
                    inner_presence_loss = float(
                        (
                            inner_presence_each
                            * inner_presence_weight
                        ).sum().item()
                        / inner_presence_weight.sum().item()
                    )
                    inner_loss += (
                        args.presence_loss_weight
                        * inner_presence_loss
                    )
                if args.action_loss_weight > 0.0:
                    action_mask = nonempty[inner_rows, 0] == False  # noqa: E712
                    if action_mask.any():
                        action_inner = inner_rows[action_mask]
                        action_scores = []
                        for start in range(
                            0, len(action_inner), 128
                        ):
                            batch_rows = action_inner[start : start + 128]
                            score, _, _, _ = model(
                                torch.from_numpy(
                                    identity[batch_rows]
                                ).to(device),
                                torch.from_numpy(
                                    shape[batch_rows]
                                ).to(device),
                                torch.from_numpy(
                                    scalars[batch_rows]
                                ).to(device),
                                torch.from_numpy(
                                    roi[batch_rows]
                                ).to(device)
                                if roi is not None
                                else None,
                                torch.from_numpy(
                                    roi_valid[batch_rows]
                                ).to(device)
                                if roi_valid is not None
                                else None,
                            )
                            action_scores.append(score.cpu().numpy())
                        action_scores = np.concatenate(
                            action_scores, axis=0
                        )
                        action_best = (
                            action_scores[:, 1:]
                            - action_scores[:, 0:1]
                        ).max(axis=1)
                        action_gain_jf = (
                            jf[action_inner, 1:].max(axis=1)
                            - jf[action_inner, 0]
                        )
                        action_target = (
                            action_gain_jf > 0.5
                        ).astype(np.float32)
                        action_weight = np.where(
                            action_target > 0.5,
                            1.0,
                            args.action_negative_weight,
                        ).astype(np.float32)
                        action_each = F.binary_cross_entropy_with_logits(
                            torch.from_numpy(action_best).to(device),
                            torch.from_numpy(action_target).to(device),
                            reduction="none",
                        )
                        action_inner_loss = float(
                            (
                                action_each
                                * torch.from_numpy(
                                    action_weight
                                ).to(device)
                            ).mean().item()
                        )
                        inner_loss += (
                            args.action_loss_weight
                            * action_inner_loss
                        )
            history.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": float(np.mean(losses)),
                    "inner_loss": inner_loss,
                }
            )
            if best_key is None or inner_loss < best_key:
                best_key = inner_loss
                best_inner = inner_loss
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            inner_scores = []
            inner_presence = []
            for start in range(0, len(inner_rows), 128):
                batch_rows = inner_rows[start : start + 128]
                scores, _, _, presence = model(
                    torch.from_numpy(identity[batch_rows]).to(device),
                    torch.from_numpy(shape[batch_rows]).to(device),
                    torch.from_numpy(scalars[batch_rows]).to(device),
                    torch.from_numpy(roi[batch_rows]).to(device)
                    if roi is not None
                    else None,
                    torch.from_numpy(roi_valid[batch_rows]).to(device)
                    if roi_valid is not None
                    else None,
                )
                inner_scores.append(scores.cpu().numpy())
                inner_presence.append(presence.cpu().numpy())
            inner_scores = np.concatenate(inner_scores, axis=0)
            val_scores = []
            val_presence = []
            for start in range(0, len(val_rows), 128):
                batch_rows = val_rows[start : start + 128]
                scores, _, _, presence = model(
                    torch.from_numpy(identity[batch_rows]).to(device),
                    torch.from_numpy(shape[batch_rows]).to(device),
                    torch.from_numpy(scalars[batch_rows]).to(device),
                    torch.from_numpy(roi[batch_rows]).to(device)
                    if roi is not None
                    else None,
                    torch.from_numpy(roi_valid[batch_rows]).to(device)
                    if roi_valid is not None
                    else None,
                )
                val_scores.append(scores.cpu().numpy())
                val_presence.append(presence.cpu().numpy())
            val_scores = np.concatenate(val_scores, axis=0)
            val_presence = np.concatenate(val_presence, axis=0)
        inner_score_parts.append(inner_scores)
        inner_row_parts.append(inner_rows)
        threshold, inner_domains = _choose_threshold(
            inner_scores,
            jf[inner_rows],
            gt_present[inner_rows],
            nonempty[inner_rows],
            frame_task[inner_rows],
            frame_pos[inner_rows],
            frame_domain[inner_rows],
        )
        thresholds.append(float(threshold))
        oof_scores[val_rows] = val_scores
        oof_presence[val_rows] = val_presence
        relative_val = val_scores[:, 1:] - val_scores[:, 0:1]
        best = relative_val.argmax(1)
        best_score = relative_val[np.arange(len(relative_val)), best]
        oof_choose[val_rows] = np.where(best_score > threshold, best + 1, 0)
        val_report = _evaluate_arrays(
            val_scores,
            jf[val_rows],
            gt_present[val_rows],
            nonempty[val_rows],
            frame_task[val_rows],
            frame_pos[val_rows],
            np.asarray([held_fold]),
            threshold,
        )
        val_report["held_fold"] = held_fold
        val_report["inner_domains"] = inner_domains
        val_report["history"] = history
        fold_reports.append(val_report)
        if args.save_fold_models:
            torch.save(
                {
                    "model": best_state,
                    "stats": {
                        "mean": stats["mean"].astype(np.float32),
                        "std": stats["std"].astype(np.float32),
                    },
                    "fold": held_fold,
                    "identity_dim": int(identity.shape[-1]),
                    "shape_dim": int(shape.shape[-1]),
                    "scalar_dim": int(scalars.shape[-1]),
                    "roi_dim": int(roi_dim),
                    "hidden": int(args.hidden),
                    "layers": int(args.layers),
                    "heads": int(args.heads),
                    "dropout": float(args.dropout),
                    "action_loss_weight": float(args.action_loss_weight),
                    "presence_loss_weight": float(
                        args.presence_loss_weight
                    ),
                    "static_keep_indices": static_keep_indices.astype(
                        np.int32
                    ),
                    "clip_mode": clip_mode,
                },
                args.out_dir / f"fold_{held_fold}.pt",
            )
        print(json.dumps(val_report), flush=True)

    valid_rows = np.flatnonzero(~np.isnan(oof_scores[:, 0]))
    inner_scores_all = np.concatenate(inner_score_parts, axis=0)
    inner_rows_all = np.concatenate(inner_row_parts, axis=0)
    overall_threshold, global_inner_domains = _choose_threshold(
        inner_scores_all,
        jf[inner_rows_all],
        gt_present[inner_rows_all],
        nonempty[inner_rows_all],
        frame_task[inner_rows_all],
        frame_pos[inner_rows_all],
        frame_domain[inner_rows_all],
    )
    overall = _evaluate_arrays(
        oof_scores[valid_rows],
        jf[valid_rows],
        gt_present[valid_rows],
        nonempty[valid_rows],
        frame_task[valid_rows],
        frame_pos[valid_rows],
        np.asarray([0]),
        overall_threshold,
    )
    by_domain = {}
    for domain in sorted(set(frame_domain[valid_rows].tolist())):
        mask = frame_domain[valid_rows] == domain
        if not mask.any():
            continue
        domain_threshold = overall_threshold
        by_domain[domain] = _evaluate_arrays(
            oof_scores[valid_rows][mask],
            jf[valid_rows][mask],
            gt_present[valid_rows][mask],
            nonempty[valid_rows][mask],
            frame_task[valid_rows][mask],
            frame_pos[valid_rows][mask],
            np.asarray([domain]),
            domain_threshold,
        )
    report = {
        "version": "p1_candidate_selector_v1_setwise_multidomain",
        "protocol": {
            "folds": 5,
            "grouping": "video-isolated task folds",
            "inner_fold": "(held_fold + 1) % 5",
            "domain_balancing": True,
            "candidate_augmentation": "permute slots 1/2/3; Base slot fixed",
            "target_domains_used_for_tuning": False,
            "train_domains": (
                sorted(args.train_domain)
                if args.train_domain
                else sorted(set(frame_domain[all_rows].tolist()))
            ),
        },
        "args": {
            key: (
                [str(item) for item in value]
                if isinstance(value, (list, tuple))
                else str(value)
                if isinstance(value, Path)
                else value
            )
            for key, value in vars(args).items()
        },
        "thresholds_by_fold": thresholds,
        "global_inner_threshold": overall_threshold,
        "global_inner_domains": global_inner_domains,
        "overall": overall,
        "by_domain": by_domain,
        "folds": fold_reports,
    }
    (args.out_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    np.savez_compressed(
        args.out_dir / "oof.npz",
        scores=oof_scores[valid_rows],
        choose=oof_choose[valid_rows],
        presence=oof_presence[valid_rows],
        rows=valid_rows,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "folds"}, indent=2))


if __name__ == "__main__":
    main()
