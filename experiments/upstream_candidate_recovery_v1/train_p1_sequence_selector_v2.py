#!/usr/bin/env python3
"""Low-capacity K=8 temporal selector trained on folds1-4 only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import train_p1_window_branch_selector_v1 as common
import train_p1_window_selector_v3 as v3


SEQUENCE_CACHE = (
    common.REMOTE_RECOVERY
    / "ref_joint/p1_sequence_features_v1.npy"
)


class LeanSequenceSelector(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden: int = 40,
        dropout: float = 0.30,
    ):
        super().__init__()
        self.feature_dropout = nn.Dropout(0.20)
        self.input_norm = nn.LayerNorm(input_dim)
        self.token_proj = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.time_embedding = nn.Parameter(
            torch.randn(8, hidden) * 0.02
        )
        self.branch_embedding = nn.Embedding(4, hidden)
        temporal_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=4,
            dim_feedforward=hidden * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            temporal_layer,
            num_layers=1,
            enable_nested_tensor=False,
        )
        self.temporal_score = nn.Linear(hidden, 1)
        branch_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=4,
            dim_feedforward=hidden * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.branch_encoder = nn.TransformerEncoder(
            branch_layer,
            num_layers=1,
            enable_nested_tensor=False,
        )
        self.branch_head = nn.Sequential(
            nn.LayerNorm(hidden * 3),
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.keep_head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        features: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.feature_dropout(features)
        bsz, t_count, branch_count, _ = features.shape
        x = self.input_norm(features)
        x = self.token_proj(x)
        x = (
            x
            + self.time_embedding[:t_count][None, :, None, :]
        )
        x = x.permute(0, 2, 1, 3).reshape(
            bsz * branch_count, t_count, -1
        )
        time_valid = valid[:, None, :].expand(
            -1, branch_count, -1
        ).reshape(bsz * branch_count, t_count)
        encoded = self.temporal_encoder(
            x, src_key_padding_mask=~time_valid
        )
        time_logits = self.temporal_score(encoded).squeeze(-1)
        time_logits = time_logits.masked_fill(~time_valid, -1e9)
        time_weight = torch.softmax(time_logits, dim=-1)
        pooled = torch.sum(
            encoded * time_weight[..., None], dim=1
        ).reshape(bsz, branch_count, -1)
        branch_ids = torch.arange(
            branch_count, device=features.device
        )
        pooled = pooled + self.branch_embedding(branch_ids)[None]
        pooled = self.branch_encoder(pooled)
        context = pooled.mean(dim=1, keepdim=True).expand_as(pooled)
        branch_score = self.branch_head(
            torch.cat(
                [pooled, context, pooled - context], dim=-1
            )
        ).squeeze(-1)
        global_context = pooled.mean(dim=1)
        keep_score = self.keep_head(global_context).squeeze(-1)
        return branch_score, keep_score


def feature_indices(mode: str) -> np.ndarray:
    if mode == "dyn":
        return np.arange(0, 40)
    if mode == "dyn_traj":
        return np.concatenate([np.arange(0, 40), np.arange(246, 313)])
    if mode == "dyn_traj_flow":
        return np.concatenate([np.arange(0, 40), np.arange(206, 313)])
    if mode == "dyn_traj_base":
        return np.concatenate(
            [np.arange(0, 40), np.arange(246, 313), np.arange(313, 393)]
        )
    raise ValueError(mode)


@torch.inference_mode()
def infer(
    model: LeanSequenceSelector,
    sequence: np.ndarray,
    valid: np.ndarray,
    indices: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    branch_scores = []
    keep_scores = []
    for start in range(0, len(indices), 256):
        batch = indices[start : start + 256]
        x = np.clip(
            (sequence[batch] - mean) / std, -10.0, 10.0
        ).astype(np.float32)
        branch_score, keep_score = model(
            torch.from_numpy(x).to(device),
            torch.from_numpy(valid[batch]).to(device),
        )
        branch_scores.append(branch_score.cpu().numpy())
        keep_scores.append(keep_score.cpu().numpy())
    return (
        np.concatenate(branch_scores, axis=0),
        np.concatenate(keep_scores, axis=0),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument(
        "--config",
        choices=[
            "dyn_cls",
            "dyn_traj_cls",
            "dyn_traj_rank",
            "dyn_traj_flow_cls",
            "dyn_traj_base_cls",
        ],
        required=True,
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument(
        "--snapshots", type=int, nargs="+", default=[20, 40, 60]
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=(
            common.REMOTE_RECOVERY
            / "ref_joint/p1_sequence_selector_v2"
        ),
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    data = v3.load_data(
        common.DEFAULT_CACHE,
        common.DEFAULT_PACKED,
        v3.TRAJECTORY,
    )
    full_sequence = np.load(
        SEQUENCE_CACHE, mmap_mode="r"
    )
    mode = (
        args.config.split("_")[0]
        if args.config.startswith("dyn_cls")
        else "dyn_traj"
    )
    if args.config == "dyn_cls":
        mode = "dyn"
    elif args.config == "dyn_traj_flow_cls":
        mode = "dyn_traj_flow"
    elif args.config == "dyn_traj_base_cls":
        mode = "dyn_traj_base"
    indices = feature_indices(mode)
    sequence = np.asarray(
        full_sequence[..., indices], dtype=np.float32
    )
    folds = [1, 2, 3, 4]
    held = args.fold
    if held not in folds:
        raise ValueError(held)
    train_indices = np.flatnonzero(
        np.isin(
            data["folds"],
            [fold for fold in folds if fold != held],
        )
    )
    predict_indices = np.flatnonzero(data["folds"] == held)
    valid = data["valid"].astype(bool)

    valid_mask = valid[train_indices][:, :, None, None]
    sum_values = (
        sequence[train_indices].astype(np.float64) * valid_mask
    ).sum(axis=(0, 1, 2), keepdims=True)
    sum_squares = (
        sequence[train_indices].astype(np.float64) ** 2 * valid_mask
    ).sum(axis=(0, 1, 2), keepdims=True)
    count = float(valid_mask.sum() * 4)
    mean = (sum_values / count).astype(np.float32)
    std = np.sqrt(
        np.maximum(sum_squares / count - mean.astype(np.float64) ** 2, 1e-8)
    ).astype(np.float32)
    std = np.maximum(std, 1e-4)

    normalized = np.clip(
        (sequence - mean) / std, -10.0, 10.0
    ).astype(np.float32)
    model = LeanSequenceSelector(normalized.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=5e-4, weight_decay=0.05
    )
    best_branch = data["branch_mean_delta"][
        train_indices
    ].argmax(axis=1)
    best_positive = (
        data["branch_mean_delta"][train_indices].max(axis=1)
        > 0.5
    )
    class_target = np.where(
        best_positive, best_branch + 1, 0
    ).astype(np.int64)
    sample_weight = data["window_weight"][train_indices].copy()
    sample_weight /= max(float(sample_weight.mean()), 1e-12)
    if args.config.endswith("_cls") and "base" not in args.config:
        counts = np.bincount(class_target, minlength=5).astype(np.float64)
        class_weight = len(class_target) / (
            5.0 * np.maximum(counts, 1.0)
        )
        sample_weight *= class_weight[class_target]
        sample_weight /= max(float(sample_weight.mean()), 1e-12)

    train_x = torch.from_numpy(normalized[train_indices])
    train_valid = torch.from_numpy(valid[train_indices])
    class_t = torch.from_numpy(class_target)
    weight_t = torch.from_numpy(sample_weight.astype(np.float32))
    winner_t = torch.from_numpy(best_branch)
    positive_t = torch.from_numpy(best_positive)
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    snapshots = {}
    model.train()
    for epoch in range(1, args.epochs + 1):
        permutation = torch.randperm(
            len(train_indices), generator=generator
        )
        total_loss = 0.0
        for start in range(0, len(train_indices), 64):
            batch = permutation[start : start + 64]
            branch_score, keep_score = model(
                train_x[batch].to(device),
                train_valid[batch].to(device),
            )
            logits = torch.cat(
                [keep_score[:, None], branch_score], dim=1
            )
            ce = F.cross_entropy(
                logits,
                class_t[batch].to(device),
                reduction="none",
            )
            weights = weight_t[batch].to(device)
            loss = (ce * weights).mean()
            if args.config == "dyn_traj_rank":
                positive = positive_t[batch].to(device)
                if positive.any():
                    rows = torch.nonzero(
                        positive, as_tuple=False
                    ).squeeze(-1)
                    winners = winner_t[batch].to(device)[rows]
                    winner_score = branch_score[
                        rows, winners
                    ][:, None]
                    mask = torch.ones(
                        (len(rows), 4),
                        dtype=torch.bool,
                        device=device,
                    )
                    mask[
                        torch.arange(len(rows), device=device),
                        winners,
                    ] = False
                    ranking = F.softplus(
                        -(winner_score - branch_score[rows])[mask]
                    ).mean()
                    loss = loss + 0.15 * ranking
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch)
        if epoch in args.snapshots:
            branch_score, keep_score = infer(
                model,
                sequence,
                valid,
                predict_indices,
                mean,
                std,
                device,
            )
            snapshots[f"epoch_{epoch}_branch"] = branch_score
            snapshots[f"epoch_{epoch}_keep"] = keep_score
            print(
                json.dumps(
                    {
                        "config": args.config,
                        "fold": held,
                        "epoch": epoch,
                        "loss": total_loss / len(train_indices),
                    }
                ),
                flush=True,
            )
            model.train()

    output_dir = args.output_root / args.config
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"fold_{held}.npz"
    np.savez_compressed(
        output,
        indices=predict_indices,
        snapshots=np.asarray(
            sorted(
                int(key.split("_")[1])
                for key in snapshots
                if key.endswith("_branch")
            ),
            dtype=np.int64,
        ),
        **snapshots,
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "config": args.config,
                "fold": held,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
