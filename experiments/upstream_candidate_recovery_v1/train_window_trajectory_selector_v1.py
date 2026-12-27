#!/usr/bin/env python3
"""Train a symmetric 16-trajectory selector over causal K=8 windows."""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


REMOTE_RECOVERY = Path(
    "/mnt/data0/qiaomai/Documents/reports/upstream_candidate_recovery_v1"
)
WINDOW_DIRS = (
    REMOTE_RECOVERY / "ref_joint/window_traj_c3_f01",
    REMOTE_RECOVERY / "ref_joint/window_traj_c3_f2",
    REMOTE_RECOVERY / "ref_joint/window_traj_c3_f3",
    REMOTE_RECOVERY / "ref_joint/window_traj_c3_f4",
)
FRAME_CACHE = (
    REMOTE_RECOVERY
    / "ref_joint/cache_true_oof_all5_c3/cache_00.npz"
)


def load_windows(dirs: tuple[Path, ...]) -> dict[str, np.ndarray]:
    arrays = []
    for directory in dirs:
        paths = sorted(directory.glob("windows_*.npz"))
        if not paths:
            raise RuntimeError(("no windows", directory))
        arrays.extend(np.load(path, allow_pickle=False) for path in paths)
    keys = list(arrays[0].files)
    merged = {
        key: np.concatenate([array[key] for array in arrays], axis=0)
        for key in keys
    }
    order = np.lexsort((merged["owner_start"], merged["global_tid"]))
    merged = {key: value[order] for key, value in merged.items()}
    unique = {
        (int(tid), int(start))
        for tid, start in zip(
            merged["global_tid"], merged["owner_start"]
        )
    }
    if len(unique) != len(merged["global_tid"]):
        raise RuntimeError(
            ("duplicate windows", len(unique), len(merged["global_tid"]))
        )
    covered = set()
    for tid, positions, owned in zip(
        merged["global_tid"],
        merged["positions"],
        merged["owned"],
    ):
        for pos in positions[owned].tolist():
            key = (int(tid), int(pos))
            if key in covered:
                raise RuntimeError(("duplicate owned frame", key))
            covered.add(key)
    if len(covered) != 28247:
        raise RuntimeError(("frame coverage", len(covered)))
    return merged


def resolve_frame_metadata() -> dict[tuple[int, int], dict]:
    with np.load(FRAME_CACHE, allow_pickle=False) as data:
        return {
            (int(tid), int(pos)): {
                "gt_present": bool(present),
                "fold": int(fold),
            }
            for tid, pos, present, fold in zip(
                data["global_tid"],
                data["pos"],
                data["gt_present"],
                data["fold"],
            )
        }


def window_labels(
    data: dict[str, np.ndarray],
) -> np.ndarray:
    owned = data["owned"].astype(np.float32)
    gain = (
        data["query_jf"].astype(np.float32)
        - data["p1_jf"].astype(np.float32)[:, :, None]
    )
    cumulative = (gain * owned[:, :, None]).sum(axis=1)
    return np.concatenate(
        [
            np.zeros((len(cumulative), 1), dtype=np.float32),
            cumulative,
        ],
        axis=1,
    )


class WindowTrajectorySelector(nn.Module):
    def __init__(
        self,
        feature_dim: int = 48,
        dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.register_buffer("feature_mean", torch.zeros(feature_dim))
        self.register_buffer("feature_std", torch.ones(feature_dim))
        self.feature_proj = nn.Sequential(
            nn.Linear(feature_dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.type_embedding = nn.Embedding(2, dim)
        self.time_embedding = nn.Parameter(torch.randn(8, dim) * 0.02)
        temporal_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=4,
            dim_feedforward=dim * 2,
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
        self.summary_proj = nn.Sequential(
            nn.Linear(dim * 3, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        set_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=4,
            dim_feedforward=dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.set_encoder = nn.TransformerEncoder(
            set_layer,
            num_layers=1,
            enable_nested_tensor=False,
        )
        self.choice_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )
        self.gain_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )

    def forward(self, features: torch.Tensor):
        # features: [B, T, 16, F]
        features = features.permute(0, 2, 1, 3)
        x = (
            features - self.feature_mean
        ) / self.feature_std.clamp_min(1e-4)
        x = x.clamp(-12.0, 12.0)
        bsz, traj_count, t_count, _ = x.shape
        x = self.feature_proj(x)
        is_p1 = torch.zeros(
            traj_count,
            dtype=torch.long,
            device=x.device,
        )
        is_p1[0] = 1
        x = (
            x
            + self.type_embedding(is_p1)[None, :, None, :]
            + self.time_embedding[
                :t_count
            ].unsqueeze(0).unsqueeze(0)
        )
        x = x.reshape(bsz * traj_count, t_count, -1)
        x = self.temporal_encoder(x).reshape(
            bsz, traj_count, t_count, -1
        )
        summary = torch.cat(
            [
                x.mean(dim=2),
                x.std(dim=2, unbiased=False),
                x.amax(dim=2),
            ],
            dim=-1,
        )
        summary = self.summary_proj(summary)
        encoded = self.set_encoder(summary)
        choice = self.choice_head(encoded).squeeze(-1)
        gain = self.gain_head(encoded).squeeze(-1)
        return choice, gain


@torch.inference_mode()
def infer(
    model,
    features: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    choices = []
    gains = []
    for start in range(0, len(indices), batch_size):
        batch = torch.from_numpy(
            np.asarray(
                features[indices[start : start + batch_size]],
                dtype=np.float32,
            )
        ).to(device)
        choice, gain = model(batch)
        choices.append(choice.cpu().numpy())
        gains.append(gain.cpu().numpy())
    return np.concatenate(choices), np.concatenate(gains)


def policy_metrics(
    data: dict[str, np.ndarray],
    indices: np.ndarray,
    selected: np.ndarray,
    frame_meta: dict[tuple[int, int], dict],
) -> dict:
    p1 = data["p1_jf"][indices].astype(np.float64)
    query = data["query_jf"][indices].astype(np.float64)
    positions = data["positions"][indices]
    owned = data["owned"][indices].astype(bool)
    tids = data["global_tid"][indices]
    chosen = p1.copy()
    query_mask = selected > 0
    rows = np.flatnonzero(query_mask)
    if len(rows):
        q_idx = selected[rows] - 1
        chosen[rows] = query[rows, :, q_idx]
    task_p1 = {}
    task_policy = {}
    frame_deltas = []
    selected_frame_deltas = []
    gt_present_deltas = {True: [], False: []}
    for row in range(len(indices)):
        tid = int(tids[row])
        for t in range(8):
            if not owned[row, t]:
                continue
            pos = int(positions[row, t])
            delta = float(chosen[row, t] - p1[row, t])
            frame_deltas.append(delta)
            if selected[row] > 0:
                selected_frame_deltas.append(delta)
            meta = frame_meta[(tid, pos)]
            gt_present_deltas[bool(meta["gt_present"])].append(
                delta
            )
            task_p1.setdefault(tid, []).append(
                float(p1[row, t])
            )
            task_policy.setdefault(tid, []).append(
                float(chosen[row, t])
            )
    task_ids = sorted(task_p1)
    baseline_macro = float(
        np.mean([np.mean(task_p1[tid]) for tid in task_ids])
    )
    policy_macro = float(
        np.mean([np.mean(task_policy[tid]) for tid in task_ids])
    )
    frame_deltas_np = np.asarray(frame_deltas)
    return {
        "windows": int(len(indices)),
        "frames": int(len(frame_deltas)),
        "baseline_macro_jf": baseline_macro,
        "policy_macro_jf": policy_macro,
        "delta_jf": policy_macro - baseline_macro,
        "switch_window_rate": float(
            (selected > 0).mean()
        ),
        "win_gt_0_5": int((frame_deltas_np > 0.5).sum()),
        "lose_lt_minus_0_5": int(
            (frame_deltas_np < -0.5).sum()
        ),
        "tie_le_0_5": int(
            (np.abs(frame_deltas_np) <= 0.5).sum()
        ),
        "selected_frame_delta_mean": float(
            np.mean(selected_frame_deltas)
        )
        if selected_frame_deltas
        else 0.0,
        "gt_present_delta_mean": float(
            np.mean(gt_present_deltas[True])
        )
        if gt_present_deltas[True]
        else 0.0,
        "gt_absent_delta_mean": float(
            np.mean(gt_present_deltas[False])
        )
        if gt_present_deltas[False]
        else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--positive-margin", type=float, default=0.0)
    parser.add_argument(
        "--query-choice-weight", type=float, default=3.0
    )
    parser.add_argument(
        "--disable-relative",
        action="store_true",
    )
    parser.add_argument(
        "--window-zscore",
        action="store_true",
    )
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--disable-motion", action="store_true")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device("cuda")

    data = load_windows(WINDOW_DIRS)
    frame_meta = resolve_frame_metadata()
    features = data["traj_features"].astype(np.float32)
    features = np.nan_to_num(
        features, nan=0.0, posinf=2.0, neginf=-100.0
    )
    # P1 masks can have tiny boxes; cap mask/box fill ratio before
    # feature standardization.
    features[:, :, :, 24] = np.clip(
        features[:, :, :, 24], 0.0, 2.0
    )
    if args.window_zscore:
        frame_mean = features.mean(axis=2, keepdims=True)
        frame_std = features.std(axis=2, keepdims=True)
        features = (
            features - frame_mean
        ) / np.where(frame_std < 1e-4, 1.0, frame_std)
    if not args.disable_relative:
        p1_features = features[:, :, 0:1, :]
        features = np.concatenate(
            [features, features - p1_features],
            axis=-1,
        )
    if args.disable_motion:
        # Columns 25:43 hold box/mask motion and velocity.
        features[:, :, :, 25:43] = 0.0
    targets = window_labels(data)
    folds = data["fold"].astype(np.int64)
    train_idx = np.flatnonzero(
        (folds >= 2) & (folds <= 4)
    )
    val_idx = np.flatnonzero(folds == 1)
    test_idx = np.flatnonzero(folds == 0)
    train_features = features[train_idx]
    feature_mean = train_features.mean(axis=(0, 1, 2))
    feature_std = train_features.std(axis=(0, 1, 2))
    feature_std = np.where(feature_std < 1e-4, 1.0, feature_std)

    # Expression-macro weights: each task contributes equally.
    task_owner_counts = {}
    for tid, count in zip(
        data["global_tid"].astype(int),
        data["owner_count"].astype(int),
    ):
        task_owner_counts[int(tid)] = (
            task_owner_counts.get(int(tid), 0) + int(count)
        )
    num_tasks = len(task_owner_counts)
    window_weight = np.asarray(
        [
            float(count)
            / float(
                num_tasks
                * task_owner_counts[int(tid)]
            )
            for tid, count in zip(
                data["global_tid"], data["owner_count"]
            )
        ],
        dtype=np.float32,
    )
    window_weight /= window_weight.mean()

    model = WindowTrajectorySelector(
        feature_dim=features.shape[-1],
        dim=args.hidden,
        dropout=args.dropout,
    ).to(device)
    model.feature_mean.copy_(
        torch.from_numpy(feature_mean).to(device)
    )
    model.feature_std.copy_(
        torch.from_numpy(feature_std).to(device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4
    )
    train_targets = targets[train_idx]
    oracle_target = np.where(
        train_targets[:, 1:].max(axis=1)
        > args.positive_margin,
        1 + train_targets[:, 1:].argmax(axis=1),
        0,
    )
    print(
        json.dumps(
            {
                "stage": "data",
                "windows": len(folds),
                "train": len(train_idx),
                "val": len(val_idx),
                "test": len(test_idx),
                "train_query_choice_rate": float(
                    (oracle_target > 0).mean()
                ),
                "feature_dim": features.shape[-1],
                "disable_motion": bool(args.disable_motion),
            }
        ),
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    best_state = copy.deepcopy(model.state_dict())
    best_val = -1e9
    best_epoch = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(train_idx)
        running_ce = 0.0
        running_reg = 0.0
        steps = 0
        for start in range(0, len(order), args.batch_size):
            idx = order[start : start + args.batch_size]
            x = torch.from_numpy(
                np.asarray(features[idx], dtype=np.float32)
            ).to(device)
            target_gain = torch.from_numpy(
                np.asarray(targets[idx], dtype=np.float32)
            ).to(device)
            local_target = torch.from_numpy(
                np.where(
                    targets[idx, 1:].max(axis=1)
                    > args.positive_margin,
                    1 + targets[idx, 1:].argmax(axis=1),
                    0,
                ).astype(np.int64)
            ).to(device)
            weights = torch.from_numpy(
                window_weight[idx]
            ).to(device)
            choice, gain = model(x)
            nll = -F.log_softmax(
                choice, dim=-1
            ).gather(1, local_target[:, None]).squeeze(1)
            choice_weight = torch.ones_like(nll)
            choice_weight = torch.where(
                local_target > 0,
                choice_weight.new_tensor(
                    float(args.query_choice_weight)
                ),
                choice_weight,
            )
            ce = nll * choice_weight
            ce = (ce * weights).sum() / weights.sum()
            reg = F.smooth_l1_loss(
                gain,
                target_gain / 50.0,
                reduction="none",
                beta=0.2,
            )
            reg = (reg.mean(dim=1) * weights).sum() / weights.sum()
            positive_windows = (
                target_gain[:, 1:].max(dim=1).values
                > args.positive_margin
            )
            if positive_windows.any():
                best_query = target_gain[
                    positive_windows, 1:
                ].argmax(dim=1)
                query_ce = F.cross_entropy(
                    choice[positive_windows, 1:],
                    best_query,
                    reduction="none",
                )
                positive_weights = weights[
                    positive_windows
                ]
                query_ce = (
                    query_ce * positive_weights
                ).sum() / positive_weights.sum()
            else:
                query_ce = choice.sum() * 0.0
            loss = ce + 0.5 * reg + 0.25 * query_ce
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5.0
            )
            optimizer.step()
            running_ce += float(ce.detach())
            running_reg += float(reg.detach())
            steps += 1

        val_choice, val_gain = infer(
            model, features, val_idx, device
        )
        val_selected = val_choice.argmax(axis=1)
        val_metrics = policy_metrics(
            data, val_idx, val_selected, frame_meta
        )
        val_target = targets[val_idx]
        val_oracle = np.where(
            val_target[:, 1:].max(axis=1)
            > args.positive_margin,
            1 + val_target[:, 1:].argmax(axis=1),
            0,
        )
        val_accuracy = float(
            (val_selected == val_oracle).mean()
        )
        record = {
            "epoch": epoch,
            "loss": (running_ce + 0.5 * running_reg)
            / max(steps, 1),
            "ce": running_ce / max(steps, 1),
            "reg": running_reg / max(steps, 1),
            "val_accuracy": val_accuracy,
            **val_metrics,
        }
        history.append(record)
        if val_metrics["delta_jf"] > best_val:
            best_val = val_metrics["delta_jf"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        print(
            json.dumps(
                {"stage": "epoch", **record}
            ),
            flush=True,
        )

    model.load_state_dict(best_state)
    reports = {}
    for name, indices in (
        ("train_234", train_idx),
        ("val_1", val_idx),
        ("test_0", test_idx),
    ):
        choice, gain = infer(
            model, features, indices, device
        )
        selected = choice.argmax(axis=1)
        reports[name] = policy_metrics(
            data, indices, selected, frame_meta
        )
        reports[name]["predicted_gain_selected_mean"] = float(
            gain[
                np.arange(len(indices)),
                selected,
            ].mean()
        )
    report = {
        "best_epoch": best_epoch,
        "seed": args.seed,
        "positive_margin": args.positive_margin,
        "disable_motion": bool(args.disable_motion),
        "disable_relative": bool(args.disable_relative),
        "query_choice_weight": args.query_choice_weight,
        "window_zscore": bool(args.window_zscore),
        "data": {
            "windows": len(folds),
            "train": len(train_idx),
            "val": len(val_idx),
            "test": len(test_idx),
        },
        "metrics": reports,
        "history": history,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "feature_dim": int(features.shape[-1]),
                "hidden": args.hidden,
                "dropout": args.dropout,
                "positive_margin": args.positive_margin,
                "disable_motion": bool(args.disable_motion),
                "seed": args.seed,
            },
            "report": report,
        },
        args.output,
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "stage": "done",
                "best_epoch": best_epoch,
                "val": reports["val_1"],
                "test": reports["test_0"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
