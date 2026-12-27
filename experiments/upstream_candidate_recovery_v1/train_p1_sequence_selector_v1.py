#!/usr/bin/env python3
"""Train a strict K=8 temporal window selector over P1's four branches."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import train_p1_window_branch_selector_v1 as common
import train_p1_window_selector_v3 as v3


DEFAULT_OUTPUT = (
    common.REMOTE_RECOVERY
    / "ref_joint/p1_sequence_selector_v1.json"
)
DEFAULT_MODEL = (
    common.REMOTE_RECOVERY
    / "ref_joint/p1_sequence_selector_v1.pt"
)


def normalize_identity(identity: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(identity, axis=-1, keepdims=True)
    return np.where(
        norm > 1e-6,
        identity / np.maximum(norm, 1e-6),
        0.0,
    ).astype(np.float32)


def build_sequence_features(
    data: dict[str, np.ndarray],
    cache_path: Path,
    packed_path: Path,
) -> np.ndarray:
    with np.load(cache_path, allow_pickle=False) as cache:
        meta = cache["meta"].astype(np.int64)
        flow = cache["flow"].astype(np.float32)
        quality = cache["quality"].astype(np.float32)
        loc = cache["loc"].astype(np.float32)
        clip = cache["clip"].astype(np.float32)
        sims = cache["sims"].astype(np.float32)
    with np.load(packed_path, allow_pickle=False) as packed:
        packed_meta = packed["meta"].astype(np.int64)
        packed_masks = packed["masks"]
        boxes = packed["boxes"].astype(np.float32)
        identity = normalize_identity(
            packed["identity"].astype(np.float32)
        )
    if not np.array_equal(meta, packed_meta):
        raise RuntimeError("sequence packed/meta mismatch")
    window_count, time_count, branch_count, _ = flow.shape[0], 8, 4, None
    x_static = data["x"].astype(np.float32)
    traj_static = data["traj"].astype(np.float32)
    base_static = data["base_features"].astype(np.float32)
    dynamic: list[np.ndarray] = []
    static_parts = [
        x_static,
        flow,
        traj_static,
    ]
    static = np.concatenate(static_parts, axis=-1)
    static_dim = static.shape[-1]

    # Dynamic features are assembled window by window. All temporal summaries
    # are restricted to the same causal K=8 clip.
    dynamic_dim = 40
    output = np.zeros(
        (
            window_count,
            time_count,
            branch_count,
            dynamic_dim + static_dim + base_static.shape[-1],
        ),
        dtype=np.float32,
    )
    for window in range(window_count):
        masks = np.unpackbits(
            packed_masks[window], axis=-1, bitorder="big"
        ).astype(bool)
        valid_time = data["valid"][window]
        flat = masks.reshape(
            time_count, branch_count, -1
        ).astype(np.float32)
        area = flat.mean(axis=-1)
        nonempty = (area > 0).astype(np.float32)
        rows = masks.any(axis=3)
        cols = masks.any(axis=2)
        row_count = rows.sum(axis=2).astype(np.float32) / 96.0
        col_count = cols.sum(axis=2).astype(np.float32) / 96.0
        grid = np.arange(96, dtype=np.float32)
        cx = np.where(
            area > 0,
            np.where(
                area > 0,
                (
                    masks.sum(axis=2) * grid[None, None, :]
                ).sum(-1)
                / np.maximum(masks.sum(axis=(2, 3)), 1.0)
                + 0.5,
                0.0,
            )
            / 96.0,
            0.0,
        )
        cy = np.where(
            area > 0,
            np.where(
                area > 0,
                (
                    masks.sum(axis=3) * grid[None, None, :]
                ).sum(-1)
                / np.maximum(masks.sum(axis=(2, 3)), 1.0)
                + 0.5,
                0.0,
            )
            / 96.0,
            0.0,
        )
        fill = area / np.maximum(row_count * col_count, 1e-6)
        border = (
            masks[:, :, 0, :].sum(-1)
            + masks[:, :, -1, :].sum(-1)
            + masks[:, :, :, 0].sum(-1)
            + masks[:, :, :, -1].sum(-1)
        ) / np.maximum(masks.sum(axis=(2, 3)), 1.0)
        mask_stats = np.stack(
            [
                area,
                nonempty,
                cx,
                cy,
                col_count,
                row_count,
                fill,
                border,
            ],
            axis=-1,
        )

        pair_iou = np.ones(
            (time_count, time_count, branch_count),
            dtype=np.float32,
        )
        pair_valid = valid_time[:, None] & valid_time[None, :]
        np.fill_diagonal(pair_valid, False)
        for branch in range(branch_count):
            current = flat[:, branch]
            inter = current @ current.T
            sums = current.sum(axis=1)
            union = sums[:, None] + sums[None, :] - inter
            iou = inter / np.maximum(union, 1.0)
            iou = np.where(union <= 0, 1.0, iou)
            pair_iou[:, :, branch] = iou
        proto_iou = np.ones(
            (time_count, branch_count), dtype=np.float32
        )
        adjacent_iou = np.ones(
            (time_count, branch_count), dtype=np.float32
        )
        for branch in range(branch_count):
            for time in range(time_count):
                others = pair_valid[time]
                if others.any():
                    proto_iou[time, branch] = float(
                        pair_iou[time, others, branch].mean()
                    )
                if time > 0:
                    previous = time - 1
                    adjacent_iou[time, branch] = pair_iou[
                        time, previous, branch
                    ]
        next_iou = np.concatenate(
            [adjacent_iou[1:], adjacent_iou[-1:]], axis=0
        )
        prev_cx = np.concatenate([cx[:1], cx[:-1]], axis=0)
        prev_cy = np.concatenate([cy[:1], cy[:-1]], axis=0)
        next_cx = np.concatenate([cx[1:], cx[-1:]], axis=0)
        next_cy = np.concatenate([cy[1:], cy[-1:]], axis=0)
        prev_area = np.concatenate([area[:1], area[:-1]], axis=0)
        next_area = np.concatenate([area[1:], area[-1:]], axis=0)
        prev_dist = np.hypot(cx - prev_cx, cy - prev_cy)
        next_dist = np.hypot(next_cx - cx, next_cy - cy)
        prev_area_log = np.log(
            (area + 1e-4) / (prev_area + 1e-4)
        )
        next_area_log = np.log(
            (next_area + 1e-4) / (area + 1e-4)
        )
        mask_dynamic = np.concatenate(
            [
                mask_stats,
                proto_iou[..., None],
                adjacent_iou[..., None],
                next_iou[..., None],
                prev_dist[..., None],
                next_dist[..., None],
                prev_area_log[..., None],
                next_area_log[..., None],
            ],
            axis=-1,
        )

        identity_window = identity[window]
        proto = np.zeros(
            (branch_count, identity_window.shape[-1]),
            dtype=np.float32,
        )
        for branch in range(branch_count):
            rows_valid = identity_window[valid_time, branch]
            mean = rows_valid.mean(axis=0)
            proto[branch] = mean / max(
                float(np.linalg.norm(mean)), 1e-6
            )
        self_cos = np.einsum(
            "tbd,bd->tb", identity_window, proto
        )
        base_cos = np.einsum(
            "tbd,d->tb", identity_window, proto[0]
        )
        fresh_cos = np.einsum(
            "tbd,d->tb", identity_window, proto[1]
        )
        prev_identity = np.concatenate(
            [identity_window[:1], identity_window[:-1]], axis=0
        )
        next_identity = np.concatenate(
            [identity_window[1:], identity_window[-1:]], axis=0
        )
        adjacent_identity = np.sum(
            identity_window * prev_identity, axis=-1
        )
        next_identity_cos = np.sum(
            identity_window * next_identity, axis=-1
        )
        identity_dynamic = np.stack(
            [
                self_cos,
                adjacent_identity,
                next_identity_cos,
                base_cos,
                fresh_cos,
            ],
            axis=-1,
        )

        q_rank = np.argsort(
            np.argsort(quality[window], axis=1, kind="stable"),
            axis=1,
        ).astype(np.float32) / 3.0
        loc_rank = np.argsort(
            np.argsort(loc[window], axis=1, kind="stable"),
            axis=1,
        ).astype(np.float32) / 3.0
        clip_sum = clip[window].sum(axis=-1)
        clip_rank = np.argsort(
            np.argsort(clip_sum, axis=1, kind="stable"),
            axis=1,
        ).astype(np.float32) / 3.0
        ranking = np.stack(
            [q_rank, loc_rank, clip_rank], axis=-1
        )

        core = np.concatenate(
            [
                mask_dynamic,
                quality[window, ..., None],
                loc[window, ..., None],
                boxes[window],
                clip[window],
                sims[window],
                identity_dynamic,
                ranking,
            ],
            axis=-1,
        )
        if core.shape[-1] != dynamic_dim:
            raise RuntimeError(
                ("dynamic dim", core.shape[-1], dynamic_dim)
            )
        for branch in range(branch_count):
            output[window, :, branch, :dynamic_dim] = core[:, branch]
            output[
                window, :, branch, dynamic_dim : dynamic_dim + static_dim
            ] = static[window, branch][None]
            output[window, :, branch, dynamic_dim + static_dim :] = (
                base_static[window][None]
            )
        if window % 250 == 0 or window + 1 == window_count:
            print(
                json.dumps(
                    {
                        "stage": "sequence_features",
                        "windows_done": window + 1,
                        "windows_total": window_count,
                    }
                ),
                flush=True,
            )
    return output


class BranchSequenceSelector(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden: int = 64,
        dropout: float = 0.20,
    ):
        super().__init__()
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
        self.branch_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=4,
            dim_feedforward=hidden * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.branch_encoder = nn.TransformerEncoder(
            self.branch_layer,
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
            nn.LayerNorm(hidden * 2),
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        features: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # features: [B, T, 4, F], valid: [B, T]
        bsz, t_count, branch_count, _ = features.shape
        x = self.input_norm(features)
        x = self.token_proj(x)
        time = self.time_embedding[:t_count][None, :, None, :]
        x = x + time
        x = x.permute(0, 2, 1, 3).reshape(
            bsz * branch_count, t_count, -1
        )
        time_valid = valid[:, None, :].expand(
            -1, branch_count, -1
        ).reshape(bsz * branch_count, t_count)
        encoded = self.temporal_encoder(
            x, src_key_padding_mask=~time_valid
        )
        attention_logits = self.temporal_score(encoded).squeeze(-1)
        attention_logits = attention_logits.masked_fill(
            ~time_valid, -1e9
        )
        attention_weight = torch.softmax(
            attention_logits, dim=-1
        )
        pooled = torch.sum(
            encoded * attention_weight[..., None], dim=1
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
        keep_score = self.keep_head(
            torch.cat([global_context, global_context], dim=-1)
        ).squeeze(-1)
        return branch_score, keep_score


def score_modes(
    branch_score: np.ndarray,
    keep_score: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    proposed = branch_score.argmax(axis=1)
    ordered = np.sort(branch_score, axis=1)
    logits = np.concatenate(
        [keep_score[:, None], branch_score], axis=1
    )
    probability = torch.softmax(
        torch.from_numpy(logits), dim=-1
    ).numpy()
    branch_probability = probability[:, 1:]
    return {
        "utility_top": (ordered[:, -1], proposed),
        "utility_margin": (
            ordered[:, -1] - ordered[:, -2],
            proposed,
        ),
        "utility_vs_keep": (
            ordered[:, -1] - keep_score,
            proposed,
        ),
        "probability_top": (
            branch_probability.max(axis=1),
            proposed,
        ),
        "probability_vs_keep": (
            branch_probability.max(axis=1) - probability[:, 0],
            proposed,
        ),
        "probability_margin": (
            np.sort(branch_probability, axis=1)[:, -1]
            - np.sort(branch_probability, axis=1)[:, -2],
            proposed,
        ),
    }


def train_one(
    sequence: np.ndarray,
    data: dict[str, np.ndarray],
    train_indices: np.ndarray,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> BranchSequenceSelector:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    feature_mean = sequence[train_indices].mean(
        axis=(0, 1, 2), keepdims=True
    )
    feature_std = sequence[train_indices].std(
        axis=(0, 1, 2), keepdims=True
    )
    feature_mean = feature_mean.astype(np.float32)
    feature_std = np.maximum(feature_std, 1e-4).astype(np.float32)
    normalized = np.clip(
        (sequence - feature_mean) / feature_std, -10.0, 10.0
    ).astype(np.float32)
    model = BranchSequenceSelector(
        normalized.shape[-1]
    ).to(device)
    model.register_buffer(
        "feature_mean", torch.from_numpy(feature_mean[0, 0, 0])
    )
    model.register_buffer(
        "feature_std", torch.from_numpy(feature_std[0, 0, 0])
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=8e-4, weight_decay=0.02
    )
    target_delta = np.clip(
        data["branch_mean_delta"][train_indices] / 10.0,
        -2.5,
        2.5,
    ).astype(np.float32)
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
    sample_weight = (
        sample_weight / max(float(sample_weight.mean()), 1e-12)
    ).astype(np.float32)
    valid = data["valid"][train_indices].astype(bool)
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_t = torch.from_numpy(normalized[train_indices])
    valid_t = torch.from_numpy(valid)
    delta_t = torch.from_numpy(target_delta)
    class_t = torch.from_numpy(class_target)
    weight_t = torch.from_numpy(sample_weight)
    best_branch_t = torch.from_numpy(best_branch)
    best_positive_t = torch.from_numpy(best_positive)
    model.train()
    for epoch in range(epochs):
        permutation = torch.randperm(
            len(train_indices), generator=generator
        )
        total_loss = 0.0
        for start in range(0, len(train_indices), batch_size):
            batch = permutation[start : start + batch_size]
            x = train_t[batch].to(device)
            v = valid_t[batch].to(device)
            branch_score, keep_score = model(x, v)
            logits = torch.cat(
                [keep_score[:, None], branch_score], dim=1
            )
            ce = F.cross_entropy(
                logits,
                class_t[batch].to(device),
                reduction="none",
            )
            reg = F.smooth_l1_loss(
                branch_score,
                delta_t[batch].to(device),
                beta=1.0,
                reduction="none",
            ).mean(dim=1)
            positive = best_positive_t[batch].to(device)
            if positive.any():
                rows = torch.nonzero(
                    positive, as_tuple=False
                ).squeeze(-1)
                winners = best_branch_t[batch].to(device)[rows]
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
            else:
                ranking = branch_score.new_zeros(())
            weights = weight_t[batch].to(device)
            loss = (
                (ce * weights).mean()
                + 0.25 * (reg * weights).mean()
                + 0.10 * ranking
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch)
        if (epoch + 1) % 20 == 0 or epoch + 1 == epochs:
            print(
                json.dumps(
                    {
                        "stage": "train",
                        "epoch": epoch + 1,
                        "epochs": epochs,
                        "loss": total_loss / len(train_indices),
                        "seed": seed,
                    }
                ),
                flush=True,
            )
    return model.eval()


@torch.inference_mode()
def infer(
    model: BranchSequenceSelector,
    sequence: np.ndarray,
    valid: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    mean = model.feature_mean.detach().cpu().numpy()
    std = model.feature_std.detach().cpu().numpy()
    branch_scores = []
    keep_scores = []
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        x = np.clip(
            (sequence[batch_indices] - mean) / std,
            -10.0,
            10.0,
        ).astype(np.float32)
        x_t = torch.from_numpy(x).to(device)
        v_t = torch.from_numpy(valid[batch_indices]).to(device)
        branch_score, keep_score = model(x_t, v_t)
        branch_scores.append(branch_score.cpu().numpy())
        keep_scores.append(keep_score.cpu().numpy())
    return (
        np.concatenate(branch_scores, axis=0),
        np.concatenate(keep_scores, axis=0),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model-output", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)
    device = torch.device("cuda")
    data = v3.load_data(
        common.DEFAULT_CACHE,
        common.DEFAULT_PACKED,
        v3.TRAJECTORY,
    )
    sequence = build_sequence_features(
        data, common.DEFAULT_CACHE, common.DEFAULT_PACKED
    )
    sequence_indices = np.flatnonzero(
        np.isin(data["folds"], [1, 2, 3, 4])
    )
    all_folds = [1, 2, 3, 4]
    branch_oof = np.zeros(
        (len(data["folds"]), 4), dtype=np.float64
    )
    keep_oof = np.zeros(len(data["folds"]), dtype=np.float64)
    for held in all_folds:
        train = np.flatnonzero(
            np.isin(
                data["folds"],
                [fold for fold in all_folds if fold != held],
            )
        )
        predict = np.flatnonzero(data["folds"] == held)
        fold_branch = np.zeros(
            (len(predict), 4), dtype=np.float64
        )
        fold_keep = np.zeros(len(predict), dtype=np.float64)
        for seed in args.seeds:
            model = train_one(
                sequence,
                data,
                train,
                args.epochs,
                args.batch_size,
                seed,
                device,
            )
            branch_score, keep_score = infer(
                model,
                sequence,
                data["valid"],
                predict,
                device,
            )
            fold_branch += branch_score / len(args.seeds)
            fold_keep += keep_score / len(args.seeds)
        branch_oof[predict] = fold_branch
        keep_oof[predict] = fold_keep

    modes = score_modes(branch_oof[sequence_indices], keep_oof[sequence_indices])
    mode_reports = {}
    for name, (score_full, proposed_full) in modes.items():
        score = np.full(len(data["folds"]), -np.inf, dtype=np.float64)
        proposed = np.zeros(len(data["folds"]), dtype=np.int64)
        score[sequence_indices] = score_full
        proposed[sequence_indices] = proposed_full
        calibration = common.select_threshold(
            data,
            sequence_indices,
            score,
            proposed,
            0.12,
            0.45,
        )
        oof = common.evaluate_policy(
            data,
            sequence_indices,
            score,
            proposed,
            calibration["threshold"],
        )
        mode_reports[name] = {
            "calibration": calibration,
            "oof_folds1to4": oof,
        }
        print(
            json.dumps(
                {
                    "stage": "mode",
                    "mode": name,
                    "oof_delta": oof["delta_jf"],
                    "worst_fold": oof["worst_fold_delta"],
                    "switches": oof["selected_windows"],
                }
            ),
            flush=True,
        )
    best_mode = max(
        mode_reports,
        key=lambda name: mode_reports[name]["oof_folds1to4"][
            "delta_jf"
        ],
    )
    best_threshold = mode_reports[best_mode]["calibration"][
        "threshold"
    ]

    train_all = np.flatnonzero(
        np.isin(data["folds"], [1, 2, 3, 4])
    )
    test0 = np.flatnonzero(data["folds"] == 0)
    fold0_branch = np.zeros((len(test0), 4), dtype=np.float64)
    fold0_keep = np.zeros(len(test0), dtype=np.float64)
    saved_models = []
    for seed in args.seeds:
        model = train_one(
            sequence,
            data,
            train_all,
            args.epochs,
            args.batch_size,
            seed,
            device,
        )
        branch_score, keep_score = infer(
            model,
            sequence,
            data["valid"],
            test0,
            device,
        )
        fold0_branch += branch_score / len(args.seeds)
        fold0_keep += keep_score / len(args.seeds)
        saved_models.append(model.state_dict())
    fold0_modes = score_modes(fold0_branch, fold0_keep)
    fold0_score, fold0_proposed = fold0_modes[best_mode]
    fold0 = common.evaluate_policy(
        data,
        test0,
        fold0_score,
        fold0_proposed,
        best_threshold,
    )
    report = {
        "protocol": {
            "selection_folds": all_folds,
            "acceptance_fold": 0,
            "epochs": args.epochs,
            "seeds": args.seeds,
            "metric": "train529 expression-macro exact96 J&F",
            "clip_attention": "bidirectional within K=8 only",
        },
        "best_mode_on_folds1to4": best_mode,
        "modes": mode_reports,
        "fold0_same_threshold": fold0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    torch.save(
        {
            "state_dicts": saved_models,
            "input_dim": sequence.shape[-1],
            "best_mode": best_mode,
            "threshold": best_threshold,
            "epochs": args.epochs,
            "seeds": args.seeds,
        },
        args.model_output,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "model_output": str(args.model_output),
                "best_mode": best_mode,
                "fold0_delta": fold0["delta_jf"],
                "fold0_switches": fold0["selected_windows"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
