#!/usr/bin/env python3
"""Tiny OOF clip-level transformer over raw traj tokens and text tokens."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


DOC = Path("/mnt/data0/qiaomai/Documents")
ROOT = DOC / "reports/upstream_candidate_recovery_v1"


class ClipTokenTransformer(nn.Module):
    def __init__(
        self,
        scalar_dim: int,
        text_dim: int = 768,
        hidden: int = 128,
        nhead: int = 4,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.ptr_proj = nn.Linear(256, hidden)
        self.mem_proj = nn.Linear(64, hidden)
        self.scalar_proj = nn.Sequential(
            nn.Linear(scalar_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.node_fuse = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=nhead,
            dim_feedforward=hidden * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.self_encoder = nn.TransformerEncoder(
            layer, num_layers=2
        )
        self.cross_attention = nn.MultiheadAttention(
            hidden,
            nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_norm = nn.LayerNorm(hidden)
        self.node_head = nn.Linear(hidden, 1)
        self.keep_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(
        self,
        ptr: torch.Tensor,
        mem: torch.Tensor,
        scalars: torch.Tensor,
        node_mask: torch.Tensor,
        text_tokens: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        node = self.node_fuse(
            torch.cat(
                [
                    F.gelu(self.ptr_proj(ptr)),
                    F.gelu(self.mem_proj(mem)),
                    self.scalar_proj(scalars),
                ],
                dim=-1,
            )
        )
        node = self.self_encoder(
            node, src_key_padding_mask=~node_mask
        )
        text = self.text_proj(text_tokens)
        cross, _ = self.cross_attention(
            node,
            text,
            text,
            key_padding_mask=~text_mask,
            need_weights=False,
        )
        node = self.cross_norm(node + cross)
        node_logits = self.node_head(node).squeeze(-1)
        node_logits = node_logits.masked_fill(~node_mask, -1e9)
        weights = node_mask.float().unsqueeze(-1)
        pooled = (node * weights).sum(dim=1) / weights.sum(
            dim=1
        ).clamp_min(1.0)
        keep_logit = self.keep_head(pooled).squeeze(-1)
        return node_logits, keep_logit


def evaluate_chosen(
    frames: dict[int, dict],
    clip_tasks: np.ndarray,
    clip_folds: np.ndarray,
    clip_groups: list[np.ndarray],
    entry_offsets: np.ndarray,
    entry_fids: np.ndarray,
    entry_gains: np.ndarray,
    chosen: dict[int, int | None],
    only_fold: int | None = None,
) -> dict:
    deltas = {}
    for clip_index, row_index in chosen.items():
        if row_index is None:
            continue
        start = int(entry_offsets[row_index])
        end = int(entry_offsets[row_index + 1])
        for entry_index in range(start, end):
            deltas[int(entry_fids[entry_index])] = float(
                entry_gains[entry_index]
            )
    by_task = defaultdict(list)
    for fid, row in frames.items():
        if only_fold is not None and int(row["fold"]) != only_fold:
            continue
        by_task[int(row["task"])].append(fid)
    task_deltas = []
    fold_values = defaultdict(list)
    wins = losses = ties = 0
    for task, fids in sorted(by_task.items()):
        values = [deltas.get(fid, 0.0) for fid in fids]
        delta = float(np.mean(values))
        task_deltas.append(delta)
        fold_values[int(frames[fids[0]]["fold"])].append(delta)
        wins += int(delta > 1e-9)
        losses += int(delta < -1e-9)
        ties += int(abs(delta) <= 1e-9)
    return {
        "delta_jf": float(np.mean(task_deltas)),
        "by_fold": {
            str(fold): float(np.mean(values))
            for fold, values in sorted(fold_values.items())
        },
        "worst_fold": float(
            min(np.mean(values) for values in fold_values.values())
        ),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "replaced_clips": sum(
            1 for value in chosen.values() if value is not None
        ),
    }


def load_frames(path: Path) -> dict[int, dict]:
    import csv

    frames = {}
    with path.open() as handle:
        for row in csv.DictReader(handle):
            fid = int(row["task"]) * 100000 + int(row["position"])
            present = row["gt_present"] == "True"
            p1_nonempty = row["p1_mask_nonempty"] == "True"
            p1_full = (
                float(row["p1_jf_gt_present"])
                if present
                else (0.0 if p1_nonempty else 100.0)
            )
            frames[fid] = {
                "task": int(row["task"]),
                "position": int(row["position"]),
                "fold": int(row["fold"]),
                "gt_present": present,
                "p1_nonempty": p1_nonempty,
                "p1_full": p1_full,
            }
    return frames


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument(
        "--text-cache",
        type=Path,
        default=ROOT / "text_tokens_roberta_full529_v1.npz",
    )
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=ROOT / "clip_reseed_full529_sorted_union_v2_audit_v1",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--loss-mode",
        choices=("expected_gain", "listwise_ce"),
        default="listwise_ce",
    )
    parser.add_argument(
        "--positive-gain-threshold",
        type=float,
        default=0.0,
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible not in {None, "1", "2", "3"}:
        raise RuntimeError(
            f"transformer training is restricted to GPU1-3, got {visible!r}"
        )
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(8)

    with np.load(args.table, allow_pickle=False) as data:
        X = data["features"].astype(np.float32)
        ptr = data["ptr_tokens"].astype(np.float32)
        mem = data["mem_tokens"].astype(np.float32)
        y = data["target_total_gain"].astype(np.float32)
        folds = data["folds"].astype(np.int64)
        tasks = data["tasks"].astype(np.int64)
        clip_values = data["online_clip"].astype(np.int64)
        entry_offsets = data["entry_offsets"].astype(np.int64)
        entry_fids = data["entry_fids"].astype(np.int64)
        entry_gains = data["entry_gains"].astype(np.float32)
    with np.load(args.text_cache, allow_pickle=False) as text:
        text_tokens = text["tokens"].astype(np.float32)
        text_mask = text["attention_mask"].astype(bool)
    frames = load_frames(args.audit_dir / "per_frame.csv")

    clip_index = {}
    clip_groups_lists: list[list[int]] = []
    clip_keys = list(zip(tasks.tolist(), clip_values.tolist()))
    for row_index, key in enumerate(clip_keys):
        if key not in clip_index:
            clip_index[key] = len(clip_groups_lists)
            clip_groups_lists.append([])
        clip_groups_lists[clip_index[key]].append(row_index)
    clip_groups = [
        np.asarray(group, dtype=np.int64)
        for group in clip_groups_lists
    ]
    clip_tasks = np.asarray(
        [tasks[group[0]] for group in clip_groups], dtype=np.int64
    )
    clip_folds = np.asarray(
        [folds[group[0]] for group in clip_groups], dtype=np.int64
    )
    task_frames = np.zeros(int(tasks.max()) + 1, dtype=np.float64)
    for row in frames.values():
        task_frames[int(row["task"])] = max(
            task_frames[int(row["task"])],
            float(int(row["position"]) + 1),
        )

    fold_values = tuple(
        int(value) for value in np.unique(clip_folds).tolist()
    )
    chosen_all = {}
    fold_reports = {}
    for held_fold in fold_values:
        train_clips = np.flatnonzero(
            clip_folds != held_fold
        ).tolist()
        test_clips = np.flatnonzero(
            clip_folds == held_fold
        ).tolist()
        train_rows = np.concatenate(
            [clip_groups[index] for index in train_clips]
        )
        mean = X[train_rows].mean(axis=0)
        std = X[train_rows].std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        Xs = (X - mean[None, :]) / std[None, :]
        Xs_t = torch.from_numpy(Xs).to(device)
        ptr_t = torch.from_numpy(ptr).to(device)
        mem_t = torch.from_numpy(mem).to(device)
        text_t = torch.from_numpy(text_tokens).to(device)
        text_mask_t = torch.from_numpy(text_mask).to(device)

        model = ClipTokenTransformer(Xs.shape[1]).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=3e-2,
        )
        rng = np.random.default_rng(args.seed + held_fold)
        model.train()
        for epoch in range(1, args.epochs + 1):
            order = np.asarray(train_clips, dtype=np.int64)
            rng.shuffle(order)
            epoch_losses = []
            for start in range(0, len(order), args.batch_size):
                batch = order[
                    start : start + args.batch_size
                ].tolist()
                counts = [len(clip_groups[index]) for index in batch]
                max_nodes = max(counts)
                node_mask = torch.zeros(
                    (len(batch), max_nodes),
                    dtype=torch.bool,
                    device=device,
                )
                ptr_batch = torch.zeros(
                    (len(batch), max_nodes, 256),
                    dtype=torch.float32,
                    device=device,
                )
                mem_batch = torch.zeros(
                    (len(batch), max_nodes, 64),
                    dtype=torch.float32,
                    device=device,
                )
                scalar_batch = torch.zeros(
                    (len(batch), max_nodes, Xs.shape[1]),
                    dtype=torch.float32,
                    device=device,
                )
                gains_batch = torch.zeros(
                    (len(batch), max_nodes),
                    dtype=torch.float32,
                    device=device,
                )
                offset = 0
                for clip_pos, (clip_idx, count) in enumerate(
                    zip(batch, counts)
                ):
                    group = clip_groups[clip_idx]
                    ptr_batch[clip_pos, :count] = ptr_t[group]
                    mem_batch[clip_pos, :count] = mem_t[group]
                    scalar_batch[clip_pos, :count] = Xs_t[group]
                    gains_batch[clip_pos, :count] = torch.from_numpy(
                        y[group]
                    ).to(device)
                    node_mask[clip_pos, :count] = True
                    offset += count
                batch_tasks = np.asarray(
                    [clip_tasks[index] for index in batch],
                    dtype=np.int64,
                )
                batch_text = text_t[torch.from_numpy(batch_tasks)]
                batch_text_mask = text_mask_t[
                    torch.from_numpy(batch_tasks)
                ]
                node_logits, keep_logits = model(
                    ptr_batch,
                    mem_batch,
                    scalar_batch,
                    node_mask,
                    batch_text,
                    batch_text_mask,
                )
                losses = []
                for clip_pos, count in enumerate(counts):
                    logits = torch.cat(
                        [
                            node_logits[clip_pos, :count],
                            keep_logits[clip_pos].reshape(1),
                        ]
                    )
                    task_id = int(clip_tasks[batch[clip_pos]])
                    weight = 8.0 / max(task_frames[task_id], 1.0)
                    if args.loss_mode == "expected_gain":
                        probs = F.softmax(logits, dim=0)
                        expected_gain = (
                            probs[:count]
                            * gains_batch[clip_pos, :count]
                        ).sum()
                        losses.append(-expected_gain * 20.0 * weight)
                    else:
                        gains = gains_batch[
                            clip_pos, :count
                        ]
                        best_local = int(
                            torch.argmax(gains).item()
                        )
                        target = (
                            best_local
                            if float(gains[best_local]) > args.positive_gain_threshold
                            else count
                        )
                        target_tensor = torch.tensor(
                            target, dtype=torch.long, device=device
                        )
                        losses.append(
                            F.cross_entropy(
                                logits.unsqueeze(0),
                                target_tensor.unsqueeze(0),
                                reduction="none",
                            )[0]
                            * weight
                        )
                loss = torch.stack(losses).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )
                optimizer.step()
                epoch_losses.append(float(loss.detach()))
            if epoch == args.epochs:
                print(
                    json.dumps(
                        {
                            "fold": held_fold,
                            "epoch": epoch,
                            "loss": float(
                                np.mean(epoch_losses)
                            ),
                        }
                    ),
                    flush=True,
                )

        model.eval()
        chosen = {}
        with torch.inference_mode():
            for start in range(0, len(test_clips), 32):
                batch = test_clips[start : start + 32]
                counts = [
                    len(clip_groups[index]) for index in batch
                ]
                max_nodes = max(counts)
                node_mask = torch.zeros(
                    (len(batch), max_nodes),
                    dtype=torch.bool,
                    device=device,
                )
                ptr_batch = torch.zeros(
                    (len(batch), max_nodes, 256),
                    dtype=torch.float32,
                    device=device,
                )
                mem_batch = torch.zeros(
                    (len(batch), max_nodes, 64),
                    dtype=torch.float32,
                    device=device,
                )
                scalar_batch = torch.zeros(
                    (len(batch), max_nodes, Xs.shape[1]),
                    dtype=torch.float32,
                    device=device,
                )
                for clip_pos, count in enumerate(counts):
                    group = clip_groups[batch[clip_pos]]
                    ptr_batch[clip_pos, :count] = ptr_t[group]
                    mem_batch[clip_pos, :count] = mem_t[group]
                    scalar_batch[clip_pos, :count] = Xs_t[group]
                    node_mask[clip_pos, :count] = True
                batch_tasks = np.asarray(
                    [clip_tasks[index] for index in batch],
                    dtype=np.int64,
                )
                node_logits, keep_logits = model(
                    ptr_batch,
                    mem_batch,
                    scalar_batch,
                    node_mask,
                    text_t[torch.from_numpy(batch_tasks)],
                    text_mask_t[torch.from_numpy(batch_tasks)],
                )
                node_logits = node_logits.cpu().numpy()
                keep_logits = keep_logits.cpu().numpy()
                for clip_pos, clip_idx in enumerate(batch):
                    count = counts[clip_pos]
                    scores = node_logits[clip_pos, :count]
                    best_local = int(np.argmax(scores))
                    if float(scores[best_local]) > float(
                        keep_logits[clip_pos]
                    ):
                        chosen[int(clip_idx)] = int(
                            clip_groups[clip_idx][best_local]
                        )
                    else:
                        chosen[int(clip_idx)] = None
        chosen_all.update(chosen)
        fold_reports[str(held_fold)] = evaluate_chosen(
            frames,
            clip_tasks,
            clip_folds,
            clip_groups,
            entry_offsets,
            entry_fids,
            entry_gains,
            chosen,
            only_fold=held_fold,
        )

    overall = evaluate_chosen(
        frames,
        clip_tasks,
        clip_folds,
        clip_groups,
        entry_offsets,
        entry_fids,
        entry_gains,
        chosen_all,
    )
    report = {
        "protocol": {
            "strictly_causal_k8": True,
            "clip_level_bidirectional": True,
            "unit": "raw obj_ptr/maskmem tracklet node + explicit KEEP",
            "architecture": (
                "2-layer self-attention + text cross-attention, 128d, "
                "listwise expected-gain objective"
            ),
            "gt_policy": "GT only offline labels/evaluation",
            "diagnostic_only": True,
            "folds": int(len(fold_values)),
        },
        "rows": int(len(y)),
        "clips": int(len(clip_groups)),
        "feature_dim": int(Xs.shape[1]),
        "by_fold": fold_reports,
        "overall": overall,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
