#!/usr/bin/env python3
"""Tiny listwise clip-level tracklet selector with a learned KEEP option."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import train_clip_tracklet_selector_oof_v1 as base


DOC = Path("/mnt/data0/qiaomai/Documents")
ROOT = DOC / "reports/upstream_candidate_recovery_v1"


class TrackScorer(nn.Module):
    def __init__(self, feature_dim: int, hidden: int = 128):
        super().__init__()
        self.row_net = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )
        self.keep_net = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(
        self, rows: torch.Tensor, counts: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        row_scores = self.row_net(rows).squeeze(-1)
        chunks = torch.split(row_scores, counts.tolist())
        keep_scores = []
        offset = 0
        for count in counts.tolist():
            clip_features = rows[offset : offset + count]
            keep_scores.append(
                self.keep_net(clip_features.mean(dim=0)).squeeze(-1)
            )
            offset += count
        return row_scores, torch.stack(keep_scores)


def build_batches(
    row_clips: list[int],
    clip_groups: list[np.ndarray],
    clip_tasks: np.ndarray,
    batch_size: int,
    rng: np.random.Generator | None = None,
) -> list[list[int]]:
    order = np.arange(len(clip_groups))
    if rng is not None:
        rng.shuffle(order)
    batches = []
    for start in range(0, len(order), batch_size):
        batches.append(order[start : start + batch_size].tolist())
    return batches


def evaluate_selection(
    frames: dict[int, dict],
    metadata: list[dict],
    chosen: dict[int, int | None],
    only_fold: int | None = None,
) -> dict:
    deltas = {}
    for clip_index, row_index in chosen.items():
        if row_index is None:
            continue
        for fid, gain in metadata[row_index]["entries"]:
            deltas[int(fid)] = float(gain)
    by_task: dict[int, list[int]] = defaultdict(list)
    for fid, row in frames.items():
        if only_fold is not None and int(row["fold"]) != only_fold:
            continue
        by_task[int(row["task"])].append(fid)
    task_deltas = []
    fold_values: dict[int, list[float]] = defaultdict(list)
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-features", type=Path, required=True)
    parser.add_argument("--track-dir", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument(
        "--ref-dir", type=Path, default=ROOT / "referdino_train529_v1"
    )
    parser.add_argument("--clip-score-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(16)

    clip_scores = base.load_clip_scores(args.clip_score_dir)
    X, y, folds, tasks, feature_names, metadata = (
        base.build_tracklet_table(
            args.candidate_features,
            args.track_dir,
            args.audit_dir,
            args.ref_dir,
            clip_scores,
        )
    )
    frames = base.load_frames(args.audit_dir / "per_frame.csv")
    X = np.nan_to_num(
        X.astype(np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    y = y.astype(np.float32)

    clip_keys = [
        (int(row["task"]), int(row["online_clip"]))
        for row in metadata
    ]
    clip_index = {}
    clip_groups_lists: list[list[int]] = []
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
        [metadata[group[0]]["task"] for group in clip_groups],
        dtype=np.int64,
    )
    clip_folds = np.asarray(
        [metadata[group[0]]["fold"] for group in clip_groups],
        dtype=np.int64,
    )
    task_frames = np.zeros(int(tasks.max()) + 1, dtype=np.float64)
    for row in frames.values():
        task_frames[int(row["task"])] = max(
            task_frames[int(row["task"])],
            float(int(row["position"]) + 1),
        )
    row_clips = np.zeros(len(metadata), dtype=np.int64)
    for clip_idx, group in enumerate(clip_groups):
        row_clips[group] = clip_idx

    all_predictions = np.full(len(metadata), np.nan, dtype=np.float64)
    chosen_all: dict[int, int | None] = {}
    keep_by_clip: dict[int, float] = {}
    fold_values = tuple(
        int(value) for value in np.unique(clip_folds).tolist()
    )
    fold_reports = {}
    for held_fold in fold_values:
        train_clip_indices = np.flatnonzero(clip_folds != held_fold)
        test_clip_indices = np.flatnonzero(clip_folds == held_fold)
        train_rows = np.concatenate(
            [clip_groups[index] for index in train_clip_indices]
        )
        mean = X[train_rows].mean(axis=0)
        std = X[train_rows].std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        Xs = (X - mean[None, :]) / std[None, :]

        train_clips = train_clip_indices.tolist()
        model = TrackScorer(Xs.shape[1])
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=1e-2,
        )
        rng = np.random.default_rng(args.seed + held_fold)
        model.train()
        for epoch in range(1, args.epochs + 1):
            order = np.asarray(train_clips, dtype=np.int64)
            rng.shuffle(order)
            epoch_loss = []
            for start in range(0, len(order), args.batch_size):
                batch_clip_indices = order[
                    start : start + args.batch_size
                ].tolist()
                row_lists = [
                    clip_groups[index] for index in batch_clip_indices
                ]
                counts = torch.as_tensor(
                    [len(group) for group in row_lists],
                    dtype=torch.int64,
                )
                rows_np = np.concatenate(row_lists, axis=0)
                rows = torch.from_numpy(Xs[rows_np])
                keep_scores = None
                row_scores, keep_scores = model(rows, counts)
                offset = 0
                losses = []
                for clip_idx, count in zip(
                    batch_clip_indices, counts.tolist()
                ):
                    group = clip_groups[clip_idx]
                    gains = torch.from_numpy(y[group])
                    score = row_scores[offset : offset + count]
                    logits = torch.cat(
                        [score, keep_scores[len(losses) : len(losses) + 1]]
                    )
                    probs = F.softmax(logits, dim=0)
                    expected_gain = (
                        probs[:count] * gains
                    ).sum()
                    clip_weight = 1.0 / max(
                        task_frames[int(metadata[group[0]]["task"])], 1.0
                    )
                    losses.append(-expected_gain * 20.0 * clip_weight)
                    offset += count
                loss = torch.stack(losses).sum() / max(
                    len(batch_clip_indices), 1
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )
                optimizer.step()
                epoch_loss.append(float(loss.detach()))
            if epoch == args.epochs:
                print(
                    json.dumps(
                        {
                            "fold": held_fold,
                            "epoch": epoch,
                            "loss": float(np.mean(epoch_loss)),
                        }
                    ),
                    flush=True,
                )

        model.eval()
        chosen = {}
        with torch.inference_mode():
            for index in test_clip_indices.tolist():
                group = clip_groups[index]
                rows = torch.from_numpy(Xs[group])
                counts = torch.as_tensor([len(group)], dtype=torch.int64)
                row_scores, keep_score = model(rows, counts)
                row_scores = row_scores.cpu().numpy()
                keep_value = float(keep_score[0])
                all_predictions[group] = row_scores
                keep_by_clip[int(index)] = keep_value
                best_local = int(np.argmax(row_scores))
                if (
                    float(row_scores[best_local])
                    > keep_value
                ):
                    chosen[index] = int(group[best_local])
                else:
                    chosen[index] = None
        chosen_all.update(chosen)
        fold_reports[str(held_fold)] = evaluate_selection(
            frames, metadata, chosen, only_fold=held_fold
        )

    for index, group in enumerate(clip_groups):
        if index in chosen_all:
            continue
        scores = all_predictions[group]
        best_local = int(np.argmax(scores))
        keep_value = keep_by_clip.get(int(index), 0.0)
        chosen_all[index] = (
            int(group[best_local])
            if float(scores[best_local]) > keep_value
            else None
        )
    overall = evaluate_selection(frames, metadata, chosen_all)
    report = {
        "protocol": {
            "strictly_causal_k8": True,
            "clip_level_bidirectional": True,
            "unit": "one current-clip tracklet or explicit KEEP",
            "training": (
                "video-grouped OOF listwise softmax maximizing expected "
                "clip gain over tracklets and KEEP"
            ),
            "gt_policy": (
                "GT is used only for offline training labels and evaluation; "
                "runtime features and choice exclude GT"
            ),
            "diagnostic_only": True,
        },
        "tracklet_rows": int(len(metadata)),
        "clip_groups": int(len(clip_groups)),
        "features": feature_names,
        "by_fold": fold_reports,
        "overall_zero_threshold": overall,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
