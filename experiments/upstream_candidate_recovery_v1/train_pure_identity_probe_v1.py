#!/usr/bin/env python3
"""Small fold-held probe of direct text-to-instance compatibility.

This does not run full529.  It tests whether a tiny head over raw SAM3
obj_ptr/maskmem tokens and cached RoBERTa tokens can rank the GT-matched
identity candidate above same-clip hard negatives on a few typical
failures, using identity labels rather than J&F gains.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class IdentityCompatibility(nn.Module):
    def __init__(
        self,
        hidden: int = 128,
        use_text: bool = True,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.use_text = bool(use_text)
        self.ptr_proj = nn.Sequential(
            nn.Linear(256, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.mem_proj = nn.Sequential(
            nn.Linear(64, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.track_fuse = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        if self.use_text:
            self.text_proj = nn.Sequential(
                nn.Linear(768, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
            )
        else:
            self.null_text = nn.Parameter(
                torch.zeros(768), requires_grad=True
            )
            self.text_proj = nn.Sequential(
                nn.Linear(768, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
            )
        self.score_head = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        ptr: torch.Tensor,
        mem: torch.Tensor,
        text: torch.Tensor,
    ) -> torch.Tensor:
        track = self.track_fuse(
            torch.cat(
                [self.ptr_proj(ptr), self.mem_proj(mem)],
                dim=-1,
            )
        )
        if not self.use_text:
            text = self.null_text.expand(text.shape[0], -1)
        language = self.text_proj(text)
        features = torch.cat(
            [track, language, track * language], dim=-1
        )
        return self.score_head(features).squeeze(-1)


def text_means(
    text_cache: Path,
) -> dict[int, np.ndarray]:
    with np.load(text_cache, allow_pickle=False) as data:
        tokens = data["tokens"].astype(np.float32)
        mask = data["attention_mask"].astype(bool)
        task_indices = data["task_indices"].astype(np.int64)
    result = {}
    for row, task_index in enumerate(task_indices.tolist()):
        weights = mask[row].astype(np.float32)
        mean = (
            tokens[row] * weights[:, None]
        ).sum(axis=0) / max(float(weights.sum()), 1.0)
        mean = mean / max(float(np.linalg.norm(mean)), 1e-8)
        result[int(task_index)] = mean.astype(np.float32)
    return result


def build_frame_groups(
    task: np.ndarray,
    frame_pos: np.ndarray,
    any_match: np.ndarray,
    task_filter: set[int],
    fold_filter: int | None = None,
) -> list[np.ndarray]:
    groups = defaultdict(list)
    for row_index in range(len(task)):
        if int(any_match[row_index]) == 0:
            continue
        task_index = int(task[row_index])
        if task_index not in task_filter:
            continue
        if fold_filter is not None:
            pass
        key = (task_index, int(frame_pos[row_index]))
        groups[key].append(row_index)
    return [
        np.asarray(indices, dtype=np.int64)
        for indices in sorted(groups.values())
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--text-cache",
        type=Path,
        required=True,
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-frames", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(8)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    if torch.cuda.is_available():
        torch.cuda.set_device(0)

    with np.load(args.dataset, allow_pickle=False) as data:
        tasks = data["task"].astype(np.int64)
        folds = data["fold"].astype(np.int64)
        online_clips = data["online_clip"].astype(np.int64)
        frame_pos = data["frame_pos"].astype(np.int64)
        object_ids = data["object_id"].astype(np.int64)
        labels = data["label"].astype(np.int64)
        ious = data["iou"].astype(np.float32)
        any_match = data["frame_any_match"].astype(np.int64)
        ptr = data["ptr"].astype(np.float32)
        mem = data["mem"].astype(np.float32)
    manifest = json.loads(args.manifest.read_text())
    text_lookup = text_means(args.text_cache)
    train_tasks = set(int(x) for x in manifest["train_tasks"])
    target_tasks = set(
        int(x) for x in manifest["target_tasks"]
    )
    random_eval_tasks = set(
        int(x) for x in manifest["random_eval_tasks"]
    )

    # Precompute row -> task/fold arrays.
    task_folds = {
        int(task_index): int(fold)
        for task_index, fold in zip(tasks.tolist(), folds.tolist())
    }
    frame_groups_by_fold = {}
    for fold in range(5):
        fold_task_filter = {
            task_index
            for task_index in train_tasks
            if task_folds.get(task_index, -1) != fold
        }
        frame_groups_by_fold[fold] = build_frame_groups(
            tasks,
            frame_pos,
            any_match,
            fold_task_filter,
        )

    eval_rows = {
        task_index: np.flatnonzero(tasks == task_index)
        for task_index in (
            target_tasks | random_eval_tasks
        )
    }
    # Deterministic random-text surrogate for each eval task.
    sorted_train_tasks = sorted(train_tasks)
    rng = np.random.default_rng(args.seed + 101)
    random_text_task = {}
    for task_index in sorted(eval_rows):
        choices = [
            candidate
            for candidate in sorted_train_tasks
            if candidate != task_index
        ]
        random_text_task[task_index] = int(
            choices[int(rng.integers(0, len(choices)))]
        ) if choices else int(task_index)

    all_predictions = []
    fold_reports = {}
    for held_fold in range(5):
        train_frames = frame_groups_by_fold[held_fold]
        if not train_frames:
            continue
        models = {}
        for model_name, use_text in (
            ("text_track", True),
            ("track_only", False),
        ):
            model = IdentityCompatibility(
                use_text=use_text
            ).to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=args.lr,
                weight_decay=1e-2,
            )
            rng_epoch = np.random.default_rng(
                args.seed + held_fold
            )
            model.train()
            for epoch in range(args.epochs):
                order = np.arange(len(train_frames))
                rng_epoch.shuffle(order)
                losses = []
                for start in range(
                    0, len(order), args.batch_frames
                ):
                    batch_groups = [
                        train_frames[index]
                        for index in order[
                            start : start + args.batch_frames
                        ]
                    ]
                    max_nodes = max(
                        len(group) for group in batch_groups
                    )
                    batch_size = len(batch_groups)
                    ptr_batch = torch.zeros(
                        (batch_size, max_nodes, 256),
                        dtype=torch.float32,
                        device=device,
                    )
                    mem_batch = torch.zeros(
                        (batch_size, max_nodes, 64),
                        dtype=torch.float32,
                        device=device,
                    )
                    text_batch = torch.zeros(
                        (batch_size, 768),
                        dtype=torch.float32,
                        device=device,
                    )
                    label_batch = torch.zeros(
                        (batch_size, max_nodes),
                        dtype=torch.bool,
                        device=device,
                    )
                    valid_batch = torch.zeros(
                        (batch_size, max_nodes),
                        dtype=torch.bool,
                        device=device,
                    )
                    for batch_index, row_indices in enumerate(
                        batch_groups
                    ):
                        task_index = int(tasks[row_indices[0]])
                        count = len(row_indices)
                        ptr_batch[batch_index, :count] = (
                            torch.from_numpy(
                                ptr[row_indices]
                            ).to(device)
                        )
                        mem_batch[batch_index, :count] = (
                            torch.from_numpy(
                                mem[row_indices]
                            ).to(device)
                        )
                        text_batch[batch_index] = torch.from_numpy(
                            text_lookup[task_index]
                        ).to(device)
                        label_batch[batch_index, :count] = (
                            torch.from_numpy(
                                labels[row_indices].astype(bool)
                            ).to(device)
                        )
                        valid_batch[batch_index, :count] = True
                    flat_logits = model(
                        ptr_batch.reshape(-1, 256),
                        mem_batch.reshape(-1, 64),
                        text_batch.repeat_interleave(
                            max_nodes, dim=0
                        )
                    ).reshape(batch_size, max_nodes)
                    flat_logits = flat_logits.masked_fill(
                        ~valid_batch, -1e9
                    )
                    log_probs = F.log_softmax(flat_logits, dim=1)
                    has_positive = label_batch.any(dim=1)
                    pos_log_probs = torch.where(
                        label_batch,
                        log_probs,
                        torch.full_like(log_probs, -1e9),
                    )
                    frame_loss = -torch.logsumexp(
                        pos_log_probs, dim=1
                    )
                    loss = frame_loss[has_positive].mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    losses.append(float(loss.detach()))
                if epoch == args.epochs - 1:
                    print(
                        json.dumps(
                            {
                                "fold": held_fold,
                                "model": model_name,
                                "loss": float(np.mean(losses)),
                                "frames": len(train_frames),
                            }
                        ),
                        flush=True,
                    )
            models[model_name] = model.eval()

        fold_eval_tasks = [
            task_index
            for task_index in sorted(eval_rows)
            if task_folds.get(task_index, -1) == held_fold
        ]
        for task_index in fold_eval_tasks:
            row_indices = eval_rows[task_index]
            if len(row_indices) == 0:
                continue
            text_real = torch.from_numpy(
                text_lookup[task_index]
            ).to(device)
            text_random = torch.from_numpy(
                text_lookup[
                    random_text_task[task_index]
                ]
            ).to(device)
            for model_name, model in models.items():
                with torch.inference_mode():
                    row_ptr = torch.from_numpy(
                        ptr[row_indices]
                    ).to(device)
                    row_mem = torch.from_numpy(
                        mem[row_indices]
                    ).to(device)
                    real_scores = model(
                        row_ptr,
                        row_mem,
                        text_real.unsqueeze(0).expand(
                            len(row_indices), -1
                        ),
                    ).cpu().numpy()
                    random_scores = model(
                        row_ptr,
                        row_mem,
                        text_random.unsqueeze(0).expand(
                            len(row_indices), -1
                        ),
                    ).cpu().numpy()
                # Store one row per record; evaluation below groups at
                # frame and clip level.
                if model_name == "text_track":
                    condition_scores = (
                        ("real_text", real_scores),
                        ("random_text", random_scores),
                    )
                else:
                    condition_scores = (
                        ("track_only", real_scores),
                    )
                for condition, score_values in condition_scores:
                    for local_index, row_index in enumerate(
                        row_indices.tolist()
                    ):
                        all_predictions.append(
                            {
                                "task": int(task_index),
                                "fold": int(held_fold),
                                "online_clip": int(
                                    online_clips[row_index]
                                ),
                                "frame_pos": int(
                                    frame_pos[row_index]
                                ),
                                "object_id": int(
                                    object_ids[row_index]
                                ),
                                "label": int(labels[row_index]),
                                "iou": float(ious[row_index]),
                                "score": float(
                                    score_values[local_index]
                                ),
                                "condition": condition,
                            }
                        )
        current_predictions = [
            row
            for row in all_predictions
            if row["task"] in fold_eval_tasks
        ]
        # De-duplicate track_only condition rows from text_track random
        # condition; keep one condition per (task,frame,obj).
        dedup = {}
        for row in current_predictions:
            key = (
                row["condition"],
                row["task"],
                row["frame_pos"],
                row["object_id"],
            )
            dedup[key] = row
        current_predictions = list(dedup.values())
        for condition in (
            "real_text",
            "random_text",
            "track_only",
        ):
            rows = [
                row
                for row in current_predictions
                if row["condition"] == condition
            ]
            if not rows:
                continue
            by_frame = defaultdict(list)
            by_clip = defaultdict(list)
            for row in rows:
                by_frame[
                    (row["task"], row["frame_pos"])
                ].append(row)
                by_clip[
                    (
                        row["task"],
                        row["online_clip"],
                        row["object_id"],
                    )
                ].append(row)
            frame_correct = []
            for frame_rows in by_frame.values():
                if not any(r["label"] > 0 for r in frame_rows):
                    continue
                best = max(
                    frame_rows, key=lambda r: r["score"]
                )
                frame_correct.append(float(best["label"] > 0))
            clip_rows = defaultdict(list)
            for (task_index, online_clip, object_id), object_rows in by_clip.items():
                clip_rows[(task_index, online_clip)].append(
                    (
                        object_id,
                        float(np.mean([r["score"] for r in object_rows])),
                        float(np.mean([r["iou"] for r in object_rows])),
                        float(np.max([r["iou"] for r in object_rows])),
                    )
                )
            clip_correct = []
            clip_iou = []
            for clip_candidates in clip_rows.values():
                if not any(candidate[2] >= 0.5 for candidate in clip_candidates):
                    continue
                chosen = max(clip_candidates, key=lambda x: x[1])
                clip_correct.append(float(chosen[2] >= 0.5))
                clip_iou.append(chosen[2])
            fold_reports.setdefault(str(held_fold), {}).setdefault(
                condition, {}
            ).update(
                {
                    "frame_top1_acc": float(np.mean(frame_correct))
                    if frame_correct
                    else 0.0,
                    "frame_opportunities": len(frame_correct),
                    "clip_top1_stable_acc": float(np.mean(clip_correct))
                    if clip_correct
                    else 0.0,
                    "clip_opportunities": len(clip_correct),
                    "clip_top1_mean_iou": float(np.mean(clip_iou))
                    if clip_iou
                    else 0.0,
                }
            )

    report = {
        "note": (
            "Small mechanism probe only; not a full529 estimate. "
            "Labels are GT IoU>=0.5 identity matches, not J&F gains."
        ),
        "dataset": str(args.dataset),
        "manifest": str(args.manifest),
        "rows": int(len(labels)),
        "train_tasks": len(train_tasks),
        "fold_reports": fold_reports,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    with (args.output_dir / "predictions.jsonl").open("w") as handle:
        for row in all_predictions:
            handle.write(json.dumps(row) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
