#!/usr/bin/env python3
"""Small-sample SOLA-style causal sequential track identity probe.

This uses the verified pure AMG+grid small probe dataset and tests a
sequence/object-aware selector against a matched mean-pool ablation.
The target is instance identity, never J&F gain.  Small-gate result only;
no full529 run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


class SolaStyleSelector(nn.Module):
    def __init__(
        self,
        hidden: int = 128,
        mode: str = "sequence",
        dropout: float = 0.0,
    ):
        super().__init__()
        self.mode = mode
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
        self.time_embed = nn.Embedding(8, hidden)
        self.temporal = nn.MultiheadAttention(
            hidden,
            num_heads=4,
            dropout=dropout,
            batch_first=True,
        )
        self.object_attn = nn.MultiheadAttention(
            hidden,
            num_heads=4,
            dropout=dropout,
            batch_first=True,
        )
        self.text_proj = nn.Sequential(
            nn.Linear(768, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.motion_embed = nn.Embedding(2, hidden)
        self.track_text_attn = nn.MultiheadAttention(
            hidden,
            num_heads=4,
            dropout=dropout,
            batch_first=True,
        )
        self.score_head = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def _encode_tracks(
        self,
        ptr: torch.Tensor,
        mem: torch.Tensor,
    ) -> torch.Tensor:
        return self.track_fuse(
            torch.cat(
                [
                    self.ptr_proj(ptr.float()),
                    self.mem_proj(mem.float()),
                ],
                dim=-1,
            )
        )

    def forward(
        self,
        ptr: torch.Tensor,
        mem: torch.Tensor,
        active: torch.Tensor,
        text: torch.Tensor,
        text_mask: torch.Tensor,
        motion_mask: torch.Tensor,
    ) -> torch.Tensor:
        # ptr/mem [B,K,T,D], active [B,K,T]
        track = self._encode_tracks(ptr, mem)
        frame_ids = torch.arange(
            track.shape[2], device=track.device
        )
        track = track + self.time_embed(
            frame_ids
        )[None, None, :, :]
        batch, n_tracks, n_frames, hidden = track.shape
        if self.mode == "sequence":
            flat_track = track.reshape(
                batch * n_tracks, n_frames, hidden
            )
            flat_active = active.reshape(
                batch * n_tracks, n_frames
            )
            safe_active = flat_active.clone()
            empty_rows = ~safe_active.any(dim=1)
            safe_active[empty_rows, 0] = True
            temporal, _ = self.temporal(
                flat_track,
                flat_track,
                flat_track,
                key_padding_mask=~safe_active,
                need_weights=False,
            )
            temporal = temporal.reshape(
                batch, n_tracks, n_frames, hidden
            )
        elif self.mode == "mean":
            temporal = track
        else:
            raise ValueError(f"unknown mode: {self.mode}")
        visual_weights = active.float().unsqueeze(-1)
        pooled = (
            temporal * visual_weights
        ).sum(dim=2) / visual_weights.sum(
            dim=2
        ).clamp_min(1.0)
        valid_track = active.any(dim=2)
        object_context, _ = self.object_attn(
            pooled,
            pooled,
            pooled,
            key_padding_mask=~valid_track,
            need_weights=False,
        )
        pooled = pooled + object_context
        text = self.text_proj(text.float())
        text = text + self.motion_embed(
            motion_mask.long()
        )
        text_context, _ = self.track_text_attn(
            pooled,
            text,
            text,
            key_padding_mask=~text_mask.bool(),
            need_weights=False,
        )
        features = torch.cat(
            [pooled, text_context, pooled * text_context],
            dim=-1,
        )
        return self.score_head(features).squeeze(-1)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_clip_groups(
    data: dict[str, np.ndarray],
) -> list[dict]:
    task_to_fold = {}
    for task, fold in zip(
        data["task"].tolist(), data["fold"].tolist()
    ):
        task_to_fold[int(task)] = int(fold)
    by_clip: dict[tuple[int, int], dict[int, list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row_index in range(len(data["task"])):
        key = (
            int(data["task"][row_index]),
            int(data["online_clip"][row_index]),
        )
        by_clip[key][int(data["object_id"][row_index])].append(
            row_index
        )
    clips = []
    for (task, online_clip), objects in sorted(by_clip.items()):
        tracks = []
        for object_id, row_indices in sorted(objects.items()):
            rows = np.asarray(row_indices, dtype=np.int64)
            ious = data["iou"][rows].astype(np.float32)
            active = np.zeros(8, dtype=bool)
            ptr = np.zeros((8, 256), dtype=np.float32)
            mem = np.zeros((8, 64), dtype=np.float32)
            for row in rows:
                offset = int(data["frame_pos"][row]) - int(
                    online_clip
                ) * 8
                if not 0 <= offset < 8:
                    continue
                active[offset] = True
                ptr[offset] = data["ptr"][row].astype(np.float32)
                mem[offset] = data["mem"][row].astype(np.float32)
            if not bool(active.any()):
                continue
            track_iou = float(ious.mean())
            tracks.append(
                {
                    "object_id": int(object_id),
                    "active": active,
                    "ptr": ptr,
                    "mem": mem,
                    "mean_iou": track_iou,
                    "positive": bool(track_iou >= 0.5),
                }
            )
        if not tracks:
            continue
        clips.append(
            {
                "task": int(task),
                "fold": int(task_to_fold[int(task)]),
                "online_clip": int(online_clip),
                "tracks": tracks,
            }
        )
    return clips


def make_batch(
    clips: list[dict],
    text_tokens: dict[int, np.ndarray],
    text_masks: dict[int, np.ndarray],
    motion_masks: dict[int, np.ndarray],
    device: torch.device,
) -> dict:
    batch_size = len(clips)
    max_tracks = max(len(clip["tracks"]) for clip in clips)
    max_text = max(
        int(text_tokens[clip["task"]].shape[0])
        for clip in clips
    )
    ptr = torch.zeros(
        batch_size, max_tracks, 8, 256, device=device
    )
    mem = torch.zeros(
        batch_size, max_tracks, 8, 64, device=device
    )
    active = torch.zeros(
        batch_size, max_tracks, 8, dtype=torch.bool, device=device
    )
    labels = torch.zeros(
        batch_size,
        max_tracks,
        dtype=torch.bool,
        device=device,
    )
    valid_track = torch.zeros(
        batch_size, max_tracks, dtype=torch.bool, device=device
    )
    text = torch.zeros(
        batch_size, max_text, 768, device=device
    )
    text_mask = torch.zeros(
        batch_size, max_text, dtype=torch.bool, device=device
    )
    motion = torch.zeros(
        batch_size, max_text, dtype=torch.bool, device=device
    )
    for batch_index, clip in enumerate(clips):
        for track_index, track in enumerate(clip["tracks"]):
            ptr[batch_index, track_index] = torch.from_numpy(
                track["ptr"]
            )
            mem[batch_index, track_index] = torch.from_numpy(
                track["mem"]
            )
            active[batch_index, track_index] = torch.from_numpy(
                track["active"]
            )
            labels[batch_index, track_index] = track["positive"]
            valid_track[batch_index, track_index] = True
        task = int(clip["task"])
        n_tokens = int(text_tokens[task].shape[0])
        text[batch_index, :n_tokens] = torch.from_numpy(
            text_tokens[task].astype(np.float32)
        )
        text_mask[batch_index, :n_tokens] = torch.from_numpy(
            text_masks[task].astype(bool)
        )
        motion[batch_index, :n_tokens] = torch.from_numpy(
            motion_masks[task].astype(bool)
        )
    return {
        "ptr": ptr,
        "mem": mem,
        "active": active,
        "labels": labels,
        "valid_track": valid_track,
        "text": text,
        "text_mask": text_mask,
        "motion": motion,
    }


def loss_for_clip(
    scores: torch.Tensor,
    labels: torch.Tensor,
    valid_track: torch.Tensor,
) -> torch.Tensor:
    valid = valid_track & labels.any() | valid_track
    # Multi-positive listwise + small BCE for stable gradients.
    masked_scores = scores.masked_fill(
        ~valid_track, -1e9
    )
    target = labels.float()
    soft = target / target.sum(
        dim=1, keepdim=True
    ).clamp_min(1.0)
    logp = F.log_softmax(masked_scores, dim=1)
    rank = -(
        soft * logp
    ).sum(dim=1)
    bce = F.binary_cross_entropy_with_logits(
        scores, target, reduction="none"
    )
    bce = (
        bce * valid_track.float()
    ).sum(dim=1) / valid_track.float().sum(
        dim=1
    ).clamp_min(1.0)
    return (rank + 0.25 * bce).mean()


@torch.inference_mode()
def predict(
    model: SolaStyleSelector,
    clips: list[dict],
    text_tokens: dict,
    text_masks: dict,
    motion_masks: dict,
    device: torch.device,
    batch_size: int = 8,
    text_override: dict | None = None,
    mask_override: dict | None = None,
) -> list[np.ndarray]:
    outputs = []
    for start in range(0, len(clips), batch_size):
        batch_clips = clips[start : start + batch_size]
        batch = make_batch(
            batch_clips,
            text_override or text_tokens,
            text_masks,
            mask_override or motion_masks,
            device,
        )
        scores = model(
            batch["ptr"],
            batch["mem"],
            batch["active"],
            batch["text"],
            batch["text_mask"],
            batch["motion"],
        )
        for row_index, clip in enumerate(batch_clips):
            outputs.append(
                scores[row_index, : len(clip["tracks"])]
                .cpu()
                .numpy()
            )
    return outputs


def metrics(
    clips: list[dict],
    scores: list[np.ndarray],
) -> dict:
    top1 = []
    top3 = []
    clip_aucs = []
    task_to_top1: dict[int, list[float]] = defaultdict(list)
    task_to_auc: dict[int, list[float]] = defaultdict(list)
    labels = []
    values = []
    pair_correct = 0
    pair_total = 0
    for clip, score in zip(clips, scores):
        tracks = clip["tracks"]
        y = np.asarray(
            [int(track["positive"]) for track in tracks],
            dtype=np.int64,
        )
        valid = np.asarray(
            [track["active"].any() for track in tracks],
            dtype=bool,
        )
        if not valid.any():
            continue
        order = np.argsort(-score, kind="stable")
        order = [int(index) for index in order if valid[index]]
        clip_top1 = float(any(y[index] > 0 for index in order[:1]))
        clip_top3 = float(any(y[index] > 0 for index in order[:3]))
        top1.append(clip_top1)
        top3.append(clip_top3)
        task_to_top1[int(clip["task"])].append(clip_top1)
        pos_rows = np.flatnonzero(valid & (y > 0))
        neg_rows = np.flatnonzero(valid & (y == 0))
        if len(pos_rows) and len(neg_rows):
            clip_auc = float(
                roc_auc_score(
                    y[valid],
                    np.asarray(score)[valid],
                )
            )
            clip_aucs.append(clip_auc)
            task_to_auc[int(clip["task"])].append(clip_auc)
        for pos_row in pos_rows:
            for neg_row in neg_rows:
                pair_total += 1
                pair_correct += int(
                    score[pos_row] > score[neg_row]
                )
        labels.extend(y[valid].tolist())
        values.extend(score[valid].astype(float).tolist())
    task_top1_means = [
        float(np.mean(values_for_task))
        for _, values_for_task in sorted(task_to_top1.items())
    ]
    task_auc_means = [
        float(np.mean(values_for_task))
        for _, values_for_task in sorted(task_to_auc.items())
    ]
    return {
        "clips": len(top1),
        "tasks": len(task_top1_means),
        "top1_positive": float(np.mean(top1)) if top1 else 0.0,
        "top3_positive": float(np.mean(top3)) if top3 else 0.0,
        "task_macro_top1_positive": (
            float(np.mean(task_top1_means))
            if task_top1_means
            else 0.0
        ),
        "clip_macro_auc": (
            float(np.mean(clip_aucs))
            if clip_aucs
            else 0.0
        ),
        "clip_auc_clips": len(clip_aucs),
        "task_macro_auc": (
            float(np.mean(task_auc_means))
            if task_auc_means
            else 0.0
        ),
        "pair_accuracy": (
            float(pair_correct / pair_total)
            if pair_total
            else 0.0
        ),
        "pairs": int(pair_total),
        "track_pooled_auc": (
            float(roc_auc_score(labels, values))
            if len(set(labels)) == 2
            else 0.0
        ),
    }


def score_records(
    clips: list[dict],
    scores: list[np.ndarray],
) -> list[dict]:
    records = []
    for clip, clip_scores in zip(clips, scores):
        records.append(
            {
                "task": int(clip["task"]),
                "fold": int(clip["fold"]),
                "online_clip": int(clip["online_clip"]),
                "tracks": [
                    {
                        "object_id": int(track["object_id"]),
                        "positive": bool(track["positive"]),
                        "mean_iou": float(track["mean_iou"]),
                        "active_frames": int(
                            track["active"].sum()
                        ),
                        "score": float(clip_scores[index]),
                    }
                    for index, track in enumerate(clip["tracks"])
                ],
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--text-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261228)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.cuda.set_device(0)
    started_at = time.time()

    with np.load(args.dataset, allow_pickle=False) as raw:
        data = {key: raw[key] for key in raw.files}
    manifest = json.loads(args.manifest.read_text())
    train_tasks = set(int(x) for x in manifest["train_tasks"])
    eval_tasks = set(
        int(x) for x in manifest["target_tasks"]
    ) | set(
        int(x) for x in manifest["random_eval_tasks"]
    )
    if not train_tasks.isdisjoint(eval_tasks):
        raise RuntimeError("train/eval task overlap")
    with np.load(args.text_cache, allow_pickle=False) as raw:
        tokens = raw["tokens"].astype(np.float32)
        attention = raw["attention_mask"].astype(bool)
        motion = raw["motion_mask"].astype(bool)
        task_indices = raw["task_indices"].astype(np.int64)
    text_tokens = {
        int(task): tokens[int(task)]
        for task in task_indices.tolist()
    }
    text_masks = {
        int(task): attention[int(task)]
        for task in task_indices.tolist()
    }
    motion_masks = {
        int(task): motion[int(task)]
        for task in task_indices.tolist()
    }

    clips = build_clip_groups(data)
    train_clips_all = [
        clip
        for clip in clips
        if int(clip["task"]) in train_tasks
        and any(track["positive"] for track in clip["tracks"])
    ]
    eval_clips_all = [
        clip
        for clip in clips
        if int(clip["task"]) in eval_tasks
    ]

    # Build shuffled text controls by task-level cyclic permutation.
    eval_task_list = sorted(eval_tasks)
    next_task = {
        task: eval_task_list[(index + 1) % len(eval_task_list)]
        for index, task in enumerate(eval_task_list)
    }
    shuffled_tokens = {
        task: text_tokens[next_task[task]]
        for task in eval_tasks
    }
    shuffled_text_masks = {
        task: text_masks[next_task[task]]
        for task in eval_tasks
    }
    shuffled_motion = {
        task: motion_masks[next_task[task]]
        for task in eval_tasks
    }

    results = {}
    predictions = {}
    epochs = args.epochs
    epoch_orders = []
    order_rng = np.random.default_rng(args.seed)
    base_order = np.arange(len(train_clips_all))
    for _ in range(epochs):
        epoch_order = base_order.copy()
        order_rng.shuffle(epoch_order)
        epoch_orders.append(epoch_order)

    for mode in ("sequence", "mean"):
        seed_everything(args.seed)
        model = SolaStyleSelector(mode=mode).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=7e-4, weight_decay=2e-2
        )
        for epoch in range(epochs):
            model.train()
            order = epoch_orders[epoch]
            losses = []
            for start in range(
                0, len(order), args.batch_size
            ):
                batch_clips = [
                    train_clips_all[index]
                    for index in order[
                        start : start + args.batch_size
                    ]
                ]
                # Fold isolation: this compact probe trains all
                # non-evaluation train videos together; held-out eval
                # tasks were excluded from train_tasks above.
                batch = make_batch(
                    batch_clips,
                    text_tokens,
                    text_masks,
                    motion_masks,
                    device,
                )
                scores = model(
                    batch["ptr"],
                    batch["mem"],
                    batch["active"],
                    batch["text"],
                    batch["text_mask"],
                    batch["motion"],
                )
                clip_losses = [
                    loss_for_clip(
                        scores[index : index + 1],
                        batch["labels"][index : index + 1],
                        batch["valid_track"][index : index + 1],
                    )
                    for index in range(len(batch_clips))
                ]
                loss = torch.stack(clip_losses).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )
                optimizer.step()
                losses.append(float(loss.detach()))
            if epoch == args.epochs - 1:
                print(
                    json.dumps(
                        {
                            "mode": mode,
                            "epoch": epoch + 1,
                            "loss": float(np.mean(losses)),
                            "elapsed_seconds": round(
                                time.time() - started_at, 3
                            ),
                        }
                    ),
                    flush=True,
                )
        model.eval()
        real_scores = predict(
            model,
            eval_clips_all,
            text_tokens,
            text_masks,
            motion_masks,
            device,
        )
        shuffled_scores = predict(
            model,
            eval_clips_all,
            text_tokens,
            shuffled_text_masks,
            motion_masks,
            device,
            text_override=shuffled_tokens,
            mask_override=shuffled_motion,
        )
        results[mode] = {
            "parameters_total": int(
                sum(
                    parameter.numel()
                    for parameter in model.parameters()
                    if parameter.requires_grad
                )
            ),
            "temporal_module_parameters": int(
                sum(
                    parameter.numel()
                    for parameter in model.temporal.parameters()
                    if parameter.requires_grad
                )
            ),
            "temporal_module_used": bool(mode == "sequence"),
            "real_text": metrics(eval_clips_all, real_scores),
            "shuffled_text": metrics(
                eval_clips_all, shuffled_scores
            ),
        }
        predictions[mode] = {
            "real_text": score_records(
                eval_clips_all, real_scores
            ),
            "shuffled_text": score_records(
                eval_clips_all, shuffled_scores
            ),
        }
    gate = {
        "identity_auroc_ge_0_80": bool(
            results["sequence"]["real_text"][
                "clip_macro_auc"
            ]
            >= 0.80
        ),
        "shuffle_auroc_drop_ge_0_10": bool(
            results["sequence"]["real_text"][
                "clip_macro_auc"
            ]
            - results["sequence"]["shuffled_text"][
                "clip_macro_auc"
            ]
            >= 0.10
        ),
        "pixel_sequence_vs_mean_auroc_gain_ge_0_05": bool(
            results["sequence"]["real_text"][
                "clip_macro_auc"
            ]
            - results["mean"]["real_text"][
                "clip_macro_auc"
            ]
            >= 0.05
        ),
        "pixel_sequence_vs_mean_top1_gain_ge_0_10": bool(
            results["sequence"]["real_text"][
                "top1_positive"
            ]
            - results["mean"]["real_text"][
                "top1_positive"
            ]
            >= 0.10
        ),
        "matched_control_only_temporal_aggregation": True,
    }
    report = {
        "protocol": {
            "small_probe_only": True,
            "strictly_causal_k8": True,
            "causal_scope": (
                "selector consumes only current online_clip K=8 slots; "
                "upstream pure SAM3 prefix parity previously passed on "
                "fixed tasks 3/7/187 at prefixes 8/16/24"
            ),
            "identity_labels": "track mean GT IoU >= 0.5; no gain labels",
            "train_videos": len(train_tasks),
            "eval_videos": len(eval_tasks),
            "train_clips": len(train_clips_all),
            "eval_clips": len(eval_clips_all),
            "eval_positive_clips": int(
                sum(
                    any(
                        track["positive"]
                        for track in clip["tracks"]
                    )
                    for clip in eval_clips_all
                )
            ),
            "epochs": args.epochs,
            "seed": args.seed,
            "dropout": 0.0,
            "paired_initialization_and_epoch_order": True,
            "only_variable": (
                "temporal MHA over K=8 vs direct active-frame mean; "
                "all other modules and data are identical"
            ),
            "primary_metric": (
                "equal-weight clip-macro AUROC on clips with both "
                "positive and negative tracks; Top1 counts every clip"
            ),
            "full529_run": False,
            "swap_gate": "not run; early gates first",
        },
        "artifacts": {
            "dataset_sha256": sha256_file(args.dataset),
            "manifest_sha256": sha256_file(args.manifest),
            "text_cache_sha256": sha256_file(args.text_cache),
            "script_sha256": sha256_file(Path(__file__)),
            "device": torch.cuda.get_device_name(0),
            "gpu_uuid": str(
                torch.cuda.get_device_properties(0).uuid
            ),
            "elapsed_seconds": round(
                time.time() - started_at, 3
            ),
        },
        "results": results,
        "early_gate": gate,
        "early_decision": (
            "CONTINUE_TO_SWAP_GATE"
            if all(gate.values())
            else "STOP_REPRESENTATION_ROUTE"
        ),
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    (args.output_dir / "predictions.json").write_text(
        json.dumps(predictions, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
