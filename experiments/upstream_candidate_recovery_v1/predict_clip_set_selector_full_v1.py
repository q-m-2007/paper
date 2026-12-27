#!/usr/bin/env python3
"""Run one or more clip selectors and export full node logits + records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import train_clip_set_selector_v2 as training
from clip_set_selector_v2 import ClipSetSelector


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", type=Path, action="append", required=True
    )
    parser.add_argument("--held-fold", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--record-output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--text-cache", type=Path, default=training.TEXT_CACHE
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)
    device = torch.device("cuda")
    clips = [
        clip
        for clip in training.load_clips(8, 8)
        if clip["fold"] == args.held_fold
    ]
    tasks = json.loads(training.TASKS.read_text())
    with np.load(args.text_cache, allow_pickle=False) as data:
        text_cache = {
            key: data[key].copy() for key in data.files
        }
    models = []
    for path in args.checkpoint:
        checkpoint = torch.load(
            path, map_location="cpu", weights_only=False
        )
        model = ClipSetSelector(
            hidden_dim=96,
            text_dim=int(text_cache["tokens"].shape[-1]),
            input_dim=256,
            aux_dim=64,
            geom_dim=int(checkpoint.get("geom_dim", 18)),
            num_sources=4,
            num_layers=2,
            heads=4,
            dropout=0.12,
            per_source_token=False,
            use_p1_features=bool(
                checkpoint.get("use_p1_features", False)
            ),
        )
        model.load_state_dict(checkpoint["state_dict"])
        models.append(model.to(device).eval())

    clip_task = []
    clip_positions = np.zeros((len(clips), 8), dtype=np.int64)
    clip_nframes = np.zeros(len(clips), dtype=np.int64)
    clip_present = np.zeros((len(clips), 8), dtype=bool)
    clip_p1_jf = np.zeros((len(clips), 8), dtype=np.float32)
    node_counts = np.zeros(len(clips), dtype=np.int64)
    node_logits_all = []
    node_frame_all = []
    node_source_all = []
    node_id_all = []
    node_record_all = []
    node_iou_all = []
    null_logits_all = np.zeros((len(clips), 8), dtype=np.float32)
    record_rows = []
    with torch.inference_mode():
        for start in range(0, len(clips), args.batch_size):
            chunk = clips[start : start + args.batch_size]
            batch = training.collate(chunk, text_cache, device)
            logits_sum = None
            null_sum = None
            for model in models:
                output = model(
                    batch["node_token"],
                    batch["node_aux"],
                    batch["node_geom"],
                    batch["node_mask16"],
                    batch["node_frame"],
                    batch["node_source"],
                    batch["node_p1"],
                    batch["node_valid"],
                    batch["text_tokens"],
                    batch["text_mask"],
                    batch["motion_mask"],
                )
                logits = output["node_logits"].float()
                null = output["null_logits"].float()
                logits_sum = (
                    logits if logits_sum is None else logits_sum + logits
                )
                null_sum = (
                    null if null_sum is None else null_sum + null
                )
            logits_sum = (logits_sum / len(models)).cpu().numpy()
            null_sum = (null_sum / len(models)).cpu().numpy()
            for local, clip in enumerate(chunk):
                clip_index = start + local
                count = len(clip["node_frame"])
                clip_task.append(int(clip["task"]))
                frame_count = len(clip["positions"])
                clip_nframes[clip_index] = frame_count
                clip_positions[clip_index, :frame_count] = clip[
                    "positions"
                ]
                clip_present[clip_index, :frame_count] = clip[
                    "frame_present"
                ].astype(bool)
                clip_p1_jf[clip_index, :frame_count] = clip[
                    "frame_p1_jf"
                ]
                node_counts[clip_index] = count
                node_logits_all.append(logits_sum[local, :count])
                node_frame_all.append(
                    clip["node_frame"][:count].astype(np.int64)
                )
                node_source_all.append(
                    clip["node_source"][:count].astype(np.int64)
                )
                node_id_all.append(
                    clip["node_id"][:count].astype(np.int64)
                )
                node_record_all.append(
                    clip["node_record_idx"][:count].astype(np.int64)
                )
                node_iou_all.append(
                    clip["node_iou"][:count].astype(np.float32)
                )
                null_logits_all[clip_index] = null_sum[local]

                for frame in range(frame_count):
                    indices = np.flatnonzero(
                        clip["node_frame"] == frame
                    )
                    source = clip["node_source"][indices]
                    scores = logits_sum[local, indices]
                    keep_mask = source == 3
                    keep_logit = (
                        float(scores[keep_mask].max())
                        if keep_mask.any()
                        else -1e9
                    )
                    keep_iou = (
                        float(
                            clip["node_iou"][indices][
                                keep_mask
                            ].max()
                        )
                        if keep_mask.any()
                        else 0.0
                    )
                    null_logit = float(null_sum[local, frame])
                    candidate_mask = source != 3
                    if candidate_mask.any():
                        candidates = np.flatnonzero(candidate_mask)
                        best = int(
                            scores[candidates].argmax()
                        )
                        node_index = int(indices[candidates[best]])
                        top_logit = float(
                            logits_sum[local, node_index]
                        )
                        top_source = int(
                            clip["node_source"][node_index]
                        )
                        top_node_id = int(
                            clip["node_id"][node_index]
                        )
                        top_record_idx = int(
                            clip["node_record_idx"][node_index]
                        )
                        top_iou = float(
                            clip["node_iou"][node_index]
                        )
                        margin = top_logit - max(
                            keep_logit, null_logit
                        )
                    else:
                        top_logit = -1e9
                        top_source = -1
                        top_node_id = -1
                        top_record_idx = -1
                        top_iou = 0.0
                        margin = -1e9
                    record_rows.append(
                        {
                            "task": int(clip["task"]),
                            "fold": int(clip["fold"]),
                            "position": int(
                                clip["positions"][frame]
                            ),
                            "frame": int(frame),
                            "present": int(
                                clip["frame_present"][frame]
                            ),
                            "p1_jf": float(
                                clip["frame_p1_jf"][frame]
                            ),
                            "task_frames": int(
                                tasks[int(clip["task"])]["frames"]
                            ),
                            "top_source": top_source,
                            "top_node_id": top_node_id,
                            "top_record_idx": top_record_idx,
                            "top_logit": top_logit,
                            "keep_logit": keep_logit,
                            "null_logit": null_logit,
                            "margin": margin,
                            "top_iou": top_iou,
                            "keep_iou": keep_iou,
                        }
                    )
    offsets = np.concatenate([[0], np.cumsum(node_counts)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        clip_task=np.asarray(clip_task),
        clip_positions=clip_positions,
        clip_nframes=clip_nframes,
        clip_present=clip_present,
        clip_p1_jf=clip_p1_jf,
        node_offsets=offsets,
        node_logits=np.concatenate(node_logits_all),
        node_frame=np.concatenate(node_frame_all),
        node_source=np.concatenate(node_source_all),
        node_id=np.concatenate(node_id_all),
        node_record_idx=np.concatenate(node_record_all),
        node_iou=np.concatenate(node_iou_all),
        null_logits=null_logits_all,
        checkpoints=np.asarray([str(path) for path in args.checkpoint]),
    )
    kwargs = {}
    for key in record_rows[0]:
        values = [row[key] for row in record_rows]
        kwargs[key] = (
            np.asarray(values, dtype=np.float64)
            if key
            in {
                "p1_jf",
                "top_logit",
                "keep_logit",
                "null_logit",
                "margin",
                "top_iou",
                "keep_iou",
            }
            else np.asarray(values)
        )
    np.savez_compressed(args.record_output, **kwargs)
    print(
        json.dumps(
            {
                "clips": len(clips),
                "frames": len(record_rows),
                "nodes": int(offsets[-1]),
                "output": str(args.output),
                "record_output": str(args.record_output),
            }
        )
    )


if __name__ == "__main__":
    main()
