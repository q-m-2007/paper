#!/usr/bin/env python3
"""Train the causal clip set selector on P1+SAM3+AMG nodes."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from clip_set_selector_v2 import ClipSetSelector


ROOT = Path(
    "/mnt/data0/qiaomai/Documents/reports/"
    "upstream_candidate_recovery_v1"
)
DATA = ROOT / "clip_set_selector_v2/data_folds1to4_v2"
TEXT_CACHE = ROOT / "text_tokens_roberta_v1.npz"
MOTION_CACHE = DATA / "node_motion_features_v1.npz"
JF_CACHE = DATA / "node_jf_exact_v1.npz"
TASKS = (
    ROOT.parent / "p1_rgle_v11/out/d17_baseline/tasks.json"
)
PACKED = (
    ROOT.parent / "p1_rgle_v11/out/d17_baseline/packed.npz"
)


def filter_nodes(
    archive: dict[str, np.ndarray],
    max_sam3: int,
    max_amg: int,
    source_mode: str = "all",
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    frame = archive["node_frame"].astype(np.int64)
    source = archive["node_source"].astype(np.int64)
    keep = np.zeros(len(frame), dtype=bool)
    for relative in range(8):
        for value, limit in ((0, 4), (1, max_sam3), (2, max_amg), (3, 1)):
            indices = np.flatnonzero(
                (frame == relative) & (source == value)
            )
            keep[indices[:limit]] = True
    allowed = {
        "all": {0, 1, 2, 3},
        "p1": {0, 3},
        "sam3": {1, 3},
        "amg": {2, 3},
    }[source_mode]
    keep &= np.isin(source, list(allowed))
    return {
        key: archive[key][keep]
        for key in (
            "node_frame",
            "node_source",
            "node_id",
            "node_record_idx",
            "node_token",
            "node_aux",
            "node_geom",
            "node_mask16",
            "node_iou",
            "node_instance_iou",
        )
    } | {
        key: archive[key]
        for key in (
            "frame_present",
            "frame_p1_jf",
            "frame_max_iou",
            "positions",
        )
    }, keep


def mask_iou16(left: np.ndarray, right: np.ndarray) -> float:
    a = left.astype(bool)
    b = right.astype(bool)
    union = int(np.count_nonzero(a | b))
    if union == 0:
        return 1.0
    return float(np.count_nonzero(a & b) / union)


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    denom = float(
        np.linalg.norm(left) * np.linalg.norm(right)
    )
    if denom <= 1e-8:
        return 0.0
    return float(np.dot(left, right) / denom)


def build_track_features(
    node_data: dict[str, np.ndarray],
    valid_frames: int,
) -> np.ndarray:
    frame = node_data["node_frame"].astype(np.int64)
    source = node_data["node_source"].astype(np.int64)
    node_id = node_data["node_id"].astype(np.int64)
    record_idx = node_data["node_record_idx"].astype(np.int64)
    mask16 = node_data["node_mask16"].astype(np.uint8)
    token = node_data["node_token"].astype(np.float32)
    track_keys = []
    for index in range(len(frame)):
        if source[index] == 2:
            key = (2, int(record_idx[index]))
        elif source[index] == 3:
            key = (3, -1)
        else:
            key = (int(source[index]), int(node_id[index]))
        track_keys.append(key)
    groups: dict[tuple[int, int], list[int]] = {}
    for index, key in enumerate(track_keys):
        groups.setdefault(key, []).append(index)
    features = np.zeros((len(frame), 8), dtype=np.float32)
    for indices in groups.values():
        by_frame = {int(frame[index]): index for index in indices}
        frames = sorted(by_frame)
        presence = float(
            len(frames) / max(valid_frames, 1)
        )
        span = float(
            (frames[-1] - frames[0])
            / max(valid_frames - 1, 1)
        ) if frames else 0.0
        for index in indices:
            current_frame = int(frame[index])
            previous = by_frame.get(current_frame - 1)
            following = by_frame.get(current_frame + 1)
            features[index, 0] = presence
            features[index, 1] = float(previous is not None)
            features[index, 2] = float(following is not None)
            features[index, 7] = span
            if previous is not None:
                features[index, 3] = mask_iou16(
                    mask16[index], mask16[previous]
                )
                features[index, 5] = cosine(
                    token[index], token[previous]
                )
            if following is not None:
                features[index, 4] = mask_iou16(
                    mask16[index], mask16[following]
                )
                features[index, 6] = cosine(
                    token[index], token[following]
                )
    return features


def build_p1_features(
    node_data: dict[str, np.ndarray],
    window_x: np.ndarray,
) -> np.ndarray:
    frame = node_data["node_frame"].astype(np.int64)
    source = node_data["node_source"].astype(np.int64)
    node_id = node_data["node_id"].astype(np.int64)
    mask16 = node_data["node_mask16"].astype(np.uint8)
    output = np.zeros(
        (len(frame), window_x.shape[-1]), dtype=np.float32
    )
    for index in range(len(frame)):
        if source[index] == 0:
            branch = int(node_id[index])
            if 0 <= branch < window_x.shape[0]:
                output[index] = window_x[branch]
    for index in range(len(frame)):
        if source[index] != 3:
            continue
        same_frame = np.flatnonzero(
            (source == 0) & (frame == frame[index])
        )
        if not len(same_frame):
            continue
        ious = [
            mask_iou16(mask16[index], mask16[candidate])
            for candidate in same_frame
        ]
        best = same_frame[int(np.argmax(ious))]
        output[index] = output[best]
    return output


def load_clips(
    max_sam3: int,
    max_amg: int,
    max_clips: int = 0,
    use_track_features: bool = True,
    source_mode: str = "all",
    use_motion_features: bool = False,
    jf_cache: Path = JF_CACHE,
) -> list[dict]:
    rows = [
        json.loads(line)
        for line in (DATA / "clip_index.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if max_clips:
        rows = rows[:max_clips]
    with np.load(PACKED, allow_pickle=False) as packed:
        packed_meta = packed["meta"].astype(np.int64)
        packed_x = packed["X"].astype(np.float32)
    window_lookup = {
        (int(tid), int(block)): packed_x[index]
        for index, (tid, block, _) in enumerate(packed_meta)
    }
    with np.load(MOTION_CACHE, allow_pickle=False) as motion:
        motion_offsets = motion["offsets"].astype(np.int64)
        motion_values = motion["node_motion"].astype(np.float32)
    with np.load(jf_cache, allow_pickle=False) as jf:
        jf_offsets = jf["offsets"].astype(np.int64)
        jf_values = jf["node_jf"].astype(np.float32)
    clips = []
    for row_index, row in enumerate(rows):
        path = ROOT / row["clip_path"]
        with np.load(path, allow_pickle=False) as archive:
            node_data, keep = filter_nodes(
                archive, max_sam3, max_amg, source_mode
            )
        if use_track_features:
            node_data["node_traj"] = build_track_features(
                node_data, len(node_data["positions"])
            )
        else:
            node_data["node_traj"] = np.zeros(
                (len(node_data["node_frame"]), 8),
                dtype=np.float32,
            )
        window_x = window_lookup.get(
            (int(row["task"]), int(row["clip_index"]))
        )
        if window_x is None:
            window_x = np.zeros(
                (4, packed_x.shape[-1]), dtype=np.float32
            )
        node_data["node_p1"] = build_p1_features(
            node_data, window_x
        )
        node_data["node_motion"] = motion_values[
            motion_offsets[row_index] : motion_offsets[row_index + 1]
        ][keep]
        node_data["node_jf"] = jf_values[
            jf_offsets[row_index] : jf_offsets[row_index + 1]
        ][keep]
        clips.append(
            {
                "task": int(row["task"]),
                "fold": int(row["fold"]),
                "positions": node_data["positions"].astype(np.int64),
                **node_data,
            }
        )
    return clips


def collate(
    clips: list[dict],
    text_cache: dict[str, np.ndarray],
    device: torch.device,
) -> dict:
    batch_size = len(clips)
    max_nodes = max(
        max(len(clip["node_frame"]) for clip in clips), 1
    )
    node_token = np.zeros(
        (batch_size, max_nodes, 256), dtype=np.float32
    )
    node_aux = np.zeros(
        (batch_size, max_nodes, 64), dtype=np.float32
    )
    node_geom = np.zeros(
        (batch_size, max_nodes, 10), dtype=np.float32
    )
    node_traj = np.zeros(
        (batch_size, max_nodes, 8), dtype=np.float32
    )
    node_p1 = np.zeros(
        (batch_size, max_nodes, 166), dtype=np.float32
    )
    node_motion = np.zeros(
        (batch_size, max_nodes, 18), dtype=np.float32
    )
    node_mask = np.zeros(
        (batch_size, max_nodes, 16, 16), dtype=np.float32
    )
    node_frame = np.zeros(
        (batch_size, max_nodes), dtype=np.int64
    )
    node_source = np.zeros(
        (batch_size, max_nodes), dtype=np.int64
    )
    node_valid = np.zeros(
        (batch_size, max_nodes), dtype=bool
    )
    node_iou = np.zeros(
        (batch_size, max_nodes), dtype=np.float32
    )
    node_jf = np.zeros(
        (batch_size, max_nodes), dtype=np.float32
    )
    node_id = np.full(
        (batch_size, max_nodes), -1, dtype=np.int64
    )
    node_record_idx = np.full(
        (batch_size, max_nodes), -1, dtype=np.int64
    )
    frame_present = np.zeros((batch_size, 8), dtype=bool)
    frame_valid = np.zeros((batch_size, 8), dtype=bool)
    frame_p1_jf = np.zeros((batch_size, 8), dtype=np.float32)
    positions = np.zeros((batch_size, 8), dtype=np.int64)
    text_dim = int(text_cache["tokens"].shape[-1])
    text_tokens = np.zeros(
        (batch_size, 32, text_dim), dtype=np.float32
    )
    text_mask = np.zeros((batch_size, 32), dtype=bool)
    motion_mask = np.zeros((batch_size, 32), dtype=bool)
    for index, clip in enumerate(clips):
        count = len(clip["node_frame"])
        frame_count = len(clip["positions"])
        node_token[index, :count] = clip["node_token"]
        node_aux[index, :count] = clip["node_aux"]
        node_geom[index, :count] = clip["node_geom"]
        node_traj[index, :count] = clip["node_traj"]
        node_p1[index, :count] = clip["node_p1"]
        node_motion[index, :count] = clip["node_motion"]
        node_mask[index, :count] = clip["node_mask16"]
        node_frame[index, :count] = clip["node_frame"]
        node_source[index, :count] = clip["node_source"]
        node_valid[index, :count] = True
        node_iou[index, :count] = clip["node_iou"]
        node_jf[index, :count] = clip["node_jf"]
        node_id[index, :count] = clip["node_id"]
        node_record_idx[index, :count] = clip["node_record_idx"]
        frame_present[index, :frame_count] = (
            clip["frame_present"].astype(bool)
        )
        frame_valid[index, :frame_count] = True
        frame_p1_jf[index, :frame_count] = clip["frame_p1_jf"]
        positions[index, :frame_count] = clip["positions"]
        task = clip["task"]
        text_tokens[index] = text_cache["tokens"][task]
        text_mask[index] = text_cache["attention_mask"][task]
        motion_mask[index] = text_cache["motion_mask"][task]
    use_motion = any(
        clip.get("use_motion_features", False)
        for clip in clips
    )
    node_geom_all = (
        np.concatenate(
            [node_geom, node_traj, node_motion], axis=-1
        )
        if use_motion
        else np.concatenate([node_geom, node_traj], axis=-1)
    )
    return {
        "node_token": torch.from_numpy(node_token).to(device),
        "node_aux": torch.from_numpy(node_aux).to(device),
        "node_geom": torch.from_numpy(node_geom_all).to(device),
        "node_mask16": torch.from_numpy(node_mask).to(device),
        "node_frame": torch.from_numpy(node_frame).to(device),
        "node_source": torch.from_numpy(node_source).to(device),
        "node_p1": torch.from_numpy(node_p1).to(device),
        "node_valid": torch.from_numpy(node_valid).to(device),
        "node_iou": torch.from_numpy(node_iou).to(device),
        "node_jf": torch.from_numpy(node_jf).to(device),
        "node_id": torch.from_numpy(node_id).to(device),
        "node_record_idx": torch.from_numpy(
            node_record_idx
        ).to(device),
        "frame_present": torch.from_numpy(frame_present).to(device),
        "frame_valid": torch.from_numpy(frame_valid).to(device),
        "frame_p1_jf": torch.from_numpy(frame_p1_jf).to(device),
        "positions": torch.from_numpy(positions).to(device),
        "text_tokens": torch.from_numpy(text_tokens).to(device),
        "text_mask": torch.from_numpy(text_mask).to(device),
        "motion_mask": torch.from_numpy(motion_mask).to(device),
    }


def compute_loss(
    output: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    task_frame_weight: torch.Tensor,
    keep_ranking_weight: float,
    target_mode: str,
) -> tuple[torch.Tensor, dict[str, float]]:
    logits = output["node_logits"]
    null_logits = output["null_logits"]
    losses = []
    weights = []
    bce_values = []
    rank_values = []
    null_values = []
    for clip_index in range(logits.shape[0]):
        frame_weight = float(task_frame_weight[clip_index])
        for frame in range(8):
            if not bool(batch["frame_valid"][clip_index, frame]):
                continue
            mask = (
                batch["node_valid"][clip_index]
                & (batch["node_frame"][clip_index] == frame)
            )
            present = bool(
                batch["frame_present"][clip_index, frame]
            )
            null_target = 0.0 if present else 1.0
            null_loss = F.binary_cross_entropy_with_logits(
                null_logits[clip_index, frame],
                torch.tensor(
                    null_target,
                    device=null_logits.device,
                ),
            )
            if not bool(mask.any()):
                losses.append(null_loss)
                weights.append(frame_weight)
                null_values.append(float(null_loss.detach()))
                continue
            frame_logits = logits[clip_index][mask]
            frame_iou = batch["node_iou"][clip_index][mask]
            target = (
                batch["node_jf"][clip_index][mask] / 100.0
                if target_mode == "jf"
                else frame_iou
            )
            frame_source = batch["node_source"][clip_index][mask]
            bce = F.binary_cross_entropy_with_logits(
                frame_logits,
                (target >= 0.5).float(),
            )
            keep_local = torch.nonzero(
                frame_source == 3, as_tuple=False
            ).squeeze(-1)
            candidate_local = torch.nonzero(
                frame_source != 3, as_tuple=False
            ).squeeze(-1)
            keep_ranking = frame_logits.new_zeros(())
            if len(keep_local) and len(candidate_local):
                keep_index = keep_local[
                    frame_logits[keep_local].argmax()
                ]
                candidate_index = candidate_local[
                    target[candidate_local].argmax()
                ]
                iou_margin = (
                    target[candidate_index]
                    - target[keep_index]
                )
                candidate_wins = torch.sigmoid(
                    20.0 * (iou_margin - 0.05)
                )
                keep_ranking = candidate_wins * F.softplus(
                    frame_logits[keep_index]
                    - frame_logits[candidate_index]
                    + 0.5
                ) + (1.0 - candidate_wins) * F.softplus(
                    frame_logits[candidate_index]
                    - frame_logits[keep_index]
                    + 0.5
                )
            if present:
                best_iou = float(target.max().detach())
                if best_iou >= 0.5:
                    temperature = 0.10
                    target = torch.softmax(
                        (target - target.max())
                        / temperature,
                        dim=0,
                    )
                    rank = -(
                        target
                        * F.log_softmax(frame_logits, dim=0)
                    ).sum()
                else:
                    # A present frame with no good node still teaches the
                    # selector which proposals are negatives.
                    rank = frame_logits.new_zeros(())
                frame_loss = (
                    bce
                    + 0.35 * null_loss
                    + rank
                    + keep_ranking_weight * keep_ranking
                )
                bce_values.append(float(bce.detach()))
                if best_iou >= 0.5:
                    rank_values.append(float(rank.detach()))
            else:
                frame_loss = 0.25 * bce + 2.0 * null_loss
                null_values.append(float(null_loss.detach()))
            losses.append(frame_loss)
            weights.append(frame_weight)
    stacked = torch.stack(losses)
    weight_t = torch.tensor(
        weights, dtype=stacked.dtype, device=stacked.device
    )
    total = (stacked * weight_t).sum() / weight_t.sum().clamp_min(
        1e-12
    )
    return total, {
        "bce": float(np.mean(bce_values)) if bce_values else 0.0,
        "rank": float(np.mean(rank_values)) if rank_values else 0.0,
        "null": float(np.mean(null_values)) if null_values else 0.0,
    }


@torch.inference_mode()
def predict_fold(
    model: ClipSetSelector,
    clips: list[dict],
    text_cache: dict[str, np.ndarray],
    task_frames: dict[int, int],
    device: torch.device,
    batch_size: int,
) -> list[dict]:
    records = []
    model.eval()
    for start in range(0, len(clips), batch_size):
        chunk = clips[start : start + batch_size]
        batch = collate(chunk, text_cache, device)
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
        logits = output["node_logits"].cpu().numpy()
        null_logits = output["null_logits"].cpu().numpy()
        for clip_index, clip in enumerate(chunk):
            frame_present = clip["frame_present"].astype(bool)
            frame_p1_jf = clip["frame_p1_jf"].astype(np.float64)
            for frame, position in enumerate(
                clip["positions"].tolist()
            ):
                node_indices = np.flatnonzero(
                    clip["node_frame"] == frame
                )
                source = clip["node_source"][node_indices]
                scores = logits[clip_index, node_indices]
                keep_mask = source == 3
                keep_logit = (
                    float(scores[keep_mask].max())
                    if keep_mask.any()
                    else -1e9
                )
                keep_iou = (
                    float(
                        clip["node_iou"][node_indices][
                            keep_mask
                        ].max()
                    )
                    if keep_mask.any()
                    else 0.0
                )
                null_logit = float(null_logits[clip_index, frame])
                candidate_mask = source != 3
                if candidate_mask.any():
                    candidate_local = np.flatnonzero(candidate_mask)
                    best_local = int(
                        scores[candidate_local].argmax()
                    )
                    node_index = int(
                        node_indices[candidate_local[best_local]]
                    )
                    top_logit = float(logits[clip_index, node_index])
                    top_source = int(clip["node_source"][node_index])
                    top_node_id = int(clip["node_id"][node_index])
                    top_record_idx = int(
                        clip["node_record_idx"][node_index]
                    )
                    top_iou = float(clip["node_iou"][node_index])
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
                records.append(
                    {
                        "task": int(clip["task"]),
                        "fold": int(clip["fold"]),
                        "position": int(position),
                        "frame": int(frame),
                        "present": int(frame_present[frame]),
                        "p1_jf": float(frame_p1_jf[frame]),
                        "task_frames": int(
                            task_frames[int(clip["task"])]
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
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--held-fold", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--max-sam3", type=int, default=8)
    parser.add_argument("--max-amg", type=int, default=8)
    parser.add_argument("--max-clips", type=int, default=0)
    parser.add_argument("--eval-limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--per-source-token", action="store_true"
    )
    parser.add_argument(
        "--disable-track-features", action="store_true"
    )
    parser.add_argument(
        "--keep-ranking-weight", type=float, default=0.0
    )
    parser.add_argument(
        "--source-mode",
        choices=["all", "p1", "sam3", "amg"],
        default="all",
    )
    parser.add_argument(
        "--use-p1-features", action="store_true"
    )
    parser.add_argument(
        "--use-motion-features", action="store_true"
    )
    parser.add_argument(
        "--target-mode",
        choices=["iou", "jf"],
        default="iou",
    )
    parser.add_argument(
        "--text-cache", type=Path, default=TEXT_CACHE
    )
    parser.add_argument(
        "--jf-cache",
        type=Path,
        default=JF_CACHE,
        help=(
            "Node exact96 J&F cache. Use node_jf_recomputed.npz for "
            "audited labels; the legacy node_jf_exact_v1.npz has a known "
            "source-0 label mismatch."
        ),
    )
    parser.add_argument(
        "--snapshots", type=int, nargs="*", default=[]
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "clip_set_selector_v2/pilot",
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    tasks = json.loads(TASKS.read_text())
    task_frames = {
        int(index): int(task.get("frames", 0))
        for index, task in enumerate(tasks)
    }
    clips = load_clips(
        args.max_sam3,
        args.max_amg,
        args.max_clips,
        use_track_features=not args.disable_track_features,
        source_mode=args.source_mode,
        use_motion_features=args.use_motion_features,
        jf_cache=args.jf_cache,
    )
    for clip in clips:
        clip["use_motion_features"] = args.use_motion_features
    train_clips = [
        clip for clip in clips if clip["fold"] != args.held_fold
    ]
    eval_clips = [
        clip for clip in clips if clip["fold"] == args.held_fold
    ]
    if args.eval_limit:
        eval_clips = eval_clips[: args.eval_limit]
    with np.load(args.text_cache, allow_pickle=False) as data:
        text_cache = {
            key: data[key].copy() for key in data.files
        }
    model = ClipSetSelector(
        hidden_dim=96,
        text_dim=int(text_cache["tokens"].shape[-1]),
        input_dim=256,
        aux_dim=64,
        geom_dim=36 if args.use_motion_features else 18,
        num_sources=4,
        num_layers=2,
        heads=4,
        dropout=0.12,
        per_source_token=args.per_source_token,
        use_p1_features=args.use_p1_features,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=8e-4, weight_decay=0.02
    )
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    print(
        json.dumps(
            {
                "stage": "dataset",
                "train_clips": len(train_clips),
                "eval_clips": len(eval_clips),
                "parameters": sum(
                    parameter.numel()
                    for parameter in model.parameters()
                ),
            }
        ),
        flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = torch.randperm(
            len(train_clips), generator=generator
        ).tolist()
        losses = []
        diagnostics = {"bce": [], "rank": [], "null": []}
        for start in range(0, len(permutation), args.batch_size):
            batch_indices = permutation[start : start + args.batch_size]
            chunk = [train_clips[index] for index in batch_indices]
            batch = collate(chunk, text_cache, device)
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
            frame_weight = torch.tensor(
                [
                    1.0 / task_frames[clip["task"]]
                    for clip in chunk
                ],
                dtype=torch.float32,
                device=device,
            )
            loss, parts = compute_loss(
                output,
                batch,
                frame_weight,
                args.keep_ranking_weight,
                args.target_mode,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )
            optimizer.step()
            losses.append(float(loss.detach()))
            for key in diagnostics:
                diagnostics[key].append(parts[key])
            if (start // args.batch_size + 1) % 50 == 0:
                print(
                    json.dumps(
                        {
                            "stage": "train",
                            "epoch": epoch,
                            "step": start // args.batch_size + 1,
                            "steps": int(
                                np.ceil(
                                    len(permutation) / args.batch_size
                                )
                            ),
                            "loss": float(
                                np.mean(losses[-50:])
                            ),
                            "bce": float(
                                np.mean(diagnostics["bce"][-50:])
                            ),
                            "rank": float(
                                np.mean(diagnostics["rank"][-50:])
                            ),
                        }
                    ),
                    flush=True,
                )
        print(
            json.dumps(
                {
                    "stage": "epoch",
                    "epoch": epoch,
                    "loss": float(np.mean(losses)),
                    "bce": float(np.mean(diagnostics["bce"])),
                    "rank": float(np.mean(diagnostics["rank"])),
                    "null": float(np.mean(diagnostics["null"])),
                }
            ),
            flush=True,
        )
        if epoch in args.snapshots:
            records = predict_fold(
                model,
                eval_clips,
                text_cache,
                task_frames,
                device,
                batch_size=args.batch_size,
            )
            args.output_dir.mkdir(parents=True, exist_ok=True)
            output = args.output_dir / f"{args.held_fold}_epoch{epoch}.npz"
            np.savez_compressed(
                output,
                **{
                    key: np.asarray(
                        [record[key] for record in records]
                    )
                    for key in records[0]
                },
            )
            print(
                json.dumps(
                    {
                        "stage": "snapshot",
                        "epoch": epoch,
                        "output": str(output),
                    }
                ),
                flush=True,
            )
            model.train()
    records = predict_fold(
        model,
        eval_clips,
        text_cache,
        task_frames,
        device,
        batch_size=args.batch_size,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / (
        f"{args.held_fold}")
    np.savez_compressed(
        str(output.with_suffix(".npz")),
        **{
            key: np.asarray([row[key] for row in records])
            for key in records[0]
        },
    )
    torch.save(
        {
            "state_dict": model.state_dict(),
            "held_fold": args.held_fold,
            "epochs": args.epochs,
            "max_sam3": args.max_sam3,
            "max_amg": args.max_amg,
            "use_p1_features": args.use_p1_features,
            "source_mode": args.source_mode,
            "text_cache": str(args.text_cache),
            "geom_dim": 36 if args.use_motion_features else 18,
            "target_mode": args.target_mode,
            "jf_cache": str(args.jf_cache),
        },
        str(output.with_suffix(".pt")),
    )
    print(
        json.dumps(
            {
                "stage": "done",
                "frames": len(records),
                "prediction": str(output.with_suffix(".npz")),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
