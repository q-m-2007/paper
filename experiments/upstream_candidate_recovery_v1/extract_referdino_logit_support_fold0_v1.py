#!/usr/bin/env python3
"""Extract query mask-logit support inside P1 and candidate regions."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import numpy as np
import torch
import torch.nn.functional as F


DOC = Path("/mnt/data0/qiaomai/Documents")
REPORTS = DOC / "reports"
TASKS = REPORTS / "p1_rgle_v11/out/d17_baseline/tasks.json"
PACKED = REPORTS / "p1_rgle_v11/out/d17_baseline/packed.npz"
REPLAY = REPORTS / "p1_rgle_v11/out/d17_baseline/replay_decisions.npz"
META = DOC / "data/MeViS_v1/train/meta_expressions.json"
MASK_DICT_PATH = DOC / "data/MeViS_v1/train/mask_dict.json"
DATA_ROOT = DOC / "data/MeViS_v1/train"
REF_CODE = REPORTS / "p1_generalization_v2/code"
REFERDINO_ROOT = REPORTS / "p3_ctvc_v1/third_party/referdino"
RECOVERY_ROOT = REPORTS / "upstream_candidate_recovery_v1"

sys.path.insert(0, str(REFERDINO_ROOT / "vendor"))
sys.path.insert(0, str(REFERDINO_ROOT / "source"))
sys.path.insert(0, str(REF_CODE))
sys.path.insert(0, str(RECOVERY_ROOT))
sys.path.insert(0, str(REPORTS / "p2_identity_metric_v1/code"))

import pilot_referdino_gap_v1 as pilot  # noqa: E402
import probe_referdino_external_v1 as ref  # noqa: E402
from fast_patch_metrics_v1 import score_masks_fast  # noqa: E402


def video_fold(video: str) -> int:
    return int(
        hashlib.sha1(video.encode("utf-8")).hexdigest()[:8], 16
    ) % 5


def summarize_logits(
    values: torch.Tensor, mask: torch.Tensor
) -> tuple[float, float, float, float]:
    selected = values[mask]
    if selected.numel() == 0:
        return 0.0, 0.0, 0.0, 0.0
    return (
        float(selected.mean()),
        float(torch.quantile(selected.float(), 0.9)),
        float(selected.max()),
        float((selected > 0).float().mean()),
    )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=3)
    parser.add_argument("--held-fold", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)

    from misc import nested_tensor_from_videos_list

    sys.path.insert(0, str(REFERDINO_ROOT / "vendor"))
    sys.path.insert(0, str(REFERDINO_ROOT / "source"))

    tasks = json.loads(TASKS.read_text())
    meta = json.loads(META.read_text())["videos"]
    mask_dict = json.loads(MASK_DICT_PATH.read_text())
    decode_gt = pilot.make_gt_decoder(mask_dict)
    packed = dict(np.load(PACKED, allow_pickle=True))
    replay = np.load(REPLAY, allow_pickle=True)
    actions = replay["combined"]
    raw_actions = replay["raw"]
    packed_meta = packed["meta"]
    row_map = {}
    for row, (task_idx, block, count) in enumerate(packed_meta):
        for h in range(int(count)):
            row_map[(int(task_idx), int(block) * 8 + h)] = (row, h)

    windows = []
    for tid, task in enumerate(tasks):
        if video_fold(str(task["video"])) != args.held_fold:
            continue
        n = int(task["frames"])
        for start in range(0, n, 8):
            windows.append((tid, start, min(n, start + 8)))
    windows = windows[args.shard :: args.num_shards]
    if args.limit > 0:
        windows = windows[: args.limit]

    cfg = ref._load_cfg()
    model = pilot.build_model_from_checkpoint(cfg, args.checkpoint)
    rows = []
    started = time.monotonic()
    for index, (tid, start, end) in enumerate(windows):
        task = tasks[tid]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        frames = meta[video]["frames"][start:end]
        clip, _ = ref._load_clip(DATA_ROOT, video, frames)
        height, width = clip.shape[-2:]
        samples = nested_tensor_from_videos_list(
            clip[None], size_divisibility=1
        )
        target = {
            "size": torch.as_tensor(
                [height, width], device=clip.device
            )
        }
        output = model.infer(
            samples, [str(task["expression"])], [target]
        )
        logits = output["pred_logits"][0].detach()
        query_scores = logits.sigmoid().mean(0).squeeze(-1)
        ordered_scores = np.sort(
            query_scores.detach().cpu().numpy()
        )[::-1]
        top_query = int(query_scores.argmax())
        mask_logits = output["pred_masks"][0].detach()
        t_count = mask_logits.shape[0]
        query_count = mask_logits.shape[1]
        resized = F.interpolate(
            mask_logits.reshape(
                -1,
                1,
                mask_logits.shape[-2],
                mask_logits.shape[-1],
            ).float(),
            size=(96, 96),
            mode="bilinear",
            align_corners=False,
        ).reshape(t_count, query_count, 96, 96)
        target_ids = [
            str(value)
            for value in meta[video]["expressions"][exp_id].get(
                "anno_id", []
            )
        ]
        for local, pos in enumerate(range(start, end)):
            row, h = row_map[(tid, pos)]
            final_action = int(actions[row, h])
            p1_mask = pilot.compose(
                pilot.unpack_branches(packed["masks"][row, h]),
                final_action,
            )
            ref_mask = resized[local, top_query] > 0
            gt = np.zeros((96, 96), dtype=bool)
            for aid in target_ids:
                gt |= decode_gt(aid, pos)
            p1_jf = float(score_masks_fast(gt, p1_mask[None])[2][0])
            ref_jf = float(
                score_masks_fast(
                    gt, ref_mask.cpu().numpy()[None]
                )[2][0]
            )
            p1_mask_t = torch.from_numpy(p1_mask).to(
                ref_mask.device
            )
            top_p1_mean, top_p1_q90, top_p1_max, top_p1_pos = (
                summarize_logits(
                    resized[local, top_query], p1_mask_t
                )
            )
            top_cand_mean, top_cand_q90, top_cand_max, top_cand_pos = (
                summarize_logits(
                    resized[local, top_query], ref_mask
                )
            )
            p1_supports, cand_supports = [], []
            p1_pos_counts, cand_pos_counts = [], []
            for q in range(query_count):
                selected_p = resized[local, q][p1_mask_t]
                mean_p = (
                    float(selected_p.mean())
                    if selected_p.numel()
                    else 0.0
                )
                pos_p = (
                    float((selected_p > 0).float().mean())
                    if selected_p.numel()
                    else 0.0
                )
                q_mask = resized[local, q] > 0
                selected_c = resized[local, q][q_mask]
                mean_c = (
                    float(selected_c.mean())
                    if selected_c.numel()
                    else 0.0
                )
                pos_c = (
                    float((selected_c > 0).float().mean())
                    if selected_c.numel()
                    else 0.0
                )
                p1_supports.append(mean_p)
                cand_supports.append(mean_c)
                p1_pos_counts.append(pos_p)
                cand_pos_counts.append(pos_c)
            p1_supports = np.asarray(p1_supports)
            cand_supports = np.asarray(cand_supports)
            p1_pos_counts = np.asarray(p1_pos_counts)
            cand_pos_counts = np.asarray(cand_pos_counts)
            quality = np.asarray(
                packed["quality"][row, h], dtype=np.float32
            )
            rows.append(
                [
                    float(tid),
                    float(pos),
                    p1_jf,
                    ref_jf,
                    ref_jf - p1_jf,
                    float(query_scores[top_query]),
                    float(
                        ordered_scores[0] - ordered_scores[1]
                        if len(ordered_scores) > 1
                        else ordered_scores[0]
                    ),
                    float(pilot.mask_iou(ref_mask.cpu().numpy(), p1_mask)),
                    float(ref_mask.float().mean()),
                    float(p1_mask.mean()),
                    float(quality.mean()),
                    float(quality.max()),
                    float(final_action),
                    float(int(raw_actions[row, h])),
                    top_p1_mean,
                    top_p1_q90,
                    top_p1_max,
                    top_p1_pos,
                    top_cand_mean,
                    top_cand_q90,
                    top_cand_max,
                    top_cand_pos,
                    top_cand_mean - top_p1_mean,
                    top_cand_q90 - top_p1_q90,
                    float(p1_supports.max()),
                    int(p1_supports.argmax()),
                    float(p1_pos_counts.max()),
                    float(cand_supports.max()),
                    int(cand_supports.argmax()),
                    float(cand_pos_counts.max()),
                    float(cand_supports.max() - p1_supports.max()),
                ]
            )
        del output, logits, mask_logits, resized, clip
        torch.cuda.empty_cache()
        if (index + 1) % 25 == 0 or index + 1 == len(windows):
            print(
                json.dumps(
                    {
                        "stage": "logit_support",
                        "done": index + 1,
                        "total": len(windows),
                        "elapsed_s": round(
                            time.monotonic() - started, 2
                        ),
                    }
                ),
                flush=True,
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output, rows=np.asarray(rows, dtype=np.float32)
    )
    print(
        json.dumps(
            {
                "stage": "done",
                "rows": len(rows),
                "output": str(args.output),
                "elapsed_s": time.monotonic() - started,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
