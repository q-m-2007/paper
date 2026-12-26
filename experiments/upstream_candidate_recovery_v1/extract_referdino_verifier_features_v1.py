#!/usr/bin/env python3
"""Extract top-query and mask-pooled ReferDINO features for P1 comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pycocotools import mask as coco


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


def pool_feature(feature: torch.Tensor, mask: np.ndarray) -> torch.Tensor:
    # feature: [C, H, W], mask: [96, 96]
    _, height, width = feature.shape
    coverage = torch.from_numpy(
        cv2.resize(
            mask.astype(np.float32),
            (width, height),
            interpolation=cv2.INTER_AREA,
        )
    ).to(feature.device)
    weight = coverage.sum().clamp_min(1e-6)
    pooled = (
        feature.float() * coverage[None]
    ).sum(dim=(1, 2)) / weight
    return F.normalize(pooled, dim=-1)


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
    captured = {}

    def class_hook(_module, inputs):
        captured["hs"] = inputs[0].detach().float()

    def pixel_hook(_module, _inputs, output):
        captured["mask_features"] = output.detach().float()

    handle_cls = model.class_embed[-1].register_forward_pre_hook(
        class_hook
    )
    handle_pix = model.pixel_decoder.register_forward_hook(
        pixel_hook
    )

    q_list, cand_list, p1_list, global_list = [], [], [], []
    scalars = []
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
        captured.clear()
        output = model.infer(
            samples, [str(task["expression"])], [target]
        )
        hs = captured["hs"]
        mask_features = captured["mask_features"]
        t_count = len(frames)
        query_count = hs.shape[1] if hs.ndim == 3 else hs.shape[0]
        if hs.ndim == 2:
            hs = hs.reshape(t_count, query_count, hs.shape[-1])
        if mask_features.ndim == 5:
            mask_features = mask_features[0]
        if mask_features.shape[0] != t_count:
            mask_features = mask_features.reshape(
                t_count,
                mask_features.shape[1],
                *mask_features.shape[-2:],
            )
        logits = output["pred_logits"][0].detach()
        query_scores = logits.sigmoid().mean(0).squeeze(-1)
        top_query = int(query_scores.argmax())
        mask_flat = output["pred_masks"][0].detach().reshape(
            -1,
            1,
            output["pred_masks"].shape[-2],
            output["pred_masks"].shape[-1],
        )
        masks96 = (
            F.interpolate(
                mask_flat,
                size=(96, 96),
                mode="bilinear",
                align_corners=False,
            )[:, 0]
            .sigmoid()
            > 0.5
        ).reshape(t_count, -1, 96, 96).cpu().numpy()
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
            ref_mask = masks96[local, top_query]
            gt = np.zeros((96, 96), dtype=bool)
            for aid in target_ids:
                gt |= decode_gt(aid, pos)
            p1_jf = float(score_masks_fast(gt, p1_mask[None])[2][0])
            ref_jf = float(score_masks_fast(gt, ref_mask[None])[2][0])
            q_emb = F.normalize(hs[local, top_query], dim=-1)
            cand_embed = pool_feature(
                mask_features[local], ref_mask
            )
            p1_embed = pool_feature(
                mask_features[local], p1_mask
            )
            global_embed = F.normalize(
                mask_features[local].mean(dim=(1, 2)), dim=-1
            )
            quality = np.asarray(
                packed["quality"][row, h], dtype=np.float32
            )
            q_list.append(q_emb.half().cpu().numpy())
            cand_list.append(cand_embed.half().cpu().numpy())
            p1_list.append(p1_embed.half().cpu().numpy())
            global_list.append(global_embed.half().cpu().numpy())
            ordered_scores = np.sort(
                query_scores.detach().cpu().numpy()
            )[::-1]
            scalars.append(
                [
                    float(tid),
                    float(pos),
                    float(p1_jf),
                    float(ref_jf),
                    float(ref_jf - p1_jf),
                    float(query_scores[top_query]),
                    float(
                        ordered_scores[0] - ordered_scores[1]
                        if len(ordered_scores) > 1
                        else ordered_scores[0]
                    ),
                    float(pilot.mask_iou(ref_mask, p1_mask)),
                    float(ref_mask.mean()),
                    float(p1_mask.mean()),
                    float(quality.mean()),
                    float(quality.max()),
                    float(final_action),
                    float(
                        int(raw_actions[row, h])
                    ),
                ]
            )
        del output, hs, mask_features, clip
        torch.cuda.empty_cache()
        if (index + 1) % 25 == 0 or index + 1 == len(windows):
            print(
                json.dumps(
                    {
                        "stage": "verifier_features",
                        "done": index + 1,
                        "total": len(windows),
                        "elapsed_s": round(
                            time.monotonic() - started, 2
                        ),
                    }
                ),
                flush=True,
            )
    handle_cls.remove()
    handle_pix.remove()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        query=np.stack(q_list),
        candidate=np.stack(cand_list),
        p1=np.stack(p1_list),
        global_context=np.stack(global_list),
        scalars=np.asarray(scalars, dtype=np.float32),
    )
    print(
        json.dumps(
            {
                "stage": "done",
                "rows": len(q_list),
                "output": str(args.output),
                "elapsed_s": time.monotonic() - started,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
