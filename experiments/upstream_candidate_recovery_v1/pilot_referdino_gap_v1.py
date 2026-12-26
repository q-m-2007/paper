#!/usr/bin/env python3
"""Evaluate clean ReferDINO clip masks on the train529 AMG-gap pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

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

sys.path.insert(0, str(REFERDINO_ROOT / "vendor"))
sys.path.insert(0, str(REFERDINO_ROOT / "source"))
sys.path.insert(0, str(REF_CODE))
sys.path.insert(0, str(REPORTS / "p2_identity_metric_v1/code"))

import probe_referdino_external_v1 as ref  # noqa: E402
from fast_patch_metrics_v1 import score_masks_fast  # noqa: E402

CODES = (0, 1, 2, 3, 4, 6)


def video_fold(video: str) -> int:
    return int(
        hashlib.sha1(video.encode("utf-8")).hexdigest()[:8], 16
    ) % 5


def build_model_from_checkpoint(cfg, checkpoint_path: Path):
    import transformers

    ref._install_python_only_deform_attn()
    original_from_pretrained = transformers.BertModel.from_pretrained

    def _from_pretrained(cls, name_or_path, *model_args, **kwargs):
        path = Path(str(name_or_path))
        has_weights = path.is_dir() and any(
            (path / filename).exists()
            for filename in (
                "pytorch_model.bin",
                "model.safetensors",
                "tf_model.h5",
                "model.ckpt.index",
            )
        )
        if path.is_dir() and not has_weights:
            config = transformers.AutoConfig.from_pretrained(path)
            return cls(config, *model_args, **kwargs)
        return original_from_pretrained(
            name_or_path, *model_args, **kwargs
        )

    transformers.BertModel.from_pretrained = classmethod(
        _from_pretrained
    )
    from models import build_model

    model, _, _ = build_model(cfg)
    transformers.BertModel.from_pretrained = original_from_pretrained
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    state = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
        else checkpoint
    )
    missing, unexpected = model.load_state_dict(state, strict=False)
    unexpected = [
        key
        for key in unexpected
        if not key.endswith(("total_params", "total_ops"))
    ]
    print(
        json.dumps(
            {
                "stage": "checkpoint_loaded",
                "path": str(checkpoint_path),
                "missing": len(missing),
                "unexpected": len(unexpected),
            }
        ),
        flush=True,
    )
    model.to("cuda").eval()
    return model


def unpack_branches(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(np.asarray(packed, dtype=np.uint8), axis=-1)[
        ..., :96
    ].astype(bool)


def compose(branches: np.ndarray, code: int) -> np.ndarray:
    if code in (0, 1, 2, 3):
        return branches[code]
    if code == 4:
        return branches[0] | branches[1]
    if code == 6:
        return np.logical_or.reduce(branches, axis=0)
    raise ValueError(code)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return 1.0 if union == 0 else float(inter) / union


def mask_bbox(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return np.zeros(4, dtype=np.float32)
    return np.asarray(
        [
            xs.min() / 96.0,
            ys.min() / 96.0,
            (xs.max() + 1) / 96.0,
            (ys.max() + 1) / 96.0,
        ],
        dtype=np.float32,
    )


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    if not (
        a[2] > a[0] and a[3] > a[1] and b[2] > b[0] and b[3] > b[1]
    ):
        return 0.0
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )
    ua = (
        (a[2] - a[0]) * (a[3] - a[1])
        + (b[2] - b[0]) * (b[3] - b[1])
        - inter
    )
    return float(inter / max(float(ua), 1e-8))


def clip_stability(masks: np.ndarray, local: int) -> float:
    if len(masks) <= 1:
        return 1.0
    values = [
        mask_iou(masks[local], masks[other])
        for other in range(len(masks))
        if other != local
    ]
    return float(np.mean(values))


def make_gt_decoder(mask_dict: dict):
    cache: dict[tuple[str, int], np.ndarray] = {}

    def decode(aid: str, pos: int) -> np.ndarray:
        key = (str(aid), int(pos))
        value = cache.get(key)
        if value is not None:
            return value
        seq = mask_dict.get(str(aid))
        if not isinstance(seq, list) or pos >= len(seq) or seq[pos] is None:
            value = np.zeros((96, 96), dtype=bool)
        else:
            rle = seq[pos]
            if float(coco.area(rle)) <= 0:
                value = np.zeros((96, 96), dtype=bool)
            else:
                native = np.asarray(coco.decode(rle), dtype=np.uint8)
                value = (
                    cv2.resize(
                        native,
                        (96, 96),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    > 0
                )
        cache[key] = value
        return value

    return decode


def load_pilot_windows() -> dict[tuple[int, int], list[int]]:
    root = REPORTS / "upstream_candidate_recovery_v1/pilot_features"
    by_window: dict[tuple[int, int], list[int]] = defaultdict(list)
    for path in sorted(root.glob("pilot_*.json")):
        for record in json.loads(path.read_text())["records"]:
            tid = int(record["tid"])
            pos = int(record["pos"])
            by_window[(tid, (pos // 8) * 8)].append(pos)
    for key in by_window:
        by_window[key] = sorted(set(by_window[key]))
    return dict(by_window)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--all-train-windows", action="store_true")
    parser.add_argument("--store-queries", action="store_true")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REFERDINO_ROOT / "ckpt/ryt_swinb.pth",
    )
    parser.add_argument("--held-fold", type=int, default=-1)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)

    from misc import nested_tensor_from_videos_list

    # fast_patch_metrics adds SAMWISE to sys.path; restart ReferDINO's
    # original import order after all frozen helper imports.
    sys.path.insert(0, str(REFERDINO_ROOT / "vendor"))
    sys.path.insert(0, str(REFERDINO_ROOT / "source"))

    tasks = json.loads(TASKS.read_text())
    meta = json.loads(META.read_text())["videos"]
    if args.all_train_windows:
        windows = {}
        for tid, task in enumerate(tasks):
            n_frames = int(task["frames"])
            for start in range(0, n_frames, 8):
                windows[(tid, start)] = list(
                    range(start, min(n_frames, start + 8))
                )
    else:
        windows = load_pilot_windows()
    if args.held_fold >= 0:
        windows = {
            key: value
            for key, value in windows.items()
            if video_fold(str(tasks[key[0]]["video"]))
            == args.held_fold
        }
    selected = list(sorted(windows.items()))[args.shard :: args.num_shards]
    partial_path = args.output.with_suffix(".partial.jsonl")
    done = set()
    if args.resume and partial_path.exists():
        for line in partial_path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                done.add((int(record["tid"]), int(record["window_start"])))
    selected = [
        item
        for item in selected
        if (int(item[0][0]), int(item[0][1])) not in done
    ]
    if args.limit > 0:
        selected = selected[: args.limit]

    mask_dict = json.loads(MASK_DICT_PATH.read_text())
    decode_gt = make_gt_decoder(mask_dict)
    packed_data = dict(np.load(PACKED, allow_pickle=True))
    replay = np.load(REPLAY, allow_pickle=True)
    actions = replay["combined"]
    raw_actions = replay["raw"]
    packed_meta = packed_data["meta"]
    row_map: dict[tuple[int, int], tuple[int, int]] = {}
    for row, (task_idx, block, count) in enumerate(packed_meta):
        for h in range(int(count)):
            row_map[(int(task_idx), int(block) * 8 + h)] = (row, h)

    cfg = ref._load_cfg()
    model = build_model_from_checkpoint(cfg, args.checkpoint)
    started = time.monotonic()
    records = []
    for index, ((tid, window_start), target_positions) in enumerate(
        selected
    ):
        task = tasks[tid]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        caption = str(task["expression"])
        all_frames = meta[video]["frames"]
        window_end = min(len(all_frames), window_start + 8)
        frame_names = all_frames[window_start:window_end]
        clip, sizes = ref._load_clip(DATA_ROOT, video, frame_names)
        height, width = clip.shape[-2:]
        samples = nested_tensor_from_videos_list(
            clip[None], size_divisibility=1
        )
        target = {
            "size": torch.as_tensor(
                [height, width], device=clip.device
            )
        }
        outputs = model.infer(samples, [caption], [target])
        logits = outputs["pred_logits"][0].detach()
        mask_logits = outputs["pred_masks"][0].detach()
        query_scores = (
            logits.sigmoid().mean(dim=0).squeeze(-1)
        )
        frame_scores = logits.sigmoid().squeeze(-1)
        clip_top_query = int(query_scores.argmax())
        mask_flat = mask_logits.reshape(
            -1, 1, mask_logits.shape[-2], mask_logits.shape[-1]
        )
        masks = (
            F.interpolate(
                mask_flat,
                size=(96, 96),
                mode="bilinear",
                align_corners=False,
            )[:, 0]
            .sigmoid()
            > 0.5
        ).reshape(
            mask_logits.shape[0],
            mask_logits.shape[1],
            96,
            96,
        ).cpu().numpy()

        target_ids = [
            str(value)
            for value in meta[video]["expressions"][exp_id].get(
                "anno_id", []
            )
        ]
        p1_masks_local = []
        for local_index, position in enumerate(
            range(window_start, window_end)
        ):
            row, h = row_map[(tid, position)]
            p1_masks_local.append(
                compose(
                    unpack_branches(packed_data["masks"][row, h]),
                    int(actions[row, h]),
                )
            )
        for pos in target_positions:
            local = pos - window_start
            if not 0 <= local < masks.shape[0]:
                continue
            gt = np.zeros((96, 96), dtype=bool)
            for aid in target_ids:
                gt |= decode_gt(aid, pos)
            row, h = row_map[(tid, pos)]
            final_action = int(actions[row, h])
            p1_mask = p1_masks_local[local]
            js, fs, jfs = score_masks_fast(gt, masks[local])
            p1_jf = float(score_masks_fast(gt, p1_mask[None])[2][0])
            clip_query_jf = float(jfs[clip_top_query])
            frame_query = int(frame_scores[local].argmax())
            frame_query_jf = float(jfs[frame_query])
            best_query = int(jfs.argmax())
            ordered_scores = np.sort(
                query_scores.detach().cpu().numpy()
            )[::-1]
            score_margin = float(
                ordered_scores[0] - ordered_scores[1]
                if len(ordered_scores) > 1
                else ordered_scores[0]
            )
            ref_mask = masks[local, clip_top_query]
            p1_bbox = mask_bbox(p1_mask)
            ref_bbox = mask_bbox(ref_mask)
            p1_area = int(p1_mask.sum())
            ref_area = int(ref_mask.sum())
            quality = np.asarray(
                packed_data["quality"][row, h], dtype=np.float32
            )
            loc = np.asarray(
                packed_data["loc"][row, h], dtype=np.float32
            )
            loc_valid = bool(
                loc[2] > loc[0] and loc[3] > loc[1]
            )
            extra = {
                "iou_ref_p1": mask_iou(ref_mask, p1_mask),
                "ref_area_frac": ref_area / 9216.0,
                "p1_area_frac": p1_area / 9216.0,
                "log_area_ratio_ref_p1": float(
                    np.log(
                        max(ref_area, 1)
                        / max(p1_area, 1)
                    )
                ),
                "box_iou_ref_p1": box_iou(ref_bbox, p1_bbox),
                "ref_clip_stability": clip_stability(
                    masks[:, clip_top_query], local
                ),
                "query_score_margin": score_margin,
                "top1_query_score": float(query_scores[clip_top_query]),
                "top2_query_score": float(ordered_scores[1]),
                "p1_quality_mean": float(quality.mean()),
                "p1_quality_max": float(quality.max()),
                "p1_quality_action": float(
                    quality[min(final_action, 3)]
                ),
                "p1_quality_gap": float(
                    quality.max() - quality[0]
                ),
                "p1_action": final_action,
                "p1_raw_action": int(raw_actions[row, h]),
                "loc_valid": float(loc_valid),
                "ref_boxfit_loc": (
                    box_iou(ref_bbox, loc) if loc_valid else 0.0
                ),
                "p1_boxfit_loc": (
                    box_iou(p1_bbox, loc) if loc_valid else 0.0
                ),
                "boxfit_diff_loc": (
                    box_iou(ref_bbox, loc)
                    - box_iou(p1_bbox, loc)
                    if loc_valid
                    else 0.0
                ),
            }
            records.append(
                {
                    "tid": tid,
                    "video": video,
                    "exp_id": exp_id,
                    "window_start": window_start,
                    "pos": pos,
                    "p1_jf": p1_jf,
                    "clip_top_query": clip_top_query,
                    "clip_top_query_score": float(
                        query_scores[clip_top_query]
                    ),
                    "clip_top_jf": clip_query_jf,
                    "clip_top_gain": clip_query_jf - p1_jf,
                    "clip_top_iou": float(js[clip_top_query]),
                    "frame_top_query": frame_query,
                    "frame_top_jf": frame_query_jf,
                    "frame_top_gain": frame_query_jf - p1_jf,
                    "best_query": best_query,
                    "best_jf": float(jfs[best_query]),
                    "best_gain": float(jfs[best_query] - p1_jf),
                    "best_iou": float(js[best_query]),
                    **extra,
                    **(
                        {
                            "top_queries": [
                                {
                                    "idx": int(q),
                                    "score": float(query_scores[q]),
                                    "jf": float(jfs[q]),
                                    "iou": float(js[q]),
                                }
                                for q in range(len(jfs))
                            ]
                        }
                        if args.store_queries
                        else {}
                    ),
                }
            )
        group_record = {
            "tid": tid,
            "window_start": window_start,
            "rows": [
                row
                for row in records
                if row["tid"] == tid
                and row["window_start"] == window_start
            ],
            "elapsed_s": time.monotonic() - started,
        }
        partial_path.parent.mkdir(parents=True, exist_ok=True)
        with partial_path.open("a") as handle:
            handle.write(json.dumps(group_record) + "\n")
            handle.flush()
        del outputs, logits, mask_logits, masks, clip
        torch.cuda.empty_cache()
        if (index + 1) % 5 == 0 or index + 1 == len(selected):
            print(
                json.dumps(
                    {
                        "stage": "referdino_gap",
                        "shard": args.shard,
                        "done": index + 1,
                        "total": len(selected),
                        "elapsed_s": round(
                            time.monotonic() - started, 2
                        ),
                    }
                ),
                flush=True,
            )

    groups = [
        json.loads(line)
        for line in partial_path.read_text().splitlines()
        if line.strip()
    ] if partial_path.exists() else []
    rows = [
        row for group in groups for row in group["rows"]
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "shard": args.shard,
                "num_shards": args.num_shards,
                "windows": len(groups),
                "rows": rows,
                "elapsed_s": time.monotonic() - started,
            }
        )
        + "\n"
    )
    partial_path.unlink(missing_ok=True)
    print(
        json.dumps(
            {
                "stage": "done",
                "shard": args.shard,
                "windows": len(groups),
                "rows": len(rows),
                "elapsed_s": time.monotonic() - started,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
