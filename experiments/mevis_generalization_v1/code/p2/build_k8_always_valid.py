#!/usr/bin/env python3
"""Generate K8-always SAMWISE masks and causal P2 records for official valid."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SAMWISE_DUMP_OBJSCORE", "1")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import numpy as np
import torch
import torch.nn.functional as F

from common.gpu2 import assert_not_valid_u_or_train, require_gpu2
from common.paths import DATA_ROOT, WEIGHTS, add_frozen_paths


def _selected_mask(masks: np.ndarray, code: int) -> np.ndarray:
    if code == 0:
        return masks[0]
    if 1 <= code <= 3:
        return masks[code]
    if code == 4:
        return masks[0] | masks[1]
    if code == 6:
        return masks.any(axis=0)
    raise ValueError(("unexpected raw_code", code))


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int((a | b).sum())
    return float((a & b).sum()) / float(max(1, union))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--full-dir", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, default=WEIGHTS)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    assert_not_valid_u_or_train(args.data_root)
    add_frozen_paths()
    from datasets.transform_utils import VideoEvalDataset
    from models.samwise import pop_objscore
    from pilot_k8_always_vs_p1_v1 import _load_model
    from tlm_common import unpack_branch_masks

    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError((args.shard_index, args.num_shards))
    cv2 = __import__("cv2")
    cv2.setNumThreads(1)
    torch.set_num_threads(3)

    tasks = json.loads(
        (args.tasks_dir / "tasks.json").read_text()
    )[: args.limit or None]
    meta = json.loads(
        (args.data_root / "meta_expressions.json").read_text()
    )["videos"]
    with np.load(
        args.tasks_dir / "pool.npz", allow_pickle=True
    ) as z:
        frame_task = z["frame_task"].astype(np.int64)
        frame_pos = z["frame_pos"].astype(np.int64)
        raw_code = z["raw_code"].astype(np.int64)
        branch_x = z["branch_x"].astype(np.float32)
        feature_names = [
            str(v) for v in z["feature_names"].astype(str)
        ]
    bidx = {name: i for i, name in enumerate(feature_names)}
    rows_by_task: dict[int, np.ndarray] = {}
    for task_idx in range(len(tasks)):
        rows = np.flatnonzero(frame_task == task_idx)
        rows = rows[np.argsort(frame_pos[rows])]
        if len(rows) != int(tasks[task_idx]["frames"]):
            raise ValueError(
                ("pool frame count mismatch", task_idx, len(rows))
            )
        if not np.array_equal(
            frame_pos[rows], np.arange(len(rows))
        ):
            raise ValueError(("non-contiguous frames", task_idx))
        rows_by_task[task_idx] = rows

    args.out_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = args.out_dir / "task_masks"
    records_dir = args.out_dir / "records_by_task"
    masks_dir.mkdir(exist_ok=True)
    records_dir.mkdir(exist_ok=True)

    task_indices = [
        task_idx
        for task_idx in range(len(tasks))
        if task_idx % args.num_shards == args.shard_index
    ]
    pending = [
        task_idx
        for task_idx in task_indices
        if not (
            args.resume
            and (masks_dir / f"{task_idx:04d}.npz").exists()
            and (
                records_dir / f"{task_idx:04d}.json"
            ).exists()
        )
    ]
    if not pending:
        print("no pending K8 tasks", flush=True)
        return

    require_gpu2()
    torch.cuda.set_device(0)
    with torch.serialization.safe_globals([argparse.Namespace]):
        model, _model_args = _load_model(args.ckpt)
    started = time.monotonic()

    for order_idx, task_idx in enumerate(pending):
        mask_path = masks_dir / f"{task_idx:04d}.npz"
        record_path = records_dir / f"{task_idx:04d}.json"
        task = tasks[task_idx]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        frames = list(meta[video]["frames"])
        rows = rows_by_task[task_idx]
        full_path = args.full_dir / f"{video}_{exp_id}.npz"
        with np.load(full_path, allow_pickle=True) as z:
            p1_branches = unpack_branch_masks(z["masks"])
        if len(p1_branches) != len(frames):
            raise ValueError(("full/p1 mismatch", video, exp_id))

        dataset = VideoEvalDataset(
            str(args.data_root / "JPEGImages" / video),
            frames,
            max_size=1024,
        )
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=False,
            pin_memory=True,
        )
        always_masks_96 = {}
        always_quality = {}
        always_object = {}
        for imgs, fid in loader:
            fid_list = [int(v) for v in fid.tolist()]
            imgs = imgs.cuda()
            size = torch.as_tensor(
                [int(imgs.shape[-2]), int(imgs.shape[-1])],
                device=imgs.device,
            )
            target = {
                "size": size,
                "frame_ids": fid_list,
                "vid": video,
                "eid": exp_id,
            }
            with torch.inference_mode():
                out = model([imgs], [str(task["expression"])], [target])
                masks = out["pred_masks"]
                if masks.dim() == 4:
                    masks = masks.squeeze(1)
                masks96 = (
                    F.interpolate(
                        masks.float()[:, None],
                        size=(96, 96),
                        mode="bilinear",
                        align_corners=False,
                    )[:, 0]
                    .sigmoid()
                    .cpu()
                    .numpy()
                    > 0.5
                )
            quality = out.get("conf", None)
            if quality is None:
                quality = torch.zeros(
                    len(fid_list), device=imgs.device
                )
            quality = (
                quality.detach()
                .float()
                .reshape(len(fid_list), -1)
                .mean(1)
                .cpu()
                .numpy()
            )
            obj = pop_objscore()
            for local, frame_id in enumerate(fid_list):
                always_masks_96[frame_id] = masks96[local]
                always_quality[frame_id] = float(quality[local])
                always_object[frame_id] = float(
                    obj[local] if local < len(obj) else 0.0
                )

        n_frames = len(frames)
        p1_arr = np.zeros((n_frames, 96, 96), dtype=bool)
        always_arr = np.zeros(
            (n_frames, 96, 96), dtype=bool
        )
        records = []
        previous_p1 = None
        previous_always = None
        for pos in range(n_frames):
            row = int(rows[pos])
            code = int(raw_code[row])
            p1 = _selected_mask(p1_branches[pos], code)
            always = always_masks_96.get(
                pos, np.zeros((96, 96), dtype=bool)
            )
            p1_arr[pos] = p1
            always_arr[pos] = always
            union = p1 | always
            inter = p1 & always
            p1_area = int(p1.sum())
            always_area = int(always.sum())
            union_area = int(union.sum())
            inter_area = int(inter.sum())
            p1_y, p1_x = np.nonzero(p1)
            al_y, al_x = np.nonzero(always)
            p1_center = (
                [float(p1_x.mean() / 96.0), float(p1_y.mean() / 96.0)]
                if len(p1_x)
                else [0.0, 0.0]
            )
            al_center = (
                [
                    float(al_x.mean() / 96.0),
                    float(al_y.mean() / 96.0),
                ]
                if len(al_x)
                else [0.0, 0.0]
            )
            p1_prev_iou = (
                _iou(p1, previous_p1)
                if previous_p1 is not None
                else 1.0
            )
            al_prev_iou = (
                _iou(always, previous_always)
                if previous_always is not None
                else 1.0
            )
            previous_p1 = p1
            previous_always = always

            def branch_value(name: str, default: float = 0.0):
                index = bidx.get(name)
                return (
                    float(branch_x[row, 0, index])
                    if index is not None
                    else default
                )

            records.append(
                {
                    "task": int(task_idx),
                    "frame_pos": int(pos),
                    "p1_nonempty": bool(p1.any()),
                    "always_nonempty": bool(always.any()),
                    "p1_area": p1_area,
                    "always_area": always_area,
                    "union_area": union_area,
                    "inter_area": inter_area,
                    "p1_center_x": p1_center[0],
                    "p1_center_y": p1_center[1],
                    "always_center_x": al_center[0],
                    "always_center_y": al_center[1],
                    "center_dist": float(
                        np.hypot(
                            p1_center[0] - al_center[0],
                            p1_center[1] - al_center[1],
                        )
                    ),
                    "p1_prev_iou": float(p1_prev_iou),
                    "always_prev_iou": float(al_prev_iou),
                    "always_quality": always_quality.get(pos, 0.0),
                    "always_object_score": always_object.get(pos, 0.0),
                    "p1_quality": branch_value("quality"),
                    "p1_nonempty_feature": branch_value(
                        "nonempty"
                    ),
                    "p1_b1_iou": branch_value("iou_to_1"),
                    "p1_b1_id_cos": branch_value("id_cos_to_1"),
                    "p1_proto_cos": branch_value("proto_cos"),
                    "p1_trust_cos": branch_value("trust_cos"),
                    "p1_anchor_cos": branch_value("anchor_cos"),
                    "p1_always_iou": float(
                        inter_area / max(1, union_area)
                    ),
                }
            )

        tmp_mask = mask_path.with_suffix(".tmp")
        with tmp_mask.open("wb") as handle:
            np.savez(
                handle,
                p1_masks=np.packbits(p1_arr, axis=-1).reshape(
                    n_frames, 96, 12
                ),
                always_masks=np.packbits(
                    always_arr, axis=-1
                ).reshape(n_frames, 96, 12),
                raw_code=raw_code[rows].astype(np.int16),
                frame_pos=np.arange(n_frames, dtype=np.int16),
            )
        tmp_mask.replace(mask_path)
        tmp_record = record_path.with_suffix(".tmp")
        tmp_record.write_text(json.dumps(records))
        tmp_record.replace(record_path)
        print(
            f"[official-k8] {order_idx + 1}/{len(pending)} "
            f"task={task_idx} frames={n_frames} "
            f"elapsed={time.monotonic() - started:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()

