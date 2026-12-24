#!/usr/bin/env python3
"""Replay P1+P2 and optional Zero-Empty-Rescue at native resolution."""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("SAMWISE_DUMP_OBJSCORE", "1")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as coco_mask

from common.gpu2 import assert_not_valid_u_or_train, require_gpu2
from common.paths import DATA_ROOT, WEIGHTS, add_frozen_paths


def _decode_branches(
    codes: np.ndarray, shape: tuple[int, int]
) -> np.ndarray:
    decoded = coco_mask.decode(
        [{"size": list(shape), "counts": bytes(code)} for code in codes]
    )
    if decoded.ndim == 2:
        decoded = decoded[..., None]
    return decoded.transpose(2, 0, 1).astype(bool)


def _selected_mask(raw: np.ndarray, code: int) -> np.ndarray:
    if code == 0:
        return raw[0]
    if 1 <= code <= 3:
        return raw[code]
    if code == 4:
        return raw[0] | raw[1]
    if code == 6:
        return raw.any(axis=0)
    raise ValueError(("unexpected raw_code", code))


def _raw_codes_by_task(
    path: Path,
    tasks: list[dict],
) -> tuple[
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    dict[int, np.ndarray],
]:
    from generalization_guard import plan_raw_codes_from_decisions

    plan = plan_raw_codes_from_decisions(path, tasks)
    return (
        plan["original_raw"],
        plan["guarded_raw"],
        plan["removed"],
    )


def _load_action_arrays(
    p2_path: Path,
    tasks: list[dict],
) -> tuple[dict[int, dict[str, np.ndarray]], int]:
    p2 = np.load(p2_path, allow_pickle=True)
    lengths = [int(t["frames"]) for t in tasks]
    offsets = np.r_[0, np.cumsum(lengths)]
    expected = int(offsets[-1])
    if len(p2["task_id"]) != expected:
        raise ValueError(
            ("P2", "frame count mismatch", len(p2["task_id"]), expected)
        )
    expected_tasks = np.concatenate(
        [
            np.full(length, idx, dtype=np.int32)
            for idx, length in enumerate(lengths)
        ]
    )
    expected_pos = np.concatenate(
        [
            np.arange(length, dtype=np.int32)
            for length in lengths
        ]
    )
    if not (
        np.array_equal(p2["task_id"].astype(np.int32), expected_tasks)
        and np.array_equal(
            p2["frame_pos"].astype(np.int32), expected_pos
        )
    ):
        raise ValueError(("P2", "row ordering mismatch"))
    by_task = {}
    for task_idx, task in enumerate(tasks):
        lo, hi = int(offsets[task_idx]), int(offsets[task_idx + 1])
        p2_task = int(np.asarray(p2["task_id"])[lo])
        if p2_task != task_idx:
            raise ValueError((task_idx, p2_task))
        by_task[task_idx] = {
            "p2_action": np.asarray(p2["p2_action"])[lo:hi],
        }
    return by_task, expected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--full-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--p1-decisions", type=Path, required=True)
    parser.add_argument("--p2-actions", type=Path, required=True)
    parser.add_argument("--rescue-swinb-full-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, default=WEIGHTS)
    parser.add_argument("--max-size", type=int, default=1024)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    assert_not_valid_u_or_train(args.data_root)
    require_gpu2()
    add_frozen_paths()
    from datasets.transform_utils import VideoEvalDataset
    from pilot_k8_always_vs_p1_v1 import _load_model

    rescue_enabled = args.rescue_swinb_full_dir is not None
    if rescue_enabled:
        from rescue.zero_empty_rescue_v1 import rescue_empty_frame

    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError((args.shard_index, args.num_shards))
    if args.max_size != 1024:
        raise ValueError(
            "frozen native replay uses max_size=1024"
        )
    tasks = json.loads(args.tasks.read_text())[
        : args.limit or None
    ]
    meta = json.loads(
        (args.data_root / "meta_expressions.json").read_text()
    )["videos"]
    raw_codes, guarded_raw_codes, guarded_removed = _raw_codes_by_task(
        args.p1_decisions, tasks
    )
    actions, total_frames = _load_action_arrays(
        args.p2_actions, tasks
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    done_dir = args.out_dir / "_done"
    done_dir.mkdir(exist_ok=True)

    torch.set_num_threads(3)
    torch.manual_seed(0)
    cv2.setNumThreads(1)
    model = None
    model_args = None
    started = time.monotonic()

    for task_idx in range(len(tasks)):
        if task_idx % args.num_shards != args.shard_index:
            continue
        done_path = done_dir / f"{task_idx:04d}.json"
        if args.resume and done_path.exists():
            if not rescue_enabled:
                continue
            try:
                previous = json.loads(done_path.read_text())
            except (OSError, ValueError):
                previous = {}
            if previous.get("rescue_enabled") is True:
                continue
        task = tasks[task_idx]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        frames = list(meta[video]["frames"])
        n_frames = len(frames)
        if n_frames != int(task["frames"]):
            raise ValueError((task_idx, n_frames, task["frames"]))
        full_path = args.full_dir / f"{video}_{exp_id}.npz"
        with np.load(full_path, allow_pickle=True) as z:
            full_rle = z["rle"]
            native_shape = tuple(int(v) for v in z["shape"].tolist())
        if len(full_rle) != n_frames:
            raise ValueError(("full frame mismatch", task_idx))
        swinb_rle = None
        if rescue_enabled:
            swinb_path = (
                args.rescue_swinb_full_dir / f"{video}_{exp_id}.npz"
            )
            with np.load(swinb_path, allow_pickle=True) as z:
                swinb_rle = z["rle"]
                swinb_shape = tuple(
                    int(v) for v in z["shape"].tolist()
                )
            if swinb_shape != native_shape:
                raise ValueError(
                    ("Swin-B native shape mismatch", task_idx)
                )
            if len(swinb_rle) != n_frames:
                raise ValueError(("Swin-B frame mismatch", task_idx))

        task_actions = actions[task_idx]
        need_k8 = task_actions["p2_action"] > 0
        k8_native: dict[int, np.ndarray] = {}
        if need_k8.any():
            if model is None:
                with torch.serialization.safe_globals(
                    [argparse.Namespace]
                ):
                    model, model_args = _load_model(args.ckpt)
                model.eval()
            dataset = VideoEvalDataset(
                str(args.data_root / "JPEGImages" / video),
                frames,
                max_size=args.max_size,
            )
            origin_shape = (
                int(dataset.origin_h),
                int(dataset.origin_w),
            )
            if origin_shape != native_shape:
                raise ValueError(
                    ("dataset/native shape mismatch", task_idx)
                )
            loader = torch.utils.data.DataLoader(
                dataset,
                batch_size=8,
                num_workers=0,
                shuffle=False,
            )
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
                local_need = [
                    i
                    for i, frame_id in enumerate(fid_list)
                    if need_k8[frame_id]
                ]
                if not local_need:
                    continue
                logits = masks[local_need]
                with torch.inference_mode():
                    masks_native = (
                        F.interpolate(
                            logits.float()[:, None],
                            size=origin_shape,
                            mode="bilinear",
                            align_corners=False,
                        )[:, 0]
                        .sigmoid()
                        .cpu()
                        .numpy()
                        > 0.5
                    )
                for local, mask in zip(local_need, masks_native):
                    k8_native[int(fid_list[local])] = mask

        out_dir = args.out_dir / video / exp_id
        out_dir.mkdir(parents=True, exist_ok=True)
        task_routes = Counter()
        task_rescue = Counter()
        task_generalization = Counter()
        for pos, frame_name in enumerate(frames):
            p2 = int(task_actions["p2_action"][pos])
            guarded_revert = bool(
                p2 == 0 and guarded_removed[task_idx][pos]
            )
            code = int(
                guarded_raw_codes[task_idx][pos]
                if p2 == 0
                else raw_codes[task_idx][pos]
            )
            if guarded_revert:
                task_generalization["removed_p1_frames"] += 1
            branches = _decode_branches(
                full_rle[pos], native_shape
            )
            p1 = _selected_mask(branches, code)
            if p2 > 0:
                final = p1 | k8_native[pos]
                route = "p2"
            else:
                final = p1
                route = "p1"
            if rescue_enabled and not final.any() and not guarded_revert:
                task_rescue["eligible_empty_frames"] += 1
                swinb_branches = _decode_branches(
                    swinb_rle[pos], native_shape
                )
                final, decision = rescue_empty_frame(
                    final, branches, swinb_branches
                )
                if decision["rescued"]:
                    if decision["layer"] == "cross_model_box_pair":
                        route = "p3_rescue_box_pair"
                    elif decision["layer"] == "fresh_consensus":
                        route = "p3_rescue_fresh"
                    else:
                        raise ValueError(decision)
                    task_rescue["rescued_frames"] += 1
                    task_rescue[f"rescued_{decision['layer']}"] += 1
                else:
                    task_rescue["not_rescued_frames"] += 1
            task_routes[route] += 1
            Image.fromarray(
                (final.astype(np.uint8) * 255), mode="L"
            ).save(out_dir / f"{frame_name}.png")

        done_tmp = done_path.with_suffix(".tmp")
        done_tmp.write_text(
            json.dumps(
                {
                    "task": task_idx,
                    "video": video,
                    "exp_id": exp_id,
                    "frames": n_frames,
                    "routes": dict(task_routes),
                    "rescue": dict(task_rescue),
                    "generalization": dict(task_generalization),
                    "rescue_enabled": rescue_enabled,
                }
            )
        )
        done_tmp.replace(done_path)
        print(
            task_idx + 1,
            len(tasks),
            video,
            exp_id,
            n_frames,
            round(time.monotonic() - started, 1),
            flush=True,
        )


if __name__ == "__main__":
    main()
