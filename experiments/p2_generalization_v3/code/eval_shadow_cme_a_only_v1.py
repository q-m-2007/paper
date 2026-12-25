#!/usr/bin/env python3
"""Replay P2-A with configurable CME gate bias on Ref-DAVIS17/YTVOS."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SAMWISE_DUMP_OBJSCORE", "1")
os.environ.setdefault("SAMWISE_GATE_STATS", "1")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
CROSS_ROOT = DOC_ROOT / "reports/p1p2_zero_empty_cross_dataset_v1"
SAMWISE_ROOT = DOC_ROOT / "code/SAMWISE"
if str(SAMWISE_ROOT) not in sys.path:
    sys.path.insert(0, str(SAMWISE_ROOT))


def load_model(ckpt: Path, gate_bias: float):
    import opts
    from models.samwise import build_samwise
    from util.misc import on_load_checkpoint

    parser = opts.get_args_parser()
    parser.set_defaults(
        resume=str(ckpt),
        device="cuda",
        max_size=1024,
        eval_clip_window=8,
        num_workers=0,
        threshold=0.5,
        mevis_path=str(DOC_ROOT / "data/MeViS_v1"),
        split="train",
        HSA=True,
        HSA_patch_size=[8, 4, 2],
        use_cme_head=True,
        switch_mem="reweight",
        gate_bias=float(gate_bias),
        reweight_scale=10.0,
        cme_decision_window=4,
    )
    args, _ = parser.parse_known_args([])
    model = build_samwise(args).to(args.device)
    checkpoint = torch.load(
        ckpt, map_location="cpu", weights_only=False
    )
    if list(checkpoint["model"].keys())[0].startswith("module"):
        checkpoint["model"] = {
            key.replace("module.", ""): value
            for key, value in checkpoint["model"].items()
        }
    checkpoint = on_load_checkpoint(model, checkpoint)
    model.load_state_dict(checkpoint["model"], strict=False)
    model.eval()
    model._dump_conf = True
    return model, args


def link_or_replace(target: Path, source: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        target.unlink()
    target.symlink_to(source)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=("davis", "ytvos"), required=True
    )
    parser.add_argument("--gate-bias", type=float, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--task-indices", type=int, nargs="*")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=DOC_ROOT / "weights/samwise_ytvos.pth",
    )
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if os.environ.get("CUDA_VISIBLE_DEVICES") not in {"2", "3"}:
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be physical GPU 2 or 3")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)
    torch.set_num_threads(3)

    from datasets.transform_utils import VideoEvalDataset
    from models.samwise import pop_objscore

    dataset = args.dataset
    data_root = (
        DOC_ROOT
        / (
            "data/MeViS_v1/cross_davis17_valid"
            if dataset == "davis"
            else "data/MeViS_v1/cross_ytvos_1fps_valid"
        )
    )
    dataset_root = CROSS_ROOT / dataset
    tasks = json.loads(
        (dataset_root / "main/p1/tasks.json").read_text()
    )
    original_task_indices = list(range(len(tasks)))
    if args.task_indices:
        selected = set(int(x) for x in args.task_indices)
        indexed = [
            (index, tasks[index])
            for index in original_task_indices
            if index in selected
        ]
    else:
        indexed = list(enumerate(tasks))
    if args.limit:
        indexed = indexed[: args.limit]
    meta = json.loads(
        (data_root / "meta_expressions.json").read_text()
    )["videos"]
    feature_views = np.load(
        dataset_root
        / "main/p2/feature_views_b/feature_views.npz",
        allow_pickle=True,
    )
    fv_task = feature_views["task_id"].astype(np.int64)
    fv_pos = feature_views["frame_pos"].astype(np.int64)
    p1_nonempty = feature_views["p1_nonempty"].astype(bool)
    p1_map = {
        (int(task), int(pos)): int(flag)
        for task, pos, flag in zip(fv_task, fv_pos, p1_nonempty)
    }
    p1_png_root = (
        dataset_root / "transfer_ablations/p1_only/pngs"
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, _ = load_model(args.ckpt, args.gate_bias)

    started = time.monotonic()
    summary = {
        "dataset": dataset,
        "gate_bias": float(args.gate_bias),
        "tasks": len(tasks),
        "tasks_with_p1_empty": 0,
        "skipped_no_p1_empty": 0,
        "p1_empty_frames": 0,
        "always_nonempty_on_p1_empty": 0,
        "a_selected": 0,
        "gate_stats": None,
    }
    task_rows = []

    for task_idx, task in indexed:
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        frames = list(meta[video]["frames"])
        n_frames = len(frames)
        task_p1_empty = [
            not bool(
                p1_map.get((task_idx, pos), 1)
            )
            for pos in range(n_frames)
        ]
        dst_dir = args.out_dir / video / exp_id
        source_dir = p1_png_root / video / exp_id
        if not any(task_p1_empty):
            if not dst_dir.exists() and not dst_dir.is_symlink():
                dst_dir.parent.mkdir(parents=True, exist_ok=True)
                dst_dir.symlink_to(
                    source_dir, target_is_directory=True
                )
            summary["skipped_no_p1_empty"] += 1
            continue

        summary["tasks_with_p1_empty"] += 1
        if dst_dir.exists() and not dst_dir.is_symlink():
            for child in dst_dir.iterdir():
                child.unlink()
        elif dst_dir.is_symlink():
            dst_dir.unlink()
        dst_dir.mkdir(parents=True, exist_ok=True)

        loader_dataset = VideoEvalDataset(
            str(data_root / "JPEGImages" / video),
            frames,
            max_size=1024,
        )
        origin_shape = (
            int(loader_dataset.origin_h),
            int(loader_dataset.origin_w),
        )
        loader = torch.utils.data.DataLoader(
            loader_dataset,
            batch_size=8,
            num_workers=0,
            shuffle=False,
        )
        always_masks = {}
        for images, frame_ids in loader:
            frame_id_list = [
                int(value) for value in frame_ids.tolist()
            ]
            images = images.cuda()
            size = torch.as_tensor(
                [int(images.shape[-2]), int(images.shape[-1])],
                device=images.device,
            )
            target = {
                "size": size,
                "frame_ids": frame_id_list,
                "vid": video,
                "eid": exp_id,
            }
            out = model(
                [images], [str(task["expression"])], [target]
            )
            masks = out["pred_masks"]
            if masks.dim() == 4:
                masks = masks.squeeze(1)
            native = (
                F.interpolate(
                    masks.float()[:, None],
                    size=origin_shape,
                    mode="bilinear",
                    align_corners=False,
                )[:, 0]
                .sigmoid()
                .cpu()
                .numpy()
                > 0.5
            )
            for local, frame_id in enumerate(frame_id_list):
                always_masks[frame_id] = native[local]
            pop_objscore()

        selected_task = 0
        for pos, frame_name in enumerate(frames):
            destination = dst_dir / f"{frame_name}.png"
            source = source_dir / f"{frame_name}.png"
            if task_p1_empty[pos]:
                summary["p1_empty_frames"] += 1
            always = always_masks.get(
                pos, np.zeros(origin_shape, dtype=bool)
            )
            if task_p1_empty[pos] and bool(always.any()):
                summary["always_nonempty_on_p1_empty"] += 1
                summary["a_selected"] += 1
                selected_task += 1
                Image.fromarray(
                    (always.astype(np.uint8) * 255), mode="L"
                ).save(destination)
            else:
                if destination.exists() or destination.is_symlink():
                    destination.unlink()
                link_or_replace(destination, source)
        task_rows.append(
            {
                "task": task_idx,
                "video": video,
                "exp_id": exp_id,
                "frames": n_frames,
                "p1_empty": int(sum(task_p1_empty)),
                "a_selected": selected_task,
            }
        )
        if (task_idx + 1) % 10 == 0 or task_idx + 1 == len(tasks):
            print(
                json.dumps(
                    {
                        "dataset": dataset,
                        "gate_bias": args.gate_bias,
                        "processed": task_idx + 1,
                        "total": len(tasks),
                        "a_selected": summary["a_selected"],
                        "elapsed_s": time.monotonic() - started,
                    }
                ),
                flush=True,
            )

    summary["gate_stats"] = getattr(model, "_gate_stats", None)
    summary["elapsed_s"] = time.monotonic() - started
    summary["tasks_with_p1_empty_rows"] = task_rows
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
