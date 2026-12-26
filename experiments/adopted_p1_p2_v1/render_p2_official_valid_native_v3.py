#!/usr/bin/env python3
"""Render native-resolution P2 union PNGs for selected official-valid frames."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SAMWISE_DUMP_OBJSCORE", "1")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import requests
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as coco_mask

requests.head = lambda *_a, **_k: (_ for _ in ()).throw(
    RuntimeError("offline cache")
)

DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
REPORTS = DOC_ROOT / "reports"
P2_ROOT = REPORTS / "p2_identity_metric_v1"
SAMWISE = DOC_ROOT / "code/SAMWISE"
DATA_ROOT = DOC_ROOT / "data/MeViS_v1/valid"
WEIGHTS = DOC_ROOT / "weights/samwise_mevis.pth"
os.environ.setdefault("HF_HOME", str(DOC_ROOT / "cache/hf"))
os.environ.setdefault("TORCH_HOME", str(DOC_ROOT / "cache/torch"))
os.environ.setdefault(
    "PYTORCH_FAIRSEQ_CACHE", str(DOC_ROOT / "cache/fairseq_offline")
)
for path in (SAMWISE, P2_ROOT, P2_ROOT / "code"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
os.chdir(SAMWISE)

from datasets.transform_utils import VideoEvalDataset  # noqa: E402
from pilot_k8_always_vs_p1_v1 import _load_model  # noqa: E402


def _selected(branches: np.ndarray, code: int) -> np.ndarray:
    if code == 0:
        return branches[0]
    if 1 <= code <= 3:
        return branches[code]
    if code == 4:
        return branches[0] | branches[1]
    if code == 6:
        return branches.any(axis=0)
    raise ValueError(("unexpected raw_code", code))


def _decode_branches(rle_row: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    decoded = coco_mask.decode(
        [
            {
                "size": [int(shape[0]), int(shape[1])],
                "counts": bytes(code),
            }
            for code in rle_row
        ]
    )
    if decoded.ndim == 2:
        decoded = decoded[..., None]
    return decoded.transpose(2, 0, 1).astype(bool)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--full-dir", type=Path, required=True)
    parser.add_argument("--selections", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-size", type=int, default=1024)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError(("bad shard", args.shard_index, args.num_shards))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.set_num_threads(3)
    torch.cuda.set_device(0)

    tasks = json.loads((args.tasks_dir / "tasks.json").read_text())
    meta = json.loads(
        (args.data_root / "meta_expressions.json").read_text()
    )["videos"]
    with np.load(args.selections, allow_pickle=True) as z:
        selected = z["selected"].astype(bool)
        task_ids = z["task_id"].astype(np.int64)[selected]
        frame_pos = z["frame_pos"].astype(np.int64)[selected]
        new_raw = z["new_raw"].astype(np.int64)[selected]
    by_task: dict[int, list[tuple[int, int]]] = {}
    for task, pos, code in zip(
        task_ids.tolist(), frame_pos.tolist(), new_raw.tolist()
    ):
        by_task.setdefault(int(task), []).append((int(pos), int(code)))
    shard_tasks = sorted(
        task
        for task in by_task
        if task % args.num_shards == args.shard_index
    )
    if not shard_tasks:
        print("no selected tasks in shard", flush=True)
        return

    with torch.serialization.safe_globals([argparse.Namespace]):
        model, _ = _load_model(WEIGHTS)
    png_root = args.out_dir / "png"
    png_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / f"manifest_shard{args.shard_index}.json"
    records = []
    started = time.monotonic()
    for order, task_index in enumerate(shard_tasks, start=1):
        task = tasks[task_index]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        frames = list(meta[video]["frames"])
        needs = by_task[task_index]
        full_path = args.full_dir / f"{video}_{exp_id}.npz"
        with np.load(full_path, allow_pickle=True) as z:
            rle = z["rle"]
            native_shape = tuple(int(v) for v in z["shape"].tolist())
        if len(frames) != len(rle):
            raise RuntimeError(
                ("frame mismatch", task_index, len(frames), len(rle))
            )
        need_map = {pos: code for pos, code in needs}
        last_needed = max(need_map)
        frames_run = frames[
            : min(len(frames), ((last_needed // 8) + 1) * 8)
        ]
        dataset = VideoEvalDataset(
            str(args.data_root / "JPEGImages" / video),
            frames_run,
            max_size=args.max_size,
        )
        origin_h, origin_w = int(dataset.origin_h), int(dataset.origin_w)
        if (origin_h, origin_w) != native_shape:
            raise RuntimeError(
                (
                    "native shape mismatch",
                    task_index,
                    (origin_h, origin_w),
                    native_shape,
                )
            )
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=8,
            num_workers=0,
            shuffle=False,
        )
        for imgs, fid in loader:
            fid_list = [int(x) for x in fid.tolist()]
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
            out = model([imgs], [str(task["expression"])], [target])
            masks = out["pred_masks"]
            if masks.dim() == 4:
                masks = masks.squeeze(1)
            wanted_positions = [
                pos for pos in fid_list if pos in need_map
            ]
            if not wanted_positions:
                continue
            wanted = torch.as_tensor(
                [fid_list.index(pos) for pos in wanted_positions],
                device=masks.device,
            )
            native_masks = (
                F.interpolate(
                    masks[wanted][:, None].float(),
                    size=(origin_h, origin_w),
                    mode="bilinear",
                    align_corners=False,
                )[:, 0]
                .sigmoid()
                .cpu()
                .numpy()
                > 0.5
            )
            for pos, k8 in zip(wanted_positions, native_masks):
                code = int(need_map[pos])
                branches = _decode_branches(
                    rle[pos], native_shape
                )
                p1 = _selected(branches, code)
                union = p1 | k8
                rel = Path(video) / exp_id / f"{frames[pos]}.png"
                dest = png_root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(".tmp.png")
                Image.fromarray(
                    union.astype(np.uint8) * 255, mode="L"
                ).save(tmp, format="PNG")
                tmp.replace(dest)
                records.append(
                    {
                        "task_id": int(task_index),
                        "frame_pos": int(pos),
                        "relative_path": str(rel),
                        "new_raw": code,
                        "p1_area": int(p1.sum()),
                        "k8_area": int(k8.sum()),
                        "union_area": int(union.sum()),
                    }
                )
        if order % 25 == 0 or order == len(shard_tasks):
            print(
                json.dumps(
                    {
                        "shard": args.shard_index,
                        "tasks_done": order,
                        "tasks_total": len(shard_tasks),
                        "frames_rendered": len(records),
                        "elapsed_s": round(time.monotonic() - started, 1),
                    }
                ),
                flush=True,
            )
    manifest_path.write_text(json.dumps(records, indent=2) + "\n")
    print(
        json.dumps(
            {
                "shard": args.shard_index,
                "tasks": len(shard_tasks),
                "frames": len(records),
                "manifest": str(manifest_path),
                "elapsed_s": round(time.monotonic() - started, 1),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
