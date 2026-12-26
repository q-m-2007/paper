#!/usr/bin/env python3
"""Generate native K8-always masks/scores only for adopted-P1 changed frames."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SAMWISE_DUMP_OBJSCORE", "1")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import cv2
import requests
import numpy as np
import torch
import torch.nn.functional as F
from pycocotools import mask as coco_mask
from skimage.morphology import disk

DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
P2_ROOT = DOC_ROOT / "reports/p2_identity_metric_v1"
SAMWISE = DOC_ROOT / "code/SAMWISE"
DATA = DOC_ROOT / "data/MeViS_v1/valid_u"
WEIGHTS = DOC_ROOT / "weights/samwise_mevis.pth"
os.environ.setdefault("HF_HOME", str(DOC_ROOT / "cache/hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", str(DOC_ROOT / "cache/torch"))
os.environ.setdefault(
    "PYTORCH_FAIRSEQ_CACHE",
    str(DOC_ROOT / "cache/fairseq_offline"),
)


def _offline_head(*_args, **_kwargs):
    raise RuntimeError("offline cache")


requests.head = _offline_head
for path in (SAMWISE, P2_ROOT, P2_ROOT / "code"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from datasets.transform_utils import VideoEvalDataset  # noqa: E402
from models.samwise import pop_objscore  # noqa: E402
from pilot_k8_always_vs_p1_v1 import _load_model  # noqa: E402
from tools.metrics import _seg2bmap  # noqa: E402


def _decode_branches(codes: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    decoded = coco_mask.decode(
        [{"size": list(shape), "counts": bytes(code)} for code in codes]
    )
    if decoded.ndim == 2:
        decoded = decoded[..., None]
    return decoded.transpose(2, 0, 1).astype(bool)


def _selected(raw: np.ndarray, code: int) -> np.ndarray:
    if code == 0:
        return raw[0]
    if 1 <= code <= 3:
        return raw[code]
    if code == 4:
        return raw[0] | raw[1]
    if code == 6:
        return raw.any(axis=0)
    raise ValueError(("unexpected raw_code", code))


def _gt_native(
    mask_dict: dict,
    anno_ids: list[str],
    pos: int,
    shape: tuple[int, int],
) -> np.ndarray:
    gt = np.zeros(shape, dtype=bool)
    for anno in anno_ids:
        seq = mask_dict.get(str(anno))
        if not isinstance(seq, list) or pos >= len(seq):
            continue
        rle = seq[pos]
        if rle is not None:
            gt |= coco_mask.decode(rle).astype(bool)
    return gt


def _score_native(
    pred: np.ndarray,
    gt: np.ndarray,
    gt_b: np.ndarray,
    gt_dil: np.ndarray,
    n_gt: int,
    disk_kernel: np.ndarray,
) -> float:
    inter = int((pred & gt).sum())
    union = int((pred | gt).sum())
    j = 1.0 if union == 0 else float(inter) / float(union)
    fg_b = _seg2bmap(pred).astype(bool)
    n_fg = int(fg_b.sum())
    if n_fg == 0 and n_gt > 0:
        precision, recall = 1.0, 0.0
    elif n_fg > 0 and n_gt == 0:
        precision, recall = 0.0, 1.0
    elif n_fg == 0 and n_gt == 0:
        precision, recall = 1.0, 1.0
    else:
        fg_dil = cv2.dilate(
            fg_b.astype(np.uint8), disk_kernel
        ).astype(bool)
        precision = float((fg_b & gt_dil).sum()) / float(n_fg)
        recall = float((gt_b & fg_dil).sum()) / float(n_gt)
    denom = precision + recall
    f = 0.0 if denom == 0.0 else 2.0 * precision * recall / denom
    return 50.0 * (j + f)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native-frame-scores", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-size", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.set_num_threads(3)
    torch.cuda.set_device(0)
    cv2.setNumThreads(1)

    tasks = json.loads(
        (
            P2_ROOT
            / "valid793_counterfactual_base_v2/features_v1/tasks.json"
        ).read_text()
    )
    info = json.loads((DATA / "meta_expressions.json").read_text())["videos"]
    mask_dict = json.loads((DATA / "mask_dict.json").read_text())
    scores = np.load(args.native_frame_scores, allow_pickle=True)
    task_arr = scores["task"].astype(np.int64)
    pos_arr = scores["frame_pos"].astype(np.int64)
    new_raw = scores["new_raw"].astype(np.int16)
    changed = scores["changed"].astype(bool)

    need_tasks = sorted(int(t) for t in np.unique(task_arr[changed]))
    need_tasks = [
        t for t in need_tasks if t % args.num_shards == args.shard_index
    ]
    if args.limit:
        need_tasks = need_tasks[: args.limit]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pending = [
        t for t in need_tasks if not (args.out_dir / f"{t:04d}.npz").exists()
    ]
    print(
        f"[changed-native-k8] shard={args.shard_index}/{args.num_shards} "
        f"tasks={len(need_tasks)} pending={len(pending)}",
        flush=True,
    )
    if not pending:
        return

    with torch.serialization.safe_globals([argparse.Namespace]):
        model, _ = _load_model(WEIGHTS)
    started = time.monotonic()
    for ordinal, ti in enumerate(pending, start=1):
        task = tasks[ti]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        frames = list(info[video]["frames"])
        anno_ids = [
            str(v)
            for v in info[video]["expressions"][exp_id]["anno_id"]
        ]
        rows = np.flatnonzero((task_arr == ti) & changed)
        rows = rows[np.argsort(pos_arr[rows])]
        local_pos = pos_arr[rows].astype(np.int64)
        raw_vals = new_raw[rows].astype(np.int64)
        last_needed = int(local_pos.max())
        frames_run = frames[
            : min(len(frames), ((last_needed // 8) + 1) * 8)
        ]
        full_path = Path(str(task["full_path"]))
        if not full_path.is_absolute():
            full_path = DOC_ROOT / full_path
        with np.load(full_path, allow_pickle=True) as z:
            rle = z["rle"]
            native_shape = tuple(int(v) for v in z["shape"].tolist())

        dataset = VideoEvalDataset(
            str(DATA / "JPEGImages" / video),
            frames_run,
            max_size=args.max_size,
        )
        origin_h, origin_w = int(dataset.origin_h), int(dataset.origin_w)
        if (origin_h, origin_w) != native_shape:
            raise RuntimeError((ti, (origin_h, origin_w), native_shape))
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=args.batch_size,
            num_workers=0,
            shuffle=False,
        )
        need_set = {int(p): int(c) for p, c in zip(local_pos, raw_vals)}
        k8_masks: dict[int, np.ndarray] = {}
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
            selected = [
                i for i, fi in enumerate(fid_list) if fi in need_set
            ]
            if selected:
                native_rows = (
                    F.interpolate(
                        masks[selected].float()[:, None],
                        size=(origin_h, origin_w),
                        mode="bilinear",
                        align_corners=False,
                    )[:, 0]
                    .sigmoid()
                    .cpu()
                    .numpy()
                    > 0.5
                )
                for local, mask in zip(selected, native_rows):
                    k8_masks[fid_list[local]] = mask
            pop_objscore()
        if set(k8_masks) != set(need_set):
            raise RuntimeError(
                ("missing K8 outputs", ti, len(k8_masks), len(need_set))
            )

        bound_pix = int(
            math.ceil(0.008 * float(np.linalg.norm(native_shape)))
        )
        disk_kernel = disk(bound_pix).astype(np.uint8)
        p1_jf = np.zeros(len(local_pos), dtype=np.float32)
        k8_jf = np.zeros(len(local_pos), dtype=np.float32)
        union_jf = np.zeros(len(local_pos), dtype=np.float32)
        for i, (p, code) in enumerate(
            zip(local_pos.tolist(), raw_vals.tolist())
        ):
            branches = _decode_branches(rle[p], native_shape)
            p1 = _selected(branches, int(code))
            k8 = k8_masks[int(p)]
            union = p1 | k8
            gt = _gt_native(mask_dict, anno_ids, int(p), native_shape)
            gt_b = _seg2bmap(gt).astype(bool)
            gt_dil = cv2.dilate(
                gt_b.astype(np.uint8), disk_kernel
            ).astype(bool)
            n_gt = int(gt_b.sum())
            p1_jf[i] = _score_native(
                p1, gt, gt_b, gt_dil, n_gt, disk_kernel
            )
            k8_jf[i] = _score_native(
                k8, gt, gt_b, gt_dil, n_gt, disk_kernel
            )
            union_jf[i] = _score_native(
                union, gt, gt_b, gt_dil, n_gt, disk_kernel
            )
        tmp = args.out_dir / f"{ti:04d}.tmp.npz"
        np.savez_compressed(
            tmp,
            task=np.full(len(local_pos), ti, dtype=np.int32),
            frame_pos=local_pos.astype(np.int32),
            new_raw=raw_vals.astype(np.int16),
            p1_jf=p1_jf,
            k8_jf=k8_jf,
            union_jf=union_jf,
        )
        tmp.replace(args.out_dir / f"{ti:04d}.npz")
        print(
            f"[changed-native-k8] {ordinal}/{len(pending)} "
            f"task={ti} changed={len(local_pos)} elapsed={time.monotonic()-started:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
