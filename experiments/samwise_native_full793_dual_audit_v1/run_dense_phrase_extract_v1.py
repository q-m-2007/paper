#!/usr/bin/env python3
"""Extract causal mask-region visual patches and full CMT token features."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import run_full793_native_dual_audit_v1 as audit


FROZEN_ENV = {
    "SAMWISE_ANCHOR_MODE": "clip",
    "SAMWISE_TEXT_TOKENS": "1",
    "SAMWISE_TEXT_SKIP_CLS": "0",
    "SAMWISE_TEXT_POOL": "0",
}


def validate_dense_npz(path: Path, n_frames: int) -> dict:
    with np.load(path) as data:
        expected = {
            "frame_ids",
            "m_patches",
            "l_patches",
            "prompt_tokens",
            "valid_tokens",
        }
        if set(data.files) != expected:
            raise RuntimeError(("dense npz keys", str(path), data.files))
        frame_ids = data["frame_ids"]
        if not np.array_equal(
            frame_ids, np.arange(n_frames, dtype=np.int64)
        ):
            raise RuntimeError(("dense frame ids", str(path)))
        for name in ("m_patches", "l_patches"):
            value = data[name]
            if value.shape != (n_frames, 64, 256):
                raise RuntimeError((name, str(path), value.shape))
            if not np.isfinite(value).all():
                raise RuntimeError((name, "non-finite", str(path)))
        prompt = data["prompt_tokens"]
        valid = data["valid_tokens"]
        if prompt.ndim != 3 or prompt.shape[0] != n_frames:
            raise RuntimeError(("prompt shape", str(path), prompt.shape))
        if prompt.shape[1:] != (prompt.shape[1], 256):
            raise RuntimeError(("prompt width", str(path), prompt.shape))
        if valid.shape != prompt.shape[:2] or valid.dtype != np.bool_:
            raise RuntimeError(("valid shape/dtype", str(path), valid.shape))
        if not np.isfinite(prompt).all():
            raise RuntimeError(("prompt non-finite", str(path)))
        if int(valid.sum(axis=1).min()) <= 0:
            raise RuntimeError(("empty prompt mask", str(path)))
        return {
            "frames": n_frames,
            "prompt_tokens": list(prompt.shape[1:]),
            "valid_tokens_min": int(valid.sum(axis=1).min()),
            "valid_tokens_max": int(valid.sum(axis=1).max()),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="valid_u", choices=["train", "valid_u"])
    ap.add_argument("--shard-index", type=int, required=True)
    ap.add_argument("--shard-count", type=int, required=True)
    ap.add_argument("--only-list", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    for key, value in FROZEN_ENV.items():
        os.environ[key] = value
    args.only_list = args.only_list.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "expressions").mkdir(exist_ok=True)
    visible = [
        x.strip()
        for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if x.strip()
    ]
    if not visible or any(x not in {"1", "2", "3"} for x in visible):
        raise RuntimeError("use only physical GPU 1/2/3")
    os.chdir(str(audit.CODE))
    sys.path.insert(0, str(audit.CODE))
    from datasets.transform_utils import VideoEvalDataset

    data_dir = audit.ROOT / "data/MeViS_v1" / args.split
    meta = json.loads((data_dir / "meta_expressions.json").read_text())["videos"]
    allowed = defaultdict(set)
    requested = set()
    for line in args.only_list.read_text().splitlines():
        pieces = line.split()
        if len(pieces) < 2:
            raise RuntimeError(("malformed only-list line", line))
        video, eid = pieces[0], str(pieces[1])
        allowed[video].add(eid)
        requested.add((video, eid))
    work_meta = {
        video: {
            "frames": meta[video]["frames"],
            "expressions": {
                eid: val
                for eid, val in meta[video]["expressions"].items()
                if eid in allowed.get(video, set())
            },
        }
        for video in allowed
        if video in meta
    }
    found = {
        (video, str(eid))
        for video, info in work_meta.items()
        for eid in info["expressions"]
    }
    missing = sorted(requested - found)
    if missing:
        raise RuntimeError(("only-list entries missing", missing))
    videos, _ = audit._video_assignments(
        work_meta, args.shard_index, args.shard_count
    )
    tasks = []
    for video in videos:
        for eid, expr in meta[video]["expressions"].items():
            if eid in allowed.get(video, set()):
                tasks.append(
                    {
                        "video": video,
                        "eid": str(eid),
                        "exp": str(expr["exp"]),
                    }
                )
    if any((task["video"], task["eid"]) not in requested for task in tasks):
        raise RuntimeError("unexpected task outside requested only-list")
    torch.manual_seed(0)
    np.random.seed(0)
    torch.cuda.set_device(0)
    torch.set_num_threads(3)
    model, model_args = audit.load_baseline_model("cuda")
    audit.install_cmc_memory_bank(model, "none")
    started = time.monotonic()
    video_cache = {}
    summaries = []
    for task_no, task in enumerate(tasks):
        video, eid, exp = task["video"], task["eid"], task["exp"]
        frames = meta[video]["frames"]
        n_frames = len(frames)
        path = args.output_dir / "expressions" / f"{video}__{eid}.npz"
        if args.skip_existing and path.exists():
            shape_info = validate_dense_npz(path, n_frames)
            summaries.append(
                {
                    "video": video,
                    "exp_id": eid,
                    "frames": n_frames,
                    "path": str(path),
                    "reused": True,
                    "shape": shape_info,
                }
            )
            continue
        if video not in video_cache:
            video_cache.clear()
            dataset = VideoEvalDataset(
                str(data_dir / "JPEGImages" / video),
                frames,
                max_size=int(model_args.max_size),
            )
            video_cache[video] = (
                [dataset[i][0] for i in range(n_frames)],
                dataset.origin_h,
                dataset.origin_w,
            )
        image_list, oh, ow = video_cache[video]
        model.memory_bank = {}
        model.last_frame_cme_applied = 0
        m_patches, l_patches = [], []
        prompt_tokens, valid_tokens = [], []
        obs = audit.DualObserver(model)
        with obs:
            for start in range(0, n_frames, 8):
                end = min(n_frames, start + 8)
                images = torch.stack(image_list[start:end]).cuda()
                target = {
                    "size": torch.as_tensor(
                        images.shape[-2:], device=images.device
                    ),
                    "frame_ids": list(range(start, end)),
                    "vid": video,
                    "eid": eid,
                }
                model._audit_clip_frames = list(range(start, end))
                with torch.no_grad():
                    _ = model([images], [exp], [target])
                clip_frames = list(range(start, end))
                clip_capture = obs.pop_clip(
                    clip_frames, oh, ow, 0.5
                )
                prompt, valid = obs.clip_prompt_tokens()
                if prompt is None or valid is None:
                    raise RuntimeError(("missing prompt tokens", video, eid))
                for frame in clip_frames:
                    pv = clip_capture[frame]["pooled_vectors"]
                    m_patches.append(pv["m_patches"].astype(np.float16))
                    l_patches.append(pv["l_patches"].astype(np.float16))
                    prompt_tokens.append(prompt)
                    valid_tokens.append(valid)
                del clip_capture, images
                torch.cuda.empty_cache()
        tmp_path = path.with_name(path.name + ".tmp")
        try:
            with tmp_path.open("wb") as handle:
                np.savez(
                    handle,
                    frame_ids=np.arange(n_frames, dtype=np.int64),
                    m_patches=np.stack(m_patches, axis=0),
                    l_patches=np.stack(l_patches, axis=0),
                    prompt_tokens=np.stack(prompt_tokens, axis=0),
                    valid_tokens=np.stack(valid_tokens, axis=0).astype(bool),
                )
            os.replace(tmp_path, path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
        shape_info = validate_dense_npz(path, n_frames)
        summaries.append(
            {
                "video": video,
                "exp_id": eid,
                "frames": n_frames,
                "path": str(path),
                "reused": False,
                "shape": shape_info,
            }
        )
        if (task_no + 1) % 10 == 0 or task_no + 1 == len(tasks):
            print(
                json.dumps(
                    {
                        "split": args.split,
                        "done": task_no + 1,
                        "total": len(tasks),
                        "elapsed_s": round(time.monotonic() - started, 2),
                    }
                ),
                flush=True,
            )
    out = {
        "split": args.split,
        "shard": args.shard_index,
        "shard_count": args.shard_count,
        "only_list": str(args.only_list),
        "skip_existing": bool(args.skip_existing),
        "frozen_env": FROZEN_ENV,
        "requested_total": len(requested),
        "assigned_tasks": len(tasks),
        "expressions": summaries,
        "elapsed_s": round(time.monotonic() - started, 2),
    }
    summary_path = args.output_dir / f"shard{args.shard_index}.json"
    tmp_summary = summary_path.with_name(summary_path.name + ".tmp")
    tmp_summary.write_text(json.dumps(out, indent=2) + "\n")
    os.replace(tmp_summary, summary_path)


if __name__ == "__main__":
    main()
