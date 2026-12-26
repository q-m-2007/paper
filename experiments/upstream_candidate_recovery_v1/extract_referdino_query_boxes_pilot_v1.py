#!/usr/bin/env python3
"""Save ReferDINO query boxes/scores for the train529 AMG-gap pilot."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch


DOC = Path("/mnt/data0/qiaomai/Documents")
REPORTS = DOC / "reports"
TASKS = REPORTS / "p1_rgle_v11/out/d17_baseline/tasks.json"
META = DOC / "data/MeViS_v1/train/meta_expressions.json"
DATA_ROOT = DOC / "data/MeViS_v1/train"
REF_CODE = REPORTS / "p1_generalization_v2/code"
REFERDINO_ROOT = REPORTS / "p3_ctvc_v1/third_party/referdino"

sys.path.insert(0, str(REFERDINO_ROOT / "vendor"))
sys.path.insert(0, str(REFERDINO_ROOT / "source"))
sys.path.insert(0, str(REF_CODE))

import probe_referdino_external_v1 as ref  # noqa: E402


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
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)

    from misc import nested_tensor_from_videos_list

    sys.path.insert(0, str(REFERDINO_ROOT / "vendor"))
    sys.path.insert(0, str(REFERDINO_ROOT / "source"))

    tasks = json.loads(TASKS.read_text())
    meta = json.loads(META.read_text())["videos"]
    windows = load_pilot_windows()
    selected = sorted(windows.items())[args.shard :: args.num_shards]
    if args.limit > 0:
        selected = selected[: args.limit]
    partial_path = args.output.with_suffix(".partial.jsonl")
    done = set()
    if args.resume and partial_path.exists():
        for line in partial_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done.add((int(rec["tid"]), int(rec["window_start"])))
    selected = [
        item
        for item in selected
        if (int(item[0][0]), int(item[0][1])) not in done
    ]

    cfg = ref._load_cfg()
    model = ref._build_model(cfg)
    started = time.monotonic()
    groups = []
    for index, ((tid, window_start), target_positions) in enumerate(
        selected
    ):
        task = tasks[tid]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        caption = str(task["expression"])
        frames = meta[video]["frames"]
        window_end = min(len(frames), window_start + 8)
        clip, _ = ref._load_clip(
            DATA_ROOT, video, frames[window_start:window_end]
        )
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
        query_boxes = (
            outputs["pred_boxes"][0].detach().float().cpu().numpy()
        )
        frame_scores = (
            logits.sigmoid().squeeze(-1).detach().float().cpu().numpy()
        )
        clip_scores = frame_scores.mean(axis=0)
        rows = []
        for pos in target_positions:
            local = pos - window_start
            if not 0 <= local < query_boxes.shape[0]:
                continue
            rows.append(
                {
                    "tid": tid,
                    "video": video,
                    "exp_id": exp_id,
                    "window_start": window_start,
                    "pos": pos,
                    "clip_query_scores": clip_scores.tolist(),
                    "frame_query_scores": frame_scores[local].tolist(),
                    "query_boxes_cxcywh": query_boxes[local].tolist(),
                }
            )
        group = {
            "tid": tid,
            "window_start": window_start,
            "rows": rows,
        }
        groups.append(group)
        partial_path.parent.mkdir(parents=True, exist_ok=True)
        with partial_path.open("a") as handle:
            handle.write(json.dumps(group) + "\n")
            handle.flush()
        del outputs, logits
        torch.cuda.empty_cache()
        if (index + 1) % 10 == 0 or index + 1 == len(selected):
            print(
                json.dumps(
                    {
                        "stage": "query_boxes",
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
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
