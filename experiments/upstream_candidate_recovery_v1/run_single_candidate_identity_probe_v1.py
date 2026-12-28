#!/usr/bin/env python3
"""Offline single-candidate Qwen probe on three typical pure-pool errors.

This tests whether the visual-text identity signal exists when the VLM
judges one candidate at a time, avoiding the unstable multi-candidate
tournament format.  It is diagnostic only and is not an online method.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

import audit_causal_clip_set_oracle_v1 as oracle
import run_hgb_top16_vlm_tournament_v1 as tournament


DOC = Path("/mnt/data0/qiaomai/Documents")
DATA_ROOT = DOC / "data/MeViS_v1/train"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track-dir", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, default=oracle.TASKS)
    parser.add_argument(
        "--model",
        type=Path,
        default=DOC / "pretrained/Qwen3-VL-4B-Instruct",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--cases",
        nargs="+",
        default=["464:4", "245:1", "130:7", "224:3"],
        help="task:online_clip cases",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(0)

    tasks = json.loads(args.tasks.read_text())
    meta = json.loads(oracle.META.read_text())["videos"]
    mask_dict = json.loads(oracle.MASK_DICT.read_text())

    from transformers import (
        AutoProcessor,
        AutoTokenizer,
        Qwen3VLForConditionalGeneration,
    )

    print("[load]", args.model, flush=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(args.model),
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
    ).eval()
    processor = AutoProcessor.from_pretrained(str(args.model))
    tokenizer = AutoTokenizer.from_pretrained(str(args.model))
    token_yes = int(
        tokenizer.encode("YES", add_special_tokens=False)[0]
    )
    token_no = int(
        tokenizer.encode("NO", add_special_tokens=False)[0]
    )
    if token_yes == token_no:
        raise RuntimeError("YES/NO token collision")

    rows = []
    started = time.monotonic()
    calls = 0
    for case_string in args.cases:
        task_index, online_clip = map(int, case_string.split(":"))
        task = tasks[task_index]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        expression = str(
            meta[video]["expressions"][exp_id]["exp"]
        )
        annos = [
            str(value)
            for value in meta[video]["expressions"][exp_id].get(
                "anno_id", []
            )
        ]
        n_frames = int(task["frames"])
        _, _, gt, present = oracle.audit.decode_gt(
            mask_dict, annos, n_frames
        )
        start = online_clip * 8
        end = min(start + 8, n_frames)
        positions = tournament.get_clip_positions(start, end)
        track_path = args.track_dir / (
            f"task_{task_index:04d}_sam3_points.npz"
        )
        with np.load(track_path, allow_pickle=False) as track:
            positions_all = track["frame_pos"].astype(np.int64)
            object_ids_all = track["obj_id"].astype(np.int64)
            masks_all = oracle.unpack96(track["packed_masks"])
        online_clips = positions_all // 8
        candidate_ids = sorted(
            {
                int(object_ids_all[index])
                for index in range(len(positions_all))
                if start <= int(positions_all[index]) < end
            }
        )
        frame_rgbs = []
        for pos in positions:
            frame_name = meta[video]["frames"][pos]
            bgr = cv2.imread(
                str(
                    DATA_ROOT
                    / "JPEGImages"
                    / video
                    / f"{frame_name}.jpg"
                )
            )
            if bgr is None:
                raise FileNotFoundError((video, pos))
            frame_rgbs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        for object_id in candidate_ids:
            sequence = {}
            selected = (
                (object_ids_all == int(object_id))
                & (online_clips == int(online_clip))
            )
            clip_mask = np.zeros((8, 96, 96), dtype=bool)
            for record_index in np.flatnonzero(selected).tolist():
                pos = int(positions_all[record_index])
                if start <= pos < end:
                    clip_mask[pos - start] |= masks_all[record_index]
            for offset in range(8):
                pos = start + offset
                if pos < end:
                    sequence[pos] = clip_mask[offset]
            if not any(mask.any() for mask in sequence.values()):
                continue
            montage = tournament.make_montage(
                frame_rgbs,
                positions,
                [sequence],
            )
            prompt = (
                "You are shown four chronological frames from one causal "
                "eight-frame clip. Candidate A is marked in green and "
                "the bottom row is its zoomed crop. Determine whether "
                "Candidate A refers to the described target. Consider "
                "appearance, motion, interaction, relative position and "
                "temporal behavior. Do not judge only mask size.\n"
                f"Referring expression: {expression}\n"
                "Answer only YES or NO."
            )
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": montage},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                do_sample_frames=False,
            )
            inputs = {
                key: value.to(model.device)
                if torch.is_tensor(value)
                else value
                for key, value in inputs.items()
            }
            logits = model(**inputs, use_cache=False).logits[0, -1]
            vals = torch.stack(
                [logits[token_yes], logits[token_no]]
            ).float()
            probs = torch.softmax(vals, dim=0).detach().cpu().numpy()
            p_yes = float(probs[0])
            calls += 1
            ious = []
            for offset in range(end - start):
                pos = start + offset
                if not bool(present[pos]):
                    continue
                a = clip_mask[offset]
                b = gt[pos]
                union = int(np.count_nonzero(a | b))
                ious.append(
                    int(np.count_nonzero(a & b))
                    / max(union, 1)
                )
            rows.append(
                {
                    "task": int(task_index),
                    "online_clip": int(online_clip),
                    "video": video,
                    "expression": expression,
                    "object_id": int(object_id),
                    "p_yes": p_yes,
                    "mean_iou": float(np.mean(ious))
                    if ious
                    else 0.0,
                    "max_iou": float(np.max(ious))
                    if ious
                    else 0.0,
                    "masked_frames": int(
                        np.any(clip_mask, axis=(1, 2)).sum()
                    ),
                }
            )
        print(
            json.dumps(
                {
                    "case": case_string,
                    "candidates": len(candidate_ids),
                    "calls": calls,
                    "elapsed": time.monotonic() - started,
                }
            ),
            flush=True,
        )

    by_case = defaultdict(list)
    for row in rows:
        by_case[(row["task"], row["online_clip"])].append(row)
    summary = {}
    for (task_index, online_clip), case_rows in by_case.items():
        ranked = sorted(
            case_rows, key=lambda row: row["p_yes"], reverse=True
        )
        best_iou = max(row["mean_iou"] for row in case_rows)
        top = ranked[0]
        summary[f"{task_index}:{online_clip}"] = {
            "candidates": len(case_rows),
            "top1_object_id": top["object_id"],
            "top1_p_yes": top["p_yes"],
            "top1_mean_iou": top["mean_iou"],
            "best_mean_iou": best_iou,
            "top1_correct": bool(top["mean_iou"] >= 0.5),
            "top3_has_correct": bool(
                any(row["mean_iou"] >= 0.5 for row in ranked[:3])
            ),
            "best_rank": next(
                index + 1
                for index, row in enumerate(ranked)
                if row["mean_iou"] == best_iou
            ),
            "top5": ranked[:5],
        }
    report = {
        "protocol": {
            "offline_diagnostic_only": True,
            "not_for_online": True,
            "single_candidate_prompt": True,
            "cases": args.cases,
            "calls": calls,
            "elapsed_sec": time.monotonic() - started,
            "peak_gpu_bytes": int(
                torch.cuda.max_memory_allocated()
            ),
        },
        "cases": summary,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    with (args.output_dir / "candidates.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
