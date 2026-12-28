#!/usr/bin/env python3
"""Offline Qwen3-VL independent check for text counterfactual pairs.

This is a diagnostic only and is forbidden as an online component.  It
asks a frozen local VLM to compare the same two fixed candidate masks
under (a) no text, (b) the correct primary expression, and (c) the
swapped alternate expression.  Both a K=8 current-clip montage and an
offline full-video montage are tested to distinguish insufficient
semantic representation from missing temporal evidence.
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
from PIL import Image

import audit_causal_clip_set_oracle_v1 as oracle


DOC = Path("/mnt/data0/qiaomai/Documents")
DATA_ROOT = DOC / "data/MeViS_v1/train"
CLIP_SIZE = 8


def unpack96(packed: np.ndarray) -> np.ndarray:
    return oracle.unpack96(packed)


def mask_with_label(
    rgb: np.ndarray,
    mask96: np.ndarray,
    color: tuple[int, int, int],
    label: str,
    tile: tuple[int, int] = (320, 180),
) -> np.ndarray:
    width, height = tile
    out = cv2.resize(
        rgb, (width, height), interpolation=cv2.INTER_AREA
    ).copy()
    mask = cv2.resize(
        mask96.astype(np.uint8),
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    if mask.any():
        color_array = np.asarray(color, dtype=np.float32)
        out[mask] = np.clip(
            out[mask].astype(np.float32) * 0.72
            + color_array * 0.28,
            0,
            255,
        ).astype(np.uint8)
        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(
            out,
            contours,
            -1,
            tuple(int(value) for value in color),
            2,
        )
        ys, xs = np.nonzero(mask)
        cx, cy = int(xs.mean()), int(ys.mean())
        cv2.rectangle(
            out, (cx - 13, cy - 17), (cx + 13, cy + 6), (0, 0, 0), -1
        )
        cv2.putText(
            out,
            label,
            (cx - 8, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            tuple(int(value) for value in color),
            2,
            cv2.LINE_AA,
        )
    return out


def mask_crop(
    rgb: np.ndarray,
    mask96: np.ndarray,
    label: str,
    color: tuple[int, int, int],
    tile: tuple[int, int] = (640, 180),
) -> np.ndarray:
    height, width = rgb.shape[:2]
    mask = cv2.resize(
        mask96.astype(np.uint8),
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    if not mask.any():
        return np.full((tile[1], tile[0], 3), 60, np.uint8)
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    side = int(max(x1 - x0 + 1, y1 - y0 + 1) * 1.45)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    xa, ya = cx - side // 2, cy - side // 2
    pad = np.zeros((side, side, 3), np.uint8)
    sx0, sy0 = max(0, xa), max(0, ya)
    sx1, sy1 = min(width, xa + side), min(height, ya + side)
    if sx1 > sx0 and sy1 > sy0:
        pad[sy0 - ya : sy1 - ya, sx0 - xa : sx1 - xa] = rgb[
            sy0:sy1, sx0:sx1
        ]
    crop = cv2.resize(
        pad, (tile[0], tile[1]), interpolation=cv2.INTER_AREA
    )
    cv2.rectangle(crop, (4, 4), (34, 30), (0, 0, 0), -1)
    cv2.putText(
        crop,
        label,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        tuple(int(value) for value in color),
        2,
        cv2.LINE_AA,
    )
    return crop


def make_montage(
    frame_items: list[tuple[int, np.ndarray, np.ndarray, np.ndarray] | None],
    role_swap: bool,
) -> Image.Image:
    """Create a 4-frame chronological scene panel plus candidate crops."""
    green = (40, 230, 70)
    magenta = (255, 70, 220)
    tiles = []
    for item in frame_items:
        if item is None:
            tiles.append(np.full((180, 320, 3), 50, np.uint8))
            continue
        _, rgb, mask_a, mask_b = item
        if role_swap:
            mask_a, mask_b = mask_b, mask_a
        tile = mask_with_label(rgb, mask_a, green, "A")
        tile = mask_with_label(tile, mask_b, magenta, "B")
        tiles.append(tile)
    while len(tiles) < 4:
        tiles.append(np.full((180, 320, 3), 50, np.uint8))
    tiles = tiles[:4]
    top = np.concatenate(tiles, axis=1)
    valid = [item for item in frame_items if item is not None]
    if valid:
        _, rgb, mask_a, mask_b = valid[len(valid) // 2]
        if role_swap:
            mask_a, mask_b = mask_b, mask_a
        crop_a = mask_crop(rgb, mask_a, "A", green)
        crop_b = mask_crop(rgb, mask_b, "B", magenta)
        bottom = np.concatenate([crop_a, crop_b], axis=1)
        canvas = np.concatenate([top, bottom], axis=0)
    else:
        canvas = top
    return Image.fromarray(canvas)


def build_task_masks(
    track_dir: Path,
    task_index: int,
    n_frames: int,
) -> dict[int, np.ndarray]:
    path = track_dir / f"task_{task_index:04d}_sam3_points.npz"
    with np.load(path, allow_pickle=False) as archive:
        positions = archive["frame_pos"].astype(np.int64)
        object_ids = archive["obj_id"].astype(np.int64)
        clip_ids = archive["clip_id"].astype(np.int64)
        packed = archive["packed_masks"]
    masks = unpack96(packed)
    online_clips = np.where(
        clip_ids >= 100000,
        clip_ids - 100000,
        positions // CLIP_SIZE,
    ).astype(np.int64)
    task_masks: dict[int, np.ndarray] = {}
    for object_id in np.unique(object_ids).tolist():
        sequence = np.zeros(
            (n_frames, masks.shape[1], masks.shape[2]),
            dtype=bool,
        )
        selected = object_ids == int(object_id)
        for record_index in np.flatnonzero(selected).tolist():
            sequence[int(positions[record_index])] |= masks[
                record_index
            ]
        task_masks[int(object_id)] = sequence
    return task_masks, online_clips


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-manifest", type=Path, required=True)
    parser.add_argument("--track-dir", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=Path,
        default=DOC / "pretrained/Qwen3-VL-4B-Instruct",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--role-swap-pairs", type=int, default=20)
    parser.add_argument("--max-pairs", type=int, default=0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(0)

    manifest = json.loads(args.pair_manifest.read_text())
    pairs = manifest["pairs"]
    if args.max_pairs:
        pairs = pairs[: args.max_pairs]
    meta = json.loads(oracle.META.read_text())["videos"]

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
    token_ids = {
        choice: int(
            tokenizer.encode(choice, add_special_tokens=False)[0]
        )
        for choice in ("A", "B", "C")
    }
    assert len(set(token_ids.values())) == 3

    prompts = {
        "no_text": (
            "You are shown up to four chronological video frames with "
            "two consistently marked candidates: A is green and B is "
            "magenta. No referring expression is provided. Based only "
            "on visual continuity, choose the candidate more likely to "
            "be the primary target. Do not use text identity because "
            "none is given. Return only A, B, or C (C means there is "
            "no visual preference)."
        ),
        "correct_text": (
            "You are shown up to four chronological video frames with "
            "two consistently marked candidates: A is green and B is "
            "magenta. Determine which candidate matches the referring "
            "expression below. Consider appearance, motion, interaction, "
            "relative position, and temporal behavior. Do not prefer a "
            "candidate merely because its mask is larger. If evidence "
            "is insufficient, choose C.\n"
            "Referring expression: {expression}\n"
            "Return only A, B, or C."
        ),
        "swapped_text": (
            "You are shown up to four chronological video frames with "
            "two consistently marked candidates: A is green and B is "
            "magenta. Determine which candidate matches the referring "
            "expression below. Consider appearance, motion, interaction, "
            "relative position, and temporal behavior. Do not prefer a "
            "candidate merely because its mask is larger. If evidence "
            "is insufficient, choose C.\n"
            "Referring expression: {expression}\n"
            "Return only A, B, or C."
        ),
    }
    (args.output_dir / "run_meta.json").write_text(
        json.dumps(
            {
                "model": str(args.model),
                "token_ids": token_ids,
                "prompt_templates": prompts,
                "offline_diagnostic_only": True,
                "forbidden_for_online": True,
            },
            indent=2,
        )
        + "\n"
    )

    score_path = args.output_dir / "scores.jsonl"
    completed = set()
    if score_path.exists():
        for line in score_path.read_text().splitlines():
            row = json.loads(line)
            completed.add(
                (
                    row["pair_id"],
                    row["scope"],
                    row["control"],
                    row["role_swap"],
                )
            )

    task_masks_cache = {}
    rgb_cache = {}
    started = time.monotonic()
    calls = 0
    with score_path.open("a") as sink:
        for pair_index, pair in enumerate(pairs):
            task_index = int(pair["task"])
            video = str(pair["video"])
            n_frames = len(meta[video]["frames"])
            if task_index not in task_masks_cache:
                task_masks_cache[task_index] = build_task_masks(
                    args.track_dir, task_index, n_frames
                )
            track_masks, _online_clips = task_masks_cache[task_index]
            candidate_a = int(
                pair["clip"]["candidate_a_object_id"]
            )
            candidate_b = int(
                pair["clip"]["candidate_b_object_id"]
            )
            mask_a_all = track_masks[candidate_a]
            mask_b_all = track_masks[candidate_b]

            clip_start = int(pair["clip"]["start"])
            clip_end = int(pair["clip"]["end"])
            clip_all = list(range(clip_start, clip_end))
            clip_positions = (
                np.linspace(
                    clip_all[0], clip_all[-1], 4
                )
                .round()
                .astype(int)
                .tolist()
            )
            if len(set(clip_positions)) < 4:
                clip_positions = clip_all[:4]
            full_positions = (
                np.linspace(0, n_frames - 1, 4)
                .round()
                .astype(int)
                .tolist()
            )
            scope_positions = {
                "clip4": clip_positions,
                "fullvideo4": full_positions,
            }
            for scope, positions in scope_positions.items():
                frame_items = []
                for pos in positions:
                    key = (video, pos)
                    if key not in rgb_cache:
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
                            raise FileNotFoundError(key)
                        rgb_cache[key] = cv2.cvtColor(
                            bgr, cv2.COLOR_BGR2RGB
                        )
                    frame_items.append(
                        (
                            int(pos),
                            rgb_cache[key],
                            mask_a_all[int(pos)],
                            mask_b_all[int(pos)],
                        )
                    )
                role_swaps = [False]
                if pair_index < args.role_swap_pairs:
                    role_swaps.append(True)
                for role_swap in role_swaps:
                    montage = make_montage(
                        frame_items, role_swap
                    )
                    for control in (
                        "no_text",
                        "correct_text",
                        "swapped_text",
                    ):
                        key = (
                            pair["pair_id"],
                            scope,
                            control,
                            role_swap,
                        )
                        if key in completed:
                            continue
                        if control == "correct_text":
                            expression = pair["primary"]["expression"]
                        elif control == "swapped_text":
                            expression = pair["alternate"]["expression"]
                        else:
                            expression = ""
                        prompt = (
                            prompts[control].format(
                                expression=expression
                            )
                            if "{expression}" in prompts[control]
                            else prompts[control]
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
                            name: value.to(model.device)
                            if torch.is_tensor(value)
                            else value
                            for name, value in inputs.items()
                        }
                        logits = model(
                            **inputs, use_cache=False
                        ).logits[0, -1]
                        vals = torch.stack(
                            [
                                logits[token_ids[choice]]
                                for choice in ("A", "B", "C")
                            ]
                        ).float()
                        probs = torch.softmax(
                            vals, dim=0
                        ).detach().cpu().numpy()
                        raw_a, raw_b, raw_c = map(float, probs)
                        if role_swap:
                            prob_a, prob_b = raw_b, raw_a
                        else:
                            prob_a, prob_b = raw_a, raw_b
                        forced_choice = (
                            "A" if prob_a >= prob_b else "B"
                        )
                        three_choice = max(
                            ("A", prob_a),
                            ("B", prob_b),
                            ("C", raw_c),
                            key=lambda item: item[1],
                        )[0]
                        row = {
                            "pair_id": pair["pair_id"],
                            "pair_index": pair_index,
                            "task": task_index,
                            "video": video,
                            "fold": int(pair["fold"]),
                            "scope": scope,
                            "control": control,
                            "role_swap": bool(role_swap),
                            "raw_prob_a": raw_a,
                            "raw_prob_b": raw_b,
                            "raw_prob_c": raw_c,
                            "prob_a": prob_a,
                            "prob_b": prob_b,
                            "prob_c": raw_c,
                            "forced_choice": forced_choice,
                            "three_choice": three_choice,
                            "ab_margin": prob_a - prob_b,
                        }
                        sink.write(json.dumps(row) + "\n")
                        sink.flush()
                        calls += 1
            if (pair_index + 1) % 10 == 0:
                print(
                    json.dumps(
                        {
                            "pairs_done": pair_index + 1,
                            "calls": calls,
                            "elapsed_sec": time.monotonic() - started,
                        }
                    ),
                    flush=True,
                )

    report = {
        "model": str(args.model),
        "pairs": len(pairs),
        "calls": calls,
        "elapsed_sec": time.monotonic() - started,
        "peak_gpu_bytes": int(torch.cuda.max_memory_allocated()),
        "offline_diagnostic_only": True,
    }
    (args.output_dir / "run_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
