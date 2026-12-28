#!/usr/bin/env python3
"""Run frozen VLM semantic reranking over the natural-distribution Top-16.

This is an offline, full529 diagnostic.  Candidate shortlisting uses the
existing HGB-L1 OOF scores without any old gate prefilter and without GT
candidate selection.  The VLM does pairwise groups of four candidates,
then a final comparison that includes the original SAMWISE prediction.
Only one strict-causal current 8-frame clip is shown per query.
"""

from __future__ import annotations

import argparse
import hashlib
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
LETTERS = "ABCDE"
COLORS = (
    (40, 230, 70),
    (255, 70, 220),
    (40, 200, 255),
    (255, 160, 30),
    (245, 225, 60),
)
D4_PERMS = (
    (0, 1, 2, 3),
    (1, 2, 3, 0),
    (2, 3, 0, 1),
    (3, 0, 1, 2),
    (0, 3, 2, 1),
    (3, 2, 1, 0),
    (2, 1, 0, 3),
    (1, 0, 3, 2),
)
CONTROLS = ("no_text", "real_text", "swapped_text")


def deterministic_rank(seed: int, value: str) -> str:
    return hashlib.sha256(
        f"{seed}:{value}".encode("utf-8")
    ).hexdigest()


def balanced_smoke_indices(
    clips: list[dict],
    seed: int,
) -> list[int]:
    quotas = {0: 3, 1: 3, 2: 2, 3: 2, 4: 2}
    by_fold: dict[int, list[dict]] = defaultdict(list)
    for clip in clips:
        by_fold[int(clip["fold"])].append(clip)
    chosen = []
    for fold, quota in quotas.items():
        ordered = sorted(
            by_fold[fold],
            key=lambda clip: deterministic_rank(
                seed,
                f"{clip['video']}:{clip['online_clip']}",
            ),
        )
        chosen.extend(
            int(clip["clip_index"]) for clip in ordered[:quota]
        )
    return sorted(chosen)


def overlay_options(
    rgb: np.ndarray,
    masks: list[np.ndarray],
    letters: str,
    tile: tuple[int, int] = (320, 180),
) -> np.ndarray:
    width, height = tile
    out = cv2.resize(
        rgb, (width, height), interpolation=cv2.INTER_AREA
    ).copy()
    for index, (mask96, letter) in enumerate(
        zip(masks, letters)
    ):
        resized = cv2.resize(
            mask96.astype(np.uint8),
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        if not resized.any():
            continue
        color = np.asarray(COLORS[index], dtype=np.float32)
        out[resized] = np.clip(
            out[resized].astype(np.float32) * 0.78
            + color * 0.22,
            0,
            255,
        ).astype(np.uint8)
        contours, _ = cv2.findContours(
            resized.astype(np.uint8),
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
        ys, xs = np.nonzero(resized)
        cx, cy = int(xs.mean()), int(ys.mean())
        cv2.rectangle(
            out, (cx - 12, cy - 17), (cx + 12, cy + 6), (0, 0, 0), -1
        )
        cv2.putText(
            out,
            letter,
            (cx - 7, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            tuple(int(value) for value in color),
            2,
            cv2.LINE_AA,
        )
    return out


def crop_option(
    rgb: np.ndarray,
    mask96: np.ndarray,
    letter: str,
    color: tuple[int, int, int],
    tile: tuple[int, int],
) -> np.ndarray:
    height, width = rgb.shape[:2]
    mask = cv2.resize(
        mask96.astype(np.uint8),
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    if not mask.any():
        out = np.full((tile[1], tile[0], 3), 58, np.uint8)
        cv2.rectangle(out, (4, 4), (34, 30), (0, 0, 0), -1)
        cv2.putText(
            out,
            letter,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )
        return out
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
    out = cv2.resize(
        pad, (tile[0], tile[1]), interpolation=cv2.INTER_AREA
    )
    cv2.rectangle(out, (4, 4), (34, 30), (0, 0, 0), -1)
    cv2.putText(
        out,
        letter,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )
    return out


def make_montage(
    frame_rgbs: list[np.ndarray],
    clip_positions: list[int],
    option_masks: list[dict[int, np.ndarray]],
) -> Image.Image:
    """Render fixed 4-frame top row plus equal-width candidate crops."""
    n_options = len(option_masks)
    letters = LETTERS[:n_options]
    while len(frame_rgbs) < 4:
        frame_rgbs.append(
            np.full((180, 320, 3), 50, np.uint8)
        )
    top_tiles = []
    for frame_index in range(4):
        pos = clip_positions[frame_index]
        masks = [
            sequence.get(pos, np.zeros((96, 96), dtype=bool))
            for sequence in option_masks
        ]
        top_tiles.append(
            overlay_options(frame_rgbs[frame_index], masks, letters)
        )
    top = np.concatenate(top_tiles[:4], axis=1)
    representative = 0
    best_nonempty = -1
    for frame_index in range(min(4, len(frame_rgbs))):
        pos = clip_positions[frame_index]
        count = sum(
            bool(sequence.get(pos, np.zeros((1, 1), bool)).any())
            for sequence in option_masks
        )
        if count > best_nonempty:
            best_nonempty = count
            representative = frame_index
    rep_pos = clip_positions[representative]
    tile_width = 1280 // max(n_options, 1)
    crops = []
    for index, sequence in enumerate(option_masks):
        letter = LETTERS[index]
        crops.append(
            crop_option(
                frame_rgbs[representative],
                sequence.get(
                    rep_pos, np.zeros((96, 96), dtype=bool)
                ),
                letter,
                COLORS[index],
                (tile_width, 180),
            )
        )
    if sum(crop.shape[1] for crop in crops) < 1280:
        crops[-1] = cv2.resize(
            crops[-1],
            (
                1280
                - sum(crop.shape[1] for crop in crops[:-1]),
                180,
            ),
        )
    bottom = np.concatenate(crops, axis=1)
    return Image.fromarray(
        np.concatenate([top, bottom], axis=0)
    )


def build_prompt(
    n_options: int,
    control: str,
    expression: str,
    is_final: bool,
) -> str:
    letters = LETTERS[:n_options]
    options_text = ", ".join(letters)
    if control == "no_text":
        task_text = (
            "No referring expression is provided. Choose the option "
            "that is most visually consistent as the primary target "
            "across the clip."
        )
    else:
        task_text = (
            f"Referring expression: {expression}\n"
            "Choose the option that best matches the referring "
            "expression, considering appearance, motion, interaction, "
            "relative position and temporal behavior."
        )
    if is_final:
        context = (
            f"Options {options_text} are the group winners and the "
            "original prediction, all rendered in the same visual "
            "style. Do not treat any option specially and do not prefer "
            "an option merely because its mask is larger."
        )
    else:
        context = (
            f"Candidate tracks {options_text} are consistently marked "
            "across four chronological frames of one causal eight-frame "
            "clip; the bottom row shows one crop per candidate. Do not "
            "prefer a candidate merely because its mask is larger."
        )
    return (
        f"{context}\n{task_text}\n"
        f"Return only one letter among {options_text}."
    )


def load_task_archive(track_dir: Path, task_index: int) -> dict:
    path = track_dir / f"task_{task_index:04d}_sam3_points.npz"
    with np.load(path, allow_pickle=False) as archive:
        positions = archive["frame_pos"].astype(np.int64)
        object_ids = archive["obj_id"].astype(np.int64)
        clip_ids = archive["clip_id"].astype(np.int64)
        masks = oracle.unpack96(archive["packed_masks"])
    online_clips = np.where(
        clip_ids >= 100000,
        clip_ids - 100000,
        positions // CLIP_SIZE,
    ).astype(np.int64)
    indices_by_object: dict[int, list[int]] = defaultdict(list)
    for record_index, object_id in enumerate(
        object_ids.tolist()
    ):
        indices_by_object[int(object_id)].append(record_index)
    return {
        "positions": positions,
        "object_ids": object_ids,
        "online_clips": online_clips,
        "masks": masks,
        "indices_by_object": indices_by_object,
    }


def clip_sequences(
    archive: dict,
    online_clip: int,
    object_ids: list[int],
    n_frames: int,
) -> dict[int, np.ndarray]:
    packed = archive["masks"]
    positions = archive["positions"]
    online_clips = archive["online_clips"]
    start = online_clip * CLIP_SIZE
    end = min(start + CLIP_SIZE, n_frames)
    result = {}
    for object_id in object_ids:
        sequence = np.zeros((end - start, 96, 96), dtype=bool)
        for record_index in archive["indices_by_object"].get(
            int(object_id), []
        ):
            if int(online_clips[record_index]) != int(
                online_clip
            ):
                continue
            pos = int(positions[record_index])
            if start <= pos < end:
                sequence[pos - start] |= packed[record_index]
        # Re-key by global frame position for montage helpers.
        result[int(object_id)] = {
            start + offset: sequence[offset]
            for offset in range(len(sequence))
        }
    return result


def get_clip_positions(start: int, end: int) -> list[int]:
    all_positions = list(range(start, end))
    sampled = (
        np.linspace(all_positions[0], all_positions[-1], 4)
        .round()
        .astype(int)
        .tolist()
    )
    if len(set(sampled)) < 4:
        sampled = (
            all_positions + [all_positions[-1]] * 4
        )[:4]
    return sampled


def permute_group(
    items: list[dict],
    clip_index: int,
    control_index: int,
    group_index: int,
) -> list[dict]:
    del control_index
    count = len(items)
    if count == 4:
        perm = D4_PERMS[
            (clip_index + group_index) % 8
        ]
        return [items[index] for index in perm]
    shift = (
        clip_index + group_index
    ) % max(count, 1)
    return items[shift:] + items[:shift]


def permute_final(
    items: list[dict],
    clip_index: int,
    control_index: int,
) -> list[dict]:
    del control_index
    shift = (
        clip_index
    ) % max(len(items), 1)
    return items[shift:] + items[:shift]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shortlist-manifest", type=Path, required=True)
    parser.add_argument("--track-dir", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, default=oracle.TASKS)
    parser.add_argument(
        "--model",
        type=Path,
        default=DOC / "pretrained/Qwen3-VL-4B-Instruct",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(0)

    manifest = json.loads(args.shortlist_manifest.read_text())
    clips = manifest["clips"]
    if args.smoke:
        selected_indices = balanced_smoke_indices(
            clips, args.seed
        )
        selected_set = set(selected_indices)
        clips = [
            clip
            for clip in clips
            if int(clip["clip_index"]) in selected_set
        ]
        (args.output_dir / "smoke_selection.json").write_text(
            json.dumps(
                {
                    "seed": args.seed,
                    "clip_indices": selected_indices,
                    "policy": (
                        "uniform deterministic hash within each fold; "
                        "format check only, no tuning"
                    ),
                },
                indent=2,
            )
            + "\n"
        )
    else:
        clips = [
            clip
            for clip in clips
            if int(clip["clip_index"]) % args.shard_count
            == args.shard_index
        ]
    suffix = (
        "smoke"
        if args.smoke
        else f"shard{args.shard_index}"
    )
    all_path = args.output_dir / f"calls_{suffix}.jsonl"
    choice_path = args.output_dir / f"choices_{suffix}.jsonl"
    completed = set()
    if choice_path.exists():
        for line in choice_path.read_text().splitlines():
            row = json.loads(line)
            completed.add(
                (int(row["clip_index"]), row["control"])
            )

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
    letter_ids = {}
    for letter in LETTERS:
        encoded = tokenizer.encode(
            letter, add_special_tokens=False
        )
        letter_ids[letter] = int(encoded[0])
    if len(set(letter_ids.values())) != len(LETTERS):
        raise RuntimeError(f"letter token collision: {letter_ids}")
    (args.output_dir / f"run_meta_{suffix}.json").write_text(
        json.dumps(
            {
                "model": str(args.model),
                "letter_ids": letter_ids,
                "offline_diagnostic_only": True,
                "not_for_online": True,
                "shard_index": args.shard_index,
                "shard_count": args.shard_count,
                "smoke": args.smoke,
                "n_clips": len(clips),
            },
            indent=2,
        )
        + "\n"
    )

    tasks_manifest = json.loads(args.tasks.read_text())
    meta = json.loads(oracle.META.read_text())["videos"]
    task_archive_cache = {}
    p1_cache = {}
    rgb_cache = {}
    started = time.monotonic()
    calls = 0

    def call_vlm(
        montage: Image.Image,
        prompt: str,
        n_options: int,
    ) -> tuple[list[float], str]:
        letters = LETTERS[:n_options]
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
        values = torch.stack(
            [logits[letter_ids[letter]] for letter in letters]
        ).float()
        probabilities = (
            torch.softmax(values, dim=0)
            .detach()
            .cpu()
            .numpy()
            .tolist()
        )
        selected_index = int(np.argmax(probabilities))
        return probabilities, letters[selected_index]

    with all_path.open("a") as all_sink, choice_path.open(
        "a"
    ) as choice_sink:
        for clip_position, clip in enumerate(clips):
            clip_index = int(clip["clip_index"])
            task_index = int(clip["task"])
            online_clip = int(clip["online_clip"])
            fold = int(clip["fold"])
            n_frames = int(tasks_manifest[task_index]["frames"])
            start = int(online_clip * CLIP_SIZE)
            end = min(start + CLIP_SIZE, n_frames)
            clip_positions = get_clip_positions(start, end)
            video = str(clip["video"])

            for key in list(task_archive_cache):
                if key != task_index:
                    del task_archive_cache[key]
            for key in list(p1_cache):
                if key != task_index:
                    del p1_cache[key]
            for rgb_key in list(rgb_cache):
                if rgb_key[0] != task_index:
                    del rgb_cache[rgb_key]
            if task_index not in task_archive_cache:
                task_archive_cache[
                    task_index
                ] = load_task_archive(
                    args.track_dir, task_index
                )
                frozen_tasks = json.loads(
                    (oracle.FROZEN / "tasks.json").read_text()
                )
                frozen_lookup = {
                    (
                        str(task["video"]),
                        str(task["exp_id"]),
                    ): index
                    for index, task in enumerate(frozen_tasks)
                }
                frozen_index = frozen_lookup[
                    (
                        video,
                        str(clip["primary"]["exp_id"]),
                    )
                ]
                with np.load(
                    oracle.FROZEN
                    / "task_masks"
                    / f"{frozen_index:04d}.npz",
                    allow_pickle=False,
                ) as frozen:
                    p1_cache[task_index] = oracle.unpack96(
                        frozen["p1_masks"]
                    )[:n_frames]

            object_ids = [
                int(value)
                for value in clip["candidate_object_ids"]
            ]
            sequences = clip_sequences(
                task_archive_cache[task_index],
                online_clip,
                object_ids,
                n_frames,
            )
            frame_rgbs = []
            for pos in clip_positions:
                rgb_key = (task_index, pos)
                if rgb_key not in rgb_cache:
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
                        raise FileNotFoundError(rgb_key)
                    rgb_cache[rgb_key] = cv2.cvtColor(
                        bgr, cv2.COLOR_BGR2RGB
                    )
                frame_rgbs.append(rgb_cache[rgb_key])

            for control_index, control in enumerate(CONTROLS):
                if (clip_index, control) in completed:
                    continue
                if control == "no_text":
                    expression = ""
                    swap_available = bool(
                        clip["swapped"].get("available", False)
                    )
                elif control == "real_text":
                    expression = clip["primary"]["expression"]
                    swap_available = bool(
                        clip["swapped"].get("available", False)
                    )
                else:
                    swap_available = bool(
                        clip["swapped"].get("available", False)
                    )
                    expression = (
                        clip["swapped"]["expression"]
                        if swap_available
                        else ""
                    )
                if control == "swapped_text" and not swap_available:
                    choice_row = {
                        "clip_index": clip_index,
                        "task": task_index,
                        "fold": fold,
                        "video": video,
                        "online_clip": online_clip,
                        "control": control,
                        "swap_available": False,
                        "selected": {
                            "kind": "p1_keep",
                            "object_id": -1,
                            "rank": 0,
                        },
                        "selected_object_id": -1,
                        "selected_kind": "p1_keep",
                        "final_probabilities": [],
                        "final_letters": [],
                        "group_winners": [],
                        "fixed_keep_reason": "swap_unavailable",
                    }
                    choice_sink.write(json.dumps(choice_row) + "\n")
                    choice_sink.flush()
                    continue
                groups = [
                    object_ids[index : index + 4]
                    for index in range(0, len(object_ids), 4)
                ]
                unit_calls = []
                group_winners = []
                for group_index, group_ids in enumerate(groups):
                    items = [
                        {
                            "kind": "candidate",
                            "object_id": int(object_id),
                            "rank": int(
                                object_ids.index(object_id) + 1
                            ),
                        }
                        for object_id in group_ids
                    ]
                    ordered = permute_group(
                        items,
                        clip_index,
                        control_index,
                        group_index,
                    )
                    if len(ordered) == 1:
                        winner = ordered[0]
                        unit_calls.append(
                            {
                                "clip_index": clip_index,
                                "task": task_index,
                                "fold": fold,
                                "online_clip": online_clip,
                                "stage": f"group_{group_index}",
                                "control": control,
                                "swap_available": swap_available,
                                "options": ordered,
                                "probabilities": [1.0],
                                "selected_letter": "A",
                                "selected": winner,
                            }
                        )
                    else:
                        option_masks = [
                            sequences[int(item["object_id"])]
                            for item in ordered
                        ]
                        montage = make_montage(
                            frame_rgbs,
                            clip_positions,
                            option_masks,
                        )
                        prompt = build_prompt(
                            len(ordered),
                            control,
                            expression,
                            is_final=False,
                        )
                        probabilities, selected_letter = call_vlm(
                            montage, prompt, len(ordered)
                        )
                        winner = ordered[
                            LETTERS.index(selected_letter)
                        ]
                        unit_calls.append(
                            {
                                "clip_index": clip_index,
                                "task": task_index,
                                "fold": fold,
                                "online_clip": online_clip,
                                "stage": f"group_{group_index}",
                                "control": control,
                                "swap_available": swap_available,
                                "options": ordered,
                                "probabilities": probabilities,
                                "selected_letter": selected_letter,
                                "selected": winner,
                            }
                        )
                        calls += 1
                    group_winners.append(winner)

                p1_sequence = {
                    start + offset: p1_cache[task_index][start + offset]
                    for offset in range(end - start)
                }
                final_items = group_winners + [
                    {
                        "kind": "p1_keep",
                        "object_id": -1,
                        "rank": 0,
                    }
                ]
                final_ordered = permute_final(
                    final_items, clip_index, control_index
                )
                final_masks = [
                    p1_sequence
                    if int(item["object_id"]) < 0
                    else sequences[int(item["object_id"])]
                    for item in final_ordered
                ]
                final_montage = make_montage(
                    frame_rgbs, clip_positions, final_masks
                )
                final_prompt = build_prompt(
                    len(final_ordered),
                    control,
                    expression,
                    is_final=True,
                )
                final_probs, final_letter = call_vlm(
                    final_montage,
                    final_prompt,
                    len(final_ordered),
                )
                calls += 1
                final_selected = final_ordered[
                    LETTERS.index(final_letter)
                ]
                unit_calls.append(
                    {
                        "clip_index": clip_index,
                        "task": task_index,
                        "fold": fold,
                        "online_clip": online_clip,
                        "stage": "final",
                        "control": control,
                        "swap_available": swap_available,
                        "options": final_ordered,
                        "probabilities": final_probs,
                        "selected_letter": final_letter,
                        "selected": final_selected,
                    }
                )
                for call_row in unit_calls:
                    all_sink.write(json.dumps(call_row) + "\n")
                choice_row = {
                    "clip_index": clip_index,
                    "task": task_index,
                    "fold": fold,
                    "video": video,
                    "online_clip": online_clip,
                    "control": control,
                    "swap_available": swap_available,
                    "selected": final_selected,
                    "selected_object_id": int(
                        final_selected["object_id"]
                    ),
                    "selected_kind": final_selected["kind"],
                    "final_probabilities": final_probs,
                    "final_letters": list(
                        LETTERS[: len(final_ordered)]
                    ),
                    "group_winners": group_winners,
                }
                choice_sink.write(json.dumps(choice_row) + "\n")
                choice_sink.flush()
                all_sink.flush()
            if (clip_position + 1) % 25 == 0:
                print(
                    json.dumps(
                        {
                            "clips_done": clip_position + 1,
                            "clips_total": len(clips),
                            "calls": calls,
                            "elapsed_sec": time.monotonic()
                            - started,
                        }
                    ),
                    flush=True,
                )

    report = {
        "model": str(args.model),
        "offline_diagnostic_only": True,
        "not_for_online": True,
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "smoke": bool(args.smoke),
        "clips": len(clips),
        "calls": calls,
        "elapsed_sec": time.monotonic() - started,
        "peak_gpu_bytes": int(torch.cuda.max_memory_allocated()),
    }
    (args.output_dir / f"run_report_{suffix}.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
