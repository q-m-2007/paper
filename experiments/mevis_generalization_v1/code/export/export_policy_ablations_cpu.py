#!/usr/bin/env python3
"""Export frozen policy ablations from existing P1/K8 artifacts on CPU.

Every ablation is a subset of the original P2 actions. Frames that retain a P2
action reuse the original native K8 prediction; frames that drop it are rebuilt
from the frozen P1 native RLE. Zero-empty rescue is recomputed only when the
selected ablation enables it and the resulting P1 mask is empty.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as coco_mask

from common.paths import add_frozen_paths
from p1.cross_domain_policy import filter_raw_actions


VARIANTS = {
    "adapter_base": {"p1": "base", "p2": "off", "rescue": False},
    "p1_only": {"p1": "original", "p2": "off", "rescue": False},
    "p1_rescue": {"p1": "original", "p2": "off", "rescue": True},
    "p2_full_no_rescue": {
        "p1": "original",
        "p2": "full",
        "rescue": False,
    },
    "p2_full_rescue": {
        "p1": "original",
        "p2": "full",
        "rescue": True,
    },
    "p2_a_only": {"p1": "original", "p2": "a", "rescue": False},
    "p2_a_only_rescue": {
        "p1": "original",
        "p2": "a",
        "rescue": True,
    },
    "p2_b_only": {"p1": "original", "p2": "b", "rescue": False},
    "p2_b_only_rescue": {
        "p1": "original",
        "p2": "b",
        "rescue": True,
    },
    "p2_b_top50_rescue": {
        "p1": "original",
        "p2": "b_top50",
        "rescue": True,
    },
    "p2_a_b_top50_rescue": {
        "p1": "original",
        "p2": "a_b_top50",
        "rescue": True,
    },
    "p1_code2_only": {
        "p1": "code2",
        "p2": "off",
        "rescue": False,
    },
    "p1_box_only": {
        "p1": "box",
        "p2": "off",
        "rescue": False,
    },
    "p1_window_ge2": {
        "p1": "window_ge2",
        "p2": "off",
        "rescue": False,
    },
    "p1_window_ge3": {
        "p1": "window_ge3",
        "p2": "off",
        "rescue": False,
    },
    "p1_window_ge4": {
        "p1": "window_ge4",
        "p2": "off",
        "rescue": False,
    },
    "p1_box_window_ge2": {
        "p1": "box_window_ge2",
        "p2": "off",
        "rescue": False,
    },
    "p1_code2_window_ge2": {
        "p1": "code2_window_ge2",
        "p2": "off",
        "rescue": False,
    },
    "p1_code2_window_ge3": {
        "p1": "code2_window_ge3",
        "p2": "off",
        "rescue": False,
    },
    "p1_code2_window_ge4": {
        "p1": "code2_window_ge4",
        "p2": "off",
        "rescue": False,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--full-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--p1-decisions", type=Path, required=True)
    parser.add_argument("--p2-actions", type=Path, required=True)
    parser.add_argument("--original-final-root", type=Path, required=True)
    parser.add_argument("--rescue-swinb-full-dir", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=sorted(VARIANTS),
        default=list(VARIANTS),
    )
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def _raw_codes_by_task(
    path: Path, tasks: list[dict]
) -> dict[int, np.ndarray]:
    dec = np.load(path, allow_pickle=True)
    expected = [
        [str(task["video"]), str(task["exp_id"])] for task in tasks
    ]
    if dec["keys"].tolist() != expected:
        raise ValueError("P1 decision task order mismatch")
    result = {
        task_idx: np.full(int(task["frames"]), -1, dtype=np.int16)
        for task_idx, task in enumerate(tasks)
    }
    for (task_idx, block, count), values in zip(
        dec["meta"], dec["raw"]
    ):
        task_idx = int(task_idx)
        start = int(block) * 8
        count = int(count)
        result[task_idx][start : start + count] = values[
            :count
        ].astype(np.int16)
    for task_idx, values in result.items():
        if (values < 0).any():
            raise ValueError(("unfilled P1 raw code", task_idx))
    return result


def _decode_task_branches(
    rle, n_frames: int, shape: tuple[int, int]
) -> np.ndarray:
    codes = np.asarray(rle).reshape(-1)
    if len(codes) != n_frames * 4:
        raise ValueError(
            ("expected four branches per frame", len(codes), n_frames)
        )
    decoded = coco_mask.decode(
        [
            {"size": list(shape), "counts": bytes(code)}
            for code in codes
        ]
    )
    if decoded.ndim == 2:
        decoded = decoded[..., None]
    if decoded.shape[-1] == len(codes):
        decoded = decoded.transpose(2, 0, 1)
    return decoded.reshape(n_frames, 4, *shape).astype(bool)


def _selected_mask(raw: np.ndarray, code: int) -> np.ndarray:
    if code == 0:
        return raw[0]
    if 1 <= code <= 3:
        return raw[code]
    if code == 4:
        return raw[0] | raw[1]
    if code == 6:
        return raw.any(axis=0)
    raise ValueError(("unexpected raw P1 code", code))


def _b_top_mask(
    b_selected: np.ndarray, b_score: np.ndarray
) -> np.ndarray:
    selected = np.flatnonzero(b_selected)
    if len(selected) == 0:
        return np.zeros_like(b_selected, dtype=bool)
    keep_count = int(np.ceil(0.5 * len(selected)))
    order = selected[np.argsort(-b_score[selected], kind="stable")]
    output = np.zeros_like(b_selected, dtype=bool)
    output[order[:keep_count]] = True
    return output


def _p2_mask(
    mode: str,
    original: np.ndarray,
    a_selected: np.ndarray,
    b_selected: np.ndarray,
    b_top: np.ndarray,
) -> np.ndarray:
    if mode == "off":
        return np.zeros_like(original, dtype=bool)
    if mode == "full":
        return original > 0
    if mode == "a":
        return a_selected
    if mode == "b":
        return b_selected
    if mode == "b_top50":
        return b_top
    if mode == "a_b_top50":
        return a_selected | b_top
    raise ValueError(mode)


def _apply_p1_policy(raw: np.ndarray, mode: str) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.int16)
    if mode == "original":
        return raw.copy()
    if mode == "base":
        return np.zeros_like(raw)
    if mode == "code2":
        return filter_raw_actions(raw)
    if mode == "box":
        return np.where(np.isin(raw, [2, 3]), raw, 0).astype(
            np.int16
        )
    if mode.startswith("window_ge"):
        threshold = int(mode.removeprefix("window_ge"))
        output = raw.copy()
        for start in range(0, len(raw), 8):
            stop = min(start + 8, len(raw))
            if int((raw[start:stop] > 0).sum()) < threshold:
                output[start:stop] = 0
        return output
    if mode == "box_window_ge2":
        output = _apply_p1_policy(raw, "box")
        for start in range(0, len(raw), 8):
            stop = min(start + 8, len(raw))
            if int((raw[start:stop] > 0).sum()) < 2:
                output[start:stop] = 0
        return output
    if mode.startswith("code2_window_ge"):
        threshold = int(mode.removeprefix("code2_window_ge"))
        output = _apply_p1_policy(raw, "code2")
        for start in range(0, len(output), 8):
            stop = min(start + 8, len(output))
            if int((output[start:stop] > 0).sum()) < threshold:
                output[start:stop] = 0
        return output
    raise ValueError(mode)


def _link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size == source.stat().st_size:
            return
        destination.unlink()
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


def _ensure_pool_image(
    pool_path: Path,
    mask: np.ndarray,
    temporary_root: Path,
) -> Path:
    if pool_path.exists():
        return pool_path
    pool_path.parent.mkdir(parents=True, exist_ok=True)
    temp = temporary_root / (
        f"{hashlib.sha1(str(pool_path).encode()).hexdigest()}.tmp.png"
    )
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(temp)
    temp.replace(pool_path)
    return pool_path


def main() -> None:
    args = parse_args()
    add_frozen_paths()
    from rescue.zero_empty_rescue_v1 import rescue_empty_frame

    tasks = json.loads(args.tasks.read_text())
    raw_codes = _raw_codes_by_task(args.p1_decisions, tasks)
    p2 = np.load(args.p2_actions, allow_pickle=True)
    p2_task = p2["task_id"].astype(np.int64)
    p2_pos = p2["frame_pos"].astype(np.int64)
    original_actions = p2["p2_action"].astype(np.int8)
    a_selected = p2["a_selected"].astype(bool)
    b_selected = p2["b_selected"].astype(bool)
    b_score = p2["p2_b_score"].astype(np.float32)
    b_top = _b_top_mask(b_selected, b_score)

    lengths = [int(task["frames"]) for task in tasks]
    offsets = np.r_[0, np.cumsum(lengths)]
    if len(p2_task) != int(offsets[-1]):
        raise ValueError(("P2 frame count mismatch", len(p2_task)))
    expected_task = np.concatenate(
        [
            np.full(count, index, dtype=np.int64)
            for index, count in enumerate(lengths)
        ]
    )
    expected_pos = np.concatenate(
        [np.arange(count, dtype=np.int64) for count in lengths]
    )
    if not (
        np.array_equal(p2_task, expected_task)
        and np.array_equal(p2_pos, expected_pos)
    ):
        raise ValueError("P2 row ordering mismatch")
    meta = json.loads(
        (args.data_root / "meta_expressions.json").read_text()
    )["videos"]

    variant_masks = {
        name: _p2_mask(
            VARIANTS[name]["p2"],
            original_actions,
            a_selected,
            b_selected,
            b_top,
        )
        for name in args.variants
    }
    args.out_root.mkdir(parents=True, exist_ok=True)
    pool_root = args.out_root / "_mask_pool"
    temp_root = args.out_root / "_tmp"
    temp_root.mkdir(exist_ok=True)

    route_counts = {name: Counter() for name in args.variants}
    action_counts = {name: Counter() for name in args.variants}
    started = time.monotonic()
    for task_idx, task in enumerate(tasks):
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        frames = list(meta[video]["frames"])
        n_frames = int(task["frames"])
        if len(frames) != n_frames:
            raise ValueError(("task frame mismatch", task_idx))
        lo, hi = int(offsets[task_idx]), int(offsets[task_idx + 1])
        full_path = args.full_dir / f"{video}_{exp_id}.npz"
        with np.load(full_path, allow_pickle=True) as archive:
            full_rle = archive["rle"]
            native_shape = tuple(
                int(value) for value in archive["shape"].tolist()
            )
        swinb_path = (
            args.rescue_swinb_full_dir / f"{video}_{exp_id}.npz"
        )
        with np.load(swinb_path, allow_pickle=True) as archive:
            swinb_rle = archive["rle"]
            swinb_shape = tuple(
                int(value) for value in archive["shape"].tolist()
            )
        if swinb_shape != native_shape:
            raise ValueError(("Swin-B shape mismatch", task_idx))
        p1_codes = {
            mode: _apply_p1_policy(raw_codes[task_idx], mode)
            for mode in {
                str(VARIANTS[variant]["p1"])
                for variant in args.variants
            }
        }

        decoded_original = _decode_task_branches(
            full_rle, n_frames, native_shape
        )
        decoded_swinb = _decode_task_branches(
            swinb_rle, n_frames, native_shape
        )
        original_final_dir = (
            args.original_final_root / video / exp_id
        )
        for pos, frame_name in enumerate(frames):
            row = lo + pos
            filename = f"{frame_name}.png"
            for variant in args.variants:
                spec = VARIANTS[variant]
                p1_code = int(p1_codes[str(spec["p1"])][pos])
                p1_mask = _selected_mask(
                    decoded_original[pos], p1_code
                )
                p2_active = bool(variant_masks[variant][row])
                if p2_active:
                    source = original_final_dir / filename
                    if not source.is_file():
                        raise FileNotFoundError(source)
                    cache_key = (
                        f"p2/{video}/{exp_id}/{frame_name}.png"
                    )
                    route = "p2"
                else:
                    final_mask = p1_mask
                    route = "p1"
                    if spec["rescue"] and not final_mask.any():
                        final_mask, decision = rescue_empty_frame(
                            final_mask,
                            decoded_original[pos],
                            decoded_swinb[pos],
                        )
                        if decision["rescued"]:
                            route = (
                                "p3_rescue_box_pair"
                                if decision["layer"]
                                == "cross_model_box_pair"
                                else "p3_rescue_fresh"
                            )
                        else:
                            route = "p1_empty_not_rescued"
                    cache_key = (
                        f"{variant}/{video}/{exp_id}/{frame_name}.png"
                    )
                    pool_piece = (
                        "base" if spec["p1"] == "base" else "p1"
                    )
                    rescue_piece = (
                        "rescue" if route.startswith("p3_") else "none"
                    )
                    # All variants share only masks with identical content.
                    mask_digest = hashlib.sha1(
                        np.packbits(final_mask).tobytes()
                    ).hexdigest()[:16]
                    cache_key = (
                        f"derived/{pool_piece}/{rescue_piece}/"
                        f"{mask_digest}.png"
                    )
                    cache_key = cache_key.replace("//", "/")
                    source = _ensure_pool_image(
                        pool_root / cache_key, final_mask, temp_root
                    )
                destination = (
                    args.out_root / variant / "pngs" / video / exp_id
                    / filename
                )
                _link_or_copy(source, destination)
                route_counts[variant][route] += 1
                action_counts[variant][
                    "p2_active" if p2_active else "p2_inactive"
                ] += 1

        if (task_idx + 1) % 10 == 0 or task_idx + 1 == len(tasks):
            print(
                json.dumps(
                    {
                        "tasks": task_idx + 1,
                        "total_tasks": len(tasks),
                        "elapsed_seconds": round(
                            time.monotonic() - started, 1
                        ),
                    }
                ),
                flush=True,
            )

    manifest = {
        "variants": {
            name: {
                "spec": VARIANTS[name],
                "routes": dict(sorted(route_counts[name].items())),
                "action_counts": dict(
                    sorted(action_counts[name].items())
                ),
                "png_root": str(args.out_root / name / "pngs"),
            }
            for name in args.variants
        },
        "original_p2_actions": int((original_actions > 0).sum()),
        "a_selected": int(a_selected.sum()),
        "b_selected": int(b_selected.sum()),
        "b_top50": int(b_top.sum()),
        "cpu_only": True,
        "model_rerun": False,
    }
    manifest_path = args.out_root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
