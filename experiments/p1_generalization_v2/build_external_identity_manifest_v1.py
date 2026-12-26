#!/usr/bin/env python3
"""Build video-isolated identity manifests for Ref-DAVIS17 and YouTube-VOS train."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def _frame_names(path: Path) -> list[str]:
    return sorted(x.stem for x in path.glob("*.jpg"))


def _top_windows(
    frames: list[str],
    object_frames: dict[str, set[str]],
    window: int = 8,
    limit: int = 1,
) -> list[tuple[list[str], list[str], int, int]]:
    """Return non-overlapping high-coverage contiguous windows."""
    if len(frames) < window:
        return []
    ranked = []
    for start in range(0, len(frames) - window + 1):
        names = frames[start : start + window]
        present = {
            key: sum(name in v for name in names)
            for key, v in object_frames.items()
        }
        active = [key for key, count in present.items() if count >= 4]
        if len(active) < 2:
            continue
        score = sum(present[key] for key in active)
        ranked.append((-score, start, names, sorted(active), score))
    ranked.sort()
    selected = []
    used_starts = []
    for _, start, names, active, score in ranked:
        if any(abs(start - old) < window // 2 for old in used_starts):
            continue
        used_starts.append(start)
        selected.append((names, active, score, start))
        if len(selected) >= limit:
            break
    return selected


def build_ref_davis(root: Path, seed: int, windows_per_video: int) -> dict:
    data_root = root / "data/ref-davis/train"
    meta_path = root / "data/ref-davis/meta_expressions/train/meta_expressions.json"
    meta = json.loads(meta_path.read_text())["videos"]
    eligible = []
    for video, info in sorted(meta.items()):
        expressions = defaultdict(list)
        for exp_id, rec in sorted(info["expressions"].items()):
            obj_id = str(rec["obj_id"])
            text = str(rec.get("exp", "")).strip()
            if text and text not in [x[1] for x in expressions[obj_id]]:
                expressions[obj_id].append((str(exp_id), text))
        if len(expressions) < 2:
            continue
        frames = list(info["frames"])
        ann_dir = data_root / "Annotations" / video
        object_frames = defaultdict(set)
        for frame in frames:
            path = ann_dir / f"{frame}.png"
            if not path.exists():
                continue
            arr = np.asarray(Image.open(path))
            for value in np.unique(arr):
                if int(value) > 0:
                    object_frames[str(int(value))].add(frame)
        eligible.append(
            {
                "video": video,
                "frames": frames,
                "expressions": dict(expressions),
                "object_frames": dict(object_frames),
            }
        )
    rng = np.random.default_rng(seed)
    rng.shuffle(eligible)
    n_train = min(24, max(0, len(eligible) - 16))
    n_val = min(8, len(eligible) - n_train)
    splits = (
        ["train"] * n_train
        + ["inner_val"] * n_val
        + ["outer"] * (len(eligible) - n_train - n_val)
    )
    items = []
    split_counts = {"train": 0, "inner_val": 0, "outer": 0}
    fold_counts = [0] * 5
    for video_index, (info, split) in enumerate(zip(eligible, splits)):
        frame_set = set(info["frames"])
        object_frames = {
            key: set(v) & frame_set for key, v in info["object_frames"].items()
            if key in info["expressions"]
        }
        object_frames = {k: v for k, v in object_frames.items() if len(v) >= 2}
        if len(object_frames) < 2:
            continue
        frames = sorted({name for values in object_frames.values() for name in values})
        selected = []
        top_windows = _top_windows(
            frames, object_frames, 8, limit=windows_per_video
        )
        for offset, (names, active, score, _) in enumerate(top_windows):
            selected.append(names)
            captions = []
            candidates = []
            for key in active[:3]:
                if key not in object_frames:
                    continue
                candidate_index = len(candidates)
                captions_for_object = info["expressions"].get(key, [])[:2]
                if not captions_for_object:
                    continue
                candidates.append(
                    {
                        "id": key,
                        "mask_value": int(key),
                        "caption_sources": [exp_id for exp_id, _ in captions_for_object],
                    }
                )
                for exp_id, text in captions_for_object:
                    captions.append(
                        {
                            "caption_id": f"{info['video']}:{exp_id}",
                            "text": text,
                            "positive_candidate": candidate_index,
                        }
                    )
            if len(candidates) < 2 or len(captions) < 2:
                selected.pop()
                continue
            items.append(
                {
                    "domain": "ref_davis17_train",
                    "video": info["video"],
                    "split": split,
                    "fold": int(video_index % 5) if split == "train" else -1,
                    "window_index": offset,
                    "window_frames": names,
                    "image_dir": str(data_root / "JPEGImages" / info["video"]),
                    "anno_dir": str(data_root / "Annotations" / info["video"]),
                    "mask_source": "png_object_id",
                    "candidates": candidates,
                    "captions": captions,
                    "co_visible_mass": int(score),
                }
            )
            split_counts[split] += 1
            if split == "train":
                fold_counts[video_index % 5] += 1
    return {
        "version": "p1_generalization_v2_ref_davis_manifest",
        "source": str(meta_path),
        "seed": int(seed),
        "videos_total": len(meta),
        "videos_multi_instance": len(eligible),
        "split_counts": split_counts,
        "fold_counts": fold_counts,
        "items": items,
    }


def build_youtube(root: Path, seed: int, max_videos: int) -> dict:
    data_root = root / "data/youtube-vos-2019/train"
    meta_path = data_root / "meta.json"
    meta = json.loads(meta_path.read_text())["videos"]
    eligible = []
    for video, info in sorted(meta.items()):
        objects = info.get("objects", {})
        if len(objects) < 2:
            continue
        options = []
        for key, rec in objects.items():
            category = str(rec.get("category", "")).strip()
            frames = set(map(str, rec.get("frames", [])))
            if category and len(frames) >= 2:
                options.append((category, str(key), frames))
        if len(options) < 2:
            continue
        eligible.append((video, options))
    rng = np.random.default_rng(seed + 17)
    rng.shuffle(eligible)
    selected_items = []
    for video, options in eligible:
        union_frames = sorted(set().union(*(x[2] for x in options)))
        best = None
        for start in range(0, len(union_frames) - 7):
            names = union_frames[start : start + 8]
            active_by_category = {}
            for category, key, frames in options:
                count = sum(name in frames for name in names)
                if count >= 4:
                    previous = active_by_category.get(category)
                    if previous is None or count > previous[0]:
                        active_by_category[category] = (count, key, frames)
            if len(active_by_category) < 2:
                continue
            score = sum(v[0] for v in active_by_category.values())
            key = (-len(active_by_category), -score, start)
            if best is None or key < best[0]:
                best = (key, names, active_by_category, score)
        if best is None:
            continue
        _, names, active_by_category, score = best
        chosen = []
        for category, (count, key, frames) in sorted(
            active_by_category.items(), key=lambda item: (-item[1][0], item[0])
        )[:3]:
            chosen.append((category, key, frames))
        if len(chosen) < 2:
            continue
        candidates = [
            {"id": key, "mask_value": int(key), "category": category}
            for category, key, _ in chosen
        ]
        captions = [
            {
                "caption_id": f"{video}:cat:{category}",
                "text": "the " + category.replace("_", " "),
                "positive_candidate": candidate_index,
            }
            for candidate_index, (category, _, _) in enumerate(chosen)
        ]
        selected_items.append(
            {
                "domain": "youtube_vos_train",
                "video": video,
                "window_index": 0,
                "window_frames": names,
                "image_dir": str(data_root / "JPEGImages" / video),
                "anno_dir": str(data_root / "Annotations" / video),
                "mask_source": "png_object_id",
                "candidates": candidates,
                "captions": captions,
                "co_visible_mass": int(score),
            }
        )
        if len(selected_items) >= max_videos:
            break
    if len(selected_items) < 300:
        raise RuntimeError(
            f"insufficient YouTube multi-category videos: {len(selected_items)}"
        )
    n_train = min(300, len(selected_items) - 100)
    n_val = min(50, len(selected_items) - n_train - 50)
    splits = (
        ["train"] * n_train
        + ["inner_val"] * n_val
        + ["outer"] * (len(selected_items) - n_train - n_val)
    )
    split_counts = {"train": 0, "inner_val": 0, "outer": 0}
    fold_counts = [0] * 5
    for video_index, (item, split) in enumerate(zip(selected_items, splits)):
        item["split"] = split
        item["fold"] = int(video_index % 5) if split == "train" else -1
        split_counts[split] += 1
        if split == "train":
            fold_counts[video_index % 5] += 1
    return {
        "version": "p1_generalization_v2_youtube_manifest",
        "source": str(meta_path),
        "seed": int(seed + 17),
        "videos_total": len(meta),
        "videos_selected": len(selected_items),
        "split_counts": split_counts,
        "fold_counts": fold_counts,
        "items": selected_items,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/mnt/data0/qiaomai/Documents"))
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/mnt/data0/qiaomai/Documents/reports/p1_generalization_v2/data"),
    )
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--max-youtube", type=int, default=400)
    parser.add_argument("--ref-davis-windows", type=int, default=2)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, manifest in (
        ("ref_davis17", build_ref_davis(args.root, args.seed, args.ref_davis_windows)),
        ("youtube_vos", build_youtube(args.root, args.seed, args.max_youtube)),
    ):
        path = args.out_dir / f"{name}_manifest.json"
        path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        summary = {k: v for k, v in manifest.items() if k != "items"}
        summary["items"] = len(manifest["items"])
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
