#!/usr/bin/env python3
"""Build MeViS-shaped train-only views for Ref-DAVIS17 and YouTube-VOS."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path


DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
REPORTS = DOC_ROOT / "reports"
MANIFESTS = {
    "davis": REPORTS / "p1_generalization_v2/data/ref_davis17_manifest.json",
    "ytvos": REPORTS / "p1_generalization_v2/data/youtube_vos_manifest.json",
}
METAS = {
    "davis": DOC_ROOT / "data/ref-davis/meta_expressions/train/meta_expressions.json",
    "ytvos": DOC_ROOT / "data/youtube-vos-2019/train/meta.json",
}
IMAGE_ROOTS = {
    "davis": DOC_ROOT / "data/ref-davis/train/JPEGImages",
    "ytvos": DOC_ROOT / "data/youtube-vos-2019/train/JPEGImages",
}
ANNO_ROOTS = {
    "davis": DOC_ROOT / "data/ref-davis/train/Annotations",
    "ytvos": DOC_ROOT / "data/youtube-vos-2019/train/Annotations",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_id(value: str) -> str:
    value = str(value).replace(" ", "_").replace("/", "_")
    return "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in value)


def _make_task(video: str, exp_id: str, expression: str) -> dict:
    app_root = str(DOC_ROOT)
    if app_root not in sys.path:
        sys.path.insert(0, app_root)
    frozen_root = str(REPORTS / "p1_k8_joint_v1")
    if frozen_root not in sys.path:
        sys.path.insert(0, frozen_root)
    from freeze_p1_joint import make_task

    task = dict(make_task(video, exp_id, expression))
    if not task.get("target_prompt"):
        task.update(
            target_prompt=expression,
            target_source="full_expression",
            parser_ok=False,
        )
    return task


def _video_splits(manifest: dict) -> dict[str, tuple[str, int]]:
    out = {}
    for item in manifest["items"]:
        video = str(item["video"])
        current = (str(item["split"]), int(item.get("fold", -1)))
        if video in out and out[video] != current:
            raise RuntimeError(("inconsistent video split", video, out[video], current))
        out[video] = current
    return out


def _davis_payload(manifest: dict) -> tuple[dict, dict]:
    meta = json.loads(METAS["davis"].read_text())["videos"]
    splits = _video_splits(manifest)
    raw_expressions: dict[str, dict[str, str]] = defaultdict(dict)
    target_ids: dict[tuple[str, str], list[str]] = {}
    captions: dict[tuple[str, str], dict] = {}

    for item in manifest["items"]:
        video = str(item["video"])
        candidate_list = list(item["candidates"])
        for caption in item["captions"]:
            candidate = candidate_list[int(caption["positive_candidate"])]
            obj_id = str(candidate["id"])
            source_caption = str(caption["caption_id"])
            exp_id = _safe_id(source_caption.split(":", 1)[-1])
            key = (video, exp_id)
            text = str(caption["text"]).strip()
            if key in raw_expressions[video] and raw_expressions[video][exp_id] != text:
                raise RuntimeError(("caption collision", key))
            raw_expressions[video][exp_id] = text
            target_ids[key] = [obj_id]
            captions[key] = {
                "source_caption_id": source_caption,
                "mask_value": int(candidate["mask_value"]),
            }

    return {
        "meta": meta,
        "splits": splits,
        "raw_expressions": raw_expressions,
        "target_ids": target_ids,
        "captions": captions,
    }


def _ytvos_payload(manifest: dict) -> tuple[dict, dict]:
    meta = json.loads(METAS["ytvos"].read_text())["videos"]
    normalized_meta = {}
    for video, info in meta.items():
        frames = sorted(
            {
                str(frame)
                for obj in info.get("objects", {}).values()
                for frame in obj.get("frames", [])
            }
        )
        normalized_meta[video] = {
            "frames": frames,
            "objects": info.get("objects", {}),
        }
    splits = _video_splits(manifest)
    raw_expressions: dict[str, dict[str, str]] = defaultdict(dict)
    target_ids: dict[tuple[str, str], list[str]] = {}
    captions: dict[tuple[str, str], dict] = {}

    for item in manifest["items"]:
        video = str(item["video"])
        candidate_list = list(item["candidates"])
        for caption in item["captions"]:
            candidate = candidate_list[int(caption["positive_candidate"])]
            obj_id = str(candidate["id"])
            category = str(candidate.get("category", "")).strip()
            exp_id = _safe_id(f"cat_{category}")
            key = (video, exp_id)
            text = str(caption["text"]).strip()
            if key in raw_expressions[video] and raw_expressions[video][exp_id] != text:
                raise RuntimeError(("caption collision", key))
            raw_expressions[video][exp_id] = text
            target_ids[key] = [obj_id]
            captions[key] = {
                "source_caption_id": str(caption["caption_id"]),
                "mask_value": int(candidate["mask_value"]),
                "category": category,
            }

    return {
        "meta": normalized_meta,
        "splits": splits,
        "raw_expressions": raw_expressions,
        "target_ids": target_ids,
        "captions": captions,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=("davis", "ytvos", "both"), default="both"
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=REPORTS / "p1_candidate_selector_v1/external_train_views_v1",
    )
    args = parser.parse_args()
    names = ("davis", "ytvos") if args.dataset == "both" else (args.dataset,)

    for name in names:
        manifest_path = MANIFESTS[name]
        manifest = json.loads(manifest_path.read_text())
        payload = (
            _davis_payload(manifest)
            if name == "davis"
            else _ytvos_payload(manifest)
        )
        source_meta = payload["meta"]
        splits = payload["splits"]
        expressions = payload["raw_expressions"]
        target_ids = payload["target_ids"]
        captions = payload["captions"]
        view = args.out_root / f"{name}_train_view"
        view.mkdir(parents=True, exist_ok=True)

        images_link = view / "JPEGImages"
        target_images = IMAGE_ROOTS[name].resolve()
        if images_link.is_symlink():
            if images_link.resolve() != target_images:
                raise RuntimeError(("image symlink mismatch", images_link))
        elif images_link.exists():
            raise RuntimeError(("image path exists", images_link))
        else:
            images_link.symlink_to(target_images, target_is_directory=True)

        view_meta = {"videos": {}}
        tasks = []
        for video in sorted(expressions):
            if video not in source_meta or video not in splits:
                raise RuntimeError(("missing source video", video))
            frames = list(source_meta[video]["frames"])
            if not frames:
                continue
            exp_rows = {}
            for exp_id, text in sorted(expressions[video].items()):
                key = (video, exp_id)
                annos = target_ids[key]
                if not annos:
                    continue
                exp_rows[exp_id] = {
                    "exp": text,
                    "raw": text,
                    "anno_id": annos,
                    "source_caption_id": captions[key][
                        "source_caption_id"
                    ],
                }
                task = _make_task(video, exp_id, text)
                split, fold = splits[video]
                task.update(
                    dataset=name,
                    frames=len(frames),
                    anno_id=annos,
                    split=split,
                    fold=int(fold),
                    source_caption_id=captions[key]["source_caption_id"],
                    mask_value=int(captions[key]["mask_value"]),
                    task_id=f"{name}_{video}_{exp_id}",
                )
                tasks.append(task)
            if exp_rows:
                view_meta["videos"][video] = {
                    "frames": frames,
                    "expressions": exp_rows,
                }

        if not view_meta["videos"] or not tasks:
            raise RuntimeError(("empty external view", name))
        meta_out = view / "meta_expressions.json"
        meta_out.write_text(
            json.dumps(view_meta, ensure_ascii=False, separators=(",", ":"))
        )
        tasks_path = view / "tasks.json"
        tasks_path.write_text(
            json.dumps(tasks, indent=2, ensure_ascii=False) + "\n"
        )
        split_tasks = Counter(str(task["split"]) for task in tasks)
        split_videos = defaultdict(set)
        for task in tasks:
            split_videos[str(task["split"])].add(str(task["video"]))
        parser_ok = sum(
            bool(task.get("parser_ok"))
            and task.get("target_source") == "parsed_target"
            for task in tasks
        )
        summary = {
            "dataset": name,
            "view": str(view),
            "source_manifest": str(manifest_path),
            "source_manifest_sha256": _sha256(manifest_path),
            "source_meta": str(METAS[name]),
            "source_meta_sha256": _sha256(METAS[name]),
            "images": str(IMAGE_ROOTS[name]),
            "annotations": str(ANNO_ROOTS[name]),
            "videos": len(view_meta["videos"]),
            "tasks": len(tasks),
            "task_frames": int(sum(int(task["frames"]) for task in tasks)),
            "split_tasks": dict(split_tasks),
            "split_videos": {
                split: len(videos) for split, videos in split_videos.items()
            },
            "trusted_target_prompts": int(parser_ok),
            "parser_ok_rate": float(parser_ok / max(len(tasks), 1)),
            "gt_read_for_labels": False,
        }
        (view / "manifest.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
