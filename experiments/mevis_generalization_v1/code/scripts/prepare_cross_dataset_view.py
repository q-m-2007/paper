#!/usr/bin/env python3
"""Build a read-only MeViS-shaped view for Ref-DAVIS17 or Ref-YTVOS 1fps."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


SOURCES = {
    "davis": {
        "root": "data/ref-davis",
        "meta": "meta_expressions/valid/meta_expressions.json",
        "images": "valid/JPEGImages",
        "view": "data/MeViS_v1/cross_davis17_valid",
    },
    "ytvos": {
        "root": "data/ref-youtube-vos-1fps",
        "meta": "meta_expressions/valid/meta_expressions.json",
        "images": "valid/JPEGImages",
        "view": "data/MeViS_v1/cross_ytvos_1fps_valid",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(SOURCES), required=True)
    parser.add_argument(
        "--doc-root", type=Path, default=Path("/mnt/data0/qiaomai/Documents")
    )
    args = parser.parse_args()

    spec = SOURCES[args.dataset]
    source_root = args.doc_root / spec["root"]
    source_meta = source_root / spec["meta"]
    source_images = source_root / spec["images"]
    out = args.doc_root / spec["view"]
    if not source_meta.is_file():
        raise FileNotFoundError(source_meta)
    if not source_images.is_dir():
        raise FileNotFoundError(source_images)

    meta = json.loads(source_meta.read_text())
    videos = meta["videos"]
    out.mkdir(parents=True, exist_ok=True)
    image_root = out / "JPEGImages"
    image_root.mkdir(exist_ok=True)

    checked_frames = 0
    for video, payload in sorted(videos.items()):
        target = source_images / video
        if not target.is_dir():
            raise FileNotFoundError(target)
        link = image_root / video
        if link.is_symlink():
            if link.resolve() != target.resolve():
                raise RuntimeError(("view symlink mismatch", link, link.resolve(), target))
        elif link.exists():
            raise RuntimeError(("view path exists and is not a symlink", link))
        else:
            link.symlink_to(target.resolve(), target_is_directory=True)
        for frame in payload["frames"]:
            path = target / f"{frame}.jpg"
            if not path.is_file():
                raise FileNotFoundError(path)
            checked_frames += 1

    (out / "meta_expressions.json").write_text(
        json.dumps(meta, ensure_ascii=False, separators=(",", ":"))
    )
    manifest = {
        "dataset": args.dataset,
        "source_root": str(source_root),
        "source_meta": str(source_meta),
        "source_meta_sha256": sha256_file(source_meta),
        "view": str(out),
        "shaped_as": "MeViS-compatible read-only symlink view",
        "videos": len(videos),
        "expressions": sum(len(v["expressions"]) for v in videos.values()),
        "unique_frames": checked_frames,
        "expression_frames": sum(
            len(v["frames"]) * len(v["expressions"]) for v in videos.values()
        ),
        "gt_read": False,
    }
    (out / "cross_dataset_view_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
