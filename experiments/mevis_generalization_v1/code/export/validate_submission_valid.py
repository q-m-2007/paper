#!/usr/bin/env python3
"""Validate PNG directory or zip against official MeViS valid metadata."""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image


def _validate_image_bytes(
    data: bytes,
    expected_size: tuple[int, int],
) -> None:
    from io import BytesIO

    with Image.open(BytesIO(data)) as image:
        if image.mode != "L":
            raise ValueError(("expected grayscale", image.mode))
        if image.size != expected_size:
            raise ValueError(
                ("size mismatch", image.size, expected_size)
            )
        values = np.unique(np.asarray(image))
        if not set(values.tolist()).issubset({0, 255}):
            raise ValueError(("non-binary values", values))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--png-root", type=Path, default=None)
    parser.add_argument("--zip", dest="zip_path", type=Path, default=None)
    parser.add_argument("--sample-every", type=int, default=1)
    args = parser.parse_args()
    if (args.png_root is None) == (args.zip_path is None):
        raise ValueError("provide exactly one of --png-root or --zip")
    meta = json.loads(
        (args.data_root / "meta_expressions.json").read_text()
    )["videos"]
    frame_sizes = {}
    for video, value in meta.items():
        first = value["frames"][0]
        with Image.open(
            args.data_root
            / "JPEGImages"
            / video
            / f"{first}.jpg"
        ) as image:
            video_size = image.size
        frame_sizes[video] = {
            frame: video_size for frame in value["frames"]
        }

    expected_files = []
    for video in sorted(meta):
        for exp_id in sorted(
            meta[video]["expressions"], key=int
        ):
            for frame in meta[video]["frames"]:
                expected_files.append(
                    (
                        video,
                        str(exp_id),
                        frame,
                        frame_sizes[video][frame],
                    )
                )
    unexpected = []
    checked = 0
    if args.zip_path is not None:
        with zipfile.ZipFile(args.zip_path) as archive:
            names = set(archive.namelist())
            for index, (video, exp_id, frame, size) in enumerate(
                expected_files
            ):
                name = f"{video}/{exp_id}/{frame}.png"
                if name not in names:
                    raise FileNotFoundError(name)
                if index % args.sample_every == 0:
                    _validate_image_bytes(
                        archive.read(name), size
                    )
                    checked += 1
            allowed = set()
            for video in meta:
                allowed.add(f"{video}/")
                for exp_id in meta[video]["expressions"]:
                    allowed.add(f"{video}/{exp_id}/")
            allowed.update(
                f"{video}/{exp_id}/{frame}.png"
                for video in meta
                for exp_id in meta[video]["expressions"]
                for frame in meta[video]["frames"]
            )
            unexpected = sorted(names - allowed)
    else:
        names = set()
        for root, _dirs, files in __import__("os").walk(
            args.png_root
        ):
            for filename in files:
                path = Path(root) / filename
                rel = str(path.relative_to(args.png_root))
                if rel.split("/", 1)[0] == "_done":
                    continue
                names.add(rel)
        for index, (video, exp_id, frame, size) in enumerate(
            expected_files
        ):
            rel = f"{video}/{exp_id}/{frame}.png"
            if rel not in names:
                raise FileNotFoundError(rel)
            if index % args.sample_every == 0:
                _validate_image_bytes(
                    (args.png_root / rel).read_bytes(), size
                )
                checked += 1
        allowed = {
            f"{video}/{exp_id}/{frame}.png"
            for video in meta
            for exp_id in meta[video]["expressions"]
            for frame in meta[video]["frames"]
        }
        unexpected = sorted(names - allowed)

    if unexpected:
        raise ValueError(
            ("unexpected entries", len(unexpected), unexpected[:10])
        )
    print(
        json.dumps(
            {
                "videos": len(meta),
                "expressions": sum(
                    len(v["expressions"]) for v in meta.values()
                ),
                "files": len(expected_files),
                "checked_images": checked,
                "valid": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
