#!/usr/bin/env python3
"""Package official valid PNG predictions into the Codabench zip layout."""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from common.provenance import sha256_file, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--png-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-zip", type=Path, required=True)
    args = parser.parse_args()

    meta = json.loads(
        (args.data_root / "meta_expressions.json").read_text()
    )["videos"]
    entries = 0
    files = 0
    args.out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_zip.with_suffix(".zip.tmp")
    with zipfile.ZipFile(
        tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True
    ) as archive:
        for video in sorted(meta):
            video_dir = args.png_root / video
            if not video_dir.is_dir():
                raise FileNotFoundError(video_dir)
            video_entry = zipfile.ZipInfo(f"{video}/")
            video_entry.external_attr = 0o40755 << 16
            archive.writestr(video_entry, b"")
            entries += 1
            for exp_id in sorted(
                meta[video]["expressions"], key=int
            ):
                exp_dir = video_dir / str(exp_id)
                if not exp_dir.is_dir():
                    raise FileNotFoundError(exp_dir)
                exp_entry = zipfile.ZipInfo(
                    f"{video}/{exp_id}/"
                )
                exp_entry.external_attr = 0o40755 << 16
                archive.writestr(exp_entry, b"")
                entries += 1
                frames = meta[video]["frames"]
                for frame in frames:
                    path = exp_dir / f"{frame}.png"
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    archive.write(
                        path, f"{video}/{exp_id}/{frame}.png"
                    )
                    entries += 1
                    files += 1
                if len(list(exp_dir.glob("*.png"))) != len(frames):
                    raise ValueError(
                        ("unexpected PNG count", video, exp_id)
                    )
    tmp.replace(args.out_zip)
    report = {
        "out": str(args.out_zip),
        "entries": entries,
        "files": files,
        "directories": entries - files,
        "bytes": args.out_zip.stat().st_size,
        "sha256": sha256_file(args.out_zip),
    }
    write_json(args.out_zip.with_suffix(".json"), report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

