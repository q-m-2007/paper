#!/usr/bin/env python3
"""Rewrite frozen-gated native P2 PNGs into the adopted-P1 official zip."""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-zip", type=Path, required=True)
    parser.add_argument("--png-dir", type=Path, required=True)
    parser.add_argument("--out-zip", type=Path, required=True)
    args = parser.parse_args()
    replacements = {
        str(path.relative_to(args.png_dir)): path.read_bytes()
        for path in sorted(args.png_dir.rglob("*.png"))
        if path.is_file()
    }
    if not replacements:
        raise RuntimeError("no replacement PNGs")
    args.out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_zip.with_suffix(".zip.tmp")
    entries = 0
    files = 0
    replaced = 0
    seen = set()
    with zipfile.ZipFile(args.base_zip, "r") as source:
        with zipfile.ZipFile(
            tmp,
            "w",
            compression=zipfile.ZIP_STORED,
            allowZip64=True,
        ) as target:
            for info in source.infolist():
                entries += 1
                if info.is_dir():
                    target.writestr(info, b"")
                    continue
                files += 1
                data = replacements.get(info.filename)
                if data is None:
                    target.writestr(info, source.read(info))
                else:
                    target.writestr(info, data)
                    replaced += 1
                    seen.add(info.filename)
    missing = sorted(set(replacements) - seen)
    if missing:
        raise RuntimeError(
            ("replacement PNG absent from base zip", len(missing), missing[:5])
        )
    tmp.replace(args.out_zip)
    report = {
        "base_zip": str(args.base_zip),
        "out_zip": str(args.out_zip),
        "entries": entries,
        "files": files,
        "directories": entries - files,
        "replacement_pngs": len(replacements),
        "rewritten_frames": replaced,
        "bytes": args.out_zip.stat().st_size,
        "sha256": _sha256(args.out_zip),
    }
    args.out_zip.with_suffix(".json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
