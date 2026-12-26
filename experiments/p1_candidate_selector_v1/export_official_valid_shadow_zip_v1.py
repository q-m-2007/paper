#!/usr/bin/env python3
"""Rewrite changed official-valid P1 frames and package a Codabench zip."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as coco


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _selected(branches: np.ndarray, code: int) -> np.ndarray:
    if code == 0:
        return branches[0]
    if 1 <= code <= 3:
        return branches[code]
    if code == 4:
        return branches[0] | branches[1]
    if code == 6:
        return branches.any(axis=0)
    raise ValueError(("invalid action", code))


def _mask_bytes(mask: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(
        buffer, format="PNG"
    )
    return buffer.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--actions-dir", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--full-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--base-zip", type=Path, required=True)
    parser.add_argument("--out-zip", type=Path, required=True)
    args = parser.parse_args()
    tasks = json.loads(args.tasks.read_text())
    meta = json.loads(
        (args.data_root / "meta_expressions.json").read_text()
    )["videos"]
    actions = np.load(args.actions_dir / "actions_shadow.npz")
    changed_task = actions["changed_task"].astype(np.int64)
    changed_pos = actions["changed_pos"].astype(np.int64)
    changed_raw = actions["changed_raw"].astype(np.int64)

    by_task: dict[int, dict[int, int]] = defaultdict(dict)
    for task, pos, code in zip(
        changed_task.tolist(),
        changed_pos.tolist(),
        changed_raw.tolist(),
    ):
        by_task[int(task)][int(pos)] = int(code)

    replacements: dict[str, bytes] = {}
    for task_index, positions in sorted(by_task.items()):
        task = tasks[task_index]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        frames = meta[video]["frames"]
        with np.load(
            args.full_dir / f"{video}_{exp_id}.npz",
            allow_pickle=True,
        ) as z:
            rle = z["rle"]
            shape = tuple(int(v) for v in z["shape"].tolist())
        rle_shape = [int(shape[0]), int(shape[1])]
        for pos, code in sorted(positions.items()):
            branches = np.stack(
                [
                    coco.decode(
                        {
                            "size": rle_shape,
                            "counts": bytes(rle[pos, branch]),
                        }
                    ).astype(bool)
                    for branch in range(4)
                ]
            )
            selected = _selected(branches, code)
            name = f"{video}/{exp_id}/{frames[pos]}.png"
            replacements[name] = _mask_bytes(selected)

    args.out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_zip.with_suffix(".zip.tmp")
    entries = 0
    files = 0
    rewritten = 0
    seen_replacements = set()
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
                if info.filename in replacements:
                    data = replacements[info.filename]
                    target.writestr(info, data)
                    rewritten += 1
                    seen_replacements.add(info.filename)
                else:
                    target.writestr(info, source.read(info))
    if seen_replacements != set(replacements):
        missing = sorted(set(replacements) - seen_replacements)
        raise RuntimeError(
            ("changed PNG absent from base zip", len(missing), missing[:5])
        )
    tmp.replace(args.out_zip)
    report = {
        "out": str(args.out_zip),
        "entries": entries,
        "files": files,
        "directories": entries - files,
        "rewritten_frames": rewritten,
        "bytes": args.out_zip.stat().st_size,
        "sha256": _sha256(args.out_zip),
    }
    args.out_zip.with_suffix(".json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
