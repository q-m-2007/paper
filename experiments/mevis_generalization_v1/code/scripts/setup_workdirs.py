#!/usr/bin/env python3
"""Create isolated work directories and frozen read-only symlinks."""
from __future__ import annotations

import argparse
from pathlib import Path

from common.paths import OFFICIAL_ROOT, P1_D16_ROOT
from common.provenance import write_json


def _symlink(target: Path, link: Path) -> None:
    target = target.resolve()
    if link.is_symlink():
        if link.resolve() != target:
            raise RuntimeError((link, link.resolve(), target))
        return
    if link.exists():
        raise RuntimeError(f"refusing to replace {link}")
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=OFFICIAL_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    shared = root / "shared/raw"
    for path in (
        shared / "full",
        shared / "boxes",
        root / "main/p1",
        root / "queryfree/p1",
        root / "main/p2",
        root / "queryfree/p2",
        root / "main/submission",
        root / "queryfree/submission",
        root / "logs",
    ):
        path.mkdir(parents=True, exist_ok=True)
    for version in ("main", "queryfree"):
        work = root / version / "p1"
        _symlink(shared / "full", work / "full")
        _symlink(shared / "boxes", work / "boxes")
        _symlink(P1_D16_ROOT / "weights.npz", work / "weights.npz")
        _symlink(P1_D16_ROOT / "models.joblib", work / "models.joblib")
    _symlink(
        root / "main/p1/edge.npz",
        root / "queryfree/p1/edge.npz",
    )
    manifest = {
        "root": str(root),
        "versions": ["main", "queryfree"],
        "shared_raw": str(shared),
        "frozen_p1_models": str(P1_D16_ROOT / "models.joblib"),
    }
    write_json(root / "workdir_manifest.json", manifest)
    print(manifest)


if __name__ == "__main__":
    main()
