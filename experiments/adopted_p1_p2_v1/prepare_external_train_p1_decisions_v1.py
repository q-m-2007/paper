#!/usr/bin/env python3
"""Prepare cached external train workdirs for frozen old-P1 decisions."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
REPORTS = DOC_ROOT / "reports"
VIEW_ROOT = REPORTS / "p1_candidate_selector_v1/external_train_views_v1"
POOL_ROOT = REPORTS / "p1_candidate_selector_v1/external_branch_pool_v1"
P1_D16_ROOT = REPORTS / "p1_d16_full793_v1"


def _replace_symlink(link: Path, target: Path) -> None:
    if link.is_symlink():
        if link.resolve() != target.resolve():
            raise RuntimeError(("symlink mismatch", link, link.resolve(), target))
        return
    if link.exists():
        raise RuntimeError(("path exists", link))
    link.symlink_to(target, target_is_directory=target.is_dir())


def _prepare_one(name: str, out_root: Path) -> dict:
    view = VIEW_ROOT / f"{name}_train_view"
    pool = POOL_ROOT / name
    work = out_root / name
    anchors = work / "anchors"
    vlm = work / "vlm"
    anchors.mkdir(parents=True, exist_ok=True)
    vlm.mkdir(parents=True, exist_ok=True)

    tasks_all = json.loads((view / "tasks.json").read_text())
    tasks = [
        task for task in tasks_all
        if str(task.get("split", "")) == "train"
    ]
    if not tasks:
        raise RuntimeError(("no train tasks", name))
    (work / "tasks.json").write_text(
        json.dumps(tasks, indent=2, ensure_ascii=False) + "\n"
    )
    _replace_symlink(work / "full", pool / "shared/full")
    _replace_symlink(work / "models.joblib", P1_D16_ROOT / "models.joblib")
    _replace_symlink(work / "weights.npz", P1_D16_ROOT / "weights.npz")

    # The frozen collector has already populated full masks for every task.
    (work / "detector.done").touch()
    (work / "collect.done").touch()

    missing = []
    total_frames = 0
    for task in tasks:
        stem = f"{task['video']}_{task['exp_id']}"
        path = work / "full" / f"{stem}.npz"
        if not path.exists():
            missing.append(str(path))
            continue
        with np.load(path, allow_pickle=True) as z:
            count = len(z["masks"])
        expected = int(task["frames"])
        if count != expected:
            raise RuntimeError(
                ("frame mismatch", name, stem, count, expected)
            )
        total_frames += count
    if missing:
        raise FileNotFoundError(("missing cached full", name, missing[:5]))
    folds = {}
    for task in tasks:
        folds[str(int(task["fold"]))] = (
            folds.get(str(int(task["fold"])), 0) + 1
        )
    return {
        "dataset": name,
        "work_dir": str(work),
        "data_root": str(view),
        "tasks": len(tasks),
        "frames": total_frames,
        "folds": folds,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=Path, required=True)
    args = parser.parse_args()
    summary = [
        _prepare_one(name, args.out_root)
        for name in ("davis", "ytvos")
    ]
    args.out_root.mkdir(parents=True, exist_ok=True)
    (args.out_root / "manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
