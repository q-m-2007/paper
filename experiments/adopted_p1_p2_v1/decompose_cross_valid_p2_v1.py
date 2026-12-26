#!/usr/bin/env python3
"""Group-level P2 union decomposition on DAVIS/YTVOS exact96."""
from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
P2_CODE = DOC_ROOT / "reports/p2_identity_metric_v1/code"
if str(P2_CODE) not in sys.path:
    sys.path.insert(0, str(P2_CODE))
from fast_patch_metrics_v1 import score_masks_fast  # noqa: E402

CONFIGS = {
    "davis": {
        "p2": DOC_ROOT
        / "reports/p1p2_zero_empty_cross_dataset_v1/davis/main/p2",
        "cand": DOC_ROOT
        / "reports/p1_candidate_selector_v1/results/cross_valid_candidates_v1/davis",
        "meta": DOC_ROOT
        / "data/ref-davis/meta_expressions/valid/meta_expressions.json",
        "anno": DOC_ROOT / "data/ref-davis/valid/Annotations",
    },
    "ytvos": {
        "p2": DOC_ROOT
        / "reports/p1p2_zero_empty_cross_dataset_v1/ytvos/main/p2",
        "cand": DOC_ROOT
        / "reports/p1_candidate_selector_v1/results/cross_valid_candidates_v1/ytvos",
        "meta": DOC_ROOT
        / "data/ref-youtube-vos-1fps/meta_expressions/valid/"
        "meta_expressions.json",
        "anno": DOC_ROOT
        / "data/ref-youtube-vos-1fps/valid/Annotations",
    },
}


def _unpack(x: np.ndarray) -> np.ndarray:
    return np.unpackbits(x.astype(np.uint8), axis=-1)[..., :96].astype(bool)


def _selected(branches: np.ndarray, code: int) -> np.ndarray:
    if code == 0:
        return branches[0]
    if 1 <= code <= 3:
        return branches[code]
    if code == 4:
        return branches[0] | branches[1]
    if code == 6:
        return branches.any(axis=0)
    raise ValueError(code)


def _gt(anno: Path, video: str, frame: str, ids: list[int]) -> np.ndarray:
    with Image.open(anno / video / f"{frame}.png") as im:
        pal = np.asarray(im)
    m = np.isin(pal, np.asarray(ids, dtype=pal.dtype))
    return cv2.resize(m.astype(np.uint8), (96, 96), interpolation=cv2.INTER_NEAREST) > 0


TASKS = META = ANNO = MASKS_DIR = FULL_PATHS = None
OLD_RAW = NEW_RAW = OLD_B = CHANGED = DATASET = None


def _eval(ti: int) -> dict:
    task = TASKS[ti]
    video = str(task["video"])
    exp_id = str(task["exp_id"])
    n = int(task["frames"])
    with np.load(FULL_PATHS[ti], allow_pickle=True) as z:
        branches = _unpack(z["masks"]).reshape(n, 4, 96, 96)
    with np.load(MASKS_DIR / f"{ti:04d}.npz", allow_pickle=True) as z:
        always = _unpack(z["always_masks"])
    obj = META[video]["expressions"][exp_id]["obj_id"]
    ids = [int(obj)] if not isinstance(obj, list) else [int(x) for x in obj]
    frames = META[video]["frames"][:n]
    start = 1 if DATASET == "ytvos" else 0
    keys = [
        "new_a_always",
        "old_b_kept_union",
        "old_b_changed_union",
        "old_a_filled_union",
        "old_a_filled_sup1",
        "changed_other_union",
        "changed_other_sup1",
        "all_changed_union",
    ]
    acc = {k: [] for k in keys}
    for pos in range(start, n):
        br = branches[pos]
        old_p1 = _selected(br, int(OLD_RAW[ti][pos]))
        new_p1 = _selected(br, int(NEW_RAW[ti][pos]))
        al = always[pos]
        union = new_p1 | al
        support = br.sum(axis=0)
        sup1 = new_p1 | (al & (support >= 1))
        gt = _gt(ANNO, video, str(frames[pos]), ids)
        _, _, jf = score_masks_fast(gt, np.stack([new_p1, al, union, sup1]))
        base = jf[0]
        changed = bool(CHANGED[ti][pos])
        old_empty = not old_p1.any()
        new_empty = not new_p1.any()
        al_nonempty = bool(al.any())
        old_b = bool(OLD_B[ti][pos]) and not old_empty
        old_a = old_empty and al_nonempty
        new_a = new_empty and al_nonempty
        groups = {
            "new_a_always": new_a,
            "old_b_kept_union": old_b and not changed,
            "old_b_changed_union": old_b and changed,
            "old_a_filled_union": old_a and changed,
            "old_a_filled_sup1": old_a and changed,
            "changed_other_union": changed and not old_a,
            "changed_other_sup1": changed and not old_a,
            "all_changed_union": changed,
        }
        vals = {
            "new_a_always": jf[1] - base,
            "old_b_kept_union": jf[2] - base,
            "old_b_changed_union": jf[2] - base,
            "old_a_filled_union": jf[2] - base,
            "old_a_filled_sup1": jf[3] - base,
            "changed_other_union": jf[2] - base,
            "changed_other_sup1": jf[3] - base,
            "all_changed_union": jf[2] - base,
        }
        for k in keys:
            acc[k].append(vals[k] if groups[k] else 0.0)
    return {
        "task": ti,
        "means": {k: float(np.mean(v)) if v else 0.0 for k, v in acc.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("davis", "ytvos"), required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    cfg = CONFIGS[args.dataset]
    cand = np.load(cfg["cand"] / "candidates.npz", allow_pickle=True)
    ev = np.load(cfg["cand"] / "eval.npz", allow_pickle=True)
    old = np.load(cfg["cand"] / "old_p1.npz", allow_pickle=True)["raw_code"].astype(np.int16)
    actions = np.load(cfg["p2"] / "p2_actions.npz", allow_pickle=True)
    rows = ev["rows"].astype(np.int64)
    n = len(cand["frame_task"])
    fs = np.full((5, n, 4), np.nan, dtype=np.float32)
    fs[:, rows] = ev["fold_scores"].astype(np.float32)
    rel = (fs[:, :, 1:] - fs[:, :, 0:1]).mean(axis=0)
    best = rel.argmax(axis=1)
    best_score = rel[np.arange(n), best]
    base_empty = cand["static"].astype(np.float32)[:, 0, 0] < 0.5
    prop = np.where(best_score > np.where(base_empty, 0.375, 0.825), best + 1, 0).astype(np.int16)
    new = old.copy()
    changed = (old == 0) & (prop != 0)
    new[changed] = prop[changed]

    global TASKS, META, ANNO, MASKS_DIR, FULL_PATHS, OLD_RAW, NEW_RAW, OLD_B, CHANGED, DATASET
    DATASET = args.dataset
    TASKS = json.loads(
        (
            DOC_ROOT
            / "reports/p1p2_zero_empty_cross_dataset_v1"
            / args.dataset
            / "main/p1/tasks.json"
        ).read_text()
    )
    META = json.loads(cfg["meta"].read_text())["videos"]
    ANNO = cfg["anno"]
    MASKS_DIR = cfg["p2"] / "k8_always/task_masks"
    FULL_PATHS = [str(x) for x in cand["task_full_path"].astype(str)]
    tf = cand["task_frames"].astype(np.int64)
    off = np.r_[0, np.cumsum(tf)]
    OLD_RAW = [old[off[i] : off[i + 1]] for i in range(len(TASKS))]
    NEW_RAW = [new[off[i] : off[i + 1]] for i in range(len(TASKS))]
    OLD_B = [
        actions["b_selected"].astype(bool)[off[i] : off[i + 1]]
        for i in range(len(TASKS))
    ]
    CHANGED = [changed[off[i] : off[i + 1]] for i in range(len(TASKS))]
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        res = list(pool.map(_eval, range(len(TASKS))))
    keys = list(res[0]["means"].keys())
    out = {
        k: float(np.mean([r["means"][k] for r in res]))
        for k in keys
    }
    out["changed_frames"] = int(changed.sum())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{args.dataset}_group_decomposition.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
