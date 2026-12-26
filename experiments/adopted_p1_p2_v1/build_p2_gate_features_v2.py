#!/usr/bin/env python3
"""Build compact causal P2-gate feature tables for train/valid/external domains."""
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
REPORTS = DOC_ROOT / "reports"
SELECTOR_ROOT = REPORTS / "p1_candidate_selector_v1/results"
P2_ROOT = REPORTS / "p2_identity_metric_v1"
P2_CODE = P2_ROOT / "code"
if str(P2_CODE) not in sys.path:
    sys.path.insert(0, str(P2_CODE))
from evaluate_patch_gate_jf_v1 import _gt_mask  # noqa: E402
from fast_patch_metrics_v1 import score_masks_fast  # noqa: E402

FEATURE_NAMES = [
    "base_empty",
    "old_raw_zero",
    "new_raw_zero",
    "changed",
    "p1_nonempty",
    "always_nonempty",
    "p1_area_frac",
    "always_area_frac",
    "union_area_frac",
    "inter_area_frac",
    "p1_always_iou",
    "always_over_p1",
    "always_support_mean",
    "always_support_ge2",
    "always_support_ge3",
    "always_support_ge4",
    "p1_support_mean",
    "p1_quality",
    "always_quality",
    "always_object_score",
    "p1_prev_iou",
    "always_prev_iou",
    "setwise_best_score",
    "setwise_margin_top2",
]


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
    raise ValueError(("unexpected raw", code))


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int((a | b).sum())
    return 1.0 if union == 0 else float((a & b).sum()) / float(union)


def _gt_png(path: Path, ids: list[int]) -> np.ndarray:
    with Image.open(path) as im:
        pal = np.asarray(im)
    m = np.isin(pal, np.asarray(ids, dtype=pal.dtype))
    return cv2.resize(
        m.astype(np.uint8), (96, 96), interpolation=cv2.INTER_NEAREST
    ) > 0


TASKS = None
GT_MODE = None
MASK_DICT = None
META = None
ANNO_ROOT = None


def _eval_task(task: dict) -> dict:
    n = int(task["n_frames"])
    with np.load(task["full_path"], allow_pickle=True) as z:
        branches = _unpack(z["masks"]).reshape(n, 4, 96, 96)
        quality = np.nan_to_num(z["quality"].astype(np.float32))
    with np.load(task["k8_mask_path"], allow_pickle=True) as z:
        always = _unpack(z["always_masks"])
    if len(always) != n:
        raise RuntimeError(("always length", task["key"], len(always), n))
    old_raw = task["old_raw"].astype(np.int64)
    new_raw = task["new_raw"].astype(np.int64)
    base_empty = task["base_empty"].astype(bool)
    best_score = task["best_score"].astype(np.float32)
    margin_top2 = task["margin_top2"].astype(np.float32)
    aq = task["always_quality"].astype(np.float32)
    ao = task["always_object_score"].astype(np.float32)
    anno_ids = task["anno_ids"]
    feature_mat = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
    delta_union = np.zeros(n, dtype=np.float32)
    p1_nonempty = np.zeros(n, dtype=bool)
    always_nonempty = np.zeros(n, dtype=bool)
    prev_p1 = None
    prev_al = None
    n_pix = 96.0 * 96.0
    for pos in range(n):
        br = branches[pos]
        new_p1 = _selected(br, int(new_raw[pos]))
        al = always[pos]
        union = new_p1 | al
        inter = new_p1 & al
        p1_ne = bool(new_p1.any())
        al_ne = bool(al.any())
        p1_nonempty[pos] = p1_ne
        always_nonempty[pos] = al_ne
        support = br.sum(axis=0)
        al_n = int(al.sum())
        p1_n = int(new_p1.sum())
        if al_n:
            vals = support[al]
            al_sup_mean = float(vals.mean()) / 4.0
            al_ge2 = float((vals >= 2).mean())
            al_ge3 = float((vals >= 3).mean())
            al_ge4 = float((vals >= 4).mean())
        else:
            al_sup_mean = al_ge2 = al_ge3 = al_ge4 = 0.0
        if p1_n:
            p1_sup_mean = float(support[new_p1].mean()) / 4.0
        else:
            p1_sup_mean = 0.0
        union_n = int(union.sum())
        p1_al_iou = (
            1.0 if union_n == 0 else float(inter.sum()) / float(union_n)
        )
        p1_quality = (
            float(quality[pos, int(new_raw[pos])])
            if 0 <= int(new_raw[pos]) < 4
            else 0.0
        )
        p1_prev = 1.0 if prev_p1 is None else _iou(new_p1, prev_p1)
        al_prev = 1.0 if prev_al is None else _iou(al, prev_al)
        prev_p1 = new_p1
        prev_al = al
        changed = bool(old_raw[pos] == 0 and new_raw[pos] != 0)
        feature_mat[pos] = np.asarray(
            [
                float(base_empty[pos]),
                float(old_raw[pos] == 0),
                float(new_raw[pos] == 0),
                float(changed),
                float(p1_ne),
                float(al_ne),
                p1_n / n_pix,
                al_n / n_pix,
                union_n / n_pix,
                int(inter.sum()) / n_pix,
                p1_al_iou,
                float(al_n) / float(max(1, p1_n)),
                al_sup_mean,
                al_ge2,
                al_ge3,
                al_ge4,
                p1_sup_mean,
                p1_quality,
                float(aq[pos]),
                float(ao[pos]),
                p1_prev,
                al_prev,
                float(best_score[pos]),
                float(margin_top2[pos]),
            ],
            dtype=np.float32,
        )
        if GT_MODE == "mevis":
            gt = _gt_mask(MASK_DICT, anno_ids, pos)
        else:
            video = str(task["video"])
            exp_id = str(task["exp_id"])
            frame = str(META[video]["frames"][pos])
            obj = META[video]["expressions"][exp_id]["obj_id"]
            ids = (
                [int(obj)]
                if not isinstance(obj, list)
                else [int(x) for x in obj]
            )
            gt = _gt_png(ANNO_ROOT / video / f"{frame}.png", ids)
        _, _, jf = score_masks_fast(gt, np.stack([new_p1, union]))
        delta_union[pos] = float(jf[1] - jf[0])
    return {
        "task_id": int(task["out_task_id"]),
        "features": feature_mat,
        "delta_union": delta_union,
        "p1_nonempty": p1_nonempty,
        "always_nonempty": always_nonempty,
        "old_raw": old_raw.astype(np.int16),
        "new_raw": new_raw.astype(np.int16),
        "base_empty": base_empty,
    }


def _relative_from_fold(
    fold_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rel = (
        fold_scores[:, :, 1:] - fold_scores[:, :, 0:1]
    ).mean(axis=0)
    best = rel.max(axis=1)
    if rel.shape[1] >= 2:
        sorted_rel = np.sort(rel, axis=1)
        gap = sorted_rel[:, -1] - sorted_rel[:, -2]
    else:
        gap = np.zeros(len(best), dtype=np.float32)
    return best.astype(np.float32), gap.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=("train529", "valid793", "davis", "ytvos"),
        required=True,
    )
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    global TASKS, GT_MODE, MASK_DICT, META, ANNO_ROOT
    out_tasks: list[dict] = []

    if args.dataset == "train529":
        GT_MODE = "mevis"
        cand = np.load(
            SELECTOR_ROOT
            / "multidomain_candidates_v1/candidates.npz",
            allow_pickle=True,
        )
        fs = np.load(
            SELECTOR_ROOT
            / "setwise_multidomain_history_roi_v1/train_fold_scores.npz",
            allow_pickle=True,
        )
        dom = cand["task_domain"].astype(str)
        split = cand["task_split"].astype(str)
        train_task_ids = np.flatnonzero(
            (dom == "mevis_train529") & (split == "oof")
        )
        fs_rows = fs["rows"].astype(np.int64)
        fs_rel = (
            fs["fold_scores"].astype(np.float32)[:, :, 1:]
            - fs["fold_scores"].astype(np.float32)[:, :, 0:1]
        ).mean(axis=0)
        fs_best = fs_rel.max(axis=1)
        sorted_rel = np.sort(fs_rel, axis=1)
        fs_gap = sorted_rel[:, -1] - sorted_rel[:, -2]
        row_to_fs = {int(r): i for i, r in enumerate(fs_rows.tolist())}
        p2_tasks = json.loads(
            (
                P2_ROOT
                / "k8_always_train529_v1/tasks/"
                "cache249_plus_extra200_plus_v3/tasks.json"
            ).read_text()
        )
        p2_pool = np.load(
            P2_ROOT
            / "k8_always_train529_v1/tasks/"
            "cache249_plus_extra200_plus_v3/pool.npz",
            allow_pickle=True,
        )
        p2_key = {
            (str(t["video"]), str(t["exp_id"])): i
            for i, t in enumerate(p2_tasks)
        }
        rec = json.loads(
            (
                P2_ROOT
                / "k8_always_train529_v1/features_combined/"
                "train_combined_records.json"
            ).read_text()
        )
        rec_map = {
            (int(r["task"]), int(r["frame_pos"])): (
                float(r.get("always_quality", 0.0)),
                float(r.get("always_object_score", 0.0)),
            )
            for r in rec
        }
        META = json.loads(
            (DOC_ROOT / "data/MeViS_v1/train/meta_expressions.json").read_text()
        )["videos"]
        MASK_DICT = json.loads(
            (DOC_ROOT / "data/MeViS_v1/train/mask_dict.json").read_text()
        )
        for out_id, ctask in enumerate(train_task_ids.tolist()):
            video = str(cand["task_video"][ctask])
            exp_id = str(cand["task_exp_id"][ctask])
            p2ti = p2_key[(video, exp_id)]
            rows = np.flatnonzero(cand["frame_task"] == ctask)
            rows = rows[np.argsort(cand["frame_pos"][rows])]
            n = len(rows)
            p2rows = np.flatnonzero(p2_pool["frame_task"] == p2ti)
            p2rows = p2rows[np.argsort(p2_pool["frame_pos"][p2rows])]
            if len(p2rows) != n:
                raise RuntimeError(("train task frame mismatch", ctask, p2ti))
            idxs = np.asarray([row_to_fs[int(r)] for r in rows])
            best = fs_best[idxs]
            gap = fs_gap[idxs]
            base_empty = cand["static"].astype(np.float32)[rows, 0, 0] < 0.5
            old_raw = p2_pool["raw_code"].astype(np.int16)[p2rows]
            proposed = np.where(
                best > np.where(base_empty, 0.375, 0.825),
                fs_rel[idxs].argmax(axis=1) + 1,
                0,
            ).astype(np.int16)
            new_raw = old_raw.copy()
            mask = (old_raw == 0) & (proposed != 0)
            new_raw[mask] = proposed[mask]
            aq = np.array([rec_map[(p2ti, p)][0] for p in range(n)], dtype=np.float32)
            ao = np.array([rec_map[(p2ti, p)][1] for p in range(n)], dtype=np.float32)
            task = p2_tasks[p2ti]
            full_path = Path(str(task["full_path"]))
            anno = META[video]["expressions"][exp_id]["anno_id"]
            anno_ids = [str(x) for x in (anno if isinstance(anno, list) else [anno])]
            out_tasks.append(
                {
                    "key": (video, exp_id),
                    "out_task_id": out_id,
                    "video": video,
                    "exp_id": exp_id,
                    "n_frames": n,
                    "full_path": str(full_path),
                    "k8_mask_path": str(
                        P2_ROOT
                        / "k8_always_train529_v1/tasks/cache249_plus_extra200_plus_v3"
                        / f"task_masks/{p2ti:04d}.npz"
                    ),
                    "old_raw": old_raw,
                    "new_raw": new_raw,
                    "base_empty": base_empty,
                    "best_score": best,
                    "margin_top2": gap,
                    "always_quality": aq,
                    "always_object_score": ao,
                    "anno_ids": anno_ids,
                    "task_fold": int(cand["task_fold"][ctask]),
                }
            )
    elif args.dataset == "valid793":
        GT_MODE = "mevis"
        p2_tasks = json.loads(
            (
                P2_ROOT
                / "valid793_counterfactual_base_v2/features_v1/tasks.json"
            ).read_text()
        )
        cand = np.load(
            SELECTOR_ROOT / "valid793_canonical_v1/candidates.npz",
            allow_pickle=True,
        )
        ev = np.load(
            SELECTOR_ROOT
            / "setwise_multidomain_history_roi_v1/valid793_eval.npz",
            allow_pickle=True,
        )
        old = np.load(
            SELECTOR_ROOT / "valid793_canonical_v1/valid793_old_p1.npz",
            allow_pickle=True,
        )
        fs = ev["fold_scores"].astype(np.float32)
        rows = ev["rows"].astype(np.int64)
        fs_full = np.full((5, len(cand["frame_task"]), 4), np.nan, dtype=np.float32)
        fs_full[:, rows] = fs
        rel = (fs_full[:, :, 1:] - fs_full[:, :, 0:1]).mean(axis=0)
        best_all = rel.max(axis=1)
        sorted_rel = np.sort(rel, axis=1)
        gap_all = sorted_rel[:, -1] - sorted_rel[:, -2]
        old_map = {int(r): i for i, r in enumerate(old["rows"].astype(np.int64).tolist())}
        cand_key = {
            (str(cand["task_video"][i]), str(cand["task_exp_id"][i])): i
            for i in range(len(cand["task_video"]))
        }
        rec = json.loads(
            (P2_ROOT / "k8_always_valid793_v1/records.json").read_text()
        )
        rec_map = {
            (int(r["task"]), int(r["frame_pos"])): (
                float(r.get("always_quality", 0.0)),
                float(r.get("always_object_score", 0.0)),
            )
            for r in rec
        }
        META = json.loads(
            (DOC_ROOT / "data/MeViS_v1/valid_u/meta_expressions.json").read_text()
        )["videos"]
        MASK_DICT = json.loads(
            (DOC_ROOT / "data/MeViS_v1/valid_u/mask_dict.json").read_text()
        )
        for p2ti, task in enumerate(p2_tasks):
            video = str(task["video"])
            exp_id = str(task["exp_id"])
            ctask = cand_key[(video, exp_id)]
            rows = np.flatnonzero(cand["frame_task"] == ctask)
            rows = rows[np.argsort(cand["frame_pos"][rows])]
            n = len(rows)
            idxs = rows
            base_empty = cand["static"].astype(np.float32)[rows, 0, 0] < 0.5
            old_raw = np.asarray(
                [old["raw_code"][old_map[int(r)]] for r in rows], dtype=np.int16
            )
            best = best_all[idxs]
            gap = gap_all[idxs]
            proposed = np.where(
                best > np.where(base_empty, 0.375, 0.825),
                rel[idxs].argmax(axis=1) + 1,
                0,
            ).astype(np.int16)
            new_raw = old_raw.copy()
            mask = (old_raw == 0) & (proposed != 0)
            new_raw[mask] = proposed[mask]
            aq = np.array([rec_map.get((p2ti, p), (0.0, 0.0))[0] for p in range(n)], dtype=np.float32)
            ao = np.array([rec_map.get((p2ti, p), (0.0, 0.0))[1] for p in range(n)], dtype=np.float32)
            anno = META[video]["expressions"][exp_id]["anno_id"]
            anno_ids = [str(x) for x in (anno if isinstance(anno, list) else [anno])]
            full = Path(str(cand["task_full_path"][ctask]))
            out_tasks.append(
                {
                    "key": (video, exp_id),
                    "out_task_id": p2ti,
                    "video": video,
                    "exp_id": exp_id,
                    "n_frames": n,
                    "full_path": str(full),
                    "k8_mask_path": str(
                        P2_ROOT / f"k8_always_valid793_v1/task_masks/{p2ti:04d}.npz"
                    ),
                    "old_raw": old_raw,
                    "new_raw": new_raw,
                    "base_empty": base_empty,
                    "best_score": best,
                    "margin_top2": gap,
                    "always_quality": aq,
                    "always_object_score": ao,
                    "anno_ids": anno_ids,
                    "task_fold": -1,
                }
            )
    else:
        GT_MODE = "png"
        name = args.dataset
        cfg = {
            "davis": {
                "p2": REPORTS / f"p1p2_zero_empty_cross_dataset_v1/davis/main/p2",
                "cand": SELECTOR_ROOT / f"cross_valid_candidates_v1/davis",
                "meta": DOC_ROOT / "data/ref-davis/meta_expressions/valid/meta_expressions.json",
                "anno": DOC_ROOT / "data/ref-davis/valid/Annotations",
            },
            "ytvos": {
                "p2": REPORTS / f"p1p2_zero_empty_cross_dataset_v1/ytvos/main/p2",
                "cand": SELECTOR_ROOT / f"cross_valid_candidates_v1/ytvos",
                "meta": DOC_ROOT / "data/ref-youtube-vos-1fps/meta_expressions/valid/meta_expressions.json",
                "anno": DOC_ROOT / "data/ref-youtube-vos-1fps/valid/Annotations",
            },
        }[name]
        cand = np.load(cfg["cand"] / "candidates.npz", allow_pickle=True)
        ev = np.load(cfg["cand"] / "eval.npz", allow_pickle=True)
        old = np.load(cfg["cand"] / "old_p1.npz", allow_pickle=True)["raw_code"].astype(np.int16)
        rows = ev["rows"].astype(np.int64)
        n = len(cand["frame_task"])
        fs = np.full((5, n, 4), np.nan, dtype=np.float32)
        fs[:, rows] = ev["fold_scores"].astype(np.float32)
        rel = (fs[:, :, 1:] - fs[:, :, 0:1]).mean(axis=0)
        best_all = rel.max(axis=1)
        sorted_rel = np.sort(rel, axis=1)
        gap_all = sorted_rel[:, -1] - sorted_rel[:, -2]
        TASKS = json.loads(
            (
                REPORTS
                / f"p1p2_zero_empty_cross_dataset_v1/{name}/main/p1/tasks.json"
            ).read_text()
        )
        META = json.loads(cfg["meta"].read_text())["videos"]
        ANNO_ROOT = cfg["anno"]
        rec = json.loads((cfg["p2"] / "k8_always/records.json").read_text())
        rec_map = {
            (int(r["task"]), int(r["frame_pos"])): (
                float(r.get("always_quality", 0.0)),
                float(r.get("always_object_score", 0.0)),
            )
            for r in rec
        }
        tf = cand["task_frames"].astype(np.int64)
        off = np.r_[0, np.cumsum(tf)]
        for ti, task in enumerate(TASKS):
            nfr = int(tf[ti])
            sl = slice(int(off[ti]), int(off[ti + 1]))
            base_empty = cand["static"].astype(np.float32)[sl, 0, 0] < 0.5
            old_raw = old[sl]
            best = best_all[sl]
            gap = gap_all[sl]
            proposed = np.where(
                best > np.where(base_empty, 0.375, 0.825),
                rel[sl].argmax(axis=1) + 1,
                0,
            ).astype(np.int16)
            new_raw = old_raw.copy()
            mask = (old_raw == 0) & (proposed != 0)
            new_raw[mask] = proposed[mask]
            aq = np.array([rec_map.get((ti, p), (0.0, 0.0))[0] for p in range(nfr)], dtype=np.float32)
            ao = np.array([rec_map.get((ti, p), (0.0, 0.0))[1] for p in range(nfr)], dtype=np.float32)
            out_tasks.append(
                {
                    "key": (str(task["video"]), str(task["exp_id"])),
                    "out_task_id": ti,
                    "video": str(task["video"]),
                    "exp_id": str(task["exp_id"]),
                    "n_frames": nfr,
                    "full_path": str(cand["task_full_path"][ti]),
                    "k8_mask_path": str(
                        cfg["p2"] / f"k8_always/task_masks/{ti:04d}.npz"
                    ),
                    "old_raw": old_raw,
                    "new_raw": new_raw,
                    "base_empty": base_empty,
                    "best_score": best,
                    "margin_top2": gap,
                    "always_quality": aq,
                    "always_object_score": ao,
                    "anno_ids": [],
                    "task_fold": -1,
                }
            )

    TASKS = out_tasks
    context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(
        max_workers=max(1, args.workers), mp_context=context
    ) as pool:
        results = list(pool.map(_eval_task, out_tasks))
    feature_parts = []
    delta_parts = []
    p1ne_parts = []
    alne_parts = []
    old_parts = []
    new_parts = []
    base_parts = []
    task_ids = []
    frame_pos = []
    task_folds = []
    task_videos = []
    task_exps = []
    for r, task in zip(results, out_tasks):
        n = int(task["n_frames"])
        feature_parts.append(r["features"])
        delta_parts.append(r["delta_union"])
        p1ne_parts.append(r["p1_nonempty"])
        alne_parts.append(r["always_nonempty"])
        old_parts.append(r["old_raw"])
        new_parts.append(r["new_raw"])
        base_parts.append(r["base_empty"])
        task_ids.append(np.full(n, int(task["out_task_id"]), dtype=np.int32))
        frame_pos.append(np.arange(n, dtype=np.int32))
        task_folds.append(np.full(n, int(task["task_fold"]), dtype=np.int16))
        task_videos.append(np.full(n, task["key"][0], dtype=object))
        task_exps.append(np.full(n, task["key"][1], dtype=object))
    payload = {
        "features": np.concatenate(feature_parts, axis=0).astype(np.float32),
        "feature_names": np.asarray(FEATURE_NAMES),
        "delta_union": np.concatenate(delta_parts).astype(np.float32),
        "task_id": np.concatenate(task_ids),
        "frame_pos": np.concatenate(frame_pos),
        "task_fold": np.concatenate(task_folds),
        "task_video": np.concatenate(task_videos).astype(str),
        "task_exp_id": np.concatenate(task_exps).astype(str),
        "p1_nonempty": np.concatenate(p1ne_parts),
        "always_nonempty": np.concatenate(alne_parts),
        "old_raw": np.concatenate(old_parts),
        "new_raw": np.concatenate(new_parts),
        "base_empty": np.concatenate(base_parts),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **payload)
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "tasks": len(TASKS),
                "frames": int(len(payload["task_id"])),
                "features": len(FEATURE_NAMES),
                "delta_union_mean": float(payload["delta_union"].mean()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
