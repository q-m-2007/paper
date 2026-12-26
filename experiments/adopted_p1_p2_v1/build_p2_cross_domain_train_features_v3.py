#!/usr/bin/env python3
"""Build cross-domain train features for P2 gate v3 on adopted P1."""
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
    "p1_prev_iou",
    "always_prev_iou",
    "setwise_best_score",
    "setwise_margin_top2",
    "p1_quality",
    "always_quality",
    "always_object_score",
    "added_area_frac",
    "added_over_p1",
    "overlap_over_always",
    "added_support_mean",
    "added_support_ge2",
    "added_support_ge3",
    "added_support_ge4",
    "added_identity_cos",
    "added_max_branch_cos",
    "added_prev_iou",
    "added_prev_p1_iou",
    "p1_prev_added_iou",
    "added_ema_identity_cos",
    "p1_ema_identity_cos",
    "added_prev_p1_identity_cos",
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


def _raw_codes(
    decisions: dict[str, np.ndarray],
    task_index: int,
    n_frames: int,
) -> np.ndarray:
    rows = np.flatnonzero(decisions["meta"][:, 0] == task_index)
    out = np.zeros(n_frames, dtype=np.int16)
    covered = np.zeros(n_frames, dtype=bool)
    for row in rows:
        task_idx, window, count = decisions["meta"][row].astype(int)
        if task_idx != task_index:
            raise RuntimeError(("decision task mismatch", task_idx, task_index))
        start = int(window) * 8
        stop = start + int(count)
        if start < 0 or stop > n_frames:
            raise RuntimeError(
                ("decision frame range", task_index, start, stop, n_frames)
            )
        out[start:stop] = decisions["raw"][row, :count].astype(np.int16)
        covered[start:stop] = True
    if not covered.all():
        missing = np.flatnonzero(~covered)
        raise RuntimeError(
            ("decision frames missing", task_index, missing[:8].tolist())
        )
    return out


def _adopted_raw(
    old_raw: np.ndarray,
    proposed: np.ndarray,
) -> np.ndarray:
    if old_raw.shape != proposed.shape:
        raise RuntimeError(("adopted raw shape", old_raw.shape, proposed.shape))
    adopted = old_raw.astype(np.int16).copy()
    changed = (adopted == 0) & (proposed != 0)
    adopted[changed] = proposed[changed].astype(np.int16)
    return adopted


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int((a | b).sum())
    return 1.0 if union == 0 else float((a & b).sum()) / float(union)


def _identity_repr(
    ids: np.ndarray,
    branches: np.ndarray,
    region: np.ndarray,
) -> np.ndarray | None:
    weights = (branches & region[None]).sum((1, 2)).astype(np.float32)
    total = float(weights.sum())
    if total <= 0.0:
        return None
    value = (ids * weights[:, None]).sum(0) / total
    norm = float(np.linalg.norm(value))
    if norm <= 1e-8:
        return None
    return value / norm


def _gt_png(path: Path, ids: list[int]) -> np.ndarray:
    with Image.open(path) as im:
        pal = np.asarray(im)
    m = np.isin(pal, np.asarray(ids, dtype=pal.dtype))
    return cv2.resize(
        m.astype(np.uint8), (96, 96), interpolation=cv2.INTER_NEAREST
    ) > 0


MASK_DICT = None


def _eval(task: dict) -> dict:
    n = int(task["n_frames"])
    with np.load(task["full_path"], allow_pickle=True) as z:
        branches = _unpack(z["masks"]).reshape(n, 4, 96, 96)
        quality = np.nan_to_num(
            z["quality"].astype(np.float32),
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        )
        identity = np.nan_to_num(
            z["identity"].astype(np.float32),
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        )
        identity = identity / np.maximum(
            np.linalg.norm(identity, axis=-1, keepdims=True), 1e-8
        )
    with np.load(task["k8_mask_path"], allow_pickle=True) as z:
        always = _unpack(z["always_masks"])
        if "always_quality" in task:
            always_quality = task["always_quality"].astype(np.float32)
            always_object_score = task[
                "always_object_score"
            ].astype(np.float32)
        else:
            always_quality = np.nan_to_num(
                z["always_quality"].astype(np.float32),
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            )
            always_object_score = np.nan_to_num(
                z["always_object_score"].astype(np.float32),
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            )
    if len(always) != n:
        raise RuntimeError(("always length", task["key"], len(always), n))
    old_raw = task["old_raw"].astype(np.int64)
    new_raw = task["new_raw"].astype(np.int64)
    if not np.array_equal(
        old_raw[new_raw != old_raw] == 0,
        np.ones(int((new_raw != old_raw).sum()), dtype=bool),
    ):
        raise RuntimeError(("unexpected adopted transition", task["key"]))
    if (new_raw[old_raw != 0] != old_raw[old_raw != 0]).any():
        raise RuntimeError(("adopted changed old non-base", task["key"]))
    best_score = task["best_score"].astype(np.float32)
    gap = task["margin_top2"].astype(np.float32)
    features = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
    delta = np.zeros(n, dtype=np.float32)
    delta_always = np.zeros(n, dtype=np.float32)
    delta_inter = np.zeros(n, dtype=np.float32)
    delta_union_ge2 = np.zeros(n, dtype=np.float32)
    delta_union_ge3 = np.zeros(n, dtype=np.float32)
    delta_union_ge4 = np.zeros(n, dtype=np.float32)
    prev_p1 = None
    prev_al = None
    prev_added = None
    prev_p1_identity = None
    p1_id_ema = None
    n_pix = 96.0 * 96.0
    for pos in range(n):
        br = branches[pos]
        p1 = _selected(br, int(new_raw[pos]))
        al = always[pos]
        added = al & ~p1
        support = br.sum(axis=0)
        union_ge2 = p1 | (al & (support >= 2))
        union_ge3 = p1 | (al & (support >= 3))
        union_ge4 = p1 | (al & (support >= 4))
        p1_n = int(p1.sum())
        al_n = int(al.sum())
        added_n = int(added.sum())
        union = p1 | al
        inter = p1 & al
        union_n = int(union.sum())
        p1_iou = (
            1.0 if union_n == 0 else float(inter.sum()) / float(union_n)
        )
        if al_n:
            vals = support[al]
            al_mean = float(vals.mean()) / 4.0
            al_ge2 = float((vals >= 2).mean())
            al_ge3 = float((vals >= 3).mean())
            al_ge4 = float((vals >= 4).mean())
        else:
            al_mean = al_ge2 = al_ge3 = al_ge4 = 0.0
        p1_mean = float(support[p1].mean()) / 4.0 if p1_n else 0.0
        p1_quality = (
            float(quality[pos, int(new_raw[pos])])
            if 0 <= int(new_raw[pos]) < 4
            else 0.0
        )
        if added_n:
            added_support = support[added]
            added_mean = float(added_support.mean()) / 4.0
            added_ge2 = float((added_support >= 2).mean())
            added_ge3 = float((added_support >= 3).mean())
            added_ge4 = float((added_support >= 4).mean())
        else:
            added_mean = added_ge2 = added_ge3 = added_ge4 = 0.0
        p1_identity = _identity_repr(identity[pos], br, p1)
        added_identity = _identity_repr(identity[pos], br, added)
        if p1_identity is not None and added_identity is not None:
            added_identity_cos = float(p1_identity @ added_identity)
        else:
            added_identity_cos = 0.0
        if p1_identity is not None and added_n:
            branch_cos = identity[pos] @ p1_identity
            added_cov = (br & added[None]).sum((1, 2))
            eligible = added_cov >= max(1.0, 0.1 * float(added_n))
            added_max_branch_cos = (
                float(branch_cos[eligible].max()) if eligible.any() else 0.0
            )
        else:
            added_max_branch_cos = 0.0
        added_prev_iou = (
            1.0 if prev_added is None else _iou(added, prev_added)
        )
        added_prev_p1_iou = (
            1.0 if prev_p1 is None else _iou(added, prev_p1)
        )
        p1_prev_added_iou = (
            1.0 if prev_added is None else _iou(p1, prev_added)
        )
        added_ema_identity_cos = (
            float(added_identity @ p1_id_ema)
            if added_identity is not None and p1_id_ema is not None
            else 0.0
        )
        p1_ema_identity_cos = (
            float(p1_identity @ p1_id_ema)
            if p1_identity is not None and p1_id_ema is not None
            else 0.0
        )
        added_prev_p1_identity_cos = (
            float(added_identity @ prev_p1_identity)
            if added_identity is not None
            and prev_p1_identity is not None
            else 0.0
        )
        p1_prev = 1.0 if prev_p1 is None else _iou(p1, prev_p1)
        al_prev = 1.0 if prev_al is None else _iou(al, prev_al)
        prev_p1 = p1
        prev_al = al
        prev_added = added
        prev_p1_identity = p1_identity
        if p1_identity is not None:
            if p1_id_ema is None:
                p1_id_ema = p1_identity
            else:
                value = 0.85 * p1_id_ema + 0.15 * p1_identity
                norm = float(np.linalg.norm(value))
                p1_id_ema = value / max(norm, 1e-8)
        features[pos] = np.asarray(
            [
                float(not br[0].any()),
                float(p1_n > 0),
                float(al_n > 0),
                p1_n / n_pix,
                al_n / n_pix,
                union_n / n_pix,
                int(inter.sum()) / n_pix,
                p1_iou,
                float(al_n) / float(max(1, p1_n)),
                al_mean,
                al_ge2,
                al_ge3,
                al_ge4,
                p1_mean,
                p1_prev,
                al_prev,
                float(best_score[pos]),
                float(gap[pos]),
                p1_quality,
                float(always_quality[pos]),
                float(always_object_score[pos]),
                added_n / n_pix,
                float(added_n) / float(max(1, p1_n)),
                float(int(inter.sum())) / float(max(1, al_n)),
                added_mean,
                added_ge2,
                added_ge3,
                added_ge4,
                added_identity_cos,
                added_max_branch_cos,
                added_prev_iou,
                added_prev_p1_iou,
                p1_prev_added_iou,
                added_ema_identity_cos,
                p1_ema_identity_cos,
                added_prev_p1_identity_cos,
            ],
            dtype=np.float32,
        )
        if task["gt_type"] == "dict":
            gt = _gt_mask(MASK_DICT, task["anno_ids"], pos)
        else:
            gt = _gt_png(
                Path(task["anno_root"])
                / task["video"]
                / f"{task['frames'][pos]}.png",
                task["ids"],
            )
        _, _, jf = score_masks_fast(
            gt,
            np.stack(
                [
                    p1,
                    union,
                    al,
                    inter,
                    union_ge2,
                    union_ge3,
                    union_ge4,
                ]
            ),
        )
        delta[pos] = float(jf[1] - jf[0])
        delta_always[pos] = float(jf[2] - jf[0])
        delta_inter[pos] = float(jf[3] - jf[0])
        delta_union_ge2[pos] = float(jf[4] - jf[0])
        delta_union_ge3[pos] = float(jf[5] - jf[0])
        delta_union_ge4[pos] = float(jf[6] - jf[0])
    return {
        "features": features,
        "delta_union": delta,
        "delta_always": delta_always,
        "delta_inter": delta_inter,
        "delta_union_ge2": delta_union_ge2,
        "delta_union_ge3": delta_union_ge3,
        "delta_union_ge4": delta_union_ge4,
        "task_id": np.full(n, int(task["out_task_id"]), dtype=np.int32),
        "frame_pos": np.arange(n, dtype=np.int32),
        "task_fold": np.full(n, int(task["task_fold"]), dtype=np.int16),
        "task_video": np.full(n, task["video"], dtype=object),
        "task_exp_id": np.full(n, task["exp_id"], dtype=object),
        "old_raw": old_raw.astype(np.int16),
        "new_raw": new_raw.astype(np.int16),
    }


def _load_candidate_scores() -> tuple[dict, dict, np.ndarray, np.ndarray, np.ndarray]:
    cand = np.load(
        SELECTOR_ROOT / "multidomain_candidates_v1/candidates.npz",
        allow_pickle=True,
    )
    fs = np.load(
        SELECTOR_ROOT
        / "setwise_multidomain_history_roi_v1/train_fold_scores.npz",
        allow_pickle=True,
    )
    rows = fs["rows"].astype(np.int64)
    rel = (
        fs["fold_scores"].astype(np.float32)[:, :, 1:]
        - fs["fold_scores"].astype(np.float32)[:, :, 0:1]
    ).mean(axis=0)
    best = rel.max(axis=1)
    sorted_rel = np.sort(rel, axis=1)
    gap = sorted_rel[:, -1] - sorted_rel[:, -2]
    row_to_fs = {int(r): i for i, r in enumerate(rows.tolist())}
    return cand, row_to_fs, best, gap, rel


def main() -> None:
    global MASK_DICT
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=("train529", "davis_train", "ytvos_train"),
        required=True,
    )
    parser.add_argument(
        "--old-p1-decisions",
        type=Path,
        default=None,
        help="Frozen old-P1 decisions.npz for external train tasks.",
    )
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cand, row_to_fs, fs_best, fs_gap, fs_rel = _load_candidate_scores()
    out_tasks = []

    if args.dataset == "train529":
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
        dom = cand["task_domain"].astype(str)
        split = cand["task_split"].astype(str)
        c_task_ids = np.flatnonzero(
            (dom == "mevis_train529") & (split == "oof")
        )
        meta = json.loads(
            (DOC_ROOT / "data/MeViS_v1/train/meta_expressions.json").read_text()
        )["videos"]
        mask_dict = json.loads(
            (DOC_ROOT / "data/MeViS_v1/train/mask_dict.json").read_text()
        )
        for out_id, cti in enumerate(c_task_ids.tolist()):
            video = str(cand["task_video"][cti])
            exp_id = str(cand["task_exp_id"][cti])
            p2ti = p2_key[(video, exp_id)]
            rows = np.flatnonzero(cand["frame_task"] == cti)
            rows = rows[np.argsort(cand["frame_pos"][rows])]
            n = len(rows)
            p2rows = np.flatnonzero(p2_pool["frame_task"] == p2ti)
            p2rows = p2rows[np.argsort(p2_pool["frame_pos"][p2rows])]
            if len(p2rows) != n:
                raise RuntimeError(("task frame mismatch", cti, p2ti))
            idxs = np.asarray([row_to_fs[int(r)] for r in rows])
            best = fs_best[idxs]
            gap = fs_gap[idxs]
            base_empty = cand["static"].astype(np.float32)[rows, 0, 0] < 0.5
            proposed = np.where(
                best > np.where(base_empty, 0.375, 0.825),
                fs_rel[idxs].argmax(axis=1) + 1,
                0,
            ).astype(np.int16)
            old_raw = p2_pool["raw_code"].astype(np.int16)[p2rows]
            adopted = _adopted_raw(old_raw, proposed)
            aq = np.asarray(
                [
                    rec_map[(p2ti, pos)][0]
                    for pos in range(n)
                ],
                dtype=np.float32,
            )
            ao = np.asarray(
                [
                    rec_map[(p2ti, pos)][1]
                    for pos in range(n)
                ],
                dtype=np.float32,
            )
            anno = meta[video]["expressions"][exp_id]["anno_id"]
            anno_ids = [
                str(x) for x in (anno if isinstance(anno, list) else [anno])
            ]

            MASK_DICT = mask_dict

            out_tasks.append(
                {
                    "key": (video, exp_id),
                    "out_task_id": out_id,
                    "video": video,
                    "exp_id": exp_id,
                    "n_frames": n,
                    "full_path": str(p2_tasks[p2ti]["full_path"]),
                    "k8_mask_path": str(
                        P2_ROOT
                        / "k8_always_train529_v1/tasks/cache249_plus_extra200_plus_v3"
                        / f"task_masks/{p2ti:04d}.npz"
                    ),
                    "old_raw": old_raw,
                    "new_raw": adopted,
                    "best_score": best,
                    "margin_top2": gap,
                    "always_quality": aq,
                    "always_object_score": ao,
                    "task_fold": int(cand["task_fold"][cti]),
                    "gt_type": "dict",
                    "anno_ids": anno_ids,
                }
            )
    else:
        if args.old_p1_decisions is None:
            raise ValueError(
                "--old-p1-decisions is required for external train domains"
            )
        with np.load(args.old_p1_decisions, allow_pickle=True) as z:
            decisions = {
                key: z[key]
                for key in ("raw", "meta", "keys")
            }
        decision_index = {
            (str(key[0]), str(key[1])): index
            for index, key in enumerate(decisions["keys"])
        }
        name = "davis" if args.dataset == "davis_train" else "ytvos"
        view = (
            REPORTS
            / f"p1_candidate_selector_v1/external_train_views_v1/{name}_train_view"
        )
        tasks = json.loads((view / "tasks.json").read_text())
        meta = json.loads((view / "meta_expressions.json").read_text())["videos"]
        dom = cand["task_domain"].astype(str)
        split = cand["task_split"].astype(str)
        c_meta_key = {}
        for cti in range(len(cand["task_video"])):
            c_meta_key[
                (str(cand["task_video"][cti]), str(cand["task_exp_id"][cti]))
            ] = cti
        pool_full = (
            REPORTS
            / f"p1_candidate_selector_v1/external_branch_pool_v1/{name}/shared/full"
        )
        anno_root = (
            DOC_ROOT / "data/ref-davis/train/Annotations"
            if name == "davis"
            else DOC_ROOT / "data/youtube-vos-2019/train/Annotations"
        )
        k8_root = (
            SELECTOR_ROOT
            / f"external_train_k8_always_v1/{name}/task_masks"
        )
        out_id = 0
        for orig_ti, task in enumerate(tasks):
            if str(task.get("split", "train")) != "train":
                continue
            video = str(task["video"])
            exp_id = str(task["exp_id"])
            cti = c_meta_key[(video, exp_id)]
            rows = np.flatnonzero(cand["frame_task"] == cti)
            rows = rows[np.argsort(cand["frame_pos"][rows])]
            n = len(rows)
            if len(rows) != int(task["frames"]):
                raise RuntimeError(("task frame mismatch", name, orig_ti))
            idxs = np.asarray([row_to_fs[int(r)] for r in rows])
            best = fs_best[idxs]
            gap = fs_gap[idxs]
            base_empty = cand["static"].astype(np.float32)[rows, 0, 0] < 0.5
            proposed = np.where(
                best > np.where(base_empty, 0.375, 0.825),
                fs_rel[idxs].argmax(axis=1) + 1,
                0,
            ).astype(np.int16)
            decision_task = decision_index.get((video, exp_id))
            if decision_task is None:
                raise KeyError(
                    ("old P1 decision missing", name, video, exp_id)
                )
            old_raw = _raw_codes(decisions, decision_task, n)
            adopted = _adopted_raw(old_raw, proposed)
            anno = task.get("anno_id") or meta[video]["expressions"][exp_id][
                "anno_id"
            ]
            ids = [
                int(v) for v in (anno if isinstance(anno, list) else [anno])
            ]
            frames = list(meta[video]["frames"][:n])

            out_tasks.append(
                {
                    "key": (video, exp_id),
                    "out_task_id": out_id,
                    "video": video,
                    "exp_id": exp_id,
                    "n_frames": n,
                    "full_path": str(pool_full / f"{video}_{exp_id}.npz"),
                    "k8_mask_path": str(k8_root / f"{orig_ti:04d}.npz"),
                    "old_raw": old_raw,
                    "new_raw": adopted,
                    "best_score": best,
                    "margin_top2": gap,
                    "task_fold": int(task.get("fold", -1)),
                    "gt_type": "png",
                    "anno_root": str(anno_root),
                    "ids": ids,
                    "frames": frames,
                }
            )
            out_id += 1
    missing = [t["k8_mask_path"] for t in out_tasks[:5] if not Path(t["k8_mask_path"]).exists()]
    if missing:
        raise FileNotFoundError(("missing K8 masks", missing))
    context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(
        max_workers=max(1, args.workers), mp_context=context
    ) as pool:
        results = list(pool.map(_eval, out_tasks))
    payload = {
        "features": np.concatenate([r["features"] for r in results], axis=0),
        "feature_names": np.asarray(FEATURE_NAMES),
        "delta_union": np.concatenate([r["delta_union"] for r in results]),
        "delta_always": np.concatenate(
            [r["delta_always"] for r in results]
        ),
        "delta_inter": np.concatenate(
            [r["delta_inter"] for r in results]
        ),
        "delta_union_ge2": np.concatenate(
            [r["delta_union_ge2"] for r in results]
        ),
        "delta_union_ge3": np.concatenate(
            [r["delta_union_ge3"] for r in results]
        ),
        "delta_union_ge4": np.concatenate(
            [r["delta_union_ge4"] for r in results]
        ),
        "task_id": np.concatenate([r["task_id"] for r in results]),
        "frame_pos": np.concatenate([r["frame_pos"] for r in results]),
        "task_fold": np.concatenate([r["task_fold"] for r in results]),
        "task_video": np.concatenate([r["task_video"] for r in results]).astype(str),
        "task_exp_id": np.concatenate([r["task_exp_id"] for r in results]).astype(str),
        "old_raw": np.concatenate([r["old_raw"] for r in results]),
        "new_raw": np.concatenate([r["new_raw"] for r in results]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **payload)
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "tasks": len(out_tasks),
                "frames": int(len(payload["task_id"])),
                "delta_union_mean": float(payload["delta_union"].mean()),
                "old_nonzero_rate": float((payload["old_raw"] != 0).mean()),
                "adopted_changed_frames": int(
                    (payload["old_raw"] != payload["new_raw"]).sum()
                ),
                "adopted_nonzero_rate": float(
                    (payload["new_raw"] != 0).mean()
                ),
                "feature_names": FEATURE_NAMES,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
