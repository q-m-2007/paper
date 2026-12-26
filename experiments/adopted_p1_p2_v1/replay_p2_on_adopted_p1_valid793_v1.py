#!/usr/bin/env python3
"""Replay P2 K8-always policies on adopted P1 for valid793 at 96x96."""
from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
P2_ROOT = DOC_ROOT / "reports/p2_identity_metric_v1"
P2_CODE = P2_ROOT / "code"
if str(P2_CODE) not in sys.path:
    sys.path.insert(0, str(P2_CODE))

from evaluate_patch_gate_jf_v1 import _gt_mask, _unpack  # noqa: E402
from fast_patch_metrics_v1 import score_masks_fast  # noqa: E402

B_THRESHOLD = 0.44586453783512114
CORRECT_MAX = 0.8
MASK_NAMES = [
    "always",
    "union",
    "supported1",
    "supported2",
    "supported3",
    "union_support2",
]

TASKS = None
INFO = None
MASK_DICT = None
MASKS_DIR = None
RAW_BY_KEY = None


def _selected(branches: np.ndarray, code: int) -> np.ndarray:
    if code == 0:
        return branches[0]
    if 1 <= code <= 3:
        return branches[code]
    if code == 4:
        return branches[0] | branches[1]
    if code == 6:
        return branches.any(axis=0)
    raise ValueError(("unexpected raw code", code))


def _eval_task(task_idx: int) -> dict:
    task = TASKS[task_idx]
    video = str(task["video"])
    exp_id = str(task["exp_id"])
    raw_codes = RAW_BY_KEY[(video, exp_id)]
    anno_ids = [
        str(v) for v in INFO[video]["expressions"][exp_id]["anno_id"]
    ]
    with np.load(
        MASKS_DIR / f"{task_idx:04d}.npz", allow_pickle=True
    ) as z:
        always_masks = _unpack(z["always_masks"])
    full_path = Path(str(task["full_path"]))
    if not full_path.is_absolute():
        full_path = DOC_ROOT / full_path
    with np.load(full_path, allow_pickle=True) as z:
        branches = _unpack(z["masks"])

    n = len(raw_codes)
    if always_masks.shape[0] != n or branches.shape[0] != n:
        raise RuntimeError(
            ("frame count mismatch", task_idx, n, always_masks.shape, branches.shape)
        )
    out = np.zeros((n, len(MASK_NAMES) + 1), dtype=np.float32)
    p1_nonempty = np.zeros(n, dtype=bool)
    always_nonempty = np.zeros(n, dtype=bool)
    for pos in range(n):
        p1 = _selected(branches[pos], int(raw_codes[pos]))
        al = always_masks[pos]
        br = branches[pos]
        support = br.sum(axis=0)
        union = p1 | al
        masks = np.stack(
            [
                p1,
                al,
                union,
                p1 | (al & (support >= 1)),
                p1 | (al & (support >= 2)),
                p1 | (al & (support >= 3)),
                union & ((al.astype(np.int8) + support) >= 2),
            ],
            axis=0,
        )
        gt = _gt_mask(MASK_DICT, anno_ids, pos)
        _, _, jf = score_masks_fast(gt, masks)
        out[pos, 0] = jf[0]
        out[pos, 1:] = jf[1:] - jf[0]
        p1_nonempty[pos] = bool(p1.any())
        always_nonempty[pos] = bool(al.any())
    return {
        "task": task_idx,
        "p1_jf": out[:, 0],
        "deltas": out[:, 1:],
        "p1_nonempty": p1_nonempty,
        "always_nonempty": always_nonempty,
    }


def _task_macro_jf(values: np.ndarray, task: np.ndarray, task_frames: np.ndarray) -> float:
    per_task = (
        np.bincount(task, weights=values, minlength=len(task_frames))
        / np.maximum(task_frames, 1.0)
    )
    return float(per_task.mean())


def _task_macro_delta(delta: np.ndarray, task: np.ndarray, task_frames: np.ndarray) -> float:
    return _task_macro_jf(delta, task, task_frames)


def _policy_report(
    delta: np.ndarray,
    task: np.ndarray,
    task_frames: np.ndarray,
    base_jf: float,
) -> dict:
    per_task = (
        np.bincount(task, weights=delta, minlength=len(task_frames))
        / np.maximum(task_frames, 1.0)
    )
    out_delta = float(per_task.mean())
    return {
        "delta_jf": out_delta,
        "total_jf": float(base_jf + out_delta),
        "positive_tasks": int((per_task > 1e-8).sum()),
        "negative_tasks": int((per_task < -1e-8).sum()),
        "nonzero_tasks": int((np.abs(per_task) > 1e-8).sum()),
    }


def _raw_by_key(decisions_path: Path, tasks: list[dict]) -> dict[tuple[str, str], np.ndarray]:
    with np.load(decisions_path, allow_pickle=True) as z:
        meta = z["meta"].astype(np.int64)
        keys = z["keys"].astype(str)
        raw = z["raw"].astype(np.int16)
    out = {}
    for j, (video, exp) in enumerate(keys.tolist()):
        rows = np.flatnonzero(meta[:, 0] == j)
        rows = rows[np.argsort(meta[rows, 1])]
        parts = []
        for row in rows.tolist():
            count = int(meta[row, 2])
            parts.append(raw[row, :count])
        values = np.concatenate(parts)
        out[(str(video), str(exp))] = values
    # Verify the P2 task ordering matches the decision key ordering.
    expected = [(str(t["video"]), str(t["exp_id"])) for t in tasks]
    if not set(expected).issubset(out):
        raise RuntimeError("adopted P1 keys do not match P2 tasks")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adopted-p1", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    global TASKS, INFO, MASK_DICT, MASKS_DIR, RAW_BY_KEY
    features_v1 = P2_ROOT / "valid793_counterfactual_base_v2/features_v1"
    data_root = DOC_ROOT / "data/MeViS_v1/valid_u"
    TASKS = json.loads((features_v1 / "tasks.json").read_text())[
        : args.limit or None
    ]
    INFO = json.loads((data_root / "meta_expressions.json").read_text())["videos"]
    MASK_DICT = json.loads((data_root / "mask_dict.json").read_text())
    MASKS_DIR = P2_ROOT / "k8_always_valid793_v1/task_masks"
    RAW_BY_KEY = _raw_by_key(
        args.adopted_p1 / "decisions.npz",
        TASKS,
    )

    context = multiprocessing.get_context("fork")
    results = []
    with ProcessPoolExecutor(
        max_workers=max(1, args.workers), mp_context=context
    ) as pool:
        for result in pool.map(_eval_task, range(len(TASKS))):
            results.append(result)
            if len(results) % 50 == 0 or len(results) == len(TASKS):
                print(
                    f"[adopted-p1-p2] {len(results)}/{len(TASKS)}",
                    flush=True,
                )

    task = np.concatenate(
        [
            np.full(len(item["p1_nonempty"]), i, dtype=np.int32)
            for i, item in enumerate(results)
        ]
    )
    pos = np.concatenate(
        [
            np.arange(len(item["p1_nonempty"]), dtype=np.int32)
            for item in results
        ]
    )
    p1_jf = np.concatenate([item["p1_jf"] for item in results])
    deltas = np.concatenate([item["deltas"] for item in results], axis=0)
    p1_nonempty = np.concatenate([item["p1_nonempty"] for item in results])
    always_nonempty = np.concatenate(
        [item["always_nonempty"] for item in results]
    )
    task_frames = np.asarray(
        [int(t["frames"]) for t in TASKS], dtype=np.float64
    )
    p1_base = _task_macro_jf(p1_jf, task, task_frames)
    by_name = {
        name: deltas[:, i] for i, name in enumerate(MASK_NAMES)
    }
    a = (~p1_nonempty) & always_nonempty
    b = p1_nonempty & always_nonempty
    d = p1_nonempty & ~always_nonempty
    e = ~p1_nonempty & ~always_nonempty

    # Old B scores are reused only as a first replay; their feature views still
    # depend on old P1 and are not claimed to be retrained on adopted P1.
    scores = np.load(
        P2_ROOT / "k8_always_b_expected_gain_v4/valid_scores.npz",
        allow_pickle=True,
    )
    score_task = scores["task_id"].astype(np.int64)
    score_pos = scores["frame_pos"].astype(np.int64)
    p_pos = scores["c15:p_pos"].astype(np.float32)
    if not (np.array_equal(score_task[:len(task)], task) and np.array_equal(score_pos[:len(pos)], pos)):
        lookup = {
            (int(t), int(p)): i
            for i, (t, p) in enumerate(zip(score_task, score_pos))
        }
        order = np.asarray(
            [lookup[(int(t), int(p))] for t, p in zip(task, pos)],
            dtype=np.int64,
        )
        p_pos = p_pos[order]
    else:
        p_pos = p_pos[: len(task)]
    correct_npz = np.load(
        P2_ROOT
        / "valid793_counterfactual_base_v2/root/clear_correct_head_v16_1531/predictions.npz",
        allow_pickle=True,
    )
    correct = None
    for key in ("train_correct", "cache_correct", "val_correct"):
        if key not in correct_npz.files:
            continue
        values = correct_npz[key].astype(np.float32)
        if len(values) == len(task):
            correct = values
            break
        if len(values) > len(task):
            correct = values[: len(task)]
            break
    if correct is None:
        raise RuntimeError("no aligned clear_correct prediction array")
    b_selected = (
        b
        & np.isfinite(p_pos)
        & (p_pos >= B_THRESHOLD)
        & (correct < CORRECT_MAX)
    )

    a_always = np.where(a, by_name["always"], 0.0)
    a_supported1 = np.where(a, by_name["supported1"], 0.0)
    b_union = np.where(b_selected, by_name["union"], 0.0)
    b_sup1 = np.where(b_selected, by_name["supported1"], 0.0)
    b_sup2 = np.where(b_selected, by_name["supported2"], 0.0)

    report = {
        "version": "adopted_p1_valid793_p2_replay_v1",
        "scope": "exact 96x96; adopted P1 masks recomputed from adopted raw_code",
        "old_b_scores_reused": True,
        "old_b_scores_note": "c15:p_pos and clear_correct are reused from old P1 feature views; not a retrained B model",
        "tasks": len(TASKS),
        "frames": int(len(task)),
        "p1_task_macro_jf": p1_base,
        "categories": {
            "A": int(a.sum()),
            "B": int(b.sum()),
            "D": int(d.sum()),
            "E": int(e.sum()),
        },
        "B_selected_frames": int(b_selected.sum()),
        "single_policies": {
            name: _policy_report(
                by_name[name], task, task_frames, p1_base
            )
            for name in MASK_NAMES
        },
        "combined_policies": {},
    }

    def combined(delta: np.ndarray) -> dict:
        return _policy_report(delta, task, task_frames, p1_base)

    report["combined_policies"] = {
        "A_always": combined(a_always),
        "A_always+B_union": combined(a_always + b_union),
        "A_always+B_supported1": combined(a_always + b_sup1),
        "A_always+B_supported2": combined(a_always + b_sup2),
        "A_supported1+B_union": combined(a_supported1 + b_union),
        "A_supported1+B_supported1": combined(
            a_supported1 + b_sup1
        ),
        "A_always+B_supported1_all": combined(
            a_always + np.where(b, by_name["supported1"], 0.0)
        ),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_dir / "valid793_frame_deltas.npz",
        task_id=task,
        frame_pos=pos,
        p1_jf=p1_jf,
        deltas=deltas,
        p1_nonempty=p1_nonempty,
        always_nonempty=always_nonempty,
        b_selected=b_selected,
        mask_names=np.asarray(MASK_NAMES),
    )
    (args.out_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
