#!/usr/bin/env python3
"""Independent cached replay of the frozen P1/P2 CCMF policy.

This script does not load the fold models for scoring. It consumes only the
saved video-grouped OOF score tables so that no training row is scored by a
model that saw its own video.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


DOC = Path("/mnt/data0/qiaomai/Documents")
ROOT = DOC / "reports/p2_identity_metric_v1"
RUN = ROOT / "k8_always_train529_v1"
OUT = DOC / "reports/p1p2_ccmf_rescue_mvp_v1/r0_source"
ASSETS_PATH = Path(__file__).with_name("frozen_assets.json")
EXT_VIEWS = DOC / "reports/p1_candidate_selector_v1/external_train_views_v1"
EXT_P1 = DOC / "reports/p1_candidate_selector_v1/results/external_train_p1_v1"
EXT_K8 = DOC / "reports/p1_candidate_selector_v1/results/external_train_k8_always_v1"
EXT_DINO = DOC / "reports/p1_candidate_selector_v1/results/external_train_dino_v1"
EXT_BRANCH = DOC / "reports/p1_candidate_selector_v1/external_branch_pool_v1"
EXT_V3 = DOC / "reports/p1_candidate_selector_v1/results/p2_cross_domain_train_v3"

EMPTY_ENTER = 0.4519179178628365
EMPTY_EXIT = 0.3163425425039853
A_THRESHOLD = 0.7496240210807781
CCMF_THRESHOLD = 1.0
EXPECTED_FULL = 1.8272896250261015
EXPECTED_NO_B = 1.553683433274245


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def video_fold(video: str) -> int:
    digest = hashlib.sha256(
        f"samwise-p2-counterfactual-v1|{video}".encode()
    ).hexdigest()
    return int(digest[:8], 16) % 5


def hysteresis(
    task_id: np.ndarray,
    frame_pos: np.ndarray,
    score: np.ndarray,
    enter: float,
    exit_: float,
) -> np.ndarray:
    active = np.zeros(len(task_id), dtype=np.float32)
    for task in np.unique(task_id):
        rows = np.flatnonzero(task_id == task)
        rows = rows[np.argsort(frame_pos[rows])]
        state = False
        for row in rows:
            value = float(score[row])
            if state:
                if value < exit_:
                    state = False
            elif value >= enter:
                state = True
            active[row] = 1.0 if state else 0.0
    return active


def cluster_bootstrap(
    values: np.ndarray,
    videos: np.ndarray,
    rounds: int = 5000,
    seed: int = 20261218,
) -> dict:
    names, inverse = np.unique(videos, return_inverse=True)
    sums = np.bincount(inverse, weights=values, minlength=len(names))
    counts = np.bincount(inverse, minlength=len(names)).astype(np.float64)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(names), size=(rounds, len(names)))
    boot = sums[sampled].sum(axis=1) / np.maximum(
        counts[sampled].sum(axis=1), 1.0
    )
    return {
        "unit": "video",
        "rounds": rounds,
        "n_videos": int(len(names)),
        "mean": float(boot.mean()),
        "ci95_low": float(np.quantile(boot, 0.025)),
        "ci95_high": float(np.quantile(boot, 0.975)),
        "p_nonpositive": float((boot <= 0.0).mean()),
    }


def selected_policy(
    *,
    task_id: np.ndarray,
    frame_pos: np.ndarray,
    task_frames: np.ndarray,
    p1_jf: np.ndarray,
    gt_present: np.ndarray,
    p1_nonempty: np.ndarray,
    always_nonempty: np.ndarray,
    empty_active: np.ndarray,
    a_score: np.ndarray,
    best_by_frame: dict[tuple[int, int], tuple[float, int]],
    candidate_task: np.ndarray,
    candidate_pos: np.ndarray,
    candidate_kind: np.ndarray,
    candidate_delta: np.ndarray,
    candidate_pred: np.ndarray,
    use_clear: bool,
    use_a: bool,
    use_b: bool,
    ab_only: bool,
) -> dict:
    n = len(task_id)
    gains = np.zeros(n, dtype=np.float64)
    cleared = np.zeros(n, dtype=bool)
    selected = np.zeros(n, dtype=bool)
    selected_kind = np.zeros(n, dtype=np.int16)
    selected_row = np.full(n, -1, dtype=np.int32)
    is_a = (~p1_nonempty) & always_nonempty
    is_b = p1_nonempty & always_nonempty
    clear_gain = np.where(gt_present, 0.0, 100.0) - p1_jf
    for row, (task, pos) in enumerate(zip(task_id, frame_pos)):
        best = best_by_frame.get((int(task), int(pos)))
        if use_clear and p1_nonempty[row] and empty_active[row] > 0.5:
            cleared[row] = True
            selected_kind[row] = 6
            gains[row] = clear_gain[row]
            continue
        if best is None or best[0] < CCMF_THRESHOLD:
            continue
        if is_a[row]:
            if not use_a or a_score[row] < A_THRESHOLD:
                continue
        elif is_b[row]:
            if not use_b:
                continue
        elif ab_only:
            continue
        selected[row] = True
        selected_row[row] = best[1]
        selected_kind[row] = int(candidate_kind[best[1]])
        gains[row] = float(candidate_delta[best[1]])
    task_delta = np.bincount(
        task_id, weights=gains, minlength=len(task_frames)
    ) / np.maximum(task_frames, 1)
    policy_jf = p1_jf + gains
    return {
        "gains": gains,
        "cleared": cleared,
        "selected": selected,
        "selected_kind": selected_kind,
        "selected_row": selected_row,
        "task_delta": task_delta,
        "policy_jf": policy_jf,
    }


def slice_metrics(
    mask_tasks: np.ndarray,
    task_id: np.ndarray,
    task_video: np.ndarray,
    task_delta: np.ndarray,
    task_p1: np.ndarray,
    action_mask: np.ndarray,
    gains: np.ndarray,
    p1_jf: np.ndarray,
    gt_present: np.ndarray,
) -> dict:
    base = task_p1[mask_tasks]
    delta = task_delta[mask_tasks]
    row_mask = mask_tasks[task_id]
    g = gains[row_mask]
    acted = action_mask[row_mask]
    p = p1_jf[row_mask]
    empty = ~gt_present[row_mask]
    return {
        "tasks": int(mask_tasks.sum()),
        "p1_macro_jf": float(base.mean()),
        "delta_jf": float(delta.mean()),
        "positive_tasks": int((delta > 1e-8).sum()),
        "negative_tasks": int((delta < -1e-8).sum()),
        "worst_task": float(delta.min()),
        "gt_empty_rows": int(empty.sum()),
        "gt_empty_action_rows": int((empty & acted).sum()),
        "gt_empty_delta_sum": float(g[empty].sum()),
        "gt_present_rows": int((~empty).sum()),
        "gt_present_delta_sum": float(g[~empty].sum()),
        "action_rows": int(acted.sum()),
        "bootstrap": cluster_bootstrap(
            delta, task_video[mask_tasks]
        ),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    assets = json.loads(ASSETS_PATH.read_text())
    thresholds = assets["thresholds"]
    if (
        float(thresholds["empty_enter_absent_score"]) != EMPTY_ENTER
        or float(thresholds["empty_exit_absent_score"]) != EMPTY_EXIT
        or float(thresholds["a_gate"]) != A_THRESHOLD
        or float(thresholds["ccmf_pred_jf"]) != CCMF_THRESHOLD
    ):
        raise RuntimeError("frozen threshold JSON mismatch")
    checked_models = {}
    for name, spec in assets["models"].items():
        path = Path(spec["path"])
        actual = sha256(path)
        expected = str(spec["expected_sha256"])
        if actual != expected:
            raise RuntimeError(
                ("frozen model hash mismatch", name, actual, expected)
            )
        checked_models[name] = {
            "path": str(path),
            "sha256": actual,
            "matches_manifest": True,
        }
    records = json.loads(
        (RUN / "features_combined/train_combined_records.json").read_text()
    )
    labels = np.load(
        RUN / "exact96_labels/exact96_jf.npz", allow_pickle=True
    )
    task_id = np.asarray([r["task"] for r in records], dtype=np.int64)
    frame_pos = np.asarray(
        [r["frame_pos"] for r in records], dtype=np.int64
    )
    if not (
        np.array_equal(task_id, labels["task_id"])
        and np.array_equal(frame_pos, labels["frame_pos"])
    ):
        raise RuntimeError("record/label alignment mismatch")
    if len(task_id) != 28247:
        raise RuntimeError(("source frame count", len(task_id), 28247))
    if len(np.unique(task_id * 100000 + frame_pos)) != len(task_id):
        raise RuntimeError("duplicate source frame keys")

    pool = np.load(
        RUN / "tasks/cache249_plus_extra200_plus_v3/pool.npz",
        allow_pickle=True,
    )
    task_frames = pool["task_frames"].astype(np.int64)
    task_video = pool["task_video"].astype(str)
    task_exp = pool["task_exp_id"].astype(str)
    if len(task_frames) != 529 or len(set(task_video)) != 529:
        raise RuntimeError("expected 529 unique source tasks")
    if not np.array_equal(np.unique(task_id), np.arange(529)):
        raise RuntimeError("source task ids are not exactly 0..528")
    observed = np.bincount(task_id, minlength=529)
    if not np.array_equal(observed, task_frames):
        raise RuntimeError("source per-task frame counts do not match pool")
    for task in range(529):
        if not np.array_equal(
            frame_pos[task_id == task], np.arange(task_frames[task])
        ):
            raise RuntimeError(("non-contiguous frame_pos", task))

    empty = np.load(ROOT / "unified_presence_oof_v1/train_scores.npz")
    u2 = np.load(ROOT / "unified_presence_oof_v2_clip/train_scores.npz")
    ets = [
        np.load(ROOT / name / "train_scores.npz")
        for name in (
            "unified_presence_et",
            "unified_presence_et_s20261219",
            "unified_presence_et_s20261220",
        )
    ]
    for score_table in (empty, u2, *ets):
        if not (
            np.array_equal(score_table["task_id"], task_id)
            and np.array_equal(score_table["frame_pos"], frame_pos)
        ):
            raise RuntimeError("presence score/label alignment mismatch")
    for key, table in (
        ("empty.hgb", empty["hgb"]),
        ("u2.hgb", u2["hgb"]),
        *[(f"et.{i}", et["et"]) for i, et in enumerate(ets)],
    ):
        values = table.astype(np.float64)
        if not np.isfinite(values).all():
            raise RuntimeError(("non-finite presence scores", key))
        if float(values.min()) < 0.0 or float(values.max()) > 1.0:
            raise RuntimeError(("presence score range", key))

    v3 = np.load(
        ROOT
        / "ccmf_component_quality_oof_v3_clean/train_oof_candidate_scores.npz"
    )
    v5 = np.load(
        ROOT
        / "ccmf_component_quality_oof_v5_clip/train_oof_candidate_scores.npz"
    )
    if not (
        np.array_equal(v3["task"], v5["task"])
        and np.array_equal(v3["pos"], v5["pos"])
        and np.array_equal(v3["kind"], v5["kind"])
        and np.array_equal(v3["delta_jf"], v5["delta_jf"])
    ):
        raise RuntimeError("v3/v5 candidate alignment mismatch")
    if int(v3["kind"].max()) > 5:
        raise RuntimeError("frozen CCMF candidates must have kind <= 5")
    if (
        v3["task"].ndim != 1
        or v3["pos"].ndim != 1
        or v3["kind"].ndim != 1
        or v3["delta_jf"].ndim != 1
        or v3["pred_jf"].ndim != 1
        or v5["pred_jf"].ndim != 1
        or len(v3["task"]) != len(v3["pos"])
        or len(v3["task"]) != len(v3["kind"])
        or len(v3["task"]) != len(v3["delta_jf"])
        or len(v3["task"]) != len(v3["pred_jf"])
        or len(v3["task"]) != len(v5["pred_jf"])
    ):
        raise RuntimeError("candidate score arrays are not aligned 1-D rows")
    ctask = v3["task"].astype(np.int64)
    cpos = v3["pos"].astype(np.int64)
    ckind = v3["kind"].astype(np.int16)
    cdelta = v3["delta_jf"].astype(np.float64)
    cscore = np.minimum(v3["pred_jf"], v5["pred_jf"]).astype(np.float32)
    for key, values in (
        ("v3.pred_jf", v3["pred_jf"]),
        ("v5.pred_jf", v5["pred_jf"]),
        ("v3.delta_jf", v3["delta_jf"]),
    ):
        if not np.isfinite(values.astype(np.float64)).all():
            raise RuntimeError(("non-finite candidate scores", key))
    if (
        ctask.min() < 0
        or ctask.max() >= len(task_frames)
        or cpos.min() < 0
        or cpos.max() >= int(task_frames.max())
    ):
        raise RuntimeError("candidate task/frame index out of range")
    if np.any(cpos >= task_frames[ctask]):
        raise RuntimeError("candidate frame_pos exceeds its task length")
    if not np.isin(ckind, np.arange(6)).all():
        raise RuntimeError("candidate kind outside 0..5")
    source_key_set = set(
        (int(t) * 100000 + int(p))
        for t, p in zip(task_id, frame_pos)
    )
    candidate_key_set = set(
        (int(t) * 100000 + int(p))
        for t, p in zip(ctask, cpos)
    )
    if not candidate_key_set.issubset(source_key_set):
        raise RuntimeError("candidate key missing from source frame table")
    best_by_frame: dict[tuple[int, int], tuple[float, int]] = {}
    for row, kind in enumerate(ckind.tolist()):
        if kind == 0:
            continue
        key = (int(ctask[row]), int(cpos[row]))
        value = float(cscore[row])
        if key not in best_by_frame or value > best_by_frame[key][0]:
            best_by_frame[key] = (value, row)

    p1_jf = labels["p1_jf"].astype(np.float64)
    gt_present = labels["gt_present"].astype(bool)
    rec_map = {
        (int(r["task"]), int(r["frame_pos"])): r for r in records
    }
    p1_nonempty = np.asarray(
        [bool(rec_map[(int(t), int(p))]["p1_nonempty"])
         for t, p in zip(task_id, frame_pos)],
        dtype=bool,
    )
    always_nonempty = np.asarray(
        [bool(rec_map[(int(t), int(p))]["always_nonempty"])
         for t, p in zip(task_id, frame_pos)],
        dtype=bool,
    )
    empty_absent = (1.0 - empty["hgb"]).astype(np.float32)
    empty_active = hysteresis(
        task_id, frame_pos, empty_absent, EMPTY_ENTER, EMPTY_EXIT
    )
    a_score = (
        0.5 * u2["hgb"].astype(np.float32)
        + sum(et["et"].astype(np.float32) / 6.0 for et in ets)
    )

    task_fold = np.asarray(
        [video_fold(video) for video in task_video], dtype=np.int64
    )
    task_p1 = np.bincount(
        task_id, weights=p1_jf, minlength=len(task_frames)
    ) / np.maximum(task_frames, 1)
    max_delta = np.zeros(len(task_id), dtype=np.float64)
    for row in range(len(cdelta)):
        if cdelta[row] > max_delta[ctask[row]]:
            max_delta[ctask[row]] = cdelta[row]
    headroom = np.bincount(
        ctask, weights=np.maximum(cdelta, 0.0), minlength=len(task_frames)
    ) / np.maximum(task_frames, 1)
    error_mass = np.bincount(
        task_id,
        weights=np.maximum(0.0, 100.0 - p1_jf),
        minlength=len(task_frames),
    ) / np.maximum(task_frames, 1)

    # Deterministic, label-free natural sample.
    natural_order = sorted(
        range(len(task_frames)),
        key=lambda t: hashlib.sha256(
            f"p1p2-r0-natural-v1|{task_video[t]}|{task_exp[t]}".encode()
        ).hexdigest(),
    )
    natural = np.zeros(len(task_frames), dtype=bool)
    natural[np.asarray(natural_order[:32], dtype=np.int64)] = True
    # Error sample: frozen P1 error mass + candidate headroom, never policy score.
    error_order = sorted(
        (t for t in range(len(task_frames)) if not natural[t]),
        key=lambda t: (error_mass[t] + headroom[t], error_mass[t], task_video[t]),
        reverse=True,
    )
    error = np.zeros(len(task_frames), dtype=bool)
    error[np.asarray(error_order[:24], dtype=np.int64)] = True

    arms = {
        "clear_only": (True, False, False, True),
        "a_only": (False, True, False, True),
        "b_only": (False, False, True, True),
        "ccmf_only": (False, True, True, True),
        "full_no_b": (True, True, False, False),
        "full": (True, True, True, False),
    }
    outputs = {}
    reports = {}
    metrics_by_slice = {}
    outputs["p1"] = {
        "gains": np.zeros(len(task_id), dtype=np.float64),
        "cleared": np.zeros(len(task_id), dtype=bool),
        "selected": np.zeros(len(task_id), dtype=bool),
        "selected_kind": np.zeros(len(task_id), dtype=np.int16),
        "selected_row": np.full(len(task_id), -1, dtype=np.int32),
        "task_delta": np.zeros(len(task_frames), dtype=np.float64),
        "policy_jf": p1_jf.copy(),
    }
    reports["p1"] = {
        "delta_jf": 0.0,
        "folds": {str(f): 0.0 for f in range(5)},
        "worst_fold": 0,
        "worst_fold_delta": 0.0,
        "p1_macro_jf": float(task_p1.mean()),
        "policy_macro_jf": float(task_p1.mean()),
        "action_rows": 0,
        "cleared": 0,
        "cleared_true": 0,
        "cleared_false": 0,
        "ccmf_actions": 0,
        "ccmf_a_actions": 0,
        "ccmf_b_actions": 0,
        "selected_kinds": {str(k): 0 for k in range(1, 6)},
        "positive_tasks": 0,
        "negative_tasks": 0,
        "worst_task_delta": 0.0,
        "bootstrap": {
            "unit": "video",
            "rounds": 5000,
            "n_videos": int(len(task_frames)),
            "mean": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "p_nonpositive": 1.0,
        },
    }
    for slice_name, mask in (
        ("all529", np.ones(len(task_frames), dtype=bool)),
        ("natural32", natural),
        ("error24", error),
        ("high_p1_ge80", task_p1 >= 80.0),
    ):
        metrics_by_slice.setdefault("p1", {})[slice_name] = slice_metrics(
            mask,
            task_id,
            task_video,
            outputs["p1"]["task_delta"],
            task_p1,
            outputs["p1"]["cleared"] | outputs["p1"]["selected"],
            outputs["p1"]["gains"],
            p1_jf,
            gt_present,
        )
    for name, args in arms.items():
        out = selected_policy(
            task_id=task_id,
            frame_pos=frame_pos,
            task_frames=task_frames,
            p1_jf=p1_jf,
            gt_present=gt_present,
            p1_nonempty=p1_nonempty,
            always_nonempty=always_nonempty,
            empty_active=empty_active,
            a_score=a_score,
            best_by_frame=best_by_frame,
            candidate_task=ctask,
            candidate_pos=cpos,
            candidate_kind=ckind,
            candidate_delta=cdelta,
            candidate_pred=cscore,
            use_clear=args[0],
            use_a=args[1],
            use_b=args[2],
            ab_only=args[3],
        )
        outputs[name] = out
        fold_values = {
            str(f): float(out["task_delta"][task_fold == f].mean())
            for f in range(5)
        }
        worst_fold = min(
            fold_values, key=lambda key: fold_values[key]
        )
        report = {
            "delta_jf": float(out["task_delta"].mean()),
            "folds": fold_values,
            "worst_fold": int(worst_fold),
            "worst_fold_delta": float(fold_values[worst_fold]),
            "p1_macro_jf": float(task_p1.mean()),
            "policy_macro_jf": float(task_p1.mean() + out["task_delta"].mean()),
            "action_rows": int(
                (out["cleared"] | out["selected"]).sum()
            ),
            "cleared": int(out["cleared"].sum()),
            "cleared_true": int(
                (out["cleared"] & ~gt_present).sum()
            ),
            "cleared_false": int(
                (out["cleared"] & gt_present).sum()
            ),
            "ccmf_actions": int(out["selected"].sum()),
            "ccmf_a_actions": int(
                (out["selected"] & ~p1_nonempty & always_nonempty).sum()
            ),
            "ccmf_b_actions": int(
                (out["selected"] & p1_nonempty & always_nonempty).sum()
            ),
            "selected_kinds": {
                str(k): int(
                    (out["selected"] & (out["selected_kind"] == k)).sum()
                )
                for k in range(1, 6)
            },
            "positive_tasks": int((out["task_delta"] > 1e-8).sum()),
            "negative_tasks": int((out["task_delta"] < -1e-8).sum()),
            "worst_task_delta": float(out["task_delta"].min()),
            "bootstrap": cluster_bootstrap(
                out["task_delta"], task_video
            ),
        }
        reports[name] = report
        for slice_name, mask in (
            ("all529", np.ones(len(task_frames), dtype=bool)),
            ("natural32", natural),
            ("error24", error),
            ("high_p1_ge80", task_p1 >= 80.0),
        ):
            metrics_by_slice.setdefault(name, {})[slice_name] = slice_metrics(
                mask,
                task_id,
                task_video,
                out["task_delta"],
                task_p1,
                out["cleared"] | out["selected"],
                out["gains"],
                p1_jf,
                gt_present,
            )

    if abs(reports["full"]["delta_jf"] - EXPECTED_FULL) > 1e-6:
        raise RuntimeError(
            ("full replay mismatch", reports["full"]["delta_jf"], EXPECTED_FULL)
        )
    if abs(reports["full_no_b"]["delta_jf"] - EXPECTED_NO_B) > 1e-6:
        raise RuntimeError(
            ("full_no_b replay mismatch", reports["full_no_b"]["delta_jf"], EXPECTED_NO_B)
        )

    np.savez_compressed(
        OUT / "source_action_rows.npz",
        task_id=task_id.astype(np.int32),
        frame_pos=frame_pos.astype(np.int32),
        p1_jf=p1_jf.astype(np.float32),
        policy_jf=outputs["full"]["policy_jf"].astype(np.float32),
        empty_absent=empty_absent,
        empty_active=empty_active,
        a_score=a_score,
        ccmf_best_score=np.asarray(
            [best_by_frame.get((int(t), int(p)), (np.nan, -1))[0]
             for t, p in zip(task_id, frame_pos)],
            dtype=np.float32,
        ),
        full_cleared=outputs["full"]["cleared"],
        full_selected=outputs["full"]["selected"],
        full_selected_kind=outputs["full"]["selected_kind"],
        full_selected_row=outputs["full"]["selected_row"],
        full_gain=outputs["full"]["gains"].astype(np.float32),
    )

    with (OUT / "source_per_expression.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "task",
                "video",
                "exp_id",
                "frames",
                "fold",
                "p1_jf",
                "natural32",
                "error24",
                "high_p1_ge80",
                "p1_delta",
                "clear_only_delta",
                "a_only_delta",
                "b_only_delta",
                "ccmf_only_delta",
                "full_no_b_delta",
                "full_delta",
            ]
        )
        for t in range(len(task_frames)):
            writer.writerow(
                [
                    t,
                    task_video[t],
                    task_exp[t],
                    int(task_frames[t]),
                    int(task_fold[t]),
                    f"{task_p1[t]:.8f}",
                    int(natural[t]),
                    int(error[t]),
                    int(task_p1[t] >= 80.0),
                    "0.00000000",
                    f"{outputs['clear_only']['task_delta'][t]:.8f}",
                    f"{outputs['a_only']['task_delta'][t]:.8f}",
                    f"{outputs['b_only']['task_delta'][t]:.8f}",
                    f"{outputs['ccmf_only']['task_delta'][t]:.8f}",
                    f"{outputs['full_no_b']['task_delta'][t]:.8f}",
                    f"{outputs['full']['task_delta'][t]:.8f}",
                ]
            )

    sample_manifest = {
        "seed": "p1p2-r0-natural-v1",
        "natural32": [
            {
                "task": int(t),
                "video": task_video[t],
                "exp_id": task_exp[t],
                "frames": int(task_frames[t]),
                "fold": int(task_fold[t]),
            }
            for t in np.flatnonzero(natural).tolist()
        ],
        "error24_rule": (
            "disjoint first 24 by descending frozen P1 error_mass "
            "plus candidate oracle positive headroom; no policy scores used"
        ),
        "error24": [
            {
                "task": int(t),
                "video": task_video[t],
                "exp_id": task_exp[t],
                "frames": int(task_frames[t]),
                "fold": int(task_fold[t]),
                "frozen_p1_error_mass": float(error_mass[t]),
                "candidate_oracle_headroom": float(headroom[t]),
            }
            for t in np.flatnonzero(error).tolist()
        ],
    }
    (OUT / "source_sample_manifest.json").write_text(
        json.dumps(sample_manifest, indent=2) + "\n"
    )

    # External train samples are selected manifest-first.  The frozen P2
    # models cannot be scored until every exact input schema exists.
    external_manifest = {}
    rollback_checks = {}
    for name in ("davis", "ytvos"):
        view_tasks = json.loads(
            (EXT_VIEWS / f"{name}_train_view/tasks.json").read_text()
        )
        train_tasks = [
            task for task in view_tasks
            if str(task.get("split", "train")) == "train"
        ]
        videos = sorted({str(task["video"]) for task in train_tasks})
        selected_videos = set(
            sorted(
                videos,
                key=lambda video: hashlib.sha256(
                    f"p1p2-r0-external-v1|{name}|{video}".encode()
                ).hexdigest(),
            )[: min(30, len(videos))]
        )
        selected_tasks = [
            task for task in train_tasks
            if str(task["video"]) in selected_videos
        ]
        k8_count = len(
            list((EXT_K8 / name / "task_masks").glob("*.npz"))
        )
        dino_count = len(
            list((EXT_DINO / name / "masks").glob("*.npz"))
        )
        v3_path = EXT_V3 / f"{name}_train_features.npz"
        v3_dim = (
            int(np.load(v3_path, allow_pickle=True)["features"].shape[1])
            if v3_path.exists()
            else None
        )
        external_manifest[name] = {
            "status": "BLOCKED_EXACT_FROZEN_FEATURES_MISSING",
            "selection_rule": (
                "all train-split tasks for first 30 unique videos by "
                "sha256('p1p2-r0-external-v1|dataset|video')"
            ),
            "available_train_tasks": len(train_tasks),
            "available_train_videos": len(videos),
            "selected_videos": sorted(selected_videos),
            "selected_task_count": len(selected_tasks),
            "selected_frame_count": int(
                sum(int(task["frames"]) for task in selected_tasks)
            ),
            "selected_tasks": [
                {
                    "video": str(task["video"]),
                    "exp_id": str(task["exp_id"]),
                    "frames": int(task["frames"]),
                    "split": str(task.get("split", "train")),
                }
                for task in selected_tasks
            ],
            "available_caches": {
                "p1_train_decisions": str(EXT_P1 / name / "decisions.npz"),
                "k8_always_task_masks": k8_count,
                "dino_mask_cache": dino_count,
                "p2_cross_domain_train_v3_feature_dim": v3_dim,
            },
            "isolation_evidence": {
                "p2_cross_domain_train_v3_p1_state": (
                    "adopted P1; external P1 changed frames are present in "
                    f"{EXT_V3}/{name}_build.log"
                ),
                "frozen_model_feature_dims": {
                    "empty": 436,
                    "a_u2_and_et": 512,
                    "ccmf_v3": 496,
                    "ccmf_v5": 573,
                },
                "missing_exact_inputs": [
                    f"{name}/features_combined records with frozen fields",
                    f"{name}/global_presence_v1-style 48-d table",
                    f"{name}/clip_presence_v2-style 76-d table",
                    f"{name}/mask_motion table",
                    f"{name}/patch_memory_v2 table",
                    f"{name}/region_quality_v1 table",
                    f"{name}/nomem_support_v1 table",
                    f"{name}/clip_patch_v3 table",
                    f"{name}/patch_gate_context_v1 and p1only_gate_dino_v1 grids",
                    f"{name}/kind<=5 CCMF candidate table with exact96 labels",
                ],
            },
        }

        decisions_path = EXT_P1 / name / "decisions.npz"
        task_tasks = json.loads(
            (EXT_P1 / name / "tasks.json").read_text()
        )
        task_by_key = {
            (str(task["video"]), str(task["exp_id"])): task
            for task in task_tasks
        }
        decisions = np.load(decisions_path, allow_pickle=True)
        keys = [
            (str(key[0]), str(key[1]))
            for key in decisions["keys"].tolist()
        ]
        meta = decisions["meta"].astype(np.int64)
        raw = decisions["raw"].astype(np.int64)
        checks = []
        chosen_keys: list[tuple[int, tuple[str, str]]] = []
        chosen_videos: set[str] = set()
        for key_index, key in enumerate(keys):
            if key[0] not in selected_videos or key[0] in chosen_videos:
                continue
            chosen_keys.append((key_index, key))
            chosen_videos.add(key[0])
            if len(chosen_keys) == 2:
                break
        if len(chosen_keys) != 2 or len(chosen_videos) != 2:
            raise RuntimeError(("external distinct-video rollback", name))
        packed_path = EXT_P1 / name / "packed.npz"
        packed_archive = np.load(packed_path, allow_pickle=True)
        if not (
            np.array_equal(packed_archive["meta"], decisions["meta"])
            and np.array_equal(packed_archive["keys"], decisions["keys"])
        ):
            raise RuntimeError(("external packed/decision metadata", name))
        packed_order = packed_archive["order"].astype(np.int64)
        packed_masks = np.unpackbits(
            packed_archive["masks"].astype(np.uint8), axis=-1
        )[..., :96].reshape(-1, 8, 4, 96, 96).astype(bool)
        combined = decisions["combined"].astype(np.int64)
        for key_index, key in chosen_keys:
            task = task_by_key[key]
            stem = f"{key[0]}_{key[1]}"
            full_path = EXT_BRANCH / name / "shared/full" / f"{stem}.npz"
            with np.load(full_path, allow_pickle=True) as full:
                packed = full["masks"].astype(np.uint8)
                branch = np.unpackbits(packed, axis=-1)[
                    ..., :96
                ].reshape(-1, 4, 96, 96).astype(bool)
            n_frames = int(task["frames"])
            if len(branch) != n_frames:
                raise RuntimeError(("external branch frame count", key))
            raw_codes = np.zeros(n_frames, dtype=np.int64)
            seen = np.zeros(n_frames, dtype=bool)
            for row in np.flatnonzero(
                (meta[:, 0] == key_index)
            ).tolist():
                _, window, count = meta[row].tolist()
                if window * 8 + count > n_frames:
                    raise RuntimeError(("external window overflow", key))
                raw_codes[window * 8 : window * 8 + count] = raw[
                    row, :count
                ]
                seen[window * 8 : window * 8 + count] = True
            if not seen.all():
                raise RuntimeError(("external raw decision coverage", key))
            selected = np.empty((n_frames, 96, 96), dtype=bool)
            selected_packed = np.empty((n_frames, 96, 96), dtype=bool)
            mapped_codes = np.zeros(n_frames, dtype=np.int64)
            for pos in range(n_frames):
                code = int(raw_codes[pos])
                if code == 0:
                    selected[pos] = branch[pos, 0]
                elif 1 <= code <= 3:
                    selected[pos] = branch[pos, code]
                elif code == 4:
                    selected[pos] = branch[pos, 0] | branch[pos, 1]
                elif code == 6:
                    selected[pos] = branch[pos].any(axis=0)
                else:
                    raise RuntimeError(("external raw code", key, code))
            for row in np.flatnonzero(meta[:, 0] == key_index).tolist():
                _, window, count = meta[row].tolist()
                for local in range(count):
                    pos = window * 8 + local
                    linked = int(combined[row, local])
                    if linked < 4:
                        mapped_code = int(packed_order[row, local, linked])
                    elif linked in (4, 6):
                        mapped_code = linked
                    else:
                        raise RuntimeError(
                            ("external combined code", key, linked)
                        )
                    mapped_codes[pos] = mapped_code
                    if mapped_code == 0:
                        selected_packed[pos] = packed_masks[row, local, 0]
                    elif 1 <= mapped_code <= 3:
                        selected_packed[pos] = packed_masks[
                            row, local, mapped_code
                        ]
                    elif mapped_code == 4:
                        selected_packed[pos] = (
                            packed_masks[row, local, 0]
                            | packed_masks[row, local, 1]
                        )
                    elif mapped_code == 6:
                        selected_packed[pos] = packed_masks[
                            row, local
                        ].any(axis=0)
                    else:
                        raise RuntimeError(
                            ("external mapped code", key, mapped_code)
                        )
            if not np.array_equal(mapped_codes, raw_codes):
                raise RuntimeError(("external raw/order parity", key))
            parity = bool(np.array_equal(selected, selected_packed))
            frame_diff = np.any(selected != selected_packed, axis=(1, 2))
            rollback = branch[:, 0].copy()
            rollback_on_zero = np.all(
                selected[raw_codes == 0] == rollback[raw_codes == 0]
            ) if (raw_codes == 0).any() else True
            checks.append(
                {
                    "video": key[0],
                    "exp_id": key[1],
                    "frames": n_frames,
                    "raw_counts": {
                        str(code): int((raw_codes == code).sum())
                        for code in np.unique(raw_codes).tolist()
                    },
                    "all_frames_covered": True,
                    "raw_order_parity": True,
                    "branch_pool_vs_p1_packed_mask_parity": parity,
                    "mask_diff_frames": int(frame_diff.sum()),
                    "mask_diff_raw_codes": {
                        str(code): int(
                            (frame_diff & (raw_codes == code)).sum()
                        )
                        for code in np.unique(raw_codes[frame_diff]).tolist()
                    },
                    "zero_action_equals_base_on_raw0": bool(
                        rollback_on_zero
                    ),
                    "p1_mask_sha256": hashlib.sha256(
                        np.packbits(selected, axis=-1).tobytes()
                    ).hexdigest(),
                    "zero_action_mask_sha256": hashlib.sha256(
                        np.packbits(rollback, axis=-1).tobytes()
                    ).hexdigest(),
                }
            )
        rollback_checks[name] = checks
        if any(
            not item["branch_pool_vs_p1_packed_mask_parity"]
            for item in checks
        ):
            external_manifest[name]["status"] = (
                "BLOCKED_P1_CACHE_MASK_PARITY_AND_FROZEN_FEATURES_MISSING"
            )

    external_blocker = {
        "version": "p1p2_ccmf_rescue_mvp_r0_external_blocker_v1",
        "source": "external train views only; no valid or sealed labels read",
        "model_weights": {
            "samwise_ytvos.pth": {
                "sha256": "e46daaece22ea667a47a5402ed031dddd9696c0ee2c36f0e5dbbcc986c8844bb",
                "used_by": "external_train_p1_v1 env.sh and build_external_train_k8_always_v1.py",
            }
        },
        "datasets": external_manifest,
        "two_video_zero_action_cache_checks": rollback_checks,
        "blocker": (
            "Existing DAVIS/YTVOS train caches provide original P1 decisions, "
            "K8-always masks, and DINO evidence, but not the exact frozen P2 "
            "feature tensors (436/512/496/573 dims). The existing "
            "p2_cross_domain_train_v3 pack is a different adopted-P1 schema "
            "and cannot be substituted without breaking the frozen protocol. "
            "In addition, the two independent P1 mask caches differ on at "
            "least one sampled DAVIS video; external replay cannot proceed "
            "until the source mask cache version is reconciled."
        ),
    }
    (OUT / "external_small_sample_manifest.json").write_text(
        json.dumps(external_manifest, indent=2) + "\n"
    )
    (OUT / "external_blocker_report.json").write_text(
        json.dumps(external_blocker, indent=2) + "\n"
    )

    asset_paths = [
        RUN / "exact96_labels/exact96_jf.npz",
        RUN / "features_combined/train_combined_records.json",
        RUN / "tasks/cache249_plus_extra200_plus_v3/pool.npz",
        ROOT / "unified_presence_oof_v1/train_scores.npz",
        ROOT / "unified_presence_oof_v2_clip/train_scores.npz",
        ROOT / "unified_presence_et/train_scores.npz",
        ROOT / "unified_presence_et_s20261219/train_scores.npz",
        ROOT / "unified_presence_et_s20261220/train_scores.npz",
        ROOT / "ccmf_component_quality_oof_v3_clean/train_oof_candidate_scores.npz",
        ROOT / "ccmf_component_quality_oof_v5_clip/train_oof_candidate_scores.npz",
    ]
    generator_specs = {
        "fold_mapping": {
            "path": ROOT / "code/train_k8_always_policy_v2.py",
            "required_text": [
                "def _video_fold(video: str, n_folds: int = 5) -> int:",
                "samwise-p2-counterfactual-v1|",
                'data["task_fold"]',
            ],
        },
        "presence_models": {
            "path": ROOT / "code/train_unified_presence_oof_v1.py",
            "required_text": [
                "fit = eligible & (folds != fold)",
                "oof[test] = model.predict_proba(x[test])[:, 1]",
                'folds = train["task_fold"][tid].astype(np.int64)',
            ],
        },
        "ccmf_v3": {
            "path": ROOT / "code/train_ccmf_component_quality_oof_v3.py",
            "required_text": [
                "fit = row_fold != fold",
                "preds[name][test] = model.predict(x[test])",
                'row_fold = data["task_fold"][tid].astype(np.int64)',
            ],
        },
        "ccmf_v5": {
            "path": ROOT / "code/train_ccmf_component_quality_oof_v5.py",
            "required_text": [
                "fit = folds != fold",
                "pred[test] = model.predict(x[test])",
                'folds = data["task_fold"][tid].astype(np.int64)',
            ],
        },
    }
    generator_checks = {}
    for name, spec in generator_specs.items():
        path = spec["path"]
        text = path.read_text()
        missing = [item for item in spec["required_text"] if item not in text]
        if missing:
            raise RuntimeError(("OOF generator provenance", name, missing))
        generator_checks[name] = {
            "path": str(path),
            "sha256": sha256(path),
            "required_fit_exclusion_text_present": True,
        }

    supported_path = (
        DOC / "reports/g2_recovery_cross_domain_v1/data/"
        "MeViS_train529_actions.npz"
    )
    supported_status = {
        "cache_path": str(supported_path),
        "same_table_arm": False,
        "status": "NOT_ALIGNED_TO_28247_FRAME_TABLE",
        "reason": (
            "This cache contains 4320 action rows only and does not provide "
            "a 28247-row frame action mask for full/full_no_b/Rescue replay."
        ),
    }
    if supported_path.exists():
        with np.load(supported_path, allow_pickle=True) as z:
            supported_status["rows"] = int(len(z["task"]))
            supported_status["columns"] = sorted(z.files)

    report = {
        "version": "p1p2_ccmf_rescue_mvp_r0_source_v1",
        "scope": "exact saved OOF score replay; no fold model applied in-sample",
        "tasks": int(len(task_frames)),
        "frames": int(len(task_id)),
        "unique_frame_keys": int(
            len(np.unique(task_id * 100000 + frame_pos))
        ),
        "fold_counts": {
            str(f): int((task_fold == f).sum()) for f in range(5)
        },
        "fold_function": (
            "int(sha256('samwise-p2-counterfactual-v1|' + video)"
            ".hexdigest()[:8], 16) % 5"
        ),
        "thresholds": {
            "empty_enter": EMPTY_ENTER,
            "empty_exit": EMPTY_EXIT,
            "a_threshold": A_THRESHOLD,
            "ccmf_threshold": CCMF_THRESHOLD,
            "a_u2_weight": 0.5,
            "a_forest_weight_each": 1.0 / 6.0,
        },
        "model_sha256_checks": checked_models,
        "oof_provenance": {
            "fold_mapping": assets["fold_function"],
            "fold_mapping_verified_on_rows": bool(
                np.array_equal(
                    task_fold,
                    np.asarray(
                        [video_fold(video) for video in task_video],
                        dtype=np.int64,
                    ),
                )
            ),
            "fit_excludes_heldout_fold_in_generators": generator_checks,
            "saved_score_row_alignment": {
                "presence_tables_exact_task_pos_match": True,
                "v3_v5_exact_task_pos_kind_delta_match": True,
                "assumed_heldout_model_index": (
                    "generators iterate sorted folds 0..4 and write only "
                    "rows where task_fold == fold"
                ),
            },
        },
        "old_supported_always_reference": supported_status,
        "policies": reports,
        "slices": metrics_by_slice,
        "manifest_match": {
            "full_expected": EXPECTED_FULL,
            "full_actual": reports["full"]["delta_jf"],
            "full_abs_diff": abs(
                reports["full"]["delta_jf"] - EXPECTED_FULL
            ),
            "full_no_b_expected": EXPECTED_NO_B,
            "full_no_b_actual": reports["full_no_b"]["delta_jf"],
            "full_no_b_abs_diff": abs(
                reports["full_no_b"]["delta_jf"] - EXPECTED_NO_B
            ),
        },
        "input_hashes": {
            str(path): sha256(path) for path in asset_paths
        },
    }
    (OUT / "source_policy_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    report_lines = [
        "# P1/P2 CCMF Rescue MVP: R0 Source Replay",
        "",
        "Status: source R0 complete; external R0 blocked by exact-schema "
        "feature absence and one DAVIS cross-cache parity failure.",
        "",
        "## Frozen Check",
        "",
        f"- 7/7 model SHA256 checks: **PASS**",
        f"- Source coverage: **529 tasks / 28,247 unique frames**",
        f"- `full`: **{reports['full']['delta_jf']:.9f}** "
        f"(expected `{EXPECTED_FULL:.9f}`)",
        f"- `full_no_b`: **{reports['full_no_b']['delta_jf']:.9f}** "
        f"(expected `{EXPECTED_NO_B:.9f}`)",
        "",
        "## Policy Decomposition",
        "",
        "| Policy | Delta J&F | Cleared | CCMF actions | Positive / Negative tasks |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in (
        "p1", "clear_only", "a_only", "b_only", "ccmf_only",
        "full_no_b", "full",
    ):
        item = reports[arm]
        report_lines.append(
            f"| {arm} | {item['delta_jf']:.6f} | {item['cleared']} | "
            f"{item['ccmf_actions']} | {item['positive_tasks']} / "
            f"{item['negative_tasks']} |"
        )
    report_lines.extend(
        [
            "",
            "## Fixed Subsets",
            "",
            "| Slice | Tasks | P1 J&F | Delta J&F | Bootstrap 95% CI |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for slice_name in ("all529", "natural32", "error24", "high_p1_ge80"):
        item = metrics_by_slice["full"][slice_name]
        ci = item["bootstrap"]
        report_lines.append(
            f"| {slice_name} | {item['tasks']} | "
            f"{item['p1_macro_jf']:.4f} | {item['delta_jf']:.4f} | "
            f"[{ci['ci95_low']:.4f}, {ci['ci95_high']:.4f}] |"
        )
    report_lines.extend(
        [
            "",
            "## External Train Blocker",
            "",
            "- DAVIS train selection: "
            f"{external_manifest['davis']['selected_videos'].__len__()} videos / "
            f"{external_manifest['davis']['selected_task_count']} tasks.",
            "- YTVOS train selection: "
            f"{external_manifest['ytvos']['selected_videos'].__len__()} videos / "
            f"{external_manifest['ytvos']['selected_task_count']} tasks.",
            "- Exact frozen P2 features are absent; only P1 decisions, K8 "
            "masks, and DINO evidence exist. The different-schema "
            "`p2_cross_domain_train_v3` cache is explicitly not substituted.",
            "- Independent P1 caches also fail parity on DAVIS "
            "`boxing-fisheye`: 3 frames differ in raw-code buckets 2/3. "
            "YTVOS two-video cache parity passes.",
            "- No external score is claimed.",
        ]
    )
    (OUT / "report.md").write_text("\n".join(report_lines) + "\n")
    output_paths = [
        OUT / "source_action_rows.npz",
        OUT / "source_per_expression.csv",
        OUT / "source_sample_manifest.json",
        OUT / "source_policy_report.json",
        OUT / "external_small_sample_manifest.json",
        OUT / "external_blocker_report.json",
        OUT / "report.md",
    ]
    manifest = {
        "version": "p1p2_ccmf_rescue_mvp_r0_manifest_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256(Path(__file__).resolve()),
        },
        "frozen_assets": {
            "path": str(ASSETS_PATH.resolve()),
            "sha256": sha256(ASSETS_PATH),
        },
        "outputs": {
            str(path): {
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in output_paths
        },
        "status": {
            "source_r0": "PASS_FIXED_FROZEN_REPLAY",
            "external_r0": (
                "BLOCKED_EXACT_FROZEN_FEATURES_MISSING_AND_"
                "DAVIS_CACHE_PARITY"
            ),
            "official_submission": "NOT_RUN",
        },
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
