#!/usr/bin/env python3
"""Train a causal component-level union gate on three train domains."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


def _macro_from_components(
    delta: np.ndarray,
    selected: np.ndarray,
    frame_uid: np.ndarray,
    frame_task: np.ndarray,
    task_frames: np.ndarray,
    domain: np.ndarray,
) -> dict[str, float]:
    n_frames = len(frame_task)
    frame_values = np.bincount(
        frame_uid,
        weights=np.where(selected, delta, 0.0),
        minlength=n_frames,
    )
    per_task = (
        np.bincount(
            frame_task,
            weights=frame_values,
            minlength=len(task_frames),
        )
        / np.maximum(task_frames, 1.0)
    )
    out = {}
    for d in sorted(set(domain.tolist())):
        tasks = np.unique(frame_task[domain == d])
        out[str(int(d))] = float(per_task[tasks].mean())
    out["overall"] = float(per_task.mean())
    return out


def _fit(model_name, X, y, w):
    kwargs = dict(
        max_iter=150,
        learning_rate=0.05,
        max_leaf_nodes=7,
        min_samples_leaf=40,
        l2_regularization=50.0,
        early_stopping=False,
        random_state=20261226,
    )
    if model_name == "hgb_bal":
        kwargs["class_weight"] = "balanced"
    return HistGradientBoostingClassifier(**kwargs).fit(
        X, y, sample_weight=w
    )


def _predict_proba(models, X):
    out = np.zeros((len(X), 2), dtype=np.float64)
    for model in models:
        p = model.predict_proba(X)
        out[:, model.classes_.astype(np.int64)] += p
    return out[:, 1] / max(len(models), 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--components", type=Path, action="append", required=True)
    parser.add_argument("--features", type=Path, action="append", required=True)
    parser.add_argument("--domain-name", action="append", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if not (len(args.components) == len(args.features) == len(args.domain_name)):
        raise ValueError("input list mismatch")
    parts = []
    names = None
    task_offset = 0
    frame_offset = 0
    for c_path, f_path, domain_name in zip(
        args.components, args.features, args.domain_name
    ):
        with np.load(c_path, allow_pickle=True) as z:
            c = {k: z[k] for k in z.files}
        with np.load(f_path, allow_pickle=True) as z:
            f = {k: z[k] for k in z.files}
        if names is None:
            names = [str(x) for x in c["feature_names"].astype(str)]
        elif [str(x) for x in c["feature_names"].astype(str)] != names:
            raise RuntimeError("component feature mismatch")
        frame_rows = c["frame_row"].astype(np.int64)
        source_task = f["task_id"].astype(np.int64)
        unique_tasks = np.unique(source_task)
        f_task = f["task_id"].astype(np.int64)
        f_unique = np.unique(f_task)
        f_remap = {
            int(t): int(i) + task_offset
            for i, t in enumerate(f_unique)
        }
        f_task = np.asarray([f_remap[int(x)] for x in f_task], dtype=np.int64)
        task_id = np.asarray(
            [f_remap[int(source_task[int(row)])] for row in frame_rows],
            dtype=np.int64,
        )
        # frame_uid uses (global task, frame_pos) for each component.
        pairs = sorted(set(zip(task_id.tolist(), c["frame_pos"].tolist())))
        pair_to_uid = {pair: i + frame_offset for i, pair in enumerate(pairs)}
        frame_uid = np.asarray(
            [pair_to_uid[(int(t), int(p))] for t, p in zip(task_id, c["frame_pos"])],
            dtype=np.int64,
        )
        # For frame-level aggregation, derive the task per frame_uid.
        local_frames = len(pairs)
        frame_task = np.empty(local_frames, dtype=np.int64)
        for pair, uid in pair_to_uid.items():
            frame_task[uid - frame_offset] = pair[0]
        domain = np.full(len(task_id), len(parts), dtype=np.int16)
        f_fold = f["task_fold"].astype(np.int64)
        frame_fold = np.empty(local_frames, dtype=np.int64)
        for pair, uid in pair_to_uid.items():
            frows = np.flatnonzero(
                (f_task == pair[0]) & (f["frame_pos"].astype(int) == pair[1])
            )
            frame_fold[uid - frame_offset] = int(f_fold[frows[0]])
        parts.append(
            {
                "X": c["features"].astype(np.float32),
                "delta": c["delta"].astype(np.float64),
                "task": task_id,
                "frame_uid": frame_uid,
                "frame_task": frame_task + 0,
                "frame_fold": frame_fold,
                "domain": domain,
                "local_frames": local_frames,
                "frame_offset": frame_offset,
                "task_offset": task_offset,
                "feature_task_frames": np.bincount(
                    f_task, minlength=task_offset + len(f_unique)
                )[task_offset : task_offset + len(f_unique)].astype(
                    np.float64
                ),
            }
        )
        frame_offset += local_frames
        task_offset += len(unique_tasks)
    X = np.concatenate([p["X"] for p in parts])
    delta = np.concatenate([p["delta"] for p in parts])
    task = np.concatenate([p["task"] for p in parts])
    frame_uid = np.concatenate([p["frame_uid"] for p in parts])
    domain = np.concatenate([p["domain"] for p in parts])
    n_tasks = task_offset
    n_frames = frame_offset
    # Build global task/frame metadata.
    task_frames = np.zeros(n_tasks, dtype=np.float64)
    for part in parts:
        off = part["task_offset"]
        tf = part["feature_task_frames"]
        task_frames[off : off + len(tf)] = tf
    task_domain = np.zeros(n_tasks, dtype=np.int16)
    for part in parts:
        off = part["task_offset"]
        task_domain[off : off + len(part["feature_task_frames"])] = int(part["domain"][0])
    frame_task = np.empty(n_frames, dtype=np.int64)
    frame_fold = np.empty(n_frames, dtype=np.int64)
    frame_domain = np.empty(n_frames, dtype=np.int16)
    for part in parts:
        foff = part["frame_offset"]
        lf = part["local_frames"]
        frame_task[foff : foff + lf] = part["frame_task"]
        frame_fold[foff : foff + lf] = part["frame_fold"]
        frame_domain[foff : foff + lf] = int(part["domain"][0])
    # Frame component multiplicity.
    component_count = np.bincount(frame_uid, minlength=n_frames)
    sample_w = 1.0 / np.maximum(task_frames[task], 1.0)
    domain_counts = np.array(
        [
            len(np.unique(task[domain == d]))
            for d in range(len(args.domain_name))
        ],
        dtype=np.float64,
    )
    sample_w = sample_w / np.maximum(domain_counts[domain], 1.0)
    sample_w = sample_w / np.maximum(component_count[frame_uid], 1.0)
    sample_w = sample_w / max(float(sample_w.mean()), 1e-8)
    y = (delta > 0.5).astype(np.int64)
    report = {"feature_names": names, "models": {}, "domains": args.domain_name}
    best = None
    for model_name in ("hgb", "hgb_bal"):
        fold_models = []
        oof = np.zeros(len(X), dtype=np.float32)
        for fold in range(5):
            fit = frame_fold[frame_uid] != fold
            val = frame_fold[frame_uid] == fold
            model = _fit(
                model_name, X[fit], y[fit], sample_w[fit]
            )
            fold_models.append(model)
            oof[val] = model.predict_proba(X[val])[:, 1]
        lodo_scores = {}
        for d in range(len(args.domain_name)):
            fit = domain != d
            target = domain == d
            model = _fit(
                model_name, X[fit], y[fit], sample_w[fit]
            )
            lodo_scores[d] = model.predict_proba(X[target])[:, 1]
        scan = []
        for threshold in [0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85]:
            oof_sel = oof >= threshold
            oof_metrics = _macro_from_components(
                delta, oof_sel, frame_uid, frame_task, task_frames, frame_domain
            )
            lodo_metrics = {}
            for d in range(len(args.domain_name)):
                sel = np.zeros(len(X), dtype=bool)
                sel[domain == d] = lodo_scores[d] >= threshold
                metrics = _macro_from_components(
                    delta, sel, frame_uid, frame_task, task_frames, frame_domain
                )
                lodo_metrics[str(d)] = metrics[str(d)]
            lodo_vals = [lodo_metrics[str(d)] for d in range(len(args.domain_name))]
            oof_vals = [oof_metrics[str(d)] for d in range(len(args.domain_name))]
            scan.append(
                {
                    "threshold": threshold,
                    "oof": oof_metrics,
                    "lodo": lodo_metrics,
                    "min_lodo": float(min(lodo_vals)),
                    "mean_lodo": float(np.mean(lodo_vals)),
                    "min_oof": float(min(oof_vals)),
                    "mean_oof": float(np.mean(oof_vals)),
                }
            )
        best_row = max(
            scan,
            key=lambda r: (
                r["min_lodo"],
                r["mean_lodo"],
                r["mean_oof"],
                -r["threshold"],
            ),
        )
        report["models"][model_name] = {"best": best_row, "scan": scan}
        print(model_name, json.dumps(best_row), flush=True)
        if best is None or (
            best_row["min_lodo"],
            best_row["mean_lodo"],
            best_row["mean_oof"],
        ) > (
            best["min_lodo"],
            best["mean_lodo"],
            best["mean_oof"],
        ):
            best = {"name": model_name, **best_row}
    report["selected"] = best
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "component_gate_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    # Save fold models for the selected model.
    selected_models = []
    for fold in range(5):
        fit = frame_fold[frame_uid] != fold
        selected_models.append(
            _fit(
                best["name"],
                X[fit],
                y[fit],
                sample_w[fit],
            )
        )
    joblib.dump(
        {
            "version": "p2_component_gate_v1",
            "model_name": best["name"],
            "feature_names": names,
            "threshold": float(best["threshold"]),
            "domains": args.domain_name,
            "fold_models": selected_models,
            "selected": best,
        },
        args.out_dir / "component_gate_bundle.joblib",
    )


if __name__ == "__main__":
    main()
