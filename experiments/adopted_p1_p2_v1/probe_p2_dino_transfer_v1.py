#!/usr/bin/env python3
"""Source-domain probe: compare geometry-only vs geometry+DINO union gates."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


ROOT = Path(
    "/mnt/data0/qiaomai/Documents/reports/p1_candidate_selector_v1/"
    "results/p2_cross_domain_train_v3"
)
BASE_BUNDLE = ROOT / "gate31_asym_m10_v2/p2_gate_v3_bundle.joblib"
GEOMETRY_NAMES = joblib.load(BASE_BUNDLE)["feature_names"]
DINO_SOURCE = (
    "/mnt/data0/qiaomai/Documents/reports/p2_identity_metric_v1/"
    "k8_always_train529_v1/features_combined/"
    "train_combined_dino_evidence.npz"
)


def _task_frames(task_id: np.ndarray) -> np.ndarray:
    return np.bincount(
        task_id, minlength=int(task_id.max()) + 1
    ).astype(np.float64)


def _macro(
    delta: np.ndarray,
    task_id: np.ndarray,
    frames: np.ndarray,
    selected: np.ndarray,
    skip_first: bool = False,
) -> float:
    if skip_first:
        selected = selected & (np.arange(len(delta)) >= 0)
    values = np.where(selected, delta, 0.0)
    per_task = (
        np.bincount(task_id, weights=values, minlength=len(frames))
        / frames
    )
    return float(per_task.mean())


def _fit_model(X, y, w):
    return HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.05,
        max_leaf_nodes=7,
        min_samples_leaf=80,
        l2_regularization=50.0,
        early_stopping=False,
        random_state=20261226,
    ).fit(X, y, sample_weight=w)


def _evaluate_dataset(
    path: Path,
    feature_names: list[str],
    models: list,
    threshold: float,
    baseline: float,
    skip_first: bool,
) -> dict:
    with np.load(path, allow_pickle=True) as z:
        d = {k: z[k] for k in z.files}
    name_index = {str(x): i for i, x in enumerate(d["feature_names"].astype(str))}
    missing = [x for x in feature_names if x not in name_index]
    if missing:
        raise RuntimeError(("missing features", path, missing[:8]))
    X = d["features"][:, [name_index[x] for x in feature_names]].astype(np.float32)
    delta = d["delta_union"].astype(np.float64)
    task_id = d["task_id"].astype(np.int64)
    pos = d["frame_pos"].astype(np.int64)
    frames = _task_frames(task_id)
    idx = {name: i for i, name in enumerate(d["feature_names"].astype(str))}
    effective = (X[:, name_index["always_area_frac"]] > 0) & (
        X[:, name_index["inter_area_frac"]]
        < X[:, name_index["always_area_frac"]] - 1e-7
    )
    if skip_first:
        effective &= pos > 0
        frames = np.maximum(frames - 1.0, 1.0)
    prob = np.mean(
        [model.predict_proba(X)[:, 1] for model in models], axis=0
    )
    selected = effective & (prob >= threshold)
    values = np.where(selected, delta, 0.0)
    per_task = (
        np.bincount(task_id, weights=values, minlength=len(frames))
        / frames
    )
    return {
        "baseline_exact96": baseline,
        "delta": float(per_task.mean()),
        "gated_exact96": float(baseline + per_task.mean()),
        "selected_frames": int(selected.sum()),
        "effective_frames": int(effective.sum()),
        "worst_task": float(per_task.min()),
    }


def main() -> None:
    with np.load(ROOT / "train529_dino_v1.npz", allow_pickle=True) as z:
        train = {k: z[k] for k in z.files}
    t_index = {
        str(x): i for i, x in enumerate(train["feature_names"].astype(str))
    }
    with np.load(DINO_SOURCE, allow_pickle=True) as z:
        dino_source_names = [
            str(x) for x in z["feature_names"].astype(str)
        ]
    # Use the exactly shared geometry set plus all DINO evidence columns.
    geom_names = [str(x) for x in GEOMETRY_NAMES]
    with np.load(ROOT / "valid793_dino_v3.npz", allow_pickle=True) as z:
        valid_names = set(str(x) for x in z["feature_names"].astype(str))
    geom_names = [x for x in geom_names if x in valid_names and x in t_index]
    dino_candidates = [
        x for x in dino_source_names
        if x in valid_names and x in t_index
    ]
    feature_sets = {
        "geometry31": geom_names,
        "geometry_dino": geom_names + dino_candidates,
    }
    train_delta = train["delta_union"].astype(np.float64)
    train_task = train["task_id"].astype(np.int64)
    train_frames = _task_frames(train_task)
    train_fold = np.full(len(train_delta), -1, dtype=np.int64)
    for tid in np.unique(train_task):
        rows = np.flatnonzero(train_task == tid)
        train_fold[rows] = int(train["task_fold"][rows[0]])
    X_eff = (
        train["features"][:, t_index["always_area_frac"]] > 0
    ) & (
        train["features"][:, t_index["inter_area_frac"]]
        < train["features"][:, t_index["always_area_frac"]] - 1e-7
    )
    rows = np.flatnonzero(X_eff)
    y = (train_delta > 1.0).astype(np.int64)
    base_w = 1.0 / np.maximum(train_frames[train_task], 1.0)
    base_w = base_w / max(float(base_w[rows].mean()), 1e-8)
    # Use the same asymmetric emphasis as the selected P2 gate.
    base_w = base_w * (
        1.0
        + np.minimum(np.maximum(-train_delta, 0.0), 10.0)
        + 0.25 * np.minimum(np.maximum(train_delta, 0.0), 10.0)
    )
    results = {}
    for set_name, names in feature_sets.items():
        X = train["features"][:, [t_index[x] for x in names]].astype(np.float32)
        models = []
        oof = np.zeros(len(train_delta), dtype=np.float32)
        for fold in range(5):
            fit = rows[train_fold[rows] != fold]
            val = rows[train_fold[rows] == fold]
            model = _fit_model(X[fit], y[fit], base_w[fit])
            models.append(model)
            oof[val] = model.predict_proba(X[val])[:, 1]
        best_t = 0.5
        best_delta = -1e9
        for threshold in [0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]:
            selected = X_eff & (oof >= threshold)
            value = _macro(
                train_delta, train_task, train_frames, selected
            )
            if value > best_delta:
                best_delta = value
                best_t = threshold
        out = {
            "features": len(names),
            "threshold": best_t,
            "train529_oof_delta": best_delta,
            "external": {
                "valid793": _evaluate_dataset(
                    ROOT / "valid793_dino_v3.npz",
                    names,
                    models,
                    best_t,
                    62.29475012937395,
                    False,
                ),
                "davis": _evaluate_dataset(
                    ROOT / "davis_dino_v3.npz",
                    names,
                    models,
                    best_t,
                    77.2046081168821,
                    False,
                ),
                "ytvos": _evaluate_dataset(
                    ROOT / "ytvos_dino_v3.npz",
                    names,
                    models,
                    best_t,
                    72.39219242362346,
                    True,
                ),
            },
        }
        results[set_name] = out
        print(set_name, json.dumps(out, indent=2), flush=True)
    (ROOT / "dino_transfer_probe_v1.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
