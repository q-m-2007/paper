#!/usr/bin/env python3
"""Train a small causal 4-action P2 selector on cross-domain train data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ACTIONS = ("union", "always", "inter")
ACTION_COLUMNS = ("delta_union", "delta_always", "delta_inter")


def _features_and_deltas(paths: list[Path], domain_names: list[str]):
    parts = []
    offset = 0
    names = None
    for path, name in zip(paths, domain_names):
        with np.load(path, allow_pickle=True) as z:
            d = {k: z[k] for k in z.files}
        if names is None:
            names = [str(x) for x in d["feature_names"].astype(str)]
        elif [str(x) for x in d["feature_names"].astype(str)] != names:
            raise RuntimeError("feature names differ")
        tid = d["task_id"].astype(np.int64)
        unique = np.unique(tid)
        remap = {int(t): int(i) + offset for i, t in enumerate(unique)}
        d["task_id"] = np.asarray(
            [remap[int(x)] for x in tid], dtype=np.int64
        )
        offset += len(unique)
        d["domain"] = np.full(len(tid), len(parts), dtype=np.int16)
        d["domain_name"] = np.full(len(tid), name, dtype=object)
        parts.append(d)
    return parts, names


def _macro(
    values: np.ndarray,
    task_id: np.ndarray,
    task_frames: np.ndarray,
    domain: np.ndarray,
    selected: np.ndarray,
    selected_action: np.ndarray,
    delta_matrix: np.ndarray,
) -> dict[str, float]:
    row_values = np.where(
        selected,
        delta_matrix[
            np.arange(len(values)),
            np.maximum(selected_action - 1, 0),
        ],
        0.0,
    )
    per_task = (
        np.bincount(task_id, weights=row_values, minlength=len(task_frames))
        / np.maximum(task_frames, 1.0)
    )
    out = {}
    for d in sorted(set(domain.tolist())):
        rows = np.flatnonzero(domain == d)
        out[str(int(d))] = float(per_task[np.unique(task_id[rows])].mean())
    out["overall"] = float(per_task.mean())
    return out


def _fit_clf(name: str, X, y, w):
    if name == "hgb_mc":
        model = HistGradientBoostingClassifier(
            max_iter=180,
            learning_rate=0.05,
            max_leaf_nodes=7,
            min_samples_leaf=80,
            l2_regularization=50.0,
            early_stopping=False,
            random_state=20261226,
        )
    elif name == "hgb_mc_bal":
        model = HistGradientBoostingClassifier(
            max_iter=180,
            learning_rate=0.05,
            max_leaf_nodes=7,
            min_samples_leaf=80,
            l2_regularization=50.0,
            early_stopping=False,
            class_weight="balanced",
            random_state=20261226,
        )
    elif name == "lr_mc":
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=3000,
                solver="lbfgs",
                C=0.1,
                class_weight="balanced",
                random_state=20261226,
            ),
        )
    else:
        raise ValueError(name)
    if hasattr(model, "steps"):
        model.fit(X, y, logisticregression__sample_weight=w)
    else:
        model.fit(X, y, sample_weight=w)
    return model


def _predict_proba4(models, X: np.ndarray) -> np.ndarray:
    out = np.zeros((len(X), 4), dtype=np.float64)
    for model in models:
        probs = model.predict_proba(X)
        out[:, model.classes_.astype(np.int64)] += probs
    return out / max(len(models), 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, action="append", required=True)
    parser.add_argument("--domain-name", action="append", required=True)
    parser.add_argument(
        "--allowed-action",
        action="append",
        choices=ACTIONS,
        default=[],
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if len(args.features) != len(args.domain_name):
        raise ValueError("features/domain mismatch")
    action_names = list(args.allowed_action) or list(ACTIONS)
    if len(set(action_names)) != len(action_names):
        raise ValueError(("duplicate allowed action", action_names))
    action_columns = [f"delta_{name}" for name in action_names]
    parts, names_all = _features_and_deltas(
        args.features, args.domain_name
    )
    drop = {
        "setwise_best_score",
        "setwise_margin_top2",
        "p1_quality",
        "always_quality",
        "always_object_score",
    }
    keep = [i for i, n in enumerate(names_all) if n not in drop]
    names = [names_all[i] for i in keep]
    X = np.concatenate(
        [p["features"].astype(np.float32)[:, keep] for p in parts], axis=0
    )
    D = np.stack(
        [
            np.concatenate(
                [p[col].astype(np.float64) for p in parts]
            )
            for col in action_columns
        ],
        axis=1,
    )
    task_id = np.concatenate([p["task_id"] for p in parts])
    frame_pos = np.concatenate(
        [p["frame_pos"].astype(np.int64) for p in parts]
    )
    domain = np.concatenate([p["domain"] for p in parts])
    fold = np.concatenate(
        [p["task_fold"].astype(np.int64) for p in parts]
    )
    video = np.concatenate([p["task_video"].astype(str) for p in parts])
    n_tasks = int(task_id.max()) + 1
    task_frames = np.bincount(task_id, minlength=n_tasks).astype(np.float64)
    task_domain = np.empty(n_tasks, dtype=np.int16)
    for t in range(n_tasks):
        domain_t = np.unique(domain[task_id == t])
        if len(domain_t) != 1:
            raise RuntimeError(("task domain", t, domain_t))
        task_domain[t] = int(domain_t[0])
    skip = args.domain_name.index("youtube_vos_train") if "youtube_vos_train" in args.domain_name else -1
    if skip >= 0:
        task_frames = np.maximum(task_frames - 1.0, 1.0)
    usable = np.ones(len(X), dtype=bool)
    if skip >= 0:
        usable &= ~((domain == skip) & (frame_pos == 0))
    # A non-base action is only valid when the two masks differ.
    feature_index = {n: i for i, n in enumerate(names)}
    effective = usable & (
        X[:, feature_index["p1_always_iou"]] < 1.0 - 1e-7
    )
    best_delta = np.maximum(0.0, D.max(axis=1))
    best_action = np.argmax(
        np.concatenate([np.zeros((len(X), 1)), D], axis=1), axis=1
    ).astype(np.int64)
    sample_w = 1.0 / np.maximum(task_frames[task_id], 1.0)
    sample_w = sample_w / np.maximum(
        np.array(
            [
                len(np.unique(task_id[(domain == d) & effective]))
                for d in range(len(args.domain_name))
            ]
        )[task_domain[task_id]],
        1.0,
    )
    sample_w = sample_w / max(float(sample_w[effective].mean()), 1e-8)
    train_rows = np.flatnonzero(effective)
    report = {
        "action_order": ["base", *action_names],
        "features": names,
        "domains": args.domain_name,
        "models": {},
    }
    best = None
    all_fold_models = {}
    for model_name in ("hgb_mc", "hgb_mc_bal", "lr_mc"):
        # Use positive best-gain frames for multiclass fitting; base frames keep
        # class 0 so the selector can reject every non-base action.
        y = best_action.astype(np.int64)
        n_classes = len(action_names) + 1
        oof = np.zeros((len(X), n_classes), dtype=np.float32)
        fold_models = []
        for f in range(5):
            fit = train_rows[(fold[train_rows] != f)]
            val = train_rows[(fold[train_rows] == f)]
            model = _fit_clf(
                model_name,
                X[fit],
                y[fit],
                sample_w[fit] * (1.0 + 0.5 * np.minimum(best_delta[fit], 10.0)),
            )
            fold_models.append(model)
            probs = model.predict_proba(X[val])
            out = np.zeros((len(val), n_classes), dtype=np.float32)
            out[:, model.classes_.astype(np.int64)] = probs
            oof[val] = out
        all_fold_models[model_name] = fold_models
        # LODO scores
        lodo_pred = {}
        for d in range(len(args.domain_name)):
            fit = train_rows[domain[train_rows] != d]
            target = np.flatnonzero((domain == d) & effective)
            model = _fit_clf(
                model_name,
                X[fit],
                y[fit],
                sample_w[fit] * (1.0 + 0.5 * np.minimum(best_delta[fit], 10.0)),
            )
            probs = model.predict_proba(X[target])
            out = np.zeros((len(target), n_classes), dtype=np.float32)
            out[:, model.classes_.astype(np.int64)] = probs
            lodo_pred[d] = out
        thresholds = [
            0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8,
            0.85, 0.9, 0.95,
        ]
        scan = []
        for threshold in thresholds:
            def choose(probs):
                action = np.argmax(probs, axis=1)
                confidence = np.max(probs, axis=1)
                return action, confidence
            oof_action, oof_conf = choose(oof)
            oof_sel = effective & (oof_action > 0) & (oof_conf >= threshold)
            oof_metrics = _macro(
                np.zeros(len(X)),
                task_id,
                task_frames,
                domain,
                oof_sel,
                oof_action,
                D,
            )
            lodo_metrics = {}
            lodo_rates = {}
            lodo_action_counts = {}
            lodo_action_delta_sum = {}
            for d in range(len(args.domain_name)):
                target = np.flatnonzero((domain == d) & effective)
                action, conf = choose(lodo_pred[d])
                sel_local = (action > 0) & (conf >= threshold)
                sel = np.zeros(len(X), dtype=bool)
                sel[target[sel_local]] = True
                full_action = np.zeros(len(X), dtype=np.int64)
                full_action[target] = action
                action_counts = {
                    str(a): int(
                        (
                            sel_local
                            & (action == a)
                        ).sum()
                    )
                    for a in range(1, n_classes)
                }
                action_delta_sum = {
                    str(a): float(
                        D[target[sel_local & (action == a)], a - 1].sum()
                    )
                    for a in range(1, n_classes)
                }
                lodo_metrics[str(d)] = _macro(
                    np.zeros(len(X)),
                    task_id,
                    task_frames,
                    domain,
                    sel,
                    full_action,
                    D,
                )[str(d)]
                lodo_rates[str(d)] = float(
                    sel_local.mean() if len(sel_local) else 0.0
                )
                lodo_action_counts[str(d)] = action_counts
                lodo_action_delta_sum[str(d)] = action_delta_sum
            oof_vals = [oof_metrics[str(d)] for d in range(len(args.domain_name))]
            lodo_vals = [lodo_metrics[str(d)] for d in range(len(args.domain_name))]
            scan.append(
                {
                    "threshold": threshold,
                    "oof": oof_metrics,
                    "lodo": lodo_metrics,
                    "oof_rate": {
                        str(d): float(
                            np.mean(
                                oof_sel[
                                    (domain == d) & usable & effective
                                ]
                            )
                        )
                        for d in range(len(args.domain_name))
                    },
                    "lodo_rate": lodo_rates,
                    "lodo_action_counts": lodo_action_counts,
                    "lodo_action_delta_sum": lodo_action_delta_sum,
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
                -sum(r["lodo_rate"].values()),
            ),
        )
        report["models"][model_name] = {
            "best": best_row,
            "threshold_scan": scan,
            "fold_models_ready": len(fold_models) == 5,
        }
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
    (args.out_dir / "multi_action_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    selected_name = best["name"]
    joblib.dump(
        {
            "version": "p2_multi_action_v1",
            "model_name": selected_name,
            "feature_names": names,
            "action_order": ["base", *action_names],
            "threshold": float(best["threshold"]),
            "domains": args.domain_name,
            "fold_models": all_fold_models[selected_name],
            "selected": best,
        },
        args.out_dir / "p2_multi_action_bundle.joblib",
    )
    print("SELECTED", json.dumps(best), flush=True)


if __name__ == "__main__":
    main()
