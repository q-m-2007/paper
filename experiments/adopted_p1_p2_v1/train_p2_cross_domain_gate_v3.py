#!/usr/bin/env python3
"""Train and LODO-select a cross-domain causal P2 gate on train domains only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class HGBSeedEnsemble:
    def __init__(self, **kwargs):
        self.models = [
            HistGradientBoostingClassifier(
                **{**kwargs, "random_state": 20261226 + seed}
            )
            for seed in range(5)
        ]

    def fit(self, X, y, sample_weight=None):
        for model in self.models:
            model.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        return np.mean(
            [model.predict_proba(X) for model in self.models], axis=0
        )


def _domain_metrics(
    delta: np.ndarray,
    task_id: np.ndarray,
    task_frames: np.ndarray,
    domain: np.ndarray,
    selected: np.ndarray,
) -> dict[str, float]:
    values = np.where(selected, delta, 0.0)
    per_task = (
        np.bincount(task_id, weights=values, minlength=len(task_frames))
        / np.maximum(task_frames, 1.0)
    )
    out = {}
    for d in sorted(set(domain.tolist())):
        rows = np.flatnonzero(domain == d)
        tasks = np.unique(task_id[rows])
        out[str(int(d))] = float(per_task[tasks].mean())
    out["overall"] = float(per_task.mean())
    return out


def _effective(
    X: np.ndarray,
    names: list[str],
    action: str,
) -> np.ndarray:
    idx = {n: i for i, n in enumerate(names)}
    al = X[:, idx["always_area_frac"]]
    inter = X[:, idx["inter_area_frac"]]
    if action == "union":
        return (al > 0.0) & (inter < al - 1e-7)
    if action == "always":
        iou = X[:, idx["p1_always_iou"]]
        return iou < 1.0 - 1e-7
    if action == "inter":
        p1 = X[:, idx["p1_area_frac"]]
        return inter < p1 - 1e-7
    raise ValueError(("unknown action", action))


def _target_values(delta: np.ndarray, mode: str) -> np.ndarray:
    if mode == "raw":
        return delta.astype(np.float32)
    if mode == "clip5":
        return np.clip(delta, -5.0, 5.0).astype(np.float32)
    if mode == "signed_log":
        return (
            np.sign(delta) * np.log1p(np.abs(delta))
        ).astype(np.float32)
    raise ValueError(("unknown target mode", mode))


def _fit_one(
    kind: str,
    X: np.ndarray,
    y: np.ndarray,
    target: np.ndarray,
    w: np.ndarray,
    factory,
):
    model = factory()
    if kind == "reg":
        model.fit(X, target, sample_weight=w)
    elif hasattr(model, "steps"):
        model.fit(X, y, logisticregression__sample_weight=w)
    else:
        model.fit(X, y, sample_weight=w)
    return model


def _predict(model, kind: str, X: np.ndarray) -> np.ndarray:
    if kind == "reg":
        return model.predict(X)
    return model.predict_proba(X)[:, 1]


def _make_specs(monotonic_cst: np.ndarray):
    def hgb_clf(**kwargs):
        return HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=7,
            min_samples_leaf=80,
            l2_regularization=50.0,
            early_stopping=False,
            random_state=20261226,
            **kwargs,
        )

    def hgb_reg(loss="squared_error"):
        return HistGradientBoostingRegressor(
            loss=loss,
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=7,
            min_samples_leaf=80,
            l2_regularization=50.0,
            early_stopping=False,
            random_state=20261226,
        )

    return {
        "lr_c0.05": (
            "clf",
            "raw",
            lambda: make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=0.05, max_iter=3000, solver="lbfgs", random_state=20261226
                ),
            ),
        ),
        "lr_c0.2": (
            "clf",
            "raw",
            lambda: make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=0.2, max_iter=3000, solver="lbfgs", random_state=20261226
                ),
            ),
        ),
        "hgb_clf": (
            "clf",
            "raw",
            lambda: hgb_clf(),
        ),
        "hgb_clf_mono": (
            "clf",
            "raw",
            lambda: hgb_clf(monotonic_cst=monotonic_cst),
        ),
        "hgb_clf_ens5": (
            "clf",
            "raw",
            lambda: HGBSeedEnsemble(
                max_iter=150,
                learning_rate=0.05,
                max_leaf_nodes=7,
                min_samples_leaf=80,
                l2_regularization=50.0,
                early_stopping=False,
            ),
        ),
        "hgb_clf_ens5_mono": (
            "clf",
            "raw",
            lambda: HGBSeedEnsemble(
                max_iter=150,
                learning_rate=0.05,
                max_leaf_nodes=7,
                min_samples_leaf=80,
                l2_regularization=50.0,
                early_stopping=False,
                monotonic_cst=monotonic_cst,
            ),
        ),
        "hgb_clf_bal": (
            "clf",
            "raw",
            lambda: hgb_clf(class_weight="balanced"),
        ),
        "hgb_clf_bal_mono": (
            "clf",
            "raw",
            lambda: hgb_clf(
                class_weight="balanced",
                monotonic_cst=monotonic_cst,
            ),
        ),
        "hgb_reg": (
            "reg",
            "raw",
            lambda: hgb_reg("squared_error"),
        ),
        "hgb_reg_l1": (
            "reg",
            "raw",
            lambda: hgb_reg("absolute_error"),
        ),
        "hgb_reg_clip5": (
            "reg",
            "clip5",
            lambda: hgb_reg("squared_error"),
        ),
        "hgb_reg_log": (
            "reg",
            "signed_log",
            lambda: hgb_reg("squared_error"),
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, action="append", required=True)
    parser.add_argument("--domain-name", action="append", required=True)
    parser.add_argument(
        "--action",
        choices=("union", "always", "inter"),
        default="union",
    )
    parser.add_argument("--drop-feature", action="append", default=[])
    parser.add_argument(
        "--keep-feature",
        action="append",
        default=[],
        help="If set, keep only the named feature(s) before applying drops.",
    )
    parser.add_argument(
        "--skip-first-frame-domain",
        action="append",
        default=[],
        help="Exclude frame 0 from fitting and task macro for a named domain.",
    )
    parser.add_argument("--label-margin", type=float, default=0.5)
    parser.add_argument(
        "--weight-mode",
        choices=("none", "abs", "asym"),
        default="none",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if len(args.features) != len(args.domain_name):
        raise ValueError("features/domain-name mismatch")
    parts = []
    domain_names = []
    task_offset = 0
    for p, name in zip(args.features, args.domain_name):
        with np.load(p, allow_pickle=True) as z:
            d = {k: z[k] for k in z.files}
        tid = d["task_id"].astype(np.int64)
        unique_tasks = np.unique(tid)
        remap = {int(t): int(i) + task_offset for i, t in enumerate(unique_tasks)}
        d["task_id"] = np.asarray([remap[int(x)] for x in tid], dtype=np.int64)
        task_offset += len(unique_tasks)
        d["domain"] = np.full(len(tid), len(domain_names), dtype=np.int16)
        parts.append(d)
        domain_names.append(name)
    names_all = [str(x) for x in parts[0]["feature_names"]]
    if any([str(x) for x in p["feature_names"]] != names_all for p in parts):
        raise RuntimeError("feature names differ across domains")
    drop = set(str(x) for x in args.drop_feature)
    keep = set(str(x) for x in args.keep_feature)
    unknown_keep = keep - set(names_all)
    if unknown_keep:
        raise ValueError(("unknown kept features", sorted(unknown_keep)))
    if keep:
        drop |= set(names_all) - keep
    unknown_drop = drop - set(names_all)
    if unknown_drop:
        raise ValueError(("unknown dropped features", sorted(unknown_drop)))
    keep_idx = [i for i, name in enumerate(names_all) if name not in drop]
    names = [names_all[i] for i in keep_idx]
    X_all = np.concatenate(
        [p["features"].astype(np.float32) for p in parts], axis=0
    )
    if not np.isfinite(X_all).all():
        raise RuntimeError("non-finite features")
    base_effective = _effective(X_all, names_all, args.action)
    X = X_all[:, keep_idx]
    delta_key = "delta_" + args.action
    delta = np.concatenate(
        [p[delta_key].astype(np.float64) for p in parts]
    )
    task_id = np.concatenate([p["task_id"] for p in parts])
    frame_pos = np.concatenate([p["frame_pos"].astype(np.int64) for p in parts])
    domain = np.concatenate([p["domain"] for p in parts])
    task_fold_frame = np.concatenate([p["task_fold"].astype(np.int64) for p in parts])
    task_video = np.concatenate([p["task_video"].astype(str) for p in parts])
    n_tasks = int(task_id.max()) + 1
    task_frames = np.bincount(task_id, minlength=n_tasks).astype(np.float64)
    skip_domains = set(args.skip_first_frame_domain)
    unknown_skip = skip_domains - set(domain_names)
    if unknown_skip:
        raise ValueError(
            ("unknown skip-first-frame-domain", sorted(unknown_skip))
        )
    task_frames_eval = task_frames.copy()
    task_fold = np.empty(n_tasks, dtype=np.int64)
    task_domain = np.empty(n_tasks, dtype=np.int16)
    task_video_one = np.empty(n_tasks, dtype=object)
    for t in range(n_tasks):
        rows = np.flatnonzero(task_id == t)
        folds = np.unique(task_fold_frame[rows])
        if len(folds) != 1:
            raise RuntimeError(("inconsistent task fold", t, folds))
        task_fold[t] = int(folds[0])
        doms = np.unique(domain[rows])
        if len(doms) != 1:
            raise RuntimeError(("task spans domains", t, doms))
        task_domain[t] = int(doms[0])
        videos = np.unique(task_video[rows])
        if len(videos) != 1:
            raise RuntimeError(("task spans videos", t, videos))
        task_video_one[t] = str(videos[0])
        if domain_names[int(doms[0])] in skip_domains:
            task_frames_eval[t] = max(float(task_frames_eval[t]) - 1.0, 1.0)
    # Check video grouping by fold within each domain.
    for d in range(len(domain_names)):
        video_folds = {}
        for t in np.flatnonzero(task_domain == d).tolist():
            video_folds.setdefault(task_video_one[t], set()).add(int(task_fold[t]))
        if any(len(v) != 1 for v in video_folds.values()):
            raise RuntimeError(("video fold leakage", domain_names[d]))
    frame_fold = task_fold[task_id]
    usable = np.ones(len(delta), dtype=bool)
    for d, name in enumerate(domain_names):
        if name in skip_domains:
            usable &= ~((domain == d) & (frame_pos == 0))
    effective = base_effective & usable
    y_bin = (delta > args.label_margin).astype(np.int32)
    train_rows = np.flatnonzero(effective)
    domain_task_counts = np.array(
        [
            len(np.unique(task_id[(domain == d) & effective]))
            for d in range(len(domain_names))
        ],
        dtype=np.float64,
    )
    w = 1.0 / np.maximum(task_frames_eval[task_id], 1.0)
    w = w / np.maximum(domain_task_counts[task_domain[task_id]], 1.0)
    if args.weight_mode == "abs":
        w = w * (1.0 + 0.5 * np.minimum(np.abs(delta), 10.0))
    elif args.weight_mode == "asym":
        negative_mass = np.minimum(np.maximum(-delta, 0.0), 10.0)
        positive_mass = np.minimum(np.maximum(delta, 0.0), 10.0)
        w = w * (1.0 + negative_mass + 0.25 * positive_mass)
    w = w / max(float(w[train_rows].mean()), 1e-8)
    monotonic_cst = np.zeros(len(names), dtype=np.int32)
    for feature_index in range(len(names)):
        auc_values = []
        for d in range(len(domain_names)):
            rows = (domain == d) & effective
            labels = y_bin[rows]
            if len(np.unique(labels)) > 1:
                auc_values.append(
                    float(
                        roc_auc_score(
                            labels, X[rows, feature_index]
                        )
                    )
                )
        if len(auc_values) == len(domain_names):
            if min(auc_values) >= 0.52:
                monotonic_cst[feature_index] = 1
            elif max(auc_values) <= 0.48:
                monotonic_cst[feature_index] = -1
    print(
        json.dumps(
            {
                "domains": domain_names,
        "action": args.action,
                "frames": int(len(delta)),
                "effective_frames": int(effective.sum()),
                "positive_effective_rate": float(y_bin[train_rows].mean()),
                "ungated": _domain_metrics(
                    delta, task_id, task_frames_eval, domain, effective
                ),
            },
            indent=2,
        ),
        flush=True,
    )
    specs = _make_specs(monotonic_cst)
    clf_thresholds = [
        0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9
    ]
    reg_thresholds = [
        -1.5, -1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0
    ]
    log_thresholds = [-0.5, -0.25, 0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
    report = {
        "feature_names": names,
        "dropped_features": sorted(drop),
        "requested_keep_features": sorted(keep),
        "skip_first_frame_domains": sorted(skip_domains),
        "label_margin": float(args.label_margin),
        "weight_mode": args.weight_mode,
        "monotonic_constraints": {
            name: int(value)
            for name, value in zip(names, monotonic_cst.tolist())
            if int(value) != 0
        },
        "models": {},
    }
    best_selected = None
    for name, (kind, target_mode, factory) in specs.items():
        target_all = _target_values(delta, target_mode)
        oof = np.full(len(delta), np.nan, dtype=np.float32)
        fold_models = []
        for fold in range(5):
            fit_rows = train_rows[frame_fold[train_rows] != fold]
            val_rows = train_rows[frame_fold[train_rows] == fold]
            model = _fit_one(
                kind,
                X[fit_rows],
                y_bin[fit_rows],
                target_all[fit_rows],
                w[fit_rows],
                factory,
            )
            oof[val_rows] = _predict(model, kind, X[val_rows])
            fold_models.append(model)
        if not np.isfinite(oof[train_rows]).all():
            raise RuntimeError(("missing OOF", name))
        auc = float(roc_auc_score(y_bin[train_rows], oof[train_rows]))
        # True leave-one-domain-out models.
        lodo_scores = {}
        for d in range(len(domain_names)):
            fit_rows = train_rows[domain[train_rows] != d]
            target_rows = np.flatnonzero((domain == d) & effective)
            lodo_model = _fit_one(
                kind,
                X[fit_rows],
                y_bin[fit_rows],
                target_all[fit_rows],
                w[fit_rows],
                factory,
            )
            lodo_scores[d] = _predict(lodo_model, kind, X[target_rows])
        if kind == "clf":
            thresholds = clf_thresholds
        elif target_mode == "signed_log":
            thresholds = log_thresholds
        else:
            thresholds = reg_thresholds
        scan = []
        for threshold in thresholds:
            oof_selected = effective & (oof >= threshold)
            oof_metrics = _domain_metrics(
                delta, task_id, task_frames_eval, domain, oof_selected
            )
            oof_selected_rate = {
                str(d): float(
                    np.mean(oof_selected[(domain == d) & usable])
                )
                for d in range(len(domain_names))
            }
            lodo_metrics = {}
            lodo_selected_rate = {}
            for d in range(len(domain_names)):
                target_rows = np.flatnonzero((domain == d) & effective)
                selected_local = lodo_scores[d] >= threshold
                selected_domain = effective & (domain == d)
                selected_domain[target_rows] = selected_local
                m = _domain_metrics(
                    delta,
                    task_id,
                    task_frames_eval,
                    domain,
                    selected_domain,
                )
                lodo_metrics[str(int(d))] = m[str(int(d))]
                lodo_selected_rate[str(int(d))] = float(
                    np.mean(
                        selected_domain[
                            (domain == d) & usable & base_effective
                        ]
                    )
                )
            oof_vals = [oof_metrics[str(d)] for d in range(len(domain_names))]
            lodo_vals = [lodo_metrics[str(d)] for d in range(len(domain_names))]
            scan.append(
                {
                    "threshold": float(threshold),
                    "oof": oof_metrics,
                    "lodo": lodo_metrics,
                    "oof_selected_rate": oof_selected_rate,
                    "lodo_selected_rate": lodo_selected_rate,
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
                -float(sum(r["lodo_selected_rate"].values())),
                -float(sum(r["oof_selected_rate"].values())),
                -abs(r["threshold"]),
            ),
        )
        report["models"][name] = {
            "kind": kind,
            "target_mode": target_mode,
            "auroc": auc,
            "threshold_scan": scan,
            "best": best_row,
        }
        selection_key = (
            best_row["min_lodo"],
            best_row["mean_lodo"],
            best_row["mean_oof"],
            -float(sum(best_row["lodo_selected_rate"].values())),
            -float(sum(best_row["oof_selected_rate"].values())),
        )
        if (
            best_selected is None
            or selection_key > best_selected["key"]
        ):
            best_selected = {
                "key": selection_key,
                "model": name,
                "kind": kind,
                "target_mode": target_mode,
                "threshold": float(best_row["threshold"]),
                "fold_models": fold_models,
                "report": best_row,
                "auc": auc,
            }
        print(
            json.dumps(
                {
                    "model": name,
                    "auroc": auc,
                    "best": best_row,
                }
            ),
            flush=True,
        )
    if best_selected is None:
        raise RuntimeError("no model")
    report["selected"] = {
        "model": best_selected["model"],
        "target_mode": best_selected["target_mode"],
        "threshold": best_selected["threshold"],
        "oof": best_selected["report"]["oof"],
        "lodo": best_selected["report"]["lodo"],
        "min_lodo": best_selected["report"]["min_lodo"],
        "mean_lodo": best_selected["report"]["mean_lodo"],
        "oof_selected_rate": best_selected["report"]["oof_selected_rate"],
        "lodo_selected_rate": best_selected["report"]["lodo_selected_rate"],
        "auroc": best_selected["auc"],
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "p2_cross_domain_gate_v3_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    joblib.dump(
        {
            "version": "p2_gate_v3_cross_domain",
            "model_name": best_selected["model"],
            "model_kind": best_selected["kind"],
            "target_mode": best_selected["target_mode"],
            "threshold": best_selected["threshold"],
            "feature_names": names,
            "fold_models": best_selected["fold_models"],
            "domains": domain_names,
            "action": args.action,
            "selected": report["selected"],
        },
        args.out_dir / "p2_gate_v3_bundle.joblib",
    )
    print(json.dumps(report["selected"], indent=2))


if __name__ == "__main__":
    main()
