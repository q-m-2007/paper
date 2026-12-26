#!/usr/bin/env python3
"""Source-stable, sign-constrained linear P2-B v2 shadow."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from train_b_v2_shadow_v1 import (
    DOMAINS,
    REPORT_ROOT,
    policy_delta,
    score_metrics,
    task_denom,
)


OUT = REPORT_ROOT / "out/b_v2_monotonic_shadow_report.json"
MODEL_OUT = REPORT_ROOT / "out/b_v2_monotonic_model_v1.joblib"
TABLE_PATH = REPORT_ROOT / "out/b_v2_feature_tables_v5.npz"
SEED = 20261226


def load_tables() -> tuple[dict[str, dict], list[str]]:
    z = np.load(TABLE_PATH, allow_pickle=True)
    output = {}
    for domain in DOMAINS:
        prefix = f"{domain}__"
        output[domain] = {
            key[len(prefix) :]: z[key]
            for key in z.files
            if key.startswith(prefix)
        }
    names = [str(x) for x in z["feature_names_v5"]]
    return output, names


def stable_source_features(
    x: np.ndarray,
    y: np.ndarray,
    video: np.ndarray,
    names: list[str],
) -> tuple[list[int], list[int]]:
    folds = GroupKFold(n_splits=5).split(x, y, video)
    folds = list(folds)
    selected_rows = []
    diagnostics = {}
    for col, name in enumerate(names):
        aucs = []
        for _, val in folds:
            if len(np.unique(y[val])) < 2:
                aucs.append(0.5)
            else:
                aucs.append(float(roc_auc_score(y[val], x[val, col])))
        mean_auc = float(np.mean(aucs))
        positive = mean_auc > 0.53 and all(value > 0.48 for value in aucs)
        negative = mean_auc < 0.47 and all(value < 0.52 for value in aucs)
        diagnostics[name] = aucs
        if positive:
            selected_rows.append((abs(mean_auc - 0.5), col, 1))
        elif negative:
            selected_rows.append((abs(mean_auc - 0.5), col, -1))
    selected_rows.sort(reverse=True)
    selected_rows = selected_rows[:12]
    selected = [col for _, col, _ in selected_rows]
    signs = [sign for _, _, sign in selected_rows]
    return selected, signs, diagnostics


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def fit_monotonic_logistic(
    x: np.ndarray,
    y: np.ndarray,
    weight: np.ndarray,
    l2: float,
) -> tuple[np.ndarray, float]:
    n, d = x.shape
    w0 = np.zeros(d + 1, dtype=np.float64)
    w0[-1] = float(
        np.log(
            max(1e-6, np.average(y, weights=weight))
            / max(
                1e-6,
                1.0 - np.average(y, weights=weight),
            )
        )
    )

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        coef = theta[:d]
        bias = theta[d]
        logits = x @ coef + bias
        # log(1 + exp(z)) - y*z in a numerically stable form.
        nll = np.logaddexp(0.0, logits) - y * logits
        loss = float(np.mean(weight * nll) + 0.5 * l2 * np.sum(coef * coef))
        residual = weight * (sigmoid(logits) - y)
        grad_coef = (x.T @ residual) / n + l2 * coef
        grad_bias = float(np.mean(residual))
        return loss, np.r_[grad_coef, grad_bias]

    bounds = [(0.0, None)] * d + [(None, None)]
    result = minimize(
        objective,
        w0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(("monotonic logistic failed", result.message))
    return result.x[:d].astype(np.float64), float(result.x[d])


def fit_monotonic_ridge(
    x: np.ndarray,
    y: np.ndarray,
    weight: np.ndarray,
    l2: float,
) -> tuple[np.ndarray, float]:
    n, d = x.shape
    mean_target = float(np.average(y, weights=weight))
    theta0 = np.r_[np.zeros(d, dtype=np.float64), mean_target]

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        coef = theta[:d]
        bias = theta[d]
        residual = x @ coef + bias - y
        loss = float(
            np.mean(weight * residual * residual)
            + 0.5 * l2 * np.sum(coef * coef)
        )
        grad_coef = 2.0 * (x.T @ (weight * residual)) / n + l2 * coef
        grad_bias = float(2.0 * np.mean(weight * residual))
        return loss, np.r_[grad_coef, grad_bias]

    result = minimize(
        objective,
        theta0,
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.0, None)] * d + [(None, None)],
        options={"maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(("monotonic ridge failed", result.message))
    return result.x[:d].astype(np.float64), float(result.x[d])


def fit_predict_fold(
    kind: str,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    w_fit: np.ndarray,
    x_pred: np.ndarray,
    l2: float,
) -> np.ndarray:
    scaler = StandardScaler()
    xf = scaler.fit_transform(x_fit)
    if kind == "logistic":
        coef, bias = fit_monotonic_logistic(xf, y_fit, w_fit, l2)
        raw = sigmoid(scaler.transform(x_pred) @ coef + bias)
    else:
        coef, bias = fit_monotonic_ridge(xf, y_fit, w_fit, l2)
        raw = scaler.transform(x_pred) @ coef + bias
    return raw.astype(np.float32)


def main() -> None:
    domains, names = load_tables()
    source = domains["train529"]
    effective = source["e_area"] > 0
    trainable = effective & (np.abs(source["gain"]) >= 0.01)
    x_all = source["x_v5"][trainable].astype(np.float32)
    gain = source["gain"][trainable].astype(np.float32)
    video = source["video"][trainable].astype(str)
    y_binary = (gain > 0).astype(np.int8)
    y_gain = np.clip(gain, -50.0, 50.0).astype(np.float64)

    selected, signs, diagnostics = stable_source_features(
        x_all, y_binary, video, names
    )
    if not selected:
        raise RuntimeError("no source-stable features")
    feature_names = [names[index] for index in selected]
    x_oriented = np.column_stack(
        [
            x_all[:, index] * sign
            for index, sign in zip(selected, signs)
        ]
    ).astype(np.float32)

    task = source["task"][trainable].astype(np.int64)
    denom = task_denom(source, "train529")[task]
    magnitude_weight = (
        np.minimum(np.abs(gain), 50.0) / denom
    ).astype(np.float64)
    magnitude_weight /= max(float(magnitude_weight.mean()), 1e-8)

    budget = int(
        (
            source["current_b_selected"].astype(bool)
            & effective
        ).sum()
    )
    if budget <= 0:
        raise RuntimeError("empty source budget")

    lambdas = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
    candidates = []
    folds = list(
        GroupKFold(n_splits=5).split(
            x_oriented, y_binary, video
        )
    )
    trainable_indices = np.flatnonzero(trainable)

    for kind in ("logistic", "ridge"):
        target_train = y_binary if kind == "logistic" else y_gain
        weight_train = (
            magnitude_weight if kind == "logistic" else magnitude_weight
        )
        for l2 in lambdas:
            oof = np.zeros(len(x_oriented), dtype=np.float32)
            for fit, val in folds:
                oof[val] = fit_predict_fold(
                    kind,
                    x_oriented[fit],
                    target_train[fit],
                    weight_train[fit],
                    x_oriented[val],
                    l2,
                )
            order = np.argsort(oof)[::-1]
            keep_train = np.zeros(len(oof), dtype=bool)
            keep_train[order[:budget]] = True
            keep_all = np.zeros(len(source["gain"]), dtype=bool)
            keep_all[trainable_indices[keep_train]] = True
            score_full = np.full(
                len(source["gain"]), -1e6, dtype=np.float32
            )
            score_full[trainable_indices] = oof
            metrics = score_metrics(
                source, keep_all, score_full, "train529"
            )
            candidates.append(
                {
                    "kind": kind,
                    "l2": float(l2),
                    "threshold_oof": float(np.min(oof[keep_train])),
                    "source_oof_delta": float(
                        policy_delta(source, keep_all, "train529")
                    ),
                    "source_oof_auroc": metrics["auroc_effective"],
                    "source_selected_positive": metrics[
                        "selected_positive_rate"
                    ],
                    "source_selected_harm5": metrics[
                        "selected_harm5_rate"
                    ],
                }
            )
    candidates.sort(
        key=lambda row: (
            row["source_oof_delta"],
            row["source_oof_auroc"],
        ),
        reverse=True,
    )
    chosen = candidates[0]
    kind = chosen["kind"]
    l2 = float(chosen["l2"])

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_oriented)
    if kind == "logistic":
        coef, bias = fit_monotonic_logistic(
            x_scaled, y_binary, magnitude_weight, l2
        )
    else:
        coef, bias = fit_monotonic_ridge(
            x_scaled, y_gain, magnitude_weight, l2
        )

    def serve(x_value: np.ndarray) -> np.ndarray:
        z = scaler.transform(x_value) @ coef + bias
        if kind == "logistic":
            z = sigmoid(z)
        return z.astype(np.float32)

    # Rebuild OOF for the chosen model.
    oof = np.zeros(len(x_oriented), dtype=np.float32)
    for fit, val in folds:
        oof[val] = fit_predict_fold(
            kind,
            x_oriented[fit],
            y_binary[fit] if kind == "logistic" else y_gain[fit],
            magnitude_weight[fit],
            x_oriented[val],
            l2,
        )
    order = np.argsort(oof)[::-1]
    keep_train = np.zeros(len(oof), dtype=bool)
    keep_train[order[:budget]] = True
    keep_all = np.zeros(len(source["gain"]), dtype=bool)
    keep_all[trainable_indices[keep_train]] = True
    source_eff_mask = effective
    source_eff_x = np.column_stack(
        [
            source["x_v5"][source_eff_mask][:, index] * sign
            for index, sign in zip(selected, signs)
        ]
    ).astype(np.float32)
    source_full_score = serve(source_eff_x)
    full_order = np.argsort(source_full_score)[::-1]
    full_keep = np.zeros(len(source_full_score), dtype=bool)
    full_keep[full_order[:budget]] = True
    threshold_full = float(
        np.min(source_full_score[full_keep])
    )

    model_payload = {
        "version": "p2-b-v2-monotonic-v1",
        "model_kind": kind,
        "raw_feature_names": feature_names,
        "signs": signs,
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
        "coef": coef,
        "bias": bias,
        "l2": l2,
        "threshold": threshold_full,
    }
    joblib.dump(model_payload, MODEL_OUT)

    report = {
        "version": "p2-b-v2-monotonic-shadow-v1",
        "protocol": {
            "strict_causal_k": 8,
            "source_only_fit": True,
            "source_split": "5-fold video-group OOF",
            "target_threshold_tuning": False,
            "v4_read": False,
            "extra223_read": False,
        },
        "feature_selection": {
                "rule": (
                    "mean source fold AUROC >0.53 with every fold >0.48 "
                    "or mean <0.47 with every fold <0.52; capped at "
                    "top 12 by source AUC margin"
                ),
            "selected": feature_names,
            "signs": signs,
            "fold_aurocs": {
                name: diagnostics[name] for name in feature_names
            },
        },
        "training": {
            "rows": int(len(x_oriented)),
            "selection_budget_rows": int(budget),
            "selection_budget_rate": float(
                budget / int(effective.sum())
            ),
            "l2": l2,
            "model_kind": kind,
            "threshold_full": threshold_full,
            "coef": {
                name: float(value)
                for name, value in zip(feature_names, coef)
            },
            "bias": bias,
            "source_oof_delta": float(
                policy_delta(source, keep_all, "train529")
            ),
            "current_b_source_proxy_delta": float(
                policy_delta(
                    source,
                    source["current_b_selected"].astype(bool)
                    & effective,
                    "train529",
                )
            ),
            "candidates": candidates,
        },
        "targets": {},
    }
    # Use the exact OOF score vector for source AUROC reporting.
    source_oof_score = np.full(
        len(source["gain"]), -1e6, dtype=np.float32
    )
    source_oof_score[trainable_indices] = oof
    report["source_oof"] = score_metrics(
        source, keep_all, source_oof_score, "train529"
    )

    for domain in DOMAINS:
        record = domains[domain]
        eff = record["e_area"] > 0
        if domain == "train529":
            report["targets"][domain] = report["source_oof"]
            continue
        score = np.full(len(record["gain"]), -1e6, dtype=np.float32)
        if eff.any():
            x_eff = np.column_stack(
                [
                    record["x_v5"][eff][:, index] * sign
                    for index, sign in zip(selected, signs)
                ]
            ).astype(np.float32)
            score[eff] = serve(x_eff)
        keep = eff & (score >= threshold_full)
        report["targets"][domain] = score_metrics(
            record, keep, score, domain
        )
        report["targets"][domain]["threshold"] = threshold_full

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(
        {
            "feature_selection": report["feature_selection"],
            "training": report["training"],
            "targets": report["targets"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
