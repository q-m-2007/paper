#!/usr/bin/env python3
"""Train and validate the low-dimensional P2-B v2 marginal verifier."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
REPORT_ROOT = DOC_ROOT / "reports/P2_GENERALIZATION_V4"
TABLE_PATH = REPORT_ROOT / "out/b_v2_feature_tables.npz"
OUT = REPORT_ROOT / "out/b_v2_shadow_report.json"
MODEL_OUT = REPORT_ROOT / "out/b_v2_model_v1.joblib"
DOMAINS = ("train529", "fresh70", "davis", "ytvos")
MODEL_NAMES = [
    "ridge",
    "logistic",
]


def load_tables() -> tuple[dict[str, dict], list[str]]:
    z = np.load(TABLE_PATH, allow_pickle=True)
    domains = {}
    for domain in DOMAINS:
        prefix = f"{domain}__"
        domains[domain] = {
            key[len(prefix) :]: z[key]
            for key in z.files
            if key.startswith(prefix)
        }
    names = [str(x) for x in z["feature_names"]]
    return domains, names


def task_denom(record: dict, domain: str) -> np.ndarray:
    denom = record["task_frames"].astype(np.float64)
    if domain == "ytvos":
        denom = np.maximum(denom - 1.0, 1.0)
    return denom


def policy_delta(record: dict, keep: np.ndarray, domain: str) -> float:
    denom = task_denom(record, domain)
    contribution = (
        keep.astype(np.float64)
        * record["gain"].astype(np.float64)
        / denom[record["task"]]
    )
    per_task = np.bincount(
        record["task"],
        weights=contribution,
        minlength=len(denom),
    )
    return float(per_task.mean())


def score_metrics(
    record: dict,
    keep: np.ndarray,
    score: np.ndarray,
    domain: str,
) -> dict:
    effective = record["e_area"] > 0
    selected = keep & effective
    gain = record["gain"]
    old = record["current_b_selected"].astype(bool) & effective
    denom = task_denom(record, domain)
    contrib = (
        selected.astype(np.float64)
        * gain.astype(np.float64)
        / denom[record["task"]]
    )
    old_contrib = (
        old.astype(np.float64)
        * gain.astype(np.float64)
        / denom[record["task"]]
    )
    scored = effective & (score > -1e5)
    y = (gain[scored] > 0).astype(np.int8)
    return {
        "effective_candidates": int(effective.sum()),
        "selected": int(selected.sum()),
        "selected_fraction": float(
            selected.sum() / max(1, effective.sum())
        ),
        "delta_vs_p1": float(
            np.bincount(
                record["task"],
                weights=contrib,
                minlength=len(denom),
            ).mean()
        ),
        "current_b_proxy_delta": float(
            np.bincount(
                record["task"],
                weights=old_contrib,
                minlength=len(denom),
            ).mean()
        ),
        "selected_gain_mean": (
            float(gain[selected].mean())
            if selected.any()
            else None
        ),
        "selected_positive_rate": (
            float((gain[selected] > 0).mean())
            if selected.any()
            else None
        ),
        "selected_harm5_rate": (
            float((gain[selected] <= -5).mean())
            if selected.any()
            else None
        ),
        "auroc_effective": (
            float(roc_auc_score(y, score[scored]))
            if len(np.unique(y)) == 2
            else None
        ),
        "flip_rate_vs_current": float(
            np.mean(selected != old)
        ),
        "new_only": int((selected & ~old).sum()),
        "old_only": int((old & ~selected).sum()),
    }


def make_model(kind: str, value: float):
    if kind == "ridge":
        return make_pipeline(
            StandardScaler(),
            Ridge(alpha=float(value)),
        )
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=float(value),
            max_iter=4000,
            solver="lbfgs",
        ),
    )


def fit_predict(
    kind: str,
    value: float,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    w_fit: np.ndarray,
    x_pred: np.ndarray,
) -> np.ndarray:
    model = make_model(kind, value)
    model.fit(x_fit, y_fit, **{f"{model.steps[-1][0]}__sample_weight": w_fit})
    if kind == "ridge":
        return model.predict(x_pred).astype(np.float32)
    return model.predict_proba(x_pred)[:, 1].astype(np.float32)


def main() -> None:
    domains, names = load_tables()
    source = domains["train529"]
    effective = source["e_area"] > 0
    train_mask = effective & (np.abs(source["gain"]) >= 0.01)
    x = source["x"][train_mask].astype(np.float32)
    gain = source["gain"][train_mask].astype(np.float32)
    video = source["video"][train_mask].astype(str)
    task = source["task"][train_mask].astype(np.int64)
    frames = task_denom(source, "train529")
    denom = frames[source["task"][train_mask]]
    row_weight = (1.0 / denom).astype(np.float64)
    row_weight /= max(float(row_weight.mean()), 1e-8)
    y_binary = (gain > 0).astype(np.int8)
    y_gain = np.clip(gain, -50.0, 50.0).astype(np.float64)
    magnitude_weight = (
        np.minimum(np.abs(gain), 50.0) / denom
    ).astype(np.float64)
    magnitude_weight /= max(
        float(magnitude_weight.mean()), 1e-8
    )

    budget = int(
        (
            source["current_b_selected"].astype(bool)
            & effective
        ).sum()
    )
    if budget <= 0:
        raise ValueError("empty current B budget")
    rate = budget / int(effective.sum())

    # Selection uses only source OOF predictions and source labels.
    grid = {
        "ridge": [1.0, 3.0, 10.0, 30.0, 100.0],
        "logistic": [0.01, 0.03, 0.1, 0.3, 1.0],
    }
    trainable_indices = np.flatnonzero(train_mask)

    models = []
    for kind in MODEL_NAMES:
        for value in grid[kind]:
            oof_train = np.zeros(len(x), dtype=np.float32)
            for fold, (fit, val) in enumerate(
                GroupKFold(n_splits=5).split(x, y_binary, video)
            ):
                if kind == "ridge":
                    pred = fit_predict(
                        kind,
                        value,
                        x[fit],
                        y_gain[fit],
                        row_weight[fit],
                        x[val],
                    )
                else:
                    pred = fit_predict(
                        kind,
                        value,
                        x[fit],
                        y_binary[fit],
                        magnitude_weight[fit],
                        x[val],
                    )
                oof_train[val] = pred
            order = np.argsort(oof_train)[::-1]
            keep_train = np.zeros(len(x), dtype=bool)
            keep_train[order[:budget]] = True
            keep_all = np.zeros(len(source["gain"]), dtype=bool)
            keep_all[trainable_indices[keep_train]] = True
            source_score = np.full(
                len(source["gain"]), -1e6, dtype=np.float32
            )
            source_score[trainable_indices] = oof_train
            delta = policy_delta(source, keep_all, "train529")
            model_score = score_metrics(source, keep_all, source_score, "train529")
            models.append(
                {
                    "kind": kind,
                    "value": float(value),
                    "threshold": float(np.min(oof_train[keep_train])),
                    "source_oof_delta": delta,
                    "source_oof_auroc_effective": model_score[
                        "auroc_effective"
                    ],
                    "source_selected_positive": model_score[
                        "selected_positive_rate"
                    ],
                    "source_selected_harm5": model_score[
                        "selected_harm5_rate"
                    ],
                }
            )

    models.sort(
        key=lambda row: (
            row["source_oof_delta"],
            row["source_oof_auroc_effective"],
        ),
        reverse=True,
    )
    chosen = models[0]
    kind = chosen["kind"]
    value = chosen["value"]
    # Refit the selected source-only configuration on all train529 rows.
    if kind == "ridge":
        full_model = make_model(kind, value)
        full_model.fit(
            x,
            y_gain,
            ridge__sample_weight=row_weight,
        )
    else:
        full_model = make_model(kind, value)
        full_model.fit(
            x,
            y_binary,
            logisticregression__sample_weight=magnitude_weight,
        )
    joblib.dump(full_model, MODEL_OUT)

    def serve_score(x_values: np.ndarray) -> np.ndarray:
        if kind == "ridge":
            return full_model.predict(x_values).astype(np.float32)
        return full_model.predict_proba(x_values)[:, 1].astype(np.float32)

    # Recreate the exact OOF predictions for reporting and thresholding.
    oof_train = np.zeros(len(x), dtype=np.float32)
    for fit, val in GroupKFold(n_splits=5).split(x, y_binary, video):
        if kind == "ridge":
            pred = fit_predict(
                kind, value, x[fit], y_gain[fit], row_weight[fit], x[val]
            )
        else:
            pred = fit_predict(
                kind,
                value,
                x[fit],
                y_binary[fit],
                magnitude_weight[fit],
                x[val],
            )
        oof_train[val] = pred
    order = np.argsort(oof_train)[::-1]
    keep_train = np.zeros(len(x), dtype=bool)
    keep_train[order[:budget]] = True
    threshold = float(np.min(oof_train[keep_train]))
    source_full_eff = serve_score(
        source["x"][effective].astype(np.float32)
    )
    full_order = np.argsort(source_full_eff)[::-1]
    full_keep_eff = np.zeros(len(source_full_eff), dtype=bool)
    full_keep_eff[full_order[:budget]] = True
    threshold_full = float(
        np.min(source_full_eff[full_keep_eff])
    )
    oof_keep = np.zeros(len(source["gain"]), dtype=bool)
    oof_keep[trainable_indices[keep_train]] = True

    report = {
        "version": "p2-b-v2-shadow-v1",
        "protocol": {
            "strict_causal_k": 8,
            "source_only_fit": True,
            "source_split": "5-fold video-group OOF",
            "target_threshold_tuning": False,
            "v4_read": False,
            "extra223_read": False,
        },
        "features": names,
        "training": {
            "rows": int(len(x)),
            "effective_candidates": int(effective.sum()),
            "selection_budget_rate": float(rate),
            "selection_budget_rows": int(budget),
            "model_family": kind,
            "model_value": float(value),
            "threshold_oof": threshold,
            "threshold_full": threshold_full,
            "source_oof_delta": float(
                policy_delta(source, oof_keep, "train529")
            ),
            "current_b_source_proxy_delta": float(
                policy_delta(
                    source,
                    source["current_b_selected"].astype(bool)
                    & effective,
                    "train529",
                )
            ),
            "candidate_models": models,
        },
        "targets": {},
    }
    if hasattr(full_model, "steps"):
        coef = full_model.steps[-1][1].coef_.reshape(-1)
        intercept = float(
            np.asarray(full_model.steps[-1][1].intercept_).reshape(-1)[0]
        )
        report["training"]["coefficients"] = {
            name: float(value)
            for name, value in zip(names, coef)
        }
        report["training"]["intercept"] = intercept
    source_score_full = np.full(
        len(source["gain"]), -1e6, dtype=np.float32
    )
    source_score_full[trainable_indices] = oof_train
    report["source_oof"] = score_metrics(
        source,
        oof_keep,
        source_score_full,
        "train529",
    )
    for domain in DOMAINS:
        record = domains[domain]
        eff = record["e_area"] > 0
        if domain == "train529":
            score = source_score_full
            keep = oof_keep
        else:
            score = np.full(len(record["gain"]), -1e6, dtype=np.float32)
            if eff.any():
                score[eff] = serve_score(
                    record["x"][eff].astype(np.float32)
                )
            keep = eff & (score >= threshold_full)
        report["targets"][domain] = score_metrics(
            record, keep, score, domain
        )
        if domain != "train529":
            report["targets"][domain]["threshold"] = threshold_full

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(
        {
            "training": report["training"],
            "targets": report["targets"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
