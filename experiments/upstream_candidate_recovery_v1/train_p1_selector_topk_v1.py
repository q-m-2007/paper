#!/usr/bin/env python3
"""Fold-internal top-K feature selector for the P1 Fresh window decision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import train_p1_window_branch_selector_v1 as common
import train_p1_window_selector_v3 as v3


DEFAULT_OUTPUT = (
    common.REMOTE_RECOVERY
    / "ref_joint/p1_selector_topk_v1.json"
)


def balanced_macro_weight(
    data: dict[str, np.ndarray],
    indices: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    weight = data["window_weight"][indices].copy()
    positive = float(target.mean())
    if 0.0 < positive < 1.0:
        weight = np.where(
            target > 0.5,
            weight * 0.5 / positive,
            weight * 0.5 / (1.0 - positive),
        )
    return weight / max(float(weight.mean()), 1e-12)


def select_features(
    features: np.ndarray,
    train: np.ndarray,
    target: np.ndarray,
    top_k: int,
) -> np.ndarray:
    x = features[train].astype(np.float64)
    y = target.astype(np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean()
    numerator = x.T @ y
    denominator = np.sqrt(
        np.maximum((x * x).sum(axis=0), 1e-12)
        * max(float((y * y).sum()), 1e-12)
    )
    score = np.abs(numerator / denominator)
    # Penalize numerically unstable near-constant columns.
    score[np.std(x, axis=0) < 1e-8] = -1.0
    return np.argsort(-score, kind="mergesort")[:top_k]


def fit_predict(
    features: np.ndarray,
    data: dict[str, np.ndarray],
    train: np.ndarray,
    predict: np.ndarray,
    model_name: str,
    top_k: int,
) -> tuple[np.ndarray, list[int]]:
    target = (
        data["branch_mean_delta"][train, 1] > 0.5
    ).astype(np.int64)
    selected = select_features(features, train, target, top_k)
    x_train = features[train][:, selected]
    x_predict = features[predict][:, selected]
    weight = balanced_macro_weight(data, train, target)
    if model_name.startswith("logreg_"):
        c_value = float(model_name.split("_")[1][1:])
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=c_value,
                max_iter=4000,
                solver="lbfgs",
            ),
        )
        model.fit(
            x_train,
            target,
            logisticregression__sample_weight=weight,
        )
        score = model.predict_proba(x_predict)[:, 1]
    elif model_name == "et":
        model = ExtraTreesClassifier(
            n_estimators=500,
            max_depth=4,
            min_samples_leaf=30,
            max_features="sqrt",
            class_weight="balanced",
            random_state=0,
            n_jobs=32,
        )
        model.fit(x_train, target, sample_weight=weight)
        score = model.predict_proba(x_predict)[:, 1]
    elif model_name == "rf":
        model = RandomForestClassifier(
            n_estimators=500,
            max_depth=5,
            min_samples_leaf=25,
            max_features="sqrt",
            class_weight="balanced",
            random_state=0,
            n_jobs=32,
        )
        model.fit(x_train, target, sample_weight=weight)
        score = model.predict_proba(x_predict)[:, 1]
    elif model_name == "hgb":
        model = HistGradientBoostingClassifier(
            max_iter=160,
            learning_rate=0.05,
            max_leaf_nodes=7,
            min_samples_leaf=30,
            l2_regularization=3.0,
            early_stopping=False,
            random_state=0,
        )
        model.fit(x_train, target, sample_weight=weight)
        score = model.predict_proba(x_predict)[:, 1]
    else:
        raise ValueError(model_name)
    return (
        np.asarray(score, dtype=np.float32),
        selected.astype(np.int64).tolist(),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    data = v3.load_data(
        common.DEFAULT_CACHE,
        common.DEFAULT_PACKED,
        v3.TRAJECTORY,
    )
    features = v3.feature_matrix(data, "fresh_top")
    indices = np.flatnonzero(np.isin(data["folds"], [1, 2, 3, 4]))
    test0 = np.flatnonzero(data["folds"] == 0)
    all_train = np.flatnonzero(np.isin(data["folds"], [1, 2, 3, 4]))
    configs = [
        ("logreg_c0.01", 8),
        ("logreg_c0.01", 16),
        ("logreg_c0.01", 32),
        ("logreg_c0.01", 64),
        ("logreg_c0.1", 16),
        ("logreg_c0.1", 32),
        ("logreg_c0.1", 64),
        ("logreg_c1.0", 32),
        ("et", 16),
        ("et", 32),
        ("et", 64),
        ("et", 128),
        ("rf", 32),
        ("rf", 64),
        ("hgb", 32),
        ("hgb", 64),
    ]
    report = {
        "protocol": {
            "selection_folds": [1, 2, 3, 4],
            "acceptance_fold": 0,
            "feature_selection": "train-fold correlation only",
        },
        "configs": {},
    }
    for model_name, top_k in configs:
        key = f"{model_name}_k{top_k}"
        print(f"[crossfit] {key}", flush=True)
        oof_score = np.full(len(data["folds"]), np.nan, dtype=np.float32)
        for held in [1, 2, 3, 4]:
            train = np.flatnonzero(
                np.isin(
                    data["folds"],
                    [fold for fold in [1, 2, 3, 4] if fold != held],
                )
            )
            predict = np.flatnonzero(data["folds"] == held)
            score, _ = fit_predict(
                features, data, train, predict, model_name, top_k
            )
            oof_score[predict] = score
        proposed = np.ones(len(data["folds"]), dtype=np.int64)
        calibration = common.select_threshold(
            data,
            indices,
            oof_score,
            proposed,
            0.12,
            0.45,
        )
        oof = common.evaluate_policy(
            data,
            indices,
            oof_score,
            proposed,
            calibration["threshold"],
        )
        fold0_score, selected = fit_predict(
            features, data, all_train, test0, model_name, top_k
        )
        fold0 = common.evaluate_policy(
            data,
            test0,
            fold0_score,
            proposed[test0],
            calibration["threshold"],
        )
        report["configs"][key] = {
            "model": model_name,
            "top_k": top_k,
            "calibration": calibration,
            "oof_folds1to4": oof,
            "fold0_same_threshold": fold0,
            "fold0_selected_feature_indices": selected,
        }
        print(
            json.dumps(
                {
                    "config": key,
                    "oof_delta": oof["delta_jf"],
                    "worst_fold": oof["worst_fold_delta"],
                    "switches": oof["selected_windows"],
                    "fold0_delta": fold0["delta_jf"],
                    "fold0_switches": fold0["selected_windows"],
                }
            ),
            flush=True,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
