#!/usr/bin/env python3
"""Strict-causal P1 window selector with K=8 trajectory features."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import train_p1_window_branch_selector_v1 as common
import train_p1_window_selector_v2 as v2


REMOTE_RECOVERY = common.REMOTE_RECOVERY
TRAJECTORY = (
    REMOTE_RECOVERY
    / "ref_joint/p1_branch_trajectory_features_v1.npz"
)
DEFAULT_OUTPUT = (
    REMOTE_RECOVERY
    / "ref_joint/p1_window_selector_v3.json"
)


@dataclass(frozen=True)
class V3Config:
    name: str
    learner: str
    feature_mode: str
    depth: int | None
    leaf: int
    max_features: str | float
    class_weight: str | None
    sample_weight: str
    c_value: float = 0.1
    iterations: int = 200
    seed: int = 0

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def load_data(
    cache_path: Path,
    packed_path: Path,
    trajectory_path: Path,
) -> dict[str, np.ndarray]:
    data = v2.load_data(cache_path, packed_path)
    with np.load(trajectory_path, allow_pickle=False) as traj:
        features = traj["trajectory_features"].astype(np.float32)
        meta = traj["meta"].astype(np.int64)
    if not np.array_equal(meta, data["meta"]):
        raise RuntimeError("trajectory/meta mismatch")
    data["traj"] = features
    data["all_branch"] = np.concatenate(
        [data["x"], data["flow"], features], axis=-1
    ).astype(np.float32)
    return data


def feature_matrix(
    data: dict[str, np.ndarray],
    mode: str,
    branch: int | None = None,
) -> np.ndarray:
    all_branch = data["all_branch"]
    traj = data["traj"]
    x = data["x"]
    flow = data["flow"]
    base = data["base_features"]
    if mode == "pointwise":
        if branch is None:
            return all_branch.reshape(len(all_branch), -1)
        return all_branch[:, branch]
    if mode == "fresh_traj":
        fresh = traj[:, 1]
        anchor = traj[:, 0]
        box1 = traj[:, 2]
        box2 = traj[:, 3]
        return np.concatenate(
            [
                fresh,
                anchor,
                fresh - anchor,
                fresh - box1,
                fresh - box2,
                flow[:, 1],
                flow[:, 0],
                flow[:, 1] - flow[:, 0],
                base,
            ],
            axis=1,
        ).astype(np.float32)
    if mode == "fresh_top":
        fresh = all_branch[:, 1]
        anchor = all_branch[:, 0]
        other = np.maximum(all_branch[:, 2], all_branch[:, 3])
        return np.concatenate(
            [
                fresh,
                fresh - anchor,
                fresh - other,
                base,
            ],
            axis=1,
        ).astype(np.float32)
    if mode == "fresh_x":
        fresh = x[:, 1]
        anchor = x[:, 0]
        other = np.maximum(x[:, 2], x[:, 3])
        return np.concatenate(
            [
                fresh,
                fresh - anchor,
                fresh - other,
                base,
            ],
            axis=1,
        ).astype(np.float32)
    if mode == "fresh_identity":
        fresh = np.concatenate(
            [
                traj[:, 1, 49:],
                flow[:, 1],
                x[:, 1],
            ],
            axis=1,
        )
        anchor = np.concatenate(
            [traj[:, 0, 49:], flow[:, 0], x[:, 0]], axis=1
        )
        other = np.maximum(
            np.concatenate(
                [traj[:, 2, 49:], flow[:, 2], x[:, 2]], axis=1
            ),
            np.concatenate(
                [traj[:, 3, 49:], flow[:, 3], x[:, 3]], axis=1
            ),
        )
        return np.concatenate(
            [fresh, fresh - anchor, fresh - other, base], axis=1
        ).astype(np.float32)
    if mode == "all_flat":
        return np.concatenate(
            [all_branch.reshape(len(all_branch), -1), base], axis=1
        ).astype(np.float32)
    raise ValueError(mode)


def weights(
    data: dict[str, np.ndarray],
    indices: np.ndarray,
    mode: str,
    target: np.ndarray | None = None,
) -> np.ndarray:
    weight = (
        data["window_weight"][indices].copy()
        if mode == "macro"
        else np.ones(len(indices), dtype=np.float64)
    )
    if target is not None:
        # Balance the binary decision after preserving expression weighting.
        positive = float(target.mean())
        if 0.0 < positive < 1.0:
            weight = np.where(
                target > 0.5,
                weight * 0.5 / positive,
                weight * 0.5 / (1.0 - positive),
            )
    return weight / max(float(weight.mean()), 1e-12)


def fit_predict_fresh_cls(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_predict: np.ndarray,
    config: V3Config,
    sample_weight: np.ndarray,
) -> np.ndarray:
    if config.learner == "et_cls":
        model = ExtraTreesClassifier(
            n_estimators=400,
            max_depth=config.depth,
            min_samples_leaf=config.leaf,
            max_features=config.max_features,
            class_weight=config.class_weight,
            random_state=config.seed,
            n_jobs=32,
        )
        model.fit(x_train, y_train, sample_weight=sample_weight)
        return model.predict_proba(x_predict)[:, 1]
    if config.learner == "rf_cls":
        model = RandomForestClassifier(
            n_estimators=400,
            max_depth=config.depth,
            min_samples_leaf=config.leaf,
            max_features=config.max_features,
            class_weight=config.class_weight,
            random_state=config.seed,
            n_jobs=32,
        )
        model.fit(x_train, y_train, sample_weight=sample_weight)
        return model.predict_proba(x_predict)[:, 1]
    if config.learner == "hgb_cls":
        model = HistGradientBoostingClassifier(
            max_iter=config.iterations,
            learning_rate=0.05,
            max_leaf_nodes=config.depth,
            min_samples_leaf=config.leaf,
            l2_regularization=2.0,
            early_stopping=False,
            random_state=config.seed,
        )
        model.fit(x_train, y_train, sample_weight=sample_weight)
        return model.predict_proba(x_predict)[:, 1]
    if config.learner == "logreg":
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=config.c_value,
                max_iter=4000,
                class_weight=config.class_weight,
                solver="lbfgs",
            ),
        )
        model.fit(
            x_train,
            y_train,
            logisticregression__sample_weight=sample_weight,
        )
        return model.predict_proba(x_predict)[:, 1]
    raise ValueError(config.learner)


def fit_predict_regressor(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_predict: np.ndarray,
    config: V3Config,
    sample_weight: np.ndarray,
) -> np.ndarray:
    if config.learner == "et_reg":
        model = ExtraTreesRegressor(
            n_estimators=400,
            max_depth=config.depth,
            min_samples_leaf=config.leaf,
            max_features=config.max_features,
            random_state=config.seed,
            n_jobs=32,
        )
    elif config.learner == "rf_reg":
        model = RandomForestRegressor(
            n_estimators=400,
            max_depth=config.depth,
            min_samples_leaf=config.leaf,
            max_features=config.max_features,
            random_state=config.seed,
            n_jobs=32,
        )
    elif config.learner == "hgb_reg":
        model = HistGradientBoostingRegressor(
            max_iter=config.iterations,
            learning_rate=0.05,
            max_leaf_nodes=config.depth,
            min_samples_leaf=config.leaf,
            l2_regularization=2.0,
            early_stopping=False,
            random_state=config.seed,
        )
    else:
        raise ValueError(config.learner)
    model.fit(x_train, y_train, sample_weight=sample_weight)
    return model.predict(x_predict)


def fit_predict(
    data: dict[str, np.ndarray],
    config: V3Config,
    train_indices: np.ndarray,
    predict_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if config.feature_mode == "pointwise":
        branch_scores = np.zeros(
            (len(predict_indices), 4), dtype=np.float64
        )
        for branch in range(4):
            x_train = feature_matrix(data, "pointwise", branch)[train_indices]
            x_predict = feature_matrix(data, "pointwise", branch)[
                predict_indices
            ]
            if config.learner.endswith("_cls"):
                target = (
                    data["branch_mean_delta"][train_indices, branch]
                    > 0.5
                ).astype(np.int64)
                weight = weights(
                    data, train_indices, config.sample_weight, target
                )
                branch_scores[:, branch] = fit_predict_fresh_cls(
                    x_train,
                    target,
                    x_predict,
                    config,
                    weight,
                )
            else:
                target = np.clip(
                    data["branch_mean_delta"][train_indices, branch],
                    -30.0,
                    30.0,
                )
                weight = weights(
                    data, train_indices, config.sample_weight
                )
                branch_scores[:, branch] = fit_predict_regressor(
                    x_train,
                    target,
                    x_predict,
                    config,
                    weight,
                )
        proposed = branch_scores.argmax(axis=1)
        ordered = np.sort(branch_scores, axis=1)
        return (
            (ordered[:, -1] - ordered[:, -2]).astype(np.float32),
            proposed.astype(np.int64),
        )

    features = feature_matrix(data, config.feature_mode)
    x_train = features[train_indices]
    x_predict = features[predict_indices]
    target_raw = data["branch_mean_delta"][train_indices, 1]
    if config.learner.endswith("_cls") or config.learner == "logreg":
        target = (target_raw > 0.5).astype(np.int64)
        weight = weights(
            data, train_indices, config.sample_weight, target
        )
        score = fit_predict_fresh_cls(
            x_train, target, x_predict, config, weight
        )
    else:
        target = np.clip(target_raw, -30.0, 30.0).astype(np.float32)
        weight = weights(data, train_indices, config.sample_weight)
        score = fit_predict_regressor(
            x_train, target, x_predict, config, weight
        )
    return (
        np.asarray(score, dtype=np.float32),
        np.ones(len(predict_indices), dtype=np.int64),
    )


def make_configs() -> list[V3Config]:
    return [
        V3Config(
            "point_et_d5_l20_bal",
            "et_cls",
            "pointwise",
            5,
            20,
            "sqrt",
            "balanced",
            "macro",
            seed=0,
        ),
        V3Config(
            "point_et_d6_l30_bal",
            "et_cls",
            "pointwise",
            6,
            30,
            "sqrt",
            "balanced",
            "macro",
            seed=1,
        ),
        V3Config(
            "point_rf_d6_l20_bal",
            "rf_cls",
            "pointwise",
            6,
            20,
            "sqrt",
            "balanced",
            "macro",
            seed=2,
        ),
        V3Config(
            "point_hgb_l15_bal",
            "hgb_cls",
            "pointwise",
            15,
            30,
            "sqrt",
            None,
            "macro",
            iterations=180,
            seed=3,
        ),
        V3Config(
            "fresh_traj_et_d4_l30_bal",
            "et_cls",
            "fresh_traj",
            4,
            30,
            "sqrt",
            "balanced",
            "macro",
            seed=4,
        ),
        V3Config(
            "fresh_traj_et_d5_l20_02_bal",
            "et_cls",
            "fresh_traj",
            5,
            20,
            0.2,
            "balanced",
            "macro",
            seed=5,
        ),
        V3Config(
            "fresh_traj_et_d6_l30_none",
            "et_cls",
            "fresh_traj",
            6,
            30,
            "sqrt",
            None,
            "macro",
            seed=6,
        ),
        V3Config(
            "fresh_traj_rf_d5_l20_bal",
            "rf_cls",
            "fresh_traj",
            5,
            20,
            "sqrt",
            "balanced",
            "macro",
            seed=7,
        ),
        V3Config(
            "fresh_traj_hgb_l15_bal",
            "hgb_cls",
            "fresh_traj",
            15,
            30,
            "sqrt",
            None,
            "macro",
            iterations=180,
            seed=8,
        ),
        V3Config(
            "fresh_traj_logreg_c001",
            "logreg",
            "fresh_traj",
            None,
            1,
            "sqrt",
            "balanced",
            "macro",
            c_value=0.01,
            seed=9,
        ),
        V3Config(
            "fresh_traj_logreg_c01",
            "logreg",
            "fresh_traj",
            None,
            1,
            "sqrt",
            "balanced",
            "macro",
            c_value=0.1,
            seed=10,
        ),
        V3Config(
            "fresh_top_et_d4_l30_bal",
            "et_cls",
            "fresh_top",
            4,
            30,
            "sqrt",
            "balanced",
            "macro",
            seed=11,
        ),
        V3Config(
            "fresh_top_rf_d5_l20_bal",
            "rf_cls",
            "fresh_top",
            5,
            20,
            "sqrt",
            "balanced",
            "macro",
            seed=12,
        ),
        V3Config(
            "fresh_top_hgb_l12_bal",
            "hgb_cls",
            "fresh_top",
            12,
            30,
            "sqrt",
            None,
            "macro",
            iterations=180,
            seed=13,
        ),
        V3Config(
            "fresh_top_logreg_c001",
            "logreg",
            "fresh_top",
            None,
            1,
            "sqrt",
            "balanced",
            "macro",
            c_value=0.01,
            seed=14,
        ),
        V3Config(
            "fresh_identity_et_d5_l20_bal",
            "et_cls",
            "fresh_identity",
            5,
            20,
            "sqrt",
            "balanced",
            "macro",
            seed=15,
        ),
        V3Config(
            "fresh_identity_hgb_l12_bal",
            "hgb_cls",
            "fresh_identity",
            12,
            30,
            "sqrt",
            None,
            "macro",
            iterations=180,
            seed=16,
        ),
        V3Config(
            "fresh_traj_etreg_d5_l20_02",
            "et_reg",
            "fresh_traj",
            5,
            20,
            0.2,
            None,
            "macro",
            seed=17,
        ),
        V3Config(
            "fresh_traj_rfreg_d5_l20",
            "rf_reg",
            "fresh_traj",
            5,
            20,
            "sqrt",
            None,
            "macro",
            seed=18,
        ),
        V3Config(
            "fresh_traj_hgbreg_l12",
            "hgb_reg",
            "fresh_traj",
            12,
            30,
            "sqrt",
            None,
            "macro",
            iterations=180,
            seed=19,
        ),
    ]


def crossfit(
    data: dict[str, np.ndarray],
    config: V3Config,
    folds: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    score = np.full(len(data["folds"]), np.nan, dtype=np.float32)
    proposed = np.full(len(data["folds"]), -1, dtype=np.int64)
    for held in folds:
        train = np.flatnonzero(
            np.isin(
                data["folds"],
                [fold for fold in folds if fold != held],
            )
        )
        predict = np.flatnonzero(data["folds"] == held)
        pred_score, pred_branch = fit_predict(
            data, config, train, predict
        )
        score[predict] = pred_score
        proposed[predict] = pred_branch
    indices = np.flatnonzero(np.isin(data["folds"], folds))
    if np.isnan(score[indices]).any():
        raise RuntimeError(("missing score", config.name))
    return indices, score, proposed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=common.DEFAULT_CACHE)
    parser.add_argument("--packed", type=Path, default=common.DEFAULT_PACKED)
    parser.add_argument("--trajectory", type=Path, default=TRAJECTORY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-switch-rate", type=float, default=0.12)
    parser.add_argument("--min-precision", type=float, default=0.45)
    args = parser.parse_args()

    data = load_data(
        args.cache, args.packed, args.trajectory
    )
    report = {
        "protocol": {
            "selection_folds": [1, 2, 3, 4],
            "acceptance_fold": 0,
            "max_switch_rate": args.max_switch_rate,
            "min_precision": args.min_precision,
            "metric": "train529 expression-macro exact96 J&F",
        },
        "baseline_train529_macro_jf": float(
            (data["macro_weight"] * data["p1"]).sum()
        ),
        "configs": {},
    }
    for config in make_configs():
        print(f"[crossfit] {config.name}", flush=True)
        indices, score, proposed = crossfit(
            data, config, [1, 2, 3, 4]
        )
        calibration = common.select_threshold(
            data,
            indices,
            score,
            proposed,
            args.max_switch_rate,
            args.min_precision,
        )
        oof = common.evaluate_policy(
            data,
            indices,
            score,
            proposed,
            calibration["threshold"],
        )
        train = np.flatnonzero(np.isin(data["folds"], [1, 2, 3, 4]))
        test = np.flatnonzero(data["folds"] == 0)
        fold0_score, fold0_branch = fit_predict(
            data, config, train, test
        )
        fold0 = common.evaluate_policy(
            data,
            test,
            fold0_score,
            fold0_branch,
            calibration["threshold"],
        )
        report["configs"][config.name] = {
            "config": config.to_dict(),
            "calibration": calibration,
            "oof_folds1to4": oof,
            "fold0_same_threshold": fold0,
        }
        print(
            json.dumps(
                {
                    "config": config.name,
                    "oof_delta": oof["delta_jf"],
                    "oof_worst_fold": oof["worst_fold_delta"],
                    "oof_switches": oof["selected_windows"],
                    "fold0_delta": fold0["delta_jf"],
                    "fold0_switches": fold0["selected_windows"],
                }
            ),
            flush=True,
        )
    ordered = sorted(
        report["configs"].items(),
        key=lambda item: item[1]["oof_folds1to4"]["delta_jf"],
        reverse=True,
    )
    report["ranked_on_folds1to4"] = [name for name, _ in ordered]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
