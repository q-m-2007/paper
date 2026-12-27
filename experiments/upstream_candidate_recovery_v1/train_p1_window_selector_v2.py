#!/usr/bin/env python3
"""Window-context selectors for P1's four causal native branches.

V2 differs from the pointwise branch probe by modeling the whole K=8 window:
all four branch states, their relative contrasts, P1 flow, quality/loc/clip
summaries, and a direct no-switch decision are visible to the selector.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

import train_p1_window_branch_selector_v1 as common


REMOTE_RECOVERY = common.REMOTE_RECOVERY
DEFAULT_CACHE = common.DEFAULT_CACHE
DEFAULT_PACKED = common.DEFAULT_PACKED
DEFAULT_OUTPUT = (
    REMOTE_RECOVERY
    / "ref_joint/p1_window_selector_v2.json"
)
BRANCH_NAMES = common.BRANCH_NAMES


@dataclass(frozen=True)
class V2Config:
    name: str
    family: str
    feature_mode: str
    depth: int | None
    leaf: int
    max_features: str | float
    class_weight: str | None
    sample_weight: str
    target_mode: str
    label_threshold: float
    score_mode: str
    seed: int

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "family": self.family,
            "feature_mode": self.feature_mode,
            "depth": self.depth,
            "leaf": self.leaf,
            "max_features": self.max_features,
            "class_weight": self.class_weight,
            "sample_weight": self.sample_weight,
            "target_mode": self.target_mode,
            "label_threshold": self.label_threshold,
            "score_mode": self.score_mode,
            "seed": self.seed,
        }


def load_data(
    cache_path: Path,
    packed_path: Path,
) -> dict[str, np.ndarray]:
    data = common.load_cache(cache_path, packed_path)
    with np.load(cache_path, allow_pickle=False) as cache:
        flow = cache["flow"].astype(np.float32)
        quality = cache["quality"].astype(np.float32)
        loc = cache["loc"].astype(np.float32)
        clip = cache["clip"].astype(np.float32)
        sims = cache["sims"].astype(np.float32)
        base = cache["B"].astype(np.float32)
    aux = []
    for branch in range(4):
        q = quality[:, :, branch]
        loc_b = loc[:, :, branch]
        clip_b = clip[:, :, branch, :]
        sim_b = sims[:, :, branch, :]
        aux.append(
            np.concatenate(
                [
                    q.mean(1, keepdims=True),
                    q.std(1, keepdims=True),
                    q.max(1, keepdims=True),
                    q.min(1, keepdims=True),
                    q[:, :1],
                    q[:, -1:],
                    q[:, -1:] - q[:, :1],
                    loc_b.mean(1, keepdims=True),
                    loc_b.max(1, keepdims=True),
                    (loc_b > 0).mean(1, keepdims=True),
                    clip_b.mean(1),
                    clip_b.std(1),
                    clip_b.max(1) - clip_b.min(1),
                    sim_b.mean(1),
                    sim_b.max(1),
                    sim_b.min(1),
                ],
                axis=1,
            ).astype(np.float32)
        )
    aux_arr = np.stack(aux, axis=1)
    core = np.concatenate(
        [data["x"], flow, aux_arr], axis=-1
    ).astype(np.float32)
    data["flow"] = flow
    data["base_features"] = base
    data["core"] = core
    return data


def context_features(
    data: dict[str, np.ndarray],
    mode: str,
) -> np.ndarray:
    core = data["core"]
    base = data["base_features"]
    if mode == "fresh_pair":
        fresh = core[:, 1]
        anchor = core[:, 0]
        box1 = core[:, 2]
        box2 = core[:, 3]
        return np.concatenate(
            [
                fresh,
                anchor,
                fresh - anchor,
                box1 - anchor,
                box2 - anchor,
                fresh - box1,
                fresh - box2,
                base,
            ],
            axis=1,
        ).astype(np.float32)
    if mode == "fresh_compact":
        fresh = core[:, 1]
        anchor = core[:, 0]
        other = np.maximum(core[:, 2], core[:, 3])
        return np.concatenate(
            [
                fresh,
                fresh - anchor,
                fresh - other,
                base,
            ],
            axis=1,
        ).astype(np.float32)
    if mode == "all_flat":
        return np.concatenate(
            [core.reshape(len(core), -1), base], axis=1
        ).astype(np.float32)
    if mode == "all_plus_diff":
        flat = core.reshape(len(core), -1)
        diffs = np.concatenate(
            [
                core[:, 1] - core[:, 0],
                core[:, 2] - core[:, 0],
                core[:, 3] - core[:, 0],
                core[:, 1] - core[:, 2],
                core[:, 1] - core[:, 3],
            ],
            axis=1,
        )
        return np.concatenate(
            [flat, diffs, base], axis=1
        ).astype(np.float32)
    raise ValueError(mode)


def sample_weight(
    data: dict[str, np.ndarray],
    indices: np.ndarray,
    mode: str,
) -> np.ndarray:
    if mode == "macro":
        weight = data["window_weight"][indices].copy()
    else:
        weight = np.ones(len(indices), dtype=np.float64)
    return weight / max(float(weight.mean()), 1e-12)


def regression_target(
    data: dict[str, np.ndarray],
    indices: np.ndarray,
    mode: str,
) -> np.ndarray:
    if mode == "mean_delta":
        return np.clip(
            data["branch_mean_delta"][indices], -30.0, 30.0
        ).astype(np.float32)
    if mode == "raw_delta":
        return np.clip(
            data["branch_mean_delta"][indices]
            * data["valid"][indices].sum(1, keepdims=True),
            -240.0,
            240.0,
        ).astype(np.float32)
    if mode == "macro_scaled":
        return (
            data["branch_contrib"][indices] * 10000.0
        ).astype(np.float32)
    if mode == "positive_macro":
        target = data["branch_contrib"][indices]
        return np.maximum(target, 0.0).astype(np.float32) * 10000.0
    raise ValueError(mode)


def fit_predict(
    data: dict[str, np.ndarray],
    config: V2Config,
    train_indices: np.ndarray,
    predict_indices: np.ndarray,
    n_estimators: int,
    n_jobs: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = context_features(data, config.feature_mode)
    train_x = features[train_indices]
    predict_x = features[predict_indices]
    weight = sample_weight(
        data, train_indices, config.sample_weight
    )

    if config.family == "fresh_ctx_cls":
        if config.target_mode == "macro_positive":
            target = (
                data["branch_contrib"][train_indices, 1] > 0.0
            )
        else:
            target = (
                data["branch_mean_delta"][train_indices, 1]
                > config.label_threshold
            )
        model = ExtraTreesClassifier(
            n_estimators=n_estimators,
            max_depth=config.depth,
            min_samples_leaf=config.leaf,
            max_features=config.max_features,
            class_weight=config.class_weight,
            random_state=config.seed,
            n_jobs=n_jobs,
        )
        model.fit(
            train_x,
            target.astype(np.int64),
            sample_weight=weight,
        )
        probability = model.predict_proba(predict_x)[:, 1]
        return (
            probability.astype(np.float32),
            np.ones(len(predict_indices), dtype=np.int64),
            probability.astype(np.float32),
        )

    if config.family == "fresh_ctx_reg":
        target = regression_target(
            data, train_indices, config.target_mode
        )[:, 1]
        model = ExtraTreesRegressor(
            n_estimators=n_estimators,
            max_depth=config.depth,
            min_samples_leaf=config.leaf,
            max_features=config.max_features,
            random_state=config.seed,
            n_jobs=n_jobs,
        )
        model.fit(train_x, target, sample_weight=weight)
        prediction = model.predict(predict_x)
        return (
            prediction.astype(np.float32),
            np.ones(len(predict_indices), dtype=np.int64),
            prediction.astype(np.float32),
        )

    if config.family == "multi_ctx_cls":
        target_matrix = (
            data["branch_mean_delta"][train_indices]
            > config.label_threshold
        )
        target = np.zeros(len(train_indices), dtype=np.int64)
        has_positive = target_matrix.any(axis=1)
        if has_positive.any():
            target[has_positive] = (
                data["branch_contrib"][
                    train_indices[has_positive]
                ].argmax(axis=1)
                + 1
            )
        model = ExtraTreesClassifier(
            n_estimators=n_estimators,
            max_depth=config.depth,
            min_samples_leaf=config.leaf,
            max_features=config.max_features,
            class_weight=config.class_weight,
            random_state=config.seed,
            n_jobs=n_jobs,
        )
        model.fit(
            train_x,
            target,
            sample_weight=weight,
        )
        probability = np.zeros(
            (len(predict_indices), 5), dtype=np.float64
        )
        probability[:, model.classes_] = model.predict_proba(predict_x)
        branch_probability = probability[:, 1:]
        proposed = branch_probability.argmax(axis=1)
        ordered = np.sort(branch_probability, axis=1)
        if config.score_mode == "top":
            score = ordered[:, -1]
        elif config.score_mode == "top_minus_keep":
            score = ordered[:, -1] - probability[:, 0]
        elif config.score_mode == "margin":
            score = ordered[:, -1] - ordered[:, -2]
        elif config.score_mode == "mixed":
            score = (
                0.5 * ordered[:, -1]
                + 0.5 * (ordered[:, -1] - probability[:, 0])
            )
        else:
            raise ValueError(config.score_mode)
        return (
            score.astype(np.float32),
            proposed.astype(np.int64),
            branch_probability.astype(np.float32),
        )

    if config.family == "multi_ctx_reg":
        target = regression_target(
            data, train_indices, config.target_mode
        )
        model = ExtraTreesRegressor(
            n_estimators=n_estimators,
            max_depth=config.depth,
            min_samples_leaf=config.leaf,
            max_features=config.max_features,
            random_state=config.seed,
            n_jobs=n_jobs,
        )
        model.fit(train_x, target, sample_weight=weight)
        prediction = model.predict(predict_x)
        proposed = prediction.argmax(axis=1)
        ordered = np.sort(prediction, axis=1)
        if config.score_mode == "top":
            score = ordered[:, -1]
        elif config.score_mode == "margin":
            score = ordered[:, -1] - ordered[:, -2]
        elif config.score_mode == "mixed":
            score = 0.5 * ordered[:, -1] + 0.5 * (
                ordered[:, -1] - ordered[:, -2]
            )
        else:
            raise ValueError(config.score_mode)
        return (
            score.astype(np.float32),
            proposed.astype(np.int64),
            prediction.astype(np.float32),
        )
    raise ValueError(config.family)


def make_configs() -> list[V2Config]:
    return [
        V2Config(
            "fresh_pair_cls_d4_l30_bal_macro",
            "fresh_ctx_cls",
            "fresh_pair",
            4,
            30,
            "sqrt",
            "balanced",
            "macro",
            "mean",
            0.5,
            "top",
            0,
        ),
        V2Config(
            "fresh_pair_cls_d5_l20_bal_macro",
            "fresh_ctx_cls",
            "fresh_pair",
            5,
            20,
            "sqrt",
            "balanced",
            "macro",
            "mean",
            0.5,
            "top",
            1,
        ),
        V2Config(
            "fresh_compact_cls_d5_l30_bal_macro",
            "fresh_ctx_cls",
            "fresh_compact",
            5,
            30,
            "sqrt",
            "balanced",
            "macro",
            "mean",
            0.5,
            "top",
            2,
        ),
        V2Config(
            "fresh_compact_cls_d6_l30_none_macro",
            "fresh_ctx_cls",
            "fresh_compact",
            6,
            30,
            "sqrt",
            None,
            "macro",
            "mean",
            0.5,
            "top",
            3,
        ),
        V2Config(
            "fresh_compact_cls_d5_l30_bal_none",
            "fresh_ctx_cls",
            "fresh_compact",
            5,
            30,
            "sqrt",
            "balanced",
            "none",
            "mean",
            0.5,
            "top",
            4,
        ),
        V2Config(
            "fresh_pair_reg_d5_l30_macro_scaled",
            "fresh_ctx_reg",
            "fresh_pair",
            5,
            30,
            "sqrt",
            None,
            "none",
            "macro_scaled",
            0.5,
            "top",
            5,
        ),
        V2Config(
            "fresh_compact_reg_d5_l30_macro_scaled",
            "fresh_ctx_reg",
            "fresh_compact",
            5,
            30,
            "sqrt",
            None,
            "none",
            "macro_scaled",
            0.5,
            "top",
            6,
        ),
        V2Config(
            "fresh_compact_reg_d6_l30_mean_macro",
            "fresh_ctx_reg",
            "fresh_compact",
            6,
            30,
            "sqrt",
            None,
            "macro",
            "mean_delta",
            0.5,
            "top",
            7,
        ),
        V2Config(
            "fresh_compact_reg_d5_l20_02_mean_macro",
            "fresh_ctx_reg",
            "fresh_compact",
            5,
            20,
            0.2,
            None,
            "macro",
            "mean_delta",
            0.5,
            "top",
            8,
        ),
        V2Config(
            "multi_cls_d4_l30_bal_macro_top",
            "multi_ctx_cls",
            "all_flat",
            4,
            30,
            "sqrt",
            "balanced",
            "macro",
            "mean",
            0.5,
            "top",
            9,
        ),
        V2Config(
            "multi_cls_d5_l30_bal_macro_top",
            "multi_ctx_cls",
            "all_flat",
            5,
            30,
            "sqrt",
            "balanced",
            "macro",
            "mean",
            0.5,
            "top",
            10,
        ),
        V2Config(
            "multi_cls_d5_l30_bal_macro_margin",
            "multi_ctx_cls",
            "all_flat",
            5,
            30,
            "sqrt",
            "balanced",
            "macro",
            "mean",
            0.5,
            "margin",
            11,
        ),
        V2Config(
            "multi_cls_d6_l40_none_macro_top",
            "multi_ctx_cls",
            "all_flat",
            6,
            40,
            "sqrt",
            None,
            "macro",
            "mean",
            0.5,
            "top",
            12,
        ),
        V2Config(
            "multi_reg_d4_l30_macro_scaled_top",
            "multi_ctx_reg",
            "all_flat",
            4,
            30,
            "sqrt",
            None,
            "none",
            "macro_scaled",
            0.5,
            "top",
            13,
        ),
        V2Config(
            "multi_reg_d5_l30_macro_scaled_top",
            "multi_ctx_reg",
            "all_flat",
            5,
            30,
            "sqrt",
            None,
            "none",
            "macro_scaled",
            0.5,
            "top",
            14,
        ),
        V2Config(
            "multi_reg_d5_l30_macro_scaled_margin",
            "multi_ctx_reg",
            "all_flat",
            5,
            30,
            "sqrt",
            None,
            "none",
            "macro_scaled",
            0.5,
            "margin",
            15,
        ),
        V2Config(
            "multi_reg_d6_l30_mean_macro_top",
            "multi_ctx_reg",
            "all_flat",
            6,
            30,
            "sqrt",
            None,
            "macro",
            "mean_delta",
            0.5,
            "top",
            16,
        ),
        V2Config(
            "multi_reg_d6_l30_mean_macro_margin",
            "multi_ctx_reg",
            "all_flat",
            6,
            30,
            "sqrt",
            None,
            "macro",
            "mean_delta",
            0.5,
            "margin",
            17,
        ),
        V2Config(
            "multi_reg_diff_d5_l30_macro_scaled_top",
            "multi_ctx_reg",
            "all_plus_diff",
            5,
            30,
            "sqrt",
            None,
            "none",
            "macro_scaled",
            0.5,
            "top",
            18,
        ),
    ]


def crossfit(
    data: dict[str, np.ndarray],
    config: V2Config,
    folds: list[int],
    n_estimators: int,
    n_jobs: int,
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
        pred_score, pred_branch, _ = fit_predict(
            data,
            config,
            train,
            predict,
            n_estimators,
            n_jobs,
        )
        score[predict] = pred_score
        proposed[predict] = pred_branch
    indices = np.flatnonzero(np.isin(data["folds"], folds))
    if np.isnan(score[indices]).any():
        raise RuntimeError(("missing score", config.name))
    return indices, score, proposed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--packed", type=Path, default=DEFAULT_PACKED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n-estimators", type=int, default=350)
    parser.add_argument("--n-jobs", type=int, default=32)
    parser.add_argument("--max-switch-rate", type=float, default=0.10)
    parser.add_argument("--min-precision", type=float, default=0.50)
    args = parser.parse_args()

    data = load_data(args.cache, args.packed)
    configs = make_configs()
    result = {
        "protocol": {
            "selection_folds": [1, 2, 3, 4],
            "acceptance_fold": 0,
            "label_threshold": 0.5,
            "max_switch_rate": args.max_switch_rate,
            "min_precision": args.min_precision,
            "n_estimators": args.n_estimators,
            "metric": "train529 expression-macro exact96 J&F",
        },
        "baseline_train529_macro_jf": float(
            (data["macro_weight"] * data["p1"]).sum()
        ),
        "configs": {},
    }
    for config in configs:
        print(f"[crossfit] {config.name}", flush=True)
        indices, score, proposed = crossfit(
            data,
            config,
            [1, 2, 3, 4],
            args.n_estimators,
            args.n_jobs,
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
        fold0_score, fold0_branch, _ = fit_predict(
            data,
            config,
            train,
            test,
            args.n_estimators,
            args.n_jobs,
        )
        fold0 = common.evaluate_policy(
            data,
            test,
            fold0_score,
            fold0_branch,
            calibration["threshold"],
        )
        result["configs"][config.name] = {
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
                    "fold0_branches": fold0["chosen_branches"],
                }
            ),
            flush=True,
        )
    ordered = sorted(
        result["configs"].items(),
        key=lambda item: item[1]["oof_folds1to4"]["delta_jf"],
        reverse=True,
    )
    result["ranked_on_folds1to4"] = [name for name, _ in ordered]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
