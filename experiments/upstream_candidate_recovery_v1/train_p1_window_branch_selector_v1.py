#!/usr/bin/env python3
"""Strict-causal window-level selector over P1's four native branches.

The selector never sees GT at inference. It consumes only the frozen branch
features already produced by P1 and either keeps the old P1 window or replaces
all eligible frames in that K=8 window with one P1 branch mask.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor


REMOTE_RECOVERY = Path(
    "/mnt/data0/qiaomai/Documents/reports/upstream_candidate_recovery_v1"
)
DEFAULT_CACHE = REMOTE_RECOVERY / "ref_joint/p1_window_branch_cache.npz"
DEFAULT_PACKED = (
    REMOTE_RECOVERY.parent
    / "p1_rgle_v11/out/d17_baseline/packed.npz"
)
DEFAULT_OUTPUT = (
    REMOTE_RECOVERY / "ref_joint/p1_window_branch_selector_v1.json"
)
BRANCH_NAMES = ("base", "fresh", "box1", "box2")


@dataclass(frozen=True)
class ModelConfig:
    name: str
    family: str
    depth: int | None
    leaf: int
    max_features: str | float
    class_weight: str | None
    sample_weight: str
    label_threshold: float
    branch_onehot: bool = True
    seed: int = 0

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "family": self.family,
            "depth": self.depth,
            "leaf": self.leaf,
            "max_features": self.max_features,
            "class_weight": self.class_weight,
            "sample_weight": self.sample_weight,
            "label_threshold": self.label_threshold,
            "branch_onehot": self.branch_onehot,
            "seed": self.seed,
        }


def load_cache(
    cache_path: Path,
    packed_path: Path,
) -> dict[str, np.ndarray]:
    with np.load(cache_path, allow_pickle=False) as data:
        cache = {key: data[key].copy() for key in data.files}
    meta = cache["meta"].astype(np.int64)
    folds = cache["folds"].astype(np.int64)
    valid = cache["valid"].astype(bool)
    p1 = cache["p1vals"].astype(np.float64)
    vals = cache["vals"][:, :, :4].astype(np.float64)
    x = cache["X"].astype(np.float32)

    with np.load(packed_path, allow_pickle=False) as packed:
        packed_meta = packed["meta"].astype(np.int64)
        packed_x = packed["X"].astype(np.float32)
        packed_masks = packed["masks"]
        if not np.array_equal(meta, packed_meta):
            raise RuntimeError("window cache and packed meta mismatch")
        if not np.array_equal(x, packed_x.astype(np.float16)):
            raise RuntimeError("window cache and packed X mismatch")
        # A bit-packed 96x96 mask is empty iff every byte is zero.
        nonempty = np.any(
            packed_masks != 0, axis=(-2, -1)
        ).astype(bool)
        if nonempty.shape != vals.shape:
            raise RuntimeError(("packed mask shape", nonempty.shape))

    # This mirrors the deployable fallback: if a selected branch has no mask on
    # a frame, that frame retains the frozen P1 mask.
    vals_eff = np.where(nonempty, vals, p1[:, :, None])
    vals_eff = np.where(valid[:, :, None], vals_eff, p1[:, :, None])

    task_ids = meta[:, 0]
    counts = np.asarray(
        [
            int(((task_ids == tid)[:, None] & valid).sum())
            for tid in range(529)
        ],
        dtype=np.float64,
    )
    if np.any(counts <= 0):
        raise RuntimeError("missing train529 task coverage")
    macro_weight = np.zeros_like(p1)
    for row in range(len(meta)):
        tid = int(task_ids[row])
        macro_weight[row] = np.where(
            valid[row],
            1.0 / (529.0 * counts[tid]),
            0.0,
        )
    owned_count = valid.sum(axis=1).astype(np.float64)
    branch_contrib = (
        (vals_eff - p1[:, :, None]) * macro_weight[:, :, None]
    ).sum(axis=1)
    branch_mean_delta = (
        (vals_eff - p1[:, :, None]) * valid[:, :, None]
    ).sum(axis=1) / np.maximum(owned_count[:, None], 1.0)
    return {
        "x": x,
        "meta": meta,
        "folds": folds,
        "valid": valid,
        "p1": p1,
        "vals": vals,
        "vals_eff": vals_eff,
        "nonempty": nonempty,
        "macro_weight": macro_weight,
        "window_weight": macro_weight.sum(axis=1),
        "branch_contrib": branch_contrib,
        "branch_mean_delta": branch_mean_delta,
    }


def model_seed(config: ModelConfig, repeat: int = 0) -> int:
    return int(config.seed + repeat * 1009)


def window_sample_weight(
    data: dict[str, np.ndarray],
    config: ModelConfig,
    indices: np.ndarray,
) -> np.ndarray:
    if config.sample_weight == "macro":
        weight = data["window_weight"][indices].copy()
    else:
        weight = np.ones(len(indices), dtype=np.float64)
    return weight / max(float(weight.mean()), 1e-12)


def shared_features(
    x: np.ndarray,
    config: ModelConfig,
) -> np.ndarray:
    count, branches, dim = x.shape
    if not config.branch_onehot:
        return x.reshape(count * branches, dim)
    onehot = np.broadcast_to(
        np.eye(branches, dtype=np.float32)[None],
        (count, branches, branches),
    )
    return np.concatenate([x, onehot], axis=-1).reshape(
        count * branches, dim + branches
    )


def fit_predict_config(
    data: dict[str, np.ndarray],
    config: ModelConfig,
    train_indices: np.ndarray,
    predict_indices: np.ndarray,
    n_estimators: int,
    n_jobs: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return [trigger_score, proposed_branch, branch_signal]."""
    x = data["x"]
    branches = x.shape[1]
    labels = (
        data["branch_mean_delta"][train_indices]
        > config.label_threshold
    )
    weights = window_sample_weight(data, config, train_indices)
    if config.family in {"shared_cls", "shared_reg"}:
        train_x = shared_features(x[train_indices], config)
        pred_x = shared_features(x[predict_indices], config)
        if config.family == "shared_cls":
            model = ExtraTreesClassifier(
                n_estimators=n_estimators,
                max_depth=config.depth,
                min_samples_leaf=config.leaf,
                max_features=config.max_features,
                class_weight=config.class_weight,
                random_state=model_seed(config),
                n_jobs=n_jobs,
            )
            model.fit(
                train_x,
                labels.reshape(-1).astype(np.int64),
                sample_weight=np.repeat(weights, branches),
            )
            probability = model.predict_proba(pred_x)[:, 1]
            probability = probability.reshape(len(predict_indices), branches)
            proposed = probability.argmax(axis=1)
            ordered = np.sort(probability, axis=1)
            score = ordered[:, -1] - ordered[:, -2]
            return (
                score.astype(np.float32),
                proposed.astype(np.int64),
                probability.astype(np.float32),
            )
        else:
            target = np.clip(
                data["branch_mean_delta"][train_indices],
                -30.0,
                30.0,
            )
            model = ExtraTreesRegressor(
                n_estimators=n_estimators,
                max_depth=config.depth,
                min_samples_leaf=config.leaf,
                max_features=config.max_features,
                random_state=model_seed(config),
                n_jobs=n_jobs,
            )
            model.fit(
                train_x,
                target.reshape(-1),
                sample_weight=np.repeat(weights, branches),
            )
            prediction = model.predict(pred_x).reshape(
                len(predict_indices), branches
            )
            proposed = prediction.argmax(axis=1)
            ordered = np.sort(prediction, axis=1)
            score = ordered[:, -1] - ordered[:, -2]
            return (
                score.astype(np.float32),
                proposed.astype(np.int64),
                prediction.astype(np.float32),
            )

    if config.family in {"branch_cls", "branch_reg"}:
        scores = np.zeros((len(predict_indices), branches), dtype=np.float32)
        for branch in range(branches):
            branch_weight = weights
            if config.family == "branch_cls":
                model = ExtraTreesClassifier(
                    n_estimators=n_estimators,
                    max_depth=config.depth,
                    min_samples_leaf=config.leaf,
                    max_features=config.max_features,
                    class_weight=config.class_weight,
                    random_state=model_seed(config, branch),
                    n_jobs=n_jobs,
                )
                model.fit(
                    x[train_indices, branch],
                    labels[:, branch].astype(np.int64),
                    sample_weight=branch_weight,
                )
                scores[:, branch] = model.predict_proba(
                    x[predict_indices, branch]
                )[:, 1]
            else:
                target = np.clip(
                    data["branch_mean_delta"][train_indices, branch],
                    -30.0,
                    30.0,
                )
                model = ExtraTreesRegressor(
                    n_estimators=n_estimators,
                    max_depth=config.depth,
                    min_samples_leaf=config.leaf,
                    max_features=config.max_features,
                    random_state=model_seed(config, branch),
                    n_jobs=n_jobs,
                )
                model.fit(
                    x[train_indices, branch],
                    target,
                    sample_weight=branch_weight,
                )
                scores[:, branch] = model.predict(
                    x[predict_indices, branch]
                )
        proposed = scores.argmax(axis=1)
        ordered = np.sort(scores, axis=1)
        return (
            ordered[:, -1] - ordered[:, -2],
            proposed.astype(np.int64),
            scores.astype(np.float32),
        )

    if config.family in {"fresh_cls", "fresh_reg"}:
        branch = 1
        if config.family == "fresh_cls":
            model = ExtraTreesClassifier(
                n_estimators=n_estimators,
                max_depth=config.depth,
                min_samples_leaf=config.leaf,
                max_features=config.max_features,
                class_weight=config.class_weight,
                random_state=model_seed(config),
                n_jobs=n_jobs,
            )
            model.fit(
                x[train_indices, branch],
                labels[:, branch].astype(np.int64),
                sample_weight=weights,
            )
            score = model.predict_proba(
                x[predict_indices, branch]
            )[:, 1]
        else:
            target = np.clip(
                data["branch_mean_delta"][train_indices, branch],
                -30.0,
                30.0,
            )
            model = ExtraTreesRegressor(
                n_estimators=n_estimators,
                max_depth=config.depth,
                min_samples_leaf=config.leaf,
                max_features=config.max_features,
                random_state=model_seed(config),
                n_jobs=n_jobs,
            )
            model.fit(
                x[train_indices, branch],
                target,
                sample_weight=weights,
            )
            score = model.predict(x[predict_indices, branch])
        return (
            np.asarray(score, dtype=np.float32),
            np.ones(len(predict_indices), dtype=np.int64),
            np.asarray(score, dtype=np.float32),
        )
    raise ValueError(config.family)


def select_threshold(
    data: dict[str, np.ndarray],
    indices: np.ndarray,
    score: np.ndarray,
    proposed: np.ndarray,
    max_switch_rate: float,
    min_precision: float,
) -> dict:
    if len(score) != len(indices):
        score = score[indices]
        proposed = proposed[indices]
    gain = data["branch_contrib"][
        indices, proposed
    ].astype(np.float64)
    order = np.argsort(-score, kind="mergesort")
    sorted_gain = gain[order]
    cumulative = np.cumsum(sorted_gain)
    win = (
        data["branch_mean_delta"][indices, proposed] > 0.5
    ).astype(np.float64)[order]
    cumulative_win = np.cumsum(win)
    max_take = max(1, int(np.floor(max_switch_rate * len(indices))))
    best = {
        "threshold": float("inf"),
        "delta_jf": 0.0,
        "taken": 0,
        "switch_rate": 0.0,
        "precision": 0.0,
    }
    for taken in range(1, max_take + 1):
        precision = float(cumulative_win[taken - 1] / taken)
        if precision < min_precision:
            continue
        delta = float(cumulative[taken - 1])
        if delta <= best["delta_jf"]:
            continue
        sorted_score = score[order][taken - 1]
        threshold = float(sorted_score)
        best = {
            "threshold": threshold,
            "delta_jf": delta,
            "taken": taken,
            "switch_rate": float(taken / len(indices)),
            "precision": precision,
            "score_quantile": float(
                (np.sum(score <= sorted_score)) / len(score)
            ),
        }
    return best


def evaluate_policy(
    data: dict[str, np.ndarray],
    indices: np.ndarray,
    score: np.ndarray,
    proposed: np.ndarray,
    threshold: float,
) -> dict:
    if len(score) != len(indices):
        score = score[indices]
        proposed = proposed[indices]
    selected = score > threshold
    branches = np.where(selected, proposed, -1)
    gain = np.zeros(len(indices), dtype=np.float64)
    if selected.any():
        gain[selected] = data["branch_contrib"][
            indices[selected], proposed[selected]
        ]
    folds = data["folds"][indices]
    per_fold = {
        str(fold): float(gain[folds == fold].sum())
        for fold in sorted(np.unique(folds).tolist())
    }
    mean_delta = np.zeros(len(indices), dtype=np.float64)
    if selected.any():
        mean_delta[selected] = data["branch_mean_delta"][
            indices[selected], proposed[selected]
        ]
    chosen_branch = {
        BRANCH_NAMES[branch]: int(
            np.sum(selected & (proposed == branch))
        )
        for branch in range(4)
    }
    return {
        "delta_jf": float(gain.sum()),
        "per_fold_delta": per_fold,
        "worst_fold_delta": float(min(per_fold.values())),
        "switch_rate": float(selected.mean()),
        "selected_windows": int(selected.sum()),
        "win_windows": int(np.sum(selected & (mean_delta > 0.5))),
        "lose_windows": int(np.sum(selected & (mean_delta < -0.5))),
        "tie_windows": int(
            np.sum(selected & (np.abs(mean_delta) <= 0.5))
        ),
        "selected_mean_delta": float(
            mean_delta[selected].mean()
        ) if selected.any() else 0.0,
        "chosen_branches": chosen_branch,
    }


def make_configs(n_estimators: int) -> list[ModelConfig]:
    del n_estimators
    configs = [
        ModelConfig(
            "shared_d5_l20_sqrt_bal_macro",
            "shared_cls",
            5,
            20,
            "sqrt",
            "balanced",
            "macro",
            0.5,
            True,
            0,
        ),
        ModelConfig(
            "shared_d6_l30_sqrt_bal_macro",
            "shared_cls",
            6,
            30,
            "sqrt",
            "balanced",
            "macro",
            0.5,
            True,
            1,
        ),
        ModelConfig(
            "shared_d5_l20_sqrt_bal_none",
            "shared_cls",
            5,
            20,
            "sqrt",
            "balanced",
            "none",
            0.5,
            False,
            2,
        ),
        ModelConfig(
            "shared_d4_l30_sqrt_bal_macro",
            "shared_cls",
            4,
            30,
            "sqrt",
            "balanced",
            "macro",
            0.5,
            True,
            3,
        ),
        ModelConfig(
            "shared_d8_l40_02_bal_macro",
            "shared_cls",
            8,
            40,
            0.2,
            "balanced",
            "macro",
            0.5,
            True,
            4,
        ),
        ModelConfig(
            "shared_d5_l20_sqrt_none_macro",
            "shared_cls",
            5,
            20,
            "sqrt",
            None,
            "macro",
            0.5,
            True,
            5,
        ),
        ModelConfig(
            "shared_d5_l20_sqrt_bal_macro_y2",
            "shared_cls",
            5,
            20,
            "sqrt",
            "balanced",
            "macro",
            2.0,
            True,
            6,
        ),
        ModelConfig(
            "branch_d5_l20_sqrt_bal_macro",
            "branch_cls",
            5,
            20,
            "sqrt",
            "balanced",
            "macro",
            0.5,
            False,
            7,
        ),
        ModelConfig(
            "branch_d6_l30_sqrt_bal_macro",
            "branch_cls",
            6,
            30,
            "sqrt",
            "balanced",
            "macro",
            0.5,
            False,
            8,
        ),
        ModelConfig(
            "branch_d5_l20_sqrt_bal_none",
            "branch_cls",
            5,
            20,
            "sqrt",
            "balanced",
            "none",
            0.5,
            False,
            9,
        ),
        ModelConfig(
            "fresh_d5_l20_sqrt_bal_macro",
            "fresh_cls",
            5,
            20,
            "sqrt",
            "balanced",
            "macro",
            0.5,
            False,
            10,
        ),
        ModelConfig(
            "fresh_d6_l30_sqrt_bal_macro",
            "fresh_cls",
            6,
            30,
            "sqrt",
            "balanced",
            "macro",
            0.5,
            False,
            11,
        ),
        ModelConfig(
            "fresh_d4_l30_sqrt_bal_macro",
            "fresh_cls",
            4,
            30,
            "sqrt",
            "balanced",
            "macro",
            0.5,
            False,
            12,
        ),
        ModelConfig(
            "fresh_d5_l20_sqrt_bal_macro_y2",
            "fresh_cls",
            5,
            20,
            "sqrt",
            "balanced",
            "macro",
            2.0,
            False,
            13,
        ),
        ModelConfig(
            "shared_reg_d6_l30_02_macro",
            "shared_reg",
            6,
            30,
            0.2,
            None,
            "macro",
            0.5,
            True,
            14,
        ),
        ModelConfig(
            "branch_reg_d6_l30_02_macro",
            "branch_reg",
            6,
            30,
            0.2,
            None,
            "macro",
            0.5,
            False,
            15,
        ),
        ModelConfig(
            "fresh_reg_d6_l30_02_macro",
            "fresh_reg",
            6,
            30,
            0.2,
            None,
            "macro",
            0.5,
            False,
            16,
        ),
    ]
    return configs


def crossfit_scores(
    data: dict[str, np.ndarray],
    config: ModelConfig,
    folds_to_fit: list[int],
    n_estimators: int,
    n_jobs: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    indices = np.flatnonzero(np.isin(data["folds"], folds_to_fit))
    score = np.full(len(data["folds"]), np.nan, dtype=np.float32)
    proposed = np.full(len(data["folds"]), -1, dtype=np.int64)
    if config.family in {"fresh_cls", "fresh_reg"}:
        signal = np.full(
            len(data["folds"]), np.nan, dtype=np.float32
        )
    else:
        signal = np.full(
            (len(data["folds"]), 4), np.nan, dtype=np.float32
        )
    for held in folds_to_fit:
        train = np.flatnonzero(
            np.isin(
                data["folds"],
                [fold for fold in folds_to_fit if fold != held],
            )
        )
        predict = np.flatnonzero(data["folds"] == held)
        pred_score, pred_branch, pred_signal = fit_predict_config(
            data,
            config,
            train,
            predict,
            n_estimators,
            n_jobs,
        )
        score[predict] = pred_score
        proposed[predict] = pred_branch
        signal[predict] = pred_signal
    if np.isnan(score[indices]).any():
        raise RuntimeError(("missing crossfit score", config.name))
    if np.isnan(signal[indices]).any():
        raise RuntimeError(("missing crossfit signal", config.name))
    return indices, score, proposed, signal


def ensemble_crossfit(
    data: dict[str, np.ndarray],
    configs: list[ModelConfig],
    fold_results: dict[
        str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ],
    folds_to_fit: list[int],
    n_estimators: int,
    n_jobs: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.flatnonzero(np.isin(data["folds"], folds_to_fit))
    families = {config.family for config in configs}
    is_fresh = families <= {"fresh_cls", "fresh_reg"}
    if is_fresh:
        averaged = np.zeros(len(data["folds"]), dtype=np.float64)
    else:
        averaged = np.zeros((len(data["folds"]), 4), dtype=np.float64)
    for config in configs:
        if config.name not in fold_results:
            fold_results[config.name] = crossfit_scores(
                data,
                config,
                folds_to_fit,
                n_estimators,
                n_jobs,
            )
        signal = fold_results[config.name][3]
        averaged += signal.astype(np.float64)
    averaged /= len(configs)
    if is_fresh:
        total = averaged
        proposed = np.ones(len(data["folds"]), dtype=np.int64)
    else:
        proposed = averaged.argmax(axis=1)
        ordered = np.sort(averaged, axis=1)
        total = ordered[:, -1] - ordered[:, -2]
    return indices, total.astype(np.float32), proposed


def fold0_acceptance(
    data: dict[str, np.ndarray],
    configs: list[ModelConfig],
    threshold: float,
    n_estimators: int,
    n_jobs: int,
) -> dict:
    train = np.flatnonzero(np.isin(data["folds"], [1, 2, 3, 4]))
    test = np.flatnonzero(data["folds"] == 0)
    first_family = configs[0].family
    if first_family in {"fresh_cls", "fresh_reg"}:
        score = np.zeros(len(test), dtype=np.float64)
        proposed = np.ones(len(test), dtype=np.int64)
        for config in configs:
            member_score, _, _ = fit_predict_config(
                data,
                config,
                train,
                test,
                n_estimators,
                n_jobs,
            )
            score += member_score
        score /= len(configs)
    else:
        averaged = np.zeros((len(test), 4), dtype=np.float64)
        for config in configs:
            _, _, member_signal = fit_predict_config(
                data,
                config,
                train,
                test,
                n_estimators,
                n_jobs,
            )
            averaged += member_signal / len(configs)
        proposed = averaged.argmax(axis=1)
        ordered = np.sort(averaged, axis=1)
        score = ordered[:, -1] - ordered[:, -2]
    result = evaluate_policy(
        data,
        test,
        score.astype(np.float32),
        proposed.astype(np.int64),
        threshold,
    )
    result["threshold"] = float(threshold)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--packed", type=Path, default=DEFAULT_PACKED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--n-jobs", type=int, default=16)
    parser.add_argument("--max-switch-rate", type=float, default=0.08)
    parser.add_argument("--min-precision", type=float, default=0.55)
    parser.add_argument("--top-k", type=int, nargs="+", default=[1, 2, 4, 6])
    args = parser.parse_args()

    data = load_cache(args.cache, args.packed)
    configs = make_configs(args.n_estimators)
    folds_to_fit = [1, 2, 3, 4]
    fold_results = {}
    config_reports = {}
    for config in configs:
        print(f"[crossfit] {config.name}", flush=True)
        indices, score, proposed, signal = crossfit_scores(
            data,
            config,
            folds_to_fit,
            args.n_estimators,
            args.n_jobs,
        )
        fold_results[config.name] = (
            indices,
            score,
            proposed,
            signal,
        )
        calibration = select_threshold(
            data,
            indices,
            score,
            proposed,
            args.max_switch_rate,
            args.min_precision,
        )
        metrics = evaluate_policy(
            data,
            indices,
            score,
            proposed,
            calibration["threshold"],
        )
        config_reports[config.name] = {
            "config": config.to_dict(),
            "calibration": calibration,
            "metrics": metrics,
        }
        print(
            json.dumps(
                {
                    "config": config.name,
                    "delta_jf": metrics["delta_jf"],
                    "worst_fold_delta": metrics["worst_fold_delta"],
                    "switch_rate": metrics["switch_rate"],
                    "selected_windows": metrics["selected_windows"],
                    "win_windows": metrics["win_windows"],
                    "lose_windows": metrics["lose_windows"],
                    "threshold": calibration["threshold"],
                }
            ),
            flush=True,
        )

    ranked_by_family = {}
    for family_group in (
        {"shared_cls"},
        {"branch_cls"},
        {"fresh_cls"},
        {"shared_reg"},
        {"branch_reg"},
        {"fresh_reg"},
    ):
        group = [
            config
            for config in configs
            if config.family in family_group
        ]
        group.sort(
            key=lambda config: (
                config_reports[config.name]["metrics"][
                    "delta_jf"
                ],
                config_reports[config.name]["metrics"][
                    "worst_fold_delta"
                ],
            ),
            reverse=True,
        )
        ranked_by_family[
            "+".join(sorted(family_group))
        ] = [config.name for config in group]

    ensembles = {}
    for family_group in (
        {"shared_cls"},
        {"branch_cls"},
        {"fresh_cls"},
        {"shared_reg"},
        {"branch_reg"},
        {"fresh_reg"},
    ):
        group_key = "+".join(sorted(family_group))
        group = [
            config
            for config in configs
            if config.family in family_group
        ]
        group.sort(
            key=lambda config: config_reports[config.name][
                "metrics"
            ]["delta_jf"],
            reverse=True,
        )
        for top_k in args.top_k:
            if top_k > len(group):
                continue
            members = group[:top_k]
            indices, score, proposed = ensemble_crossfit(
                data,
                members,
                fold_results,
                folds_to_fit,
                args.n_estimators,
                args.n_jobs,
            )
            calibration = select_threshold(
                data,
                indices,
                score,
                proposed,
                args.max_switch_rate,
                args.min_precision,
            )
            metrics = evaluate_policy(
                data,
                indices,
                score,
                proposed,
                calibration["threshold"],
            )
            fold0 = fold0_acceptance(
                data,
                members,
                calibration["threshold"],
                args.n_estimators,
                args.n_jobs,
            )
            key = f"{group_key}_top{top_k}"
            ensembles[key] = {
                "members": [config.name for config in members],
                "calibration": calibration,
                "oof_folds1to4": metrics,
                "fold0_same_threshold": fold0,
            }
            print(
                json.dumps(
                    {
                        "ensemble": key,
                        "oof_delta": metrics["delta_jf"],
                        "fold0_delta": fold0["delta_jf"],
                        "fold0_switch": fold0["switch_rate"],
                        "fold0_selected": fold0[
                            "selected_windows"
                        ],
                        "fold0_branches": fold0[
                            "chosen_branches"
                        ],
                        "threshold": calibration["threshold"],
                    }
                ),
                flush=True,
            )

    report = {
        "protocol": {
            "selection_folds": folds_to_fit,
            "acceptance_fold": 0,
            "threshold_source": "folds1to4 crossfit OOF",
            "max_switch_rate": args.max_switch_rate,
            "min_precision": args.min_precision,
            "n_estimators": args.n_estimators,
            "n_jobs": args.n_jobs,
            "features": "frozen P1 branch X only",
            "fallback": "old P1 mask on missing branch frame",
        },
        "baseline_train529_macro_jf": float(
            (data["macro_weight"] * data["p1"]).sum()
        ),
        "cache_stats": {
            "windows": int(len(data["p1"])),
            "valid_frames": int(data["valid"].sum()),
            "nonempty_by_branch": {
                BRANCH_NAMES[branch]: int(
                    data["nonempty"][:, :, branch].sum()
                )
                for branch in range(4)
            },
        },
        "configs": config_reports,
        "ranked_by_family": ranked_by_family,
        "ensembles": ensembles,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
