#!/usr/bin/env python3
"""Joint residual-mask and low-dimensional verifier selection for B-v2."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from train_b_v2_monotonic_v1 import (
    fit_monotonic_logistic,
    fit_monotonic_ridge,
    fit_predict_fold,
    load_tables,
    stable_source_features,
)
from train_b_v2_shadow_v1 import (
    DOMAINS,
    REPORT_ROOT,
    policy_delta,
    score_metrics,
    task_denom,
)


RESIDUAL_PATH = REPORT_ROOT / "out/b_v2_residual_gains.npz"
OUT = REPORT_ROOT / "out/b_v2_residual_shadow_report.json"
MODEL_OUT = REPORT_ROOT / "out/b_v2_residual_model_v1.joblib"
LAMBDAS = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


def main() -> None:
    domains, names = load_tables()
    residual = np.load(RESIDUAL_PATH, allow_pickle=True)
    variants = [str(x) for x in residual["variant_names"]]
    full_gains = {
        domain: domains[domain]["gain"].copy()
        for domain in DOMAINS
    }
    reports = {}

    for variant in variants:
        for domain in DOMAINS:
            domains[domain]["gain"] = residual[
                f"{domain}__{variant}"
            ].astype(np.float32)
        source = domains["train529"]
        effective = source["e_area"] > 0
        trainable = effective & (
            np.abs(source["gain"]) >= 0.01
        )
        x_all = source["x_v5"][trainable].astype(np.float32)
        gain = source["gain"][trainable].astype(np.float32)
        video = source["video"][trainable].astype(str)
        y_binary = (gain > 0).astype(np.int8)
        y_gain = np.clip(gain, -50.0, 50.0).astype(np.float64)
        selected, signs, diagnostics = stable_source_features(
            x_all, y_binary, video, names
        )
        feature_names = [names[i] for i in selected]
        x_oriented = np.column_stack(
            [
                x_all[:, i] * sign
                for i, sign in zip(selected, signs)
            ]
        ).astype(np.float32)
        task = source["task"][trainable].astype(np.int64)
        denom = task_denom(source, "train529")[task]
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
        trainable_indices = np.flatnonzero(trainable)
        folds = list(
            GroupKFold(n_splits=5).split(
                x_oriented, y_binary, video
            )
        )
        candidates = []
        for kind in ("logistic", "ridge"):
            target = y_binary if kind == "logistic" else y_gain
            for l2 in LAMBDAS:
                oof = np.zeros(len(x_oriented), dtype=np.float32)
                for fit, val in folds:
                    oof[val] = fit_predict_fold(
                        kind,
                        x_oriented[fit],
                        target[fit],
                        magnitude_weight[fit],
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
                        "source_oof_delta": float(
                            policy_delta(
                                source, keep_all, "train529"
                            )
                        ),
                        "source_oof_auroc": metrics["auroc_effective"],
                        "source_selected_positive": metrics[
                            "selected_positive_rate"
                        ],
                        "source_selected_harm5": metrics[
                            "selected_harm5_rate"
                        ],
                        "keep_all": keep_all,
                        "oof": oof,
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
        l2 = chosen["l2"]
        scaler = StandardScaler()
        scaled = scaler.fit_transform(x_oriented)
        if kind == "logistic":
            coef, bias = fit_monotonic_logistic(
                scaled, y_binary, magnitude_weight, l2
            )
        else:
            coef, bias = fit_monotonic_ridge(
                scaled, y_gain, magnitude_weight, l2
            )

        def serve(x_value: np.ndarray) -> np.ndarray:
            z = scaler.transform(x_value) @ coef + bias
            if kind == "logistic":
                z = 1.0 / (
                    1.0 + np.exp(-np.clip(z, -40, 40))
                )
            return z.astype(np.float32)

        source_eff_x = np.column_stack(
            [
                source["x_v5"][effective][:, i] * sign
                for i, sign in zip(selected, signs)
            ]
        ).astype(np.float32)
        source_full_score = serve(source_eff_x)
        full_order = np.argsort(source_full_score)[::-1]
        full_keep = np.zeros(len(source_full_score), dtype=bool)
        full_keep[full_order[:budget]] = True
        threshold = float(np.min(source_full_score[full_keep]))

        model_payload = {
            "version": f"p2-b-v2-residual-{variant}",
            "variant": variant,
            "model_kind": kind,
            "l2": l2,
            "raw_feature_names": feature_names,
            "signs": signs,
            "scaler_mean": scaler.mean_,
            "scaler_scale": scaler.scale_,
            "coef": coef,
            "bias": bias,
            "threshold": threshold,
        }
        if variant == variants[0]:
            pass

        # The new verifier is evaluated on the chosen residual gain.
        source_oof_keep = chosen["keep_all"]
        source_oof_score = np.full(
            len(source["gain"]), -1e6, dtype=np.float32
        )
        source_oof_score[trainable_indices] = chosen["oof"]
        target_report = {
            "train529": score_metrics(
                source,
                source_oof_keep,
                source_oof_score,
                "train529",
            )
        }
        for domain in ("fresh70", "davis", "ytvos"):
            record = domains[domain]
            eff = record["e_area"] > 0
            x_eff = np.column_stack(
                [
                    record["x_v5"][eff][:, i] * sign
                    for i, sign in zip(selected, signs)
                ]
            ).astype(np.float32)
            score = np.full(
                len(record["gain"]), -1e6, dtype=np.float32
            )
            if eff.any():
                score[eff] = serve(x_eff)
            keep = eff & (score >= threshold)
            target_report[domain] = score_metrics(
                record, keep, score, domain
            )
            target_report[domain]["threshold"] = threshold

        # Compare the residual action under the old B selection with full union.
        old_full_gain = full_gains["train529"]
        old_full_keep = (
            source["current_b_selected"].astype(bool)
            & effective
        )
        old_full_delta = float(
            np.bincount(
                source["task"],
                weights=(
                    old_full_keep.astype(np.float64)
                    * old_full_gain.astype(np.float64)
                    / task_denom(source, "train529")[source["task"]]
                ),
                minlength=len(source["task_frames"]),
            ).mean()
        )
        reports[variant] = {
            "model_kind": kind,
            "l2": l2,
            "feature_names": feature_names,
            "signs": signs,
            "coef": {
                name: float(value)
                for name, value in zip(feature_names, coef)
            },
            "bias": bias,
            "threshold": threshold,
            "source_oof_delta": float(chosen["source_oof_delta"]),
            "source_oof_auroc": chosen["source_oof_auroc"],
            "old_b_full_union_source_delta": old_full_delta,
            "targets": target_report,
            "model": model_payload,
        }

    # Preselect only by source OOF. The target reports are retained for audit.
    best_variant = max(
        reports,
        key=lambda name: reports[name]["source_oof_delta"],
    )
    joblib.dump(reports[best_variant]["model"], MODEL_OUT)
    report = {
        "version": "p2-b-v2-residual-shadow-v1",
        "protocol": {
            "strict_causal_k": 8,
            "source_only_model_selection": True,
            "target_threshold_tuning": False,
            "v4_read": False,
            "extra223_read": False,
        },
        "selected_by_source_oof": best_variant,
        "variants": {
            name: {
                key: value
                for key, value in row.items()
                if key != "model"
            }
            for name, row in reports.items()
        },
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(
        {
            "selected_by_source_oof": best_variant,
            "variants": {
                name: {
                    "source_oof_delta": row["source_oof_delta"],
                    "old_b_full_union_source_delta": row[
                        "old_b_full_union_source_delta"
                    ],
                    "fresh70": row["targets"]["fresh70"][
                        "delta_vs_p1"
                    ],
                    "davis": row["targets"]["davis"]["delta_vs_p1"],
                    "ytvos": row["targets"]["ytvos"]["delta_vs_p1"],
                    "selected_fresh70": row["targets"]["fresh70"][
                        "selected"
                    ],
                    "selected_davis": row["targets"]["davis"][
                        "selected"
                    ],
                    "selected_ytvos": row["targets"]["ytvos"][
                        "selected"
                    ],
                }
                for name, row in reports.items()
            },
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
