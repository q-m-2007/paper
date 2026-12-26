#!/usr/bin/env python3
"""Leave-one-family-out ablation for the frozen P2 A/B risk-gate features."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold

from audit_p2_protocol_v1 import (
    GATE_A,
    GATE_B,
    OUT_ROOT,
    feature_group,
    hgb_model,
    safe_auc,
    select_threshold,
    weighted_delta_subset,
)


DOMAINS = ("train529", "fresh70", "davis", "ytvos")


def load_records(path: Path) -> dict[str, dict]:
    archive = np.load(path, allow_pickle=True)
    out = {}
    for domain in DOMAINS:
        prefix = f"{domain}__"
        out[domain] = {
            key[len(prefix) :]: archive[key]
            for key in archive.files
            if key.startswith(prefix)
        }
    return out


def oof_gate(
    records: dict,
    category: int,
    columns: list[int],
    seed_base: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    source = records["train529"]
    mask = source["category"] == category
    x = source["x_gate"][mask][:, columns]
    y = source["gain"][mask]
    video = source["video"][mask]
    task = source["task"][mask]
    pred = np.zeros(len(y), dtype=np.float32)
    for fold, (fit, val) in enumerate(
        GroupKFold(n_splits=5).split(x, y, video)
    ):
        model = hgb_model(seed_base + fold)
        model.fit(x[fit], y[fit])
        pred[val] = model.predict(x[val])
    threshold, delta, selected = select_threshold(
        pred, y, task, source["task_frames"]
    )
    full = hgb_model(seed_base + 100)
    full.fit(x, y)
    return full, pred, np.asarray(
        [threshold, delta, selected], dtype=np.float64
    ), y


def denom_for(domain: str, record: dict) -> np.ndarray:
    denom = record["task_frames"].astype(np.float64)
    if domain == "ytvos":
        denom = np.maximum(denom - 1.0, 1.0)
    return denom


def evaluate_policy_fixed(
    domain: str,
    record: dict,
    category: int,
    columns: list[int],
    model,
    threshold: float,
) -> dict:
    mask = record["category"] == category
    rows = np.flatnonzero(mask & record["selected_orig"].astype(bool))
    score = model.predict(record["x_gate"][rows][:, columns])
    keep = np.zeros(len(record["gain"]), dtype=bool)
    keep[rows[score >= threshold]] = True
    keep &= record["category"] == category
    denom = denom_for(domain, record)
    contribution = (
        keep.astype(np.float64)
        * record["gain"].astype(np.float64)
        / denom[record["task"]]
    )
    delta = float(
        np.bincount(
            record["task"],
            weights=contribution,
            minlength=len(denom),
        ).mean()
    )
    return {"delta_vs_p1": delta, "selected": int(keep.sum())}


def main() -> None:
    report_root = Path(__file__).resolve().parents[1]
    records = load_records(report_root / "out/action_records.npz")
    gate_a = joblib.load(GATE_A)
    gate_names = [str(x) for x in gate_a["common_features"]]
    for domain in DOMAINS:
        records[domain]["name"] = domain

    groups: dict[str, list[int]] = defaultdict(list)
    for i, name in enumerate(gate_names):
        groups[feature_group(name)].append(i)

    variants = {"full": list(range(len(gate_names)))}
    for group, cols in sorted(groups.items()):
        removed = set(cols)
        variants[f"drop_{group}"] = [
            i for i in range(len(gate_names)) if i not in removed
        ]

    report = {"version": "p2-risk-gate-family-loo-v1", "variants": {}}
    for variant, cols in variants.items():
        row = {"features": len(cols), "A": {}, "B": {}}
        for category, seed_base, label in (
            (0, 1000, "A"),
            (1, 2100, "B"),
        ):
            model, oof, meta, y = oof_gate(
                records, category, cols, seed_base
            )
            threshold, oof_delta, oof_selected = meta.tolist()
            entry = {
                "source_oof_delta": float(oof_delta),
                "source_oof_selected": int(oof_selected),
                "source_oof_auroc": safe_auc(
                    (y > 0).astype(np.int8), oof
                ),
                "threshold": float(threshold),
            }
            for domain in DOMAINS:
                entry[domain] = evaluate_policy_fixed(
                    domain,
                    records[domain],
                    category,
                    cols,
                    model,
                    threshold,
                )
            row[label] = entry
        row["combined_proxy_delta"] = {
            domain: (
                row["A"][domain]["delta_vs_p1"]
                + row["B"][domain]["delta_vs_p1"]
            )
            for domain in DOMAINS
        }
        report["variants"][variant] = row

    out = report_root / "out/feature_family_loo.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(
        {
            name: {
                "source_oof": (
                    v["A"]["source_oof_delta"]
                    + v["B"]["source_oof_delta"]
                ),
                **v["combined_proxy_delta"],
            }
            for name, v in report["variants"].items()
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
