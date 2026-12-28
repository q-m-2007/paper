#!/usr/bin/env python3
"""Video-held-out minimal learned P1 proof on the frozen dev32 slice."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def _sigmoid_margin(v):
    if v is None:
        return 0.0
    return math.tanh(float(v))


def _reading(value):
    return 0.0 if value is None else float(value)


def _features(rows):
    out = []
    hist = {
        "d_obj": [],
        "d_iou": [],
        "iou": [],
        "d_area": [],
    }
    for row in rows:
        m_obj = _reading(row["m_obj_score"])
        l_obj = _reading(row["l_obj_score"])
        m_iou = _reading(row["m_iou_pred"])
        l_iou = _reading(row["l_iou_pred"])
        m_area = float(row["m96_area_frac"])
        l_area = float(row["l96_area_frac"])
        d_obj = l_obj - m_obj
        d_iou = l_iou - m_iou
        miou = float(row["m_l_mask_iou96"])
        d_area = math.log((l_area + 1e-4) / (m_area + 1e-4))
        cme = row["cme_margin"]
        cur = [d_obj, d_iou, miou, d_area, _sigmoid_margin(cme)]
        for name, value in (
            ("d_obj", d_obj),
            ("d_iou", d_iou),
            ("iou", miou),
            ("d_area", d_area),
        ):
            hist[name].append(value)
            hist[name] = hist[name][-8:]
        rolling = [
            float(np.mean(hist[name]))
            for name in ("d_obj", "d_iou", "iou", "d_area")
        ]
        out.append(cur + rolling)
    return np.asarray(out, dtype=np.float64)


def _frame_delta(row):
    return (
        (float(row["l_J"]) + float(row["l_F"]))
        - (float(row["m_J"]) + float(row["m_F"]))
    ) / 2.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    rows = []
    for path in sorted(args.input_dir.glob("shard*_perframe.jsonl")):
        rows.extend(
            json.loads(line)
            for line in path.read_text().splitlines()
            if line.strip()
        )
    by_video = defaultdict(list)
    for row in rows:
        by_video[row["video"]].append(row)
    for values in by_video.values():
        values.sort(key=lambda r: int(r["frame"]))
    videos = sorted(by_video)

    all_x = {}
    all_y = {}
    all_w = {}
    for video in videos:
        vr = by_video[video]
        all_x[video] = _features(vr)
        delta = np.asarray([_frame_delta(r) for r in vr])
        all_y[video] = (delta > 1e-9).astype(np.int64)
        all_w[video] = np.maximum(np.abs(delta), 1e-6)

    per_expr = []
    for holdout in videos:
        x_train = np.concatenate(
            [all_x[v] for v in videos if v != holdout], axis=0
        )
        y_train = np.concatenate(
            [all_y[v] for v in videos if v != holdout], axis=0
        )
        w_train = np.concatenate(
            [all_w[v] for v in videos if v != holdout], axis=0
        )
        scaler = StandardScaler()
        xt = scaler.fit_transform(x_train)
        clf = LogisticRegression(
            C=1.0,
            max_iter=2000,
            solver="lbfgs",
            random_state=0,
        )
        clf.fit(xt, y_train, sample_weight=w_train)
        xh = scaler.transform(all_x[holdout])
        p_l = clf.predict_proba(xh)[:, 1]
        choose_l = p_l >= 0.5
        vr = by_video[holdout]
        selected_j = [
            float(r["l_J"] if choose else r["m_J"])
            for r, choose in zip(vr, choose_l)
        ]
        selected_f = [
            float(r["l_F"] if choose else r["m_F"])
            for r, choose in zip(vr, choose_l)
        ]
        native_j = float(np.mean([float(r["native_J"]) for r in vr]))
        native_f = float(np.mean([float(r["native_F"]) for r in vr]))
        pol_j = float(np.mean(selected_j))
        pol_f = float(np.mean(selected_f))
        per_expr.append(
            {
                "video": holdout,
                "exp_id": str(vr[0]["exp_id"]),
                "n_frames": len(vr),
                "J_policy": pol_j,
                "F_policy": pol_f,
                "JF_policy": 0.5 * (pol_j + pol_f),
                "J_native": native_j,
                "F_native": native_f,
                "JF_native": 0.5 * (native_j + native_f),
                "delta": 0.5 * (pol_j - native_j + pol_f - native_f),
                "n_L": int(choose_l.sum()),
                "mean_p_L": float(p_l.mean()),
            }
        )
    deltas = np.asarray([r["delta"] for r in per_expr])
    rng = np.random.default_rng(20261229)
    boot = np.mean(
        rng.choice(deltas, size=(5000, len(deltas)), replace=True), axis=1
    )
    result = {
        "status": (
            "DEV32_LOVO_LOGISTIC_POSITIVE"
            if float(deltas.mean()) > 0
            else "DEV32_LOVO_LOGISTIC_NOT_POSITIVE"
        ),
        "n_expressions": len(per_expr),
        "n_frames": len(rows),
        "native_JF": float(
            np.mean([r["JF_native"] for r in per_expr])
        ),
        "policy_JF": float(
            np.mean([r["JF_policy"] for r in per_expr])
        ),
        "delta_JF": float(deltas.mean()),
        "wins": int((deltas > 1e-9).sum()),
        "losses": int((deltas < -1e-9).sum()),
        "ties": int((np.abs(deltas) <= 1e-9).sum()),
        "worst": float(deltas.min()),
        "best": float(deltas.max()),
        "bootstrap95_ci": [
            float(np.quantile(boot, 0.025)),
            float(np.quantile(boot, 0.975)),
        ],
        "L_selected_frames": int(sum(r["n_L"] for r in per_expr)),
        "L_selected_rate": float(
            sum(r["n_L"] for r in per_expr) / len(rows)
        ),
        "per_expression": per_expr,
    }
    (args.output_dir / "dev32_lovo_logistic_report.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    with (args.output_dir / "dev32_lovo_logistic.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(per_expr[0].keys())
        )
        writer.writeheader()
        writer.writerows(per_expr)
    print(json.dumps({k: v for k, v in result.items() if k != "per_expression"}, indent=2))


if __name__ == "__main__":
    main()
