#!/usr/bin/env python3
"""LOVO proof with enhanced SAMWISE internal branch representations."""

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

import dev32_lovo_logistic_v1 as base


def _read(value):
    return 0.0 if value is None else float(value)


def _cos(a, b):
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return 0.0 if denom <= 1e-8 else float(np.dot(a, b) / denom)


def _enhanced_features(rows, npz_path: Path):
    x0 = base._features(rows)
    with np.load(npz_path) as z:
        mp = z["m_obj_ptr"].astype(np.float32)
        lp = z["l_obj_ptr"].astype(np.float32)
        me = z["m_early_obj_ptr"].astype(np.float32)
        le = z["l_early_obj_ptr"].astype(np.float32)
    extra = []
    hist = defaultdict(list)
    for t, row in enumerate(rows):
        m_prev = 1.0 if t == 0 else _cos(mp[t], mp[t - 1])
        l_prev = 1.0 if t == 0 else _cos(lp[t], lp[t - 1])
        m_to_l_prev = 1.0 if t == 0 else _cos(mp[t], lp[t - 1])
        l_to_m_prev = 1.0 if t == 0 else _cos(lp[t], mp[t - 1])
        ptr_cross = _cos(mp[t], lp[t])
        early_cross = _cos(me[t], le[t])
        m_conf = _read(row.get("m_confidence"))
        l_conf = _read(row.get("l_confidence"))
        vals = [
            m_conf - l_conf,
            _read(row.get("cos_mem_own_nomem_own")),
            _read(row.get("cos_memM_vs_memL")),
            _read(row.get("cos_nomemM_vs_nomemL")),
            _read(row.get("cos_memM_vs_nomemM")),
            _read(row.get("cos_memL_vs_nomemL")),
            m_prev,
            l_prev,
            m_prev - l_prev,
            m_to_l_prev - l_to_m_prev,
            ptr_cross,
            early_cross,
        ]
        for name, value in (
            ("m_prev", m_prev),
            ("l_prev", l_prev),
            ("ptr_cross", ptr_cross),
            ("m_to_l_prev", m_to_l_prev),
            ("l_to_m_prev", l_to_m_prev),
        ):
            hist[name].append(value)
            hist[name] = hist[name][-8:]
        vals.extend(
            float(np.mean(hist[name]))
            for name in (
                "m_prev",
                "l_prev",
                "ptr_cross",
                "m_to_l_prev",
                "l_to_m_prev",
            )
        )
        extra.append(vals)
    return np.concatenate([x0, np.asarray(extra, dtype=np.float64)], axis=1)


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
    for vals in by_video.values():
        vals.sort(key=lambda r: int(r["frame"]))
    videos = sorted(by_video)
    x_by_video = {
        video: _enhanced_features(
            by_video[video],
            args.input_dir
            / "expressions"
            / f"{video}__{by_video[video][0]['exp_id']}.npz",
        )
        for video in videos
    }
    y_by_video = {
        video: np.asarray(
            [base._frame_delta(r) for r in by_video[video]]
        )
        for video in videos
    }
    records = []
    for holdout in videos:
        train_videos = [v for v in videos if v != holdout]
        x_train = np.concatenate([x_by_video[v] for v in train_videos])
        y_train_raw = np.concatenate([y_by_video[v] for v in train_videos])
        y_train = (y_train_raw > 1e-9).astype(np.int64)
        w_train = np.maximum(np.abs(y_train_raw), 1e-6)
        scaler = StandardScaler()
        xt = scaler.fit_transform(x_train)
        clf = LogisticRegression(
            C=0.5,
            max_iter=3000,
            solver="lbfgs",
            random_state=0,
        ).fit(xt, y_train, sample_weight=w_train)
        p_l = clf.predict_proba(
            scaler.transform(x_by_video[holdout])
        )[:, 1]
        choose_l = p_l >= 0.5
        vr = by_video[holdout]
        j = float(
            np.mean(
                [
                    float(r["l_J"] if c else r["m_J"])
                    for r, c in zip(vr, choose_l)
                ]
            )
        )
        f = float(
            np.mean(
                [
                    float(r["l_F"] if c else r["m_F"])
                    for r, c in zip(vr, choose_l)
                ]
            )
        )
        native = float(np.mean([float(r["native_JF"]) for r in vr]))
        records.append(
            {
                "video": holdout,
                "exp_id": str(vr[0]["exp_id"]),
                "n_frames": len(vr),
                "JF_policy": 0.5 * (j + f),
                "JF_native": native,
                "delta": 0.5 * (j + f) - native,
                "n_L": int(choose_l.sum()),
            }
        )
    deltas = np.asarray([r["delta"] for r in records])
    rng = np.random.default_rng(20261229)
    boot = np.mean(
        rng.choice(deltas, size=(5000, len(deltas)), replace=True), axis=1
    )
    out = {
        "status": (
            "DEV32_ENHANCED_LOVO_POSITIVE"
            if float(deltas.mean()) > 0
            else "DEV32_ENHANCED_LOVO_NOT_POSITIVE"
        ),
        "n_expressions": len(records),
        "n_frames": len(rows),
        "native_JF": float(np.mean([r["JF_native"] for r in records])),
        "policy_JF": float(np.mean([r["JF_policy"] for r in records])),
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
        "L_selected_frames": int(sum(r["n_L"] for r in records)),
        "L_selected_rate": float(
            sum(r["n_L"] for r in records) / len(rows)
        ),
        "per_expression": records,
    }
    (args.output_dir / "dev32_enhanced_lovo_report.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    with (args.output_dir / "dev32_enhanced_lovo.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(records[0].keys())
        )
        writer.writeheader()
        writer.writerows(records)
    print(
        json.dumps(
            {k: v for k, v in out.items() if k != "per_expression"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
