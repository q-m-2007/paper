#!/usr/bin/env python3
"""Evaluate the frozen train64 bilinear identity head on dev64 once."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import train64_bilinear_identity_v1 as bil


def load_split_multi(root: Path):
    rows = []
    for path in sorted(root.glob("shard*_perframe.jsonl")):
        rows.extend(
            json.loads(line)
            for line in path.read_text().splitlines()
            if line.strip()
        )
    by_expr = {}
    for row in rows:
        key = f"{row['video']}::{row['exp_id']}"
        by_expr.setdefault(key, []).append(row)
    out = {}
    for key, values in by_expr.items():
        values.sort(key=lambda r: int(r["frame"]))
        video, eid = key.split("::", 1)
        with np.load(root / "expressions" / f"{video}__{eid}.npz") as z:
            m_mem = z["m_mem_pooled"].astype(np.float32)
            m_nomem = z["m_nomem_pooled"].astype(np.float32)
            l_mem = z["l_mem_pooled"].astype(np.float32)
            l_nomem = z["l_nomem_pooled"].astype(np.float32)
            prompt = z["prompt_cls"].astype(np.float32)

        def norm(x):
            return x / np.maximum(
                np.linalg.norm(x, axis=1, keepdims=True), 1e-8
            )

        out[key] = {
            "rows": values,
            "vm": torch.from_numpy(
                np.concatenate(
                    [norm(m_mem), norm(m_nomem)], axis=1
                )
            ),
            "vl": torch.from_numpy(
                np.concatenate(
                    [norm(l_mem), norm(l_nomem)], axis=1
                )
            ),
            "p": torch.from_numpy(norm(prompt)),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", type=Path, required=True)
    ap.add_argument("--dev-dir", type=Path, required=True)
    ap.add_argument("--train-manifest", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--margin", type=float, default=0.95)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train = bil.load_split(args.train_dir)
    dev = load_split_multi(args.dev_dir)
    train_videos = sorted(train)
    models = [
        bil.fit_model(train, train_videos, seed) for seed in (0, 1, 2)
    ]
    margins = [bil.margins_for(model, dev) for model in models]
    dev_margins = {
        video: np.mean([m[video] for m in margins], axis=0)
        for video in dev
    }
    result = bil.evaluate_margin(dev, dev_margins, args.margin)
    out = {
        "status": (
            "FROZEN_BILINEAR_DEV64_POSITIVE"
            if result["delta_JF"] > 0
            else "FROZEN_BILINEAR_DEV64_NOT_POSITIVE"
        ),
        "frozen_margin": args.margin,
        "n_expressions": len(dev),
        "n_frames": sum(len(d["rows"]) for d in dev.values()),
        "native_JF": result["native_JF"],
        "policy_JF": result["policy_JF"],
        "delta_JF": result["delta_JF"],
        "wins": result["wins"],
        "losses": result["losses"],
        "ties": result["ties"],
        "worst": result["worst"],
        "best": result["best"],
        "L_selected_frames": result["L_selected_frames"],
        "L_selected_rate": result["L_selected_rate"],
        "per_expression": result["per_expression"],
    }
    (args.output_dir / "frozen_bilinear_dev64_report.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    with (args.output_dir / "frozen_bilinear_dev64.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(result["per_expression"][0].keys()),
        )
        writer.writeheader()
        writer.writerows(result["per_expression"])
    print(
        json.dumps(
            {k: v for k, v in out.items() if k != "per_expression"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
