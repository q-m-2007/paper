#!/usr/bin/env python3
"""Train on 128 train529 videos; evaluate only after train-OOF calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import train64_bilinear_identity_v1 as bil
import eval_frozen_bilinear_dev64_v1 as e64


def load_train(paths):
    merged = {}
    for path in paths:
        merged.update(bil.load_split(path))
    return merged


def arrays_all(train, videos):
    vm = torch.cat([train[v]["vm"] for v in videos])
    vl = torch.cat([train[v]["vl"] for v in videos])
    p = torch.cat([train[v]["p"] for v in videos])
    y = []
    for v in videos:
        for row in train[v]["rows"]:
            pos = (
                float(row["m_l_mask_iou96"]) < 0.5
                and float(row["m_J"]) < 50.0
                and float(row["l_J"]) >= 50.0
            )
            y.append(1 if pos else 0)
    return vm, vl, p, torch.tensor(y, dtype=torch.long)


def arrays_labeled(train, videos):
    vm, vl, p, y = [], [], [], []
    for v in videos:
        d = train[v]
        inds, yy = [], []
        for i, row in enumerate(d["rows"]):
            if float(row["m_l_mask_iou96"]) >= 0.5:
                continue
            mc = float(row["m_J"]) >= 50.0
            lc = float(row["l_J"]) >= 50.0
            if mc and not lc:
                inds.append(i)
                yy.append(0)
            elif lc and not mc:
                inds.append(i)
                yy.append(1)
        if not inds:
            continue
        idx = torch.tensor(inds, dtype=torch.long)
        vm.append(d["vm"][idx])
        vl.append(d["vl"][idx])
        p.append(d["p"][idx])
        y.extend(yy)
    return (
        torch.cat(vm),
        torch.cat(vl),
        torch.cat(p),
        torch.tensor(y, dtype=torch.long),
    )


def fit(train, videos, seed, label_mode):
    torch.manual_seed(seed)
    if label_mode == "all":
        vm, vl, p, y = arrays_all(train, videos)
    else:
        vm, vl, p, y = arrays_labeled(train, videos)
    model = bil.BilinearScorer()
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.02)
    for _ in range(80):
        opt.zero_grad()
        logits = torch.stack([model(vm, p), model(vl, p)], dim=1)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        opt.step()
    model.eval()
    return model


def get_margins(models, data):
    per_model = [bil.margins_for(model, data) for model in models]
    return {
        key: np.mean([m[key] for m in per_model], axis=0)
        for key in data
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--dev32", type=Path, required=True)
    ap.add_argument("--dev64", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train = load_train(args.train_dirs)
    dev32 = bil.load_split(args.dev32)
    dev64 = e64.load_split_multi(args.dev64)
    manifest = json.loads(args.manifest.read_text())
    fold = {str(r["video"]): int(r["fold"]) for r in manifest["expressions"]}
    videos = sorted(train)
    if len(videos) != 128:
        raise RuntimeError(("expected 128 train videos", len(videos)))
    thresholds = [0.5, 0.8, 0.9, 0.93, 0.95, 0.97, 0.99]
    report = {}
    for label_mode in ("all", "labeled"):
        oof = {}
        for f in range(5):
            tv = [v for v in videos if fold[v] != f]
            vv = [v for v in videos if fold[v] == f]
            models = [fit(train, tv, s, label_mode) for s in (0, 1, 2)]
            oof.update(get_margins(models, {v: train[v] for v in vv}))
        calibration = []
        for t in thresholds:
            result = bil.evaluate_margin(train, oof, t)
            calibration.append(
                {
                    "threshold": t,
                    "delta_JF": result["delta_JF"],
                    "L_selected_rate": result["L_selected_rate"],
                }
            )
        best = max(calibration, key=lambda x: x["delta_JF"])
        t = float(best["threshold"])
        full_models = [fit(train, videos, s, label_mode) for s in (0, 1, 2)]
        m32 = get_margins(full_models, dev32)
        m64 = get_margins(full_models, dev64)
        r32 = bil.evaluate_margin(dev32, m32, t)
        r64 = bil.evaluate_margin(dev64, m64, t)
        report[label_mode] = {
            "chosen_threshold": t,
            "calibration": calibration,
            "train128_oof": bil.evaluate_margin(train, oof, t),
            "dev32": {k: v for k, v in r32.items() if k != "per_expression"},
            "dev64": {k: v for k, v in r64.items() if k != "per_expression"},
        }
    (args.output_dir / "train128_bilinear_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
