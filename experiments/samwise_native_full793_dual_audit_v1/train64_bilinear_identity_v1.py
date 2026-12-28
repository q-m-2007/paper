#!/usr/bin/env python3
"""Train a tiny shared-projection text/mask identity head on train64."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_split(root: Path):
    rows = []
    for path in sorted(root.glob("shard*_perframe.jsonl")):
        rows.extend(
            json.loads(line)
            for line in path.read_text().splitlines()
            if line.strip()
        )
    by_video = defaultdict(list)
    for row in rows:
        by_video[row["video"]].append(row)
    out = {}
    for video, values in by_video.items():
        values.sort(key=lambda r: int(r["frame"]))
        eid = str(values[0]["exp_id"])
        with np.load(root / "expressions" / f"{video}__{eid}.npz") as z:
            m_mem = z["m_mem_pooled"].astype(np.float32)
            m_nomem = z["m_nomem_pooled"].astype(np.float32)
            l_mem = z["l_mem_pooled"].astype(np.float32)
            l_nomem = z["l_nomem_pooled"].astype(np.float32)
            prompt = z["prompt_cls"].astype(np.float32)

        def norm(x):
            return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)

        vm = np.concatenate([norm(m_mem), norm(m_nomem)], axis=1)
        vl = np.concatenate([norm(l_mem), norm(l_nomem)], axis=1)
        out[video] = {
            "rows": values,
            "vm": torch.from_numpy(vm),
            "vl": torch.from_numpy(vl),
            "p": torch.from_numpy(norm(prompt)),
        }
    return out


class BilinearScorer(nn.Module):
    def __init__(self, rank=8):
        super().__init__()
        self.v_proj = nn.Linear(512, rank, bias=False)
        self.p_proj = nn.Linear(256, rank, bias=False)
        nn.init.normal_(self.v_proj.weight, std=0.02)
        nn.init.normal_(self.p_proj.weight, std=0.02)

    def forward(self, visual, prompt):
        v = F.normalize(self.v_proj(visual), dim=-1, eps=1e-6)
        p = F.normalize(self.p_proj(prompt), dim=-1, eps=1e-6)
        return (v * p).sum(dim=-1)


def training_arrays(split_data, videos):
    vms, vls, ps, ys = [], [], [], []
    for video in videos:
        d = split_data[video]
        rows = d["rows"]
        inds, yy = [], []
        for i, row in enumerate(rows):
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
        vms.append(d["vm"][idx])
        vls.append(d["vl"][idx])
        ps.append(d["p"][idx])
        ys.append(torch.tensor(yy, dtype=torch.long))
    return (
        torch.cat(vms),
        torch.cat(vls),
        torch.cat(ps),
        torch.cat(ys),
    )


def fit_model(train_data, videos, seed):
    torch.manual_seed(seed)
    vm, vl, p, y = training_arrays(train_data, videos)
    model = BilinearScorer()
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.02)
    for _ in range(60):
        opt.zero_grad()
        sm = model(vm, p)
        sl = model(vl, p)
        logits = torch.stack([sm, sl], dim=1)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        opt.step()
    model.eval()
    return model


def margins_for(model, split_data):
    result = {}
    with torch.no_grad():
        for video, d in split_data.items():
            result[video] = (
                model(d["vl"], d["p"]) - model(d["vm"], d["p"])
            ).cpu().numpy()
    return result


def evaluate_margin(split_data, margins, margin, *, update_meta=False):
    records = []
    selected = 0
    total = 0
    for video, d in sorted(split_data.items()):
        rows = d["rows"]
        choose = np.asarray(
            [
                (
                    float(row["m_l_mask_iou96"]) < 0.5
                    and float(margins[video][i]) > margin
                )
                for i, row in enumerate(rows)
            ],
            dtype=bool,
        )
        j = float(
            np.mean(
                [
                    float(r["l_J"] if c else r["m_J"])
                    for r, c in zip(rows, choose)
                ]
            )
        )
        f = float(
            np.mean(
                [
                    float(r["l_F"] if c else r["m_F"])
                    for r, c in zip(rows, choose)
                ]
            )
        )
        native = 0.5 * (
            float(np.mean([float(r["native_J"]) for r in rows]))
            + float(np.mean([float(r["native_F"]) for r in rows]))
        )
        records.append(
            {
                "video": video,
                "exp_id": str(rows[0]["exp_id"]),
                "n_frames": len(rows),
                "J_policy": j,
                "F_policy": f,
                "JF_policy": 0.5 * (j + f),
                "JF_native": native,
                "delta": 0.5 * (j + f) - native,
                "n_L": int(choose.sum()),
                "mean_L": None,
            }
        )
        selected += int(choose.sum())
        total += len(rows)
    deltas = np.asarray([r["delta"] for r in records])
    return {
        "native_JF": float(np.mean([r["JF_native"] for r in records])),
        "policy_JF": float(np.mean([r["JF_policy"] for r in records])),
        "delta_JF": float(deltas.mean()),
        "wins": int((deltas > 1e-9).sum()),
        "losses": int((deltas < -1e-9).sum()),
        "ties": int((np.abs(deltas) <= 1e-9).sum()),
        "worst": float(deltas.min()),
        "best": float(deltas.max()),
        "L_selected_frames": selected,
        "L_selected_rate": selected / max(total, 1),
        "per_expression": records,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", type=Path, required=True)
    ap.add_argument("--dev-dir", type=Path, required=True)
    ap.add_argument("--train-manifest", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train = load_split(args.train_dir)
    dev = load_split(args.dev_dir)
    manifest = json.loads(args.train_manifest.read_text())
    fold = {str(r["video"]): int(r["fold"]) for r in manifest["expressions"]}
    videos = sorted(train)

    # Five-fold video-grouped OOF predictions on train64.
    oof = {}
    fold_metrics = []
    for f in range(5):
        train_videos = [v for v in videos if fold[v] != f]
        val_videos = [v for v in videos if fold[v] == f]
        models = [fit_model(train, train_videos, seed) for seed in (0, 1, 2)]
        val_margins = [margins_for(model, {v: train[v] for v in val_videos}) for model in models]
        for video in val_videos:
            oof[video] = np.mean([m[video] for m in val_margins], axis=0)
        metrics = evaluate_margin(
            {v: train[v] for v in val_videos},
            oof,
            0.0,
        )
        fold_metrics.append(
            {
                "fold": f,
                "delta_JF": metrics["delta_JF"],
                "L_selected_frames": metrics["L_selected_frames"],
                "wins": metrics["wins"],
                "losses": metrics["losses"],
            }
        )

    # Calibrate one margin on train OOF only.
    margin_grid = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
    calibration = []
    for margin in margin_grid:
        result = evaluate_margin(train, oof, margin)
        calibration.append(
            {
                "margin": margin,
                "delta_JF": result["delta_JF"],
                "L_selected_rate": result["L_selected_rate"],
            }
        )
    best = max(calibration, key=lambda x: x["delta_JF"])
    chosen_margin = float(best["margin"])
    train_oof = evaluate_margin(train, oof, chosen_margin)

    # Refit on all train64, average 3 deterministic seeds, test once on dev32.
    full_models = [fit_model(train, videos, seed) for seed in (0, 1, 2)]
    dev_margins_list = [margins_for(model, dev) for model in full_models]
    dev_margins = {
        video: np.mean([m[video] for m in dev_margins_list], axis=0)
        for video in dev
    }
    dev_result = evaluate_margin(dev, dev_margins, chosen_margin)
    for row in dev_result["per_expression"]:
        row["mean_L"] = None
    result = {
        "status": (
            "BILINEAR_TRAIN64_TO_DEV32_POSITIVE"
            if dev_result["delta_JF"] > 0
            else "BILINEAR_TRAIN64_TO_DEV32_NOT_POSITIVE"
        ),
        "rank": 8,
        "calibration_on_train_oof": calibration,
        "chosen_margin": chosen_margin,
        "train64_oof": {
            k: v for k, v in train_oof.items() if k != "per_expression"
        },
        "train64_folds": fold_metrics,
        "dev32": {
            k: v for k, v in dev_result.items() if k != "per_expression"
        },
        "dev32_per_expression": dev_result["per_expression"],
    }
    (args.output_dir / "train64_dev32_bilinear_report.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    with (args.output_dir / "train64_dev32_bilinear_predictions.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(dev_result["per_expression"][0].keys()),
        )
        writer.writeheader()
        writer.writerows(dev_result["per_expression"])
    print(
        json.dumps(
            {
                "status": result["status"],
                "chosen_margin": chosen_margin,
                "train64_oof": result["train64_oof"],
                "train64_folds": fold_metrics,
                "dev32": result["dev32"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
