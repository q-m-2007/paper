#!/usr/bin/env python3
"""Video-grouped OOF embedding verifier for ReferDINO candidate vs P1."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler


TASKS = Path(
    "/mnt/data0/qiaomai/Documents/reports/"
    "p1_rgle_v11/out/d17_baseline/tasks.json"
)


def gate_fold(video: str) -> int:
    return int(
        hashlib.sha1(
            ("gate:" + video).encode("utf-8")
        ).hexdigest()[:8],
        16,
    ) % 5


def metrics(rows, p1_jf, ref_jf, prediction, threshold=0.0):
    triggered = prediction > threshold
    chosen = np.where(triggered, ref_jf, p1_jf)
    gain = chosen - p1_jf
    by_task = {}
    base_by_task = {}
    for (tid, _pos, _raw), value, base in zip(
        rows, chosen, p1_jf
    ):
        by_task.setdefault(tid, []).append(float(value))
        base_by_task.setdefault(tid, []).append(float(base))
    policy = float(
        np.mean([np.mean(values) for values in by_task.values()])
    )
    baseline = float(
        np.mean(
            [np.mean(values) for values in base_by_task.values()]
        )
    )
    raw0 = np.asarray(
        [raw == 0 for _, _, raw in rows], dtype=bool
    )
    raw0_triggered = triggered & raw0
    raw0_chosen = np.where(raw0_triggered, ref_jf, p1_jf)
    raw0_by_task = {}
    raw0_base = {}
    for (tid, _pos, _raw), value, base in zip(
        rows, raw0_chosen, p1_jf
    ):
        raw0_by_task.setdefault(tid, []).append(float(value))
        raw0_base.setdefault(tid, []).append(float(base))
    return {
        "frames": len(rows),
        "baseline_jf": baseline,
        "policy_jf": policy,
        "delta_jf": policy - baseline,
        "triggered": int(triggered.sum()),
        "trigger_rate": float(triggered.mean()),
        "wins_gt_0_5": int((gain[triggered] > 0.5).sum()),
        "losses_lt_minus_0_5": int(
            (gain[triggered] < -0.5).sum()
        ),
        "ties": int((np.abs(gain[triggered]) <= 0.5).sum()),
        "raw0_delta_jf": float(
            np.mean(
                [
                    np.mean(values)
                    for values in raw0_by_task.values()
                ]
            )
            - np.mean(
                [
                    np.mean(values)
                    for values in raw0_base.values()
                ]
            )
        ),
    }


class BilinearVerifier(nn.Module):
    def __init__(self, dim: int = 256, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden // 2, 1),
        )

    def forward(
        self, query: torch.Tensor, feature: torch.Tensor
    ) -> torch.Tensor:
        return self.net(
            torch.cat([query, feature, query * feature], dim=-1)
        ).squeeze(-1)


def train_diagonal(
    q: np.ndarray,
    cand: np.ndarray,
    p1: np.ndarray,
    gain: np.ndarray,
    folds: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    out = np.zeros(len(q), dtype=np.float64)
    delta = cand - p1
    for fold in range(5):
        train = folds != fold
        hold = folds == fold
        weight = torch.zeros(256, requires_grad=True, device=device)
        bias = torch.zeros((), requires_grad=True, device=device)
        qt = torch.from_numpy(q[train]).to(device)
        dt = torch.from_numpy(delta[train]).to(device)
        yt = torch.from_numpy(
            np.clip(gain[train], -80, 80).astype(np.float32)
        ).to(device)
        optimizer = torch.optim.Adam([weight, bias], lr=0.03)
        for _ in range(250):
            pred = (qt * dt * weight).sum(-1) + bias
            loss = F.smooth_l1_loss(pred, yt, beta=5.0)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.inference_mode():
            pred = (
                torch.from_numpy(q[hold]).to(device)
                * torch.from_numpy(delta[hold]).to(device)
                * weight
            ).sum(-1) + bias
        out[hold] = pred.cpu().numpy()
    return out


def train_mlp(
    q: np.ndarray,
    cand: np.ndarray,
    p1: np.ndarray,
    gain: np.ndarray,
    folds: np.ndarray,
    device: torch.device,
    binary: bool,
) -> np.ndarray:
    out = np.zeros(len(q), dtype=np.float64)
    for fold in range(5):
        train = folds != fold
        hold = folds == fold
        torch.manual_seed(20261227 + fold)
        model = BilinearVerifier().to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=1e-3, weight_decay=0.03
        )
        q_train = torch.from_numpy(q[train]).to(device)
        c_train = torch.from_numpy(cand[train]).to(device)
        p_train = torch.from_numpy(p1[train]).to(device)
        target = (
            (gain[train] > 0.0).astype(np.float32)
            if binary
            else np.clip(gain[train], -80, 80).astype(np.float32)
        )
        target_t = torch.from_numpy(target).to(device)
        rng = np.random.default_rng(20261227 + fold)
        for _ in range(80):
            order = rng.permutation(len(q_train))
            for start in range(0, len(order), 256):
                idx = torch.from_numpy(
                    order[start : start + 256]
                ).long().to(device)
                diff = model(q_train[idx], c_train[idx]) - model(
                    q_train[idx], p_train[idx]
                )
                if binary:
                    loss = F.binary_cross_entropy_with_logits(
                        diff, target_t[idx]
                    )
                else:
                    loss = F.smooth_l1_loss(
                        diff, target_t[idx], beta=5.0
                    )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        model.eval()
        with torch.inference_mode():
            diff = model(
                torch.from_numpy(q[hold]).to(device),
                torch.from_numpy(cand[hold]).to(device),
            ) - model(
                torch.from_numpy(q[hold]).to(device),
                torch.from_numpy(p1[hold]).to(device),
            )
        out[hold] = diff.cpu().numpy()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parts = [
        dict(np.load(path, allow_pickle=True))
        for path in sorted(args.inputs.glob("shard_*.npz"))
    ]
    arrays = {
        key: np.concatenate([part[key] for part in parts], axis=0)
        for key in (
            "query",
            "candidate",
            "p1",
            "global_context",
            "scalars",
        )
    }
    q = arrays["query"].astype(np.float32)
    cand = arrays["candidate"].astype(np.float32)
    p1 = arrays["p1"].astype(np.float32)
    context = arrays["global_context"].astype(np.float32)
    scalar = arrays["scalars"]
    tid = scalar[:, 0].astype(np.int64)
    pos = scalar[:, 1].astype(np.int64)
    p1_jf = scalar[:, 2].astype(np.float64)
    ref_jf = scalar[:, 3].astype(np.float64)
    gain = scalar[:, 4].astype(np.float64)
    action = scalar[:, 12].astype(np.int64)
    raw = scalar[:, 13].astype(np.int64)
    tasks = json.loads(TASKS.read_text())
    rows = [
        (int(t), int(p), int(raw_value))
        for t, p, raw_value in zip(tid, pos, raw)
    ]
    folds = np.asarray(
        [gate_fold(str(tasks[int(t)]["video"])) for t in tid],
        dtype=np.int64,
    )

    q_cand = (q * cand).sum(1)
    q_p1 = (q * p1).sum(1)
    cand_p1 = (cand * p1).sum(1)
    q_global = (q * context).sum(1)
    cand_global = (cand * context).sum(1)
    p1_global = (p1 * context).sum(1)
    scalar_features = np.stack(
        [
            q_cand,
            q_p1,
            q_cand - q_p1,
            cand_p1,
            q_global,
            cand_global,
            p1_global,
            cand_global - p1_global,
            scalar[:, 5],
            scalar[:, 6],
            scalar[:, 7],
            scalar[:, 8] / np.maximum(scalar[:, 9], 1e-5),
            np.log(np.maximum(scalar[:, 8], 1e-5))
            - np.log(np.maximum(scalar[:, 9], 1e-5)),
            scalar[:, 10],
            scalar[:, 11],
            (raw == 0).astype(np.float32),
        ],
        axis=1,
    ).astype(np.float32)

    predictions = {
        "fixed_q_dot_difference": q_cand - q_p1,
    }
    for name, model in (
        ("scalar_ridge", "ridge"),
        ("scalar_logistic", "logistic"),
        ("scalar_hgb", "hgb"),
    ):
        pred = np.zeros(len(rows), dtype=np.float64)
        for fold in range(5):
            train = folds != fold
            hold = folds == fold
            if model == "hgb":
                fitted = HistGradientBoostingRegressor(
                    max_iter=120,
                    learning_rate=0.04,
                    max_leaf_nodes=15,
                    min_samples_leaf=100,
                    l2_regularization=50.0,
                    max_features=0.8,
                    random_state=20261227 + fold,
                )
                fitted.fit(
                    scalar_features[train],
                    np.clip(gain[train], -80, 80),
                )
                pred[hold] = fitted.predict(scalar_features[hold])
            else:
                scaler = StandardScaler().fit(
                    scalar_features[train]
                )
                xtr = np.clip(
                    scaler.transform(scalar_features[train]), -5, 5
                )
                xte = np.clip(
                    scaler.transform(scalar_features[hold]), -5, 5
                )
                if model == "ridge":
                    fitted = Ridge(alpha=20.0)
                    fitted.fit(xtr, np.clip(gain[train], -80, 80))
                    pred[hold] = fitted.predict(xte)
                else:
                    fitted = LogisticRegression(
                        C=0.05,
                        max_iter=2000,
                        class_weight="balanced",
                    )
                    fitted.fit(xtr, (gain[train] > 0).astype(int))
                    pred[hold] = fitted.predict_proba(xte)[:, 1]
        predictions[name] = pred

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    predictions["diagonal_bilinear"] = train_diagonal(
        q, cand, p1, gain, folds, device
    )
    predictions["mlp_regression"] = train_mlp(
        q, cand, p1, gain, folds, device, binary=False
    )
    predictions["mlp_binary"] = train_mlp(
        q, cand, p1, gain, folds, device, binary=True
    )

    report = {
        "scope": {
            "frames": len(rows),
            "tasks": len(set(tid.tolist())),
            "folds": "video-grouped internal 5-fold",
            "model_held_out": True,
            "strictly_causal_k8": True,
            "threshold_search": False,
        },
        "dot_signal": {
            "q_cand_minus_q_p1_mean": float(
                (q_cand - q_p1).mean()
            ),
        },
        "models": {},
    }
    for name, pred in predictions.items():
        threshold = 0.5 if name == "scalar_logistic" else 0.0
        report["models"][name] = {
            "threshold": threshold,
            **metrics(rows, p1_jf, ref_jf, pred, threshold),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
