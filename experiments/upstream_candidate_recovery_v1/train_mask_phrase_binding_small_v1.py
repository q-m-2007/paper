#!/usr/bin/env python3
"""Small-sample test of mask-region phrase-to-track identity binding.

Uses the existing caption-independent dense mask-region features from
``dervos_tais_pilot_v1/out/features_clean_v1/tais_features_v1.npz``.
This is only a small pre-gate probe; it does not touch full529 or sealed
data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


class PhraseTrackMatcher(nn.Module):
    def __init__(
        self,
        visual_dim: int = 224,
        text_dim: int = 768,
        hidden: int = 128,
        mode: str = "phrase",
        dropout: float = 0.10,
    ):
        super().__init__()
        self.mode = mode
        self.visual_proj = nn.Sequential(
            nn.Linear(visual_dim, hidden),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
        )
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, hidden),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
        )
        self.kind_embed = nn.Embedding(2, hidden)
        self.token_gate = nn.Linear(hidden, 1)
        self.logit_scale = nn.Parameter(torch.tensor(2.3))

    def forward(
        self,
        visual_q: torch.Tensor,
        text: torch.Tensor,
        text_valid: torch.Tensor,
        motion_mask: torch.Tensor,
        active: torch.Tensor,
    ) -> torch.Tensor:
        v = F.normalize(
            self.visual_proj(visual_q.float()), dim=-1
        )  # [B,K,T,H]
        t = self.text_proj(text.float())
        t = F.normalize(
            t + self.kind_embed(motion_mask.long()), dim=-1
        )  # [B,L,H]
        text_valid = text_valid.bool()
        active = active.bool()
        if self.mode == "phrase":
            # Each candidate frame queries each text token.  Max over
            # active frames captures when a phrase is true in the clip.
            sim = torch.einsum("bktc,blc->bktl", v, t)
            sim = sim.masked_fill(
                ~active.unsqueeze(-1), -1e9
            )
            phrase_sim = sim.max(dim=2).values  # [B,K,L]
            phrase_sim = phrase_sim.masked_fill(
                ~text_valid[:, None, :], 0.0
            )
            gate = F.softplus(
                self.token_gate(t).squeeze(-1)
            )
            gate = gate * text_valid.float()
            denom = gate.sum(dim=1, keepdim=True).clamp_min(1e-6)
            score = (phrase_sim * gate[:, None, :]).sum(
                dim=-1
            ) / denom
            return score * self.logit_scale.exp().clamp(max=100.0)
        # Mean ablation: same trainable projections but one pooled visual
        # and one pooled text vector, matching prior TAIS direct baselines.
        visual_weights = active.float()
        pooled_v = (
            v * visual_weights.unsqueeze(-1)
        ).sum(dim=2) / visual_weights.sum(
            dim=2, keepdim=True
        ).clamp_min(1.0)
        pooled_v = F.normalize(pooled_v, dim=-1)
        text_weights = text_valid.float()
        pooled_t = (
            t * text_weights.unsqueeze(-1)
        ).sum(dim=1) / text_weights.sum(
            dim=1, keepdim=True
        ).clamp_min(1.0)
        pooled_t = F.normalize(pooled_t, dim=-1)
        return torch.einsum(
            "bkc,bc->bk", pooled_v, pooled_t
        ) * self.logit_scale.exp().clamp(max=100.0)


def seeded(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def metric_report(
    scores: np.ndarray,
    active: np.ndarray,
    positive: np.ndarray,
    negative: np.ndarray,
) -> dict:
    top1 = []
    top3 = []
    pair_correct = 0
    pair_total = 0
    labels = []
    values = []
    for index in range(len(scores)):
        valid = active[index].any(axis=1)
        if not valid.any() or not positive[index].any():
            continue
        ranked = np.argsort(-scores[index], kind="stable")
        ranked = [int(row) for row in ranked if valid[row]]
        top1.append(int(positive[index, ranked[0]] > 0))
        top3.append(
            int(any(positive[index, row] > 0 for row in ranked[:3]))
        )
        pos_rows = np.flatnonzero(valid & (positive[index] > 0))
        neg_rows = np.flatnonzero(valid & (negative[index] > 0))
        for pos_row in pos_rows:
            for neg_row in neg_rows:
                pair_total += 1
                pair_correct += int(
                    scores[index, pos_row] > scores[index, neg_row]
                )
        labeled = valid & positive[index].astype(bool) | valid & negative[index].astype(bool)
        labels.extend(
            (positive[index, labeled] > 0).astype(int).tolist()
        )
        values.extend(scores[index, labeled].astype(float).tolist())
    return {
        "tasks": len(top1),
        "top1_positive": float(np.mean(top1)) if top1 else 0.0,
        "top3_positive": float(np.mean(top3)) if top3 else 0.0,
        "within_task_pair_accuracy": (
            float(pair_correct / pair_total)
            if pair_total
            else 0.0
        ),
        "within_task_pairs": int(pair_total),
        "balanced_track_auc": (
            float(roc_auc_score(labels, values))
            if len(set(labels)) == 2
            else 0.0
        ),
    }


def make_folds(video: list[str]) -> np.ndarray:
    return np.asarray(
        [
            int(
                hashlib.sha256(
                    ("dervos-tais-v1|" + v).encode()
                ).hexdigest()[:8],
                16,
            )
            % 5
            for v in video
        ],
        dtype=np.int64,
    )


def batch_from(
    data: dict[str, np.ndarray],
    indices: np.ndarray,
    device: torch.device,
    text_override: np.ndarray | None = None,
    text_mask_override: np.ndarray | None = None,
    mask_override: np.ndarray | None = None,
) -> dict[str, torch.Tensor]:
    return {
        "visual_q": torch.from_numpy(
            data["visual_q"][indices].astype(np.float32)
        ).to(device),
        "text": torch.from_numpy(
            (
                data["text"][indices]
                if text_override is None
                else text_override[indices]
            ).astype(np.float32)
        ).to(device),
        "text_mask": torch.from_numpy(
            (
                data["text_mask"][indices]
                if text_mask_override is None
                else text_mask_override[indices]
            ).astype(bool)
        ).to(device),
        "motion_mask": torch.from_numpy(
            (
                data["motion_mask"][indices]
                if mask_override is None
                else mask_override[indices]
            ).astype(bool)
        ).to(device),
        "active": torch.from_numpy(
            data["candidate_active"][indices].astype(bool)
        ).to(device),
        "positive": torch.from_numpy(
            data["candidate_positive"][indices].astype(np.int64)
        ).to(device),
        "negative": torch.from_numpy(
            data["candidate_negative"][indices].astype(np.int64)
        ).to(device),
    }


def loss_fn(scores: torch.Tensor, batch: dict) -> torch.Tensor:
    valid = batch["active"].any(2)
    considered = valid & (
        (batch["positive"] > 0) | (batch["negative"] > 0)
    )
    target = batch["positive"].float()
    bce = F.binary_cross_entropy_with_logits(
        scores, target, reduction="none"
    )
    bce = (
        bce * considered.float()
    ).sum() / considered.float().sum().clamp_min(1)
    has_pos = (batch["positive"].sum(1) > 0) & considered.any(1)
    if not bool(has_pos.any()):
        return bce
    soft = target[has_pos] / target[has_pos].sum(
        1, keepdim=True
    ).clamp_min(1)
    masked_scores = scores[has_pos].masked_fill(
        ~considered[has_pos], -1e9
    )
    rank = -(soft * F.log_softmax(masked_scores, dim=-1)).sum(
        -1
    ).mean()
    return bce + rank


def train_model(
    mode: str,
    data: dict,
    train_idx: np.ndarray,
    device: torch.device,
    epochs: int,
    seed: int,
) -> PhraseTrackMatcher:
    seeded(seed)
    model = PhraseTrackMatcher(mode=mode).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=8e-4, weight_decay=2e-2
    )
    rng = np.random.default_rng(seed)
    order = np.arange(len(train_idx))
    for _epoch in range(epochs):
        model.train()
        rng.shuffle(order)
        for start in range(0, len(order), 24):
            take = train_idx[order[start : start + 24]]
            batch = batch_from(data, take, device)
            scores = model(
                batch["visual_q"],
                batch["text"],
                batch["text_mask"],
                batch["motion_mask"],
                batch["active"],
            )
            loss = loss_fn(scores, batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )
            optimizer.step()
    return model.eval()


@torch.inference_mode()
def predict(
    model: PhraseTrackMatcher,
    data: dict,
    indices: np.ndarray,
    device: torch.device,
    text: np.ndarray | None = None,
    text_mask: np.ndarray | None = None,
    motion: np.ndarray | None = None,
    batch_size: int = 32,
) -> np.ndarray:
    outputs = []
    for start in range(0, len(indices), batch_size):
        batch = batch_from(
            data,
            indices[start : start + batch_size],
            device,
            text_override=text,
            text_mask_override=text_mask,
            mask_override=motion,
        )
        outputs.append(
            model(
                batch["visual_q"],
                batch["text"],
                batch["text_mask"],
                batch["motion_mask"],
                batch["active"],
            ).cpu()
        )
    return torch.cat(outputs, dim=0).numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261228)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.cuda.set_device(0)
    with np.load(args.features, allow_pickle=True) as archive:
        data = {key: archive[key] for key in archive.files}
    split = data["split"].astype(str)
    positive = data["candidate_positive"].astype(np.int64)
    negative = data["candidate_negative"].astype(np.int64)
    active = data["candidate_active"].astype(bool)
    competition = (positive.sum(1) > 0) & (negative.sum(1) > 0)
    train_all = np.flatnonzero(
        (split == "train80") & competition
    )
    test_idx = np.flatnonzero(
        (split == "hard80") & competition
    )
    folds = make_folds(data["video"].astype(str).tolist())
    # Shuffled caption/motion control: rotate text within split.
    shifted_text = np.roll(data["text"], 1, axis=0)
    shifted_text_mask = np.roll(data["text_mask"], 1, axis=0)
    shifted_motion = np.roll(data["motion_mask"], 1, axis=0)
    results = {}
    for mode in ("phrase", "mean"):
        oof = np.full(
            (len(split), positive.shape[1]),
            -1e9,
            dtype=np.float32,
        )
        hard_predictions = []
        shuffled_predictions = []
        folds_report = []
        for fold in range(5):
            train_idx = train_all[
                folds[train_all] != fold
            ]
            val_idx = train_all[
                folds[train_all] == fold
            ]
            if len(train_idx) == 0 or len(val_idx) == 0:
                continue
            model = train_model(
                mode,
                data,
                train_idx,
                device,
                args.epochs,
                args.seed + fold * 97,
            )
            val_pred = predict(model, data, val_idx, device)
            oof[val_idx] = val_pred
            hard_predictions.append(
                predict(model, data, test_idx, device)
            )
            shuffled_predictions.append(
                predict(
                    model,
                    data,
                    test_idx,
                    device,
                    text=shifted_text,
                    text_mask=shifted_text_mask,
                    motion=shifted_motion,
                )
            )
            folds_report.append(
                {
                    "fold": fold,
                    "train_tasks": int(len(train_idx)),
                    "val_tasks": int(len(val_idx)),
                    "val": metric_report(
                        val_pred,
                        active[val_idx],
                        positive[val_idx],
                        negative[val_idx],
                    ),
                }
            )
        hard_mean = np.mean(
            np.stack(hard_predictions), axis=0
        )
        shuffled_mean = np.mean(
            np.stack(shuffled_predictions), axis=0
        )
        results[mode] = {
            "parameters": int(
                sum(
                    p.numel()
                    for p in PhraseTrackMatcher(
                        mode=mode
                    ).parameters()
                    if p.requires_grad
                )
            ),
            "train80_oof": metric_report(
                oof[train_all],
                active[train_all],
                positive[train_all],
                negative[train_all],
            ),
            "hard80_original": metric_report(
                hard_mean,
                active[test_idx],
                positive[test_idx],
                negative[test_idx],
            ),
            "hard80_shuffled": metric_report(
                shuffled_mean,
                active[test_idx],
                positive[test_idx],
                negative[test_idx],
            ),
            "folds": folds_report,
        }
    gate = {
        "identity_auroc_ge_0_80": bool(
            results["phrase"]["hard80_original"][
                "balanced_track_auc"
            ]
            >= 0.80
        ),
        "shuffle_drop_ge_0_10": bool(
            results["phrase"]["hard80_original"][
                "balanced_track_auc"
            ]
            - results["phrase"]["hard80_shuffled"][
                "balanced_track_auc"
            ]
            >= 0.10
        ),
        "phrase_vs_mean_auroc_gain_ge_0_05": bool(
            results["phrase"]["hard80_original"][
                "balanced_track_auc"
            ]
            - results["mean"]["hard80_original"][
                "balanced_track_auc"
            ]
            >= 0.05
        ),
        "phrase_vs_mean_top1_gain_ge_0_10": bool(
            results["phrase"]["hard80_original"][
                "top1_positive"
            ]
            - results["mean"]["hard80_original"][
                "top1_positive"
            ]
            >= 0.10
        ),
    }
    report = {
        "protocol": {
            "small_probe_only": True,
            "features": str(args.features),
            "train": "train80 video-isolated 5-fold OOF",
            "test": "hard80 video-disjoint fixed holdout",
            "epochs": args.epochs,
            "seed": args.seed,
            "online_qwen": False,
            "full529_run": False,
            "swap_gate": "not run yet; early gates must pass first",
        },
        "results": results,
        "early_gate": gate,
        "early_decision": (
            "CONTINUE_TO_SWAP_GATE"
            if all(gate.values())
            else "STOP_REPRESENTATION_ROUTE"
        ),
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
