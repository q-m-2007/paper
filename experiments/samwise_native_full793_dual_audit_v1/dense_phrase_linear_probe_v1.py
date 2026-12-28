#!/usr/bin/env python3
"""Low-capacity clip-level probe over fixed dense phrase-patch statistics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import dense_phrase_identity_adapter_v1 as dense


FEATURE_NAMES = [
    "tok_mean__patch_mean",
    "tok_mean__patch_max",
    "tok_max__patch_max",
    "patch_mean__tok_max",
    "patch_max__tok_max",
    "cls__patch_mean",
    "cls__patch_max",
    "pool_full",
    "pool_cls",
]
FEATURE_SETS = {
    "cls_only": [5, 6, 8],
    "pool_full": [7, 8],
    "dense_mean": [0, 1, 5, 7, 8],
    "dense_all": list(range(len(FEATURE_NAMES))),
}


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(
        np.linalg.norm(x, axis=-1, keepdims=True), 1e-8
    )


def _align_stats(
    patches: np.ndarray,
    prompt: np.ndarray,
    prompt_valid: np.ndarray,
) -> np.ndarray:
    """Return fixed phrase-patch alignment statistics for each frame."""
    patches = patches.astype(np.float32)
    prompt = prompt.astype(np.float32)
    prompt = prompt[prompt_valid]
    if prompt.shape[0] == 0:
        return np.zeros((patches.shape[0], len(FEATURE_NAMES)), dtype=np.float32)
    patch_valid = np.abs(patches).sum(axis=-1) > 1e-7
    q = _normalize(prompt)
    k = _normalize(patches)
    sim = np.einsum("lc,fpc->flp", q, k)
    sim = np.where(patch_valid[:, None, :], sim, -1e4)
    tok_mean = sim.mean(axis=2)
    tok_max = sim.max(axis=2)
    patch_max = np.max(sim, axis=1)
    pooled = (
        (patches * patch_valid[:, :, None]).sum(axis=1)
        / np.maximum(patch_valid.sum(axis=1, keepdims=True), 1)
    )
    pooled = _normalize(pooled)
    pool_full = (pooled[:, None, :] * q[None, :, :]).sum(axis=-1).mean(axis=1)
    pool_cls = (pooled * q[0][None]).sum(axis=-1)
    return np.stack(
        [
            tok_mean.mean(axis=1),
            tok_max.mean(axis=1),
            tok_max.max(axis=1),
            patch_max.mean(axis=1),
            patch_max.max(axis=1),
            sim[:, 0, :].mean(axis=1),
            sim[:, 0, :].max(axis=1),
            pool_full,
            pool_cls,
        ],
        axis=1,
    ).astype(np.float32)


def clip_features(
    split: dict,
    *,
    donor_prompts: bool = False,
) -> dict:
    expressions = split["expressions"]
    max_len = split["max_prompt_len"]
    donors = dense._donor_mapping(expressions)
    clips = []
    for key in sorted(expressions):
        expr = expressions[key]
        for clip in expr["clips"]:
            local = clip["conflict_local"]
            if len(local) == 0:
                continue
            if donor_prompts:
                prompt, valid = dense._clip_prompt(
                    expressions,
                    donors[key],
                    clip["clip_id"],
                    max_len,
                )
                prompt = prompt.numpy()
                valid = valid.numpy()
            else:
                prompt = clip["prompt"]
                valid = clip["prompt_valid"]
            m_stats = _align_stats(
                clip["m_patches"][local], prompt, valid
            )
            l_stats = _align_stats(
                clip["l_patches"][local], prompt, valid
            )
            diff_frame = l_stats - m_stats
            labels = clip["labels"][local]
            labeled = labels[labels >= 0]
            if len(labeled):
                nm = int((labeled == 0).sum())
                nl = int((labeled == 1).sum())
                y = 0 if nm > nl else 1 if nl > nm else -1
            else:
                y = -1
            clips.append(
                {
                    "key": key,
                    "video": expr["video"],
                    "clip_id": int(clip["clip_id"]),
                    "diff_frame": diff_frame,
                    "x": diff_frame.mean(axis=0),
                    "labels": labels,
                    "label": int(y),
                    "n_conflict": int(len(local)),
                }
            )
    return {
        "clips": clips,
        "by_key_clip": {
            (row["key"], row["clip_id"]): row for row in clips
        },
    }


def fit_logistic(
    clips: list[dict],
    feature_ids: list[int],
    *,
    epochs: int = 300,
    l2: float = 0.05,
) -> dict:
    train = [row for row in clips if row["label"] >= 0]
    x = np.stack([row["x"][feature_ids] for row in train]).astype(np.float32)
    y = np.asarray([row["label"] for row in train], dtype=np.float32)
    mean = x.mean(axis=0)
    std = np.maximum(x.std(axis=0), 1e-5)
    xt = torch.from_numpy((x - mean) / std)
    yt = torch.from_numpy(y)
    weight = torch.zeros(
        (len(feature_ids),), dtype=torch.float32, requires_grad=True
    )
    bias = torch.zeros((), dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.Adam([weight, bias], lr=0.05)
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = xt @ weight + bias
        loss = F.binary_cross_entropy_with_logits(logits, yt)
        loss = loss + l2 * weight.pow(2).sum()
        loss.backward()
        optimizer.step()
    return {
        "feature_ids": list(feature_ids),
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "weight": weight.detach().numpy().astype(np.float32),
        "bias": float(bias.detach()),
        "train_clips": len(train),
        "train_accuracy": float(
            (((xt @ weight + bias).detach().numpy() > 0) == (y > 0.5)).mean()
        ),
    }


def predict(clip_rows: list[dict], model: dict) -> np.ndarray:
    ids = model["feature_ids"]
    x = np.stack([row["x"][ids] for row in clip_rows]).astype(np.float32)
    z = (x - model["mean"]) / model["std"]
    return z @ model["weight"] + model["bias"]


def choices_from_logits(
    clip_rows: list[dict],
    logits: np.ndarray,
) -> dict[tuple[str, int], bool]:
    return {
        (row["key"], row["clip_id"]): bool(value > 0.0)
        for row, value in zip(clip_rows, logits)
    }


def run_oof(
    train_clips: list[dict],
    fold_map: dict[str, int],
    feature_ids: list[int],
) -> tuple[dict, dict, dict]:
    all_choices_by_fold = {}
    clip_logits = {}
    for fold in range(5):
        train_rows = [
            row
            for row in train_clips
            if row["label"] >= 0 and fold_map[row["video"]] != fold
        ]
        model = fit_logistic(train_rows, feature_ids)
        val_rows = [
            row for row in train_clips if fold_map[row["video"]] == fold
        ]
        logits = predict(val_rows, model)
        choices = choices_from_logits(val_rows, logits)
        all_choices_by_fold.update(choices)
        clip_logits.update(
            {
                (row["key"], row["clip_id"]): float(value)
                for row, value in zip(val_rows, logits)
            }
        )
    train_all = [
        row for row in train_clips if row["label"] >= 0
    ]
    full_model = fit_logistic(train_all, feature_ids)
    return all_choices_by_fold, clip_logits, full_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dense", type=Path, required=True)
    ap.add_argument("--train-audit", type=Path, required=True)
    ap.add_argument("--train-manifest", type=Path, required=True)
    ap.add_argument("--dev32-dense", type=Path)
    ap.add_argument("--dev32-audit", type=Path)
    ap.add_argument("--dev64-dense", type=Path)
    ap.add_argument("--dev64-audit", type=Path)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--skip-dev", action="store_true")
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_split = dense.load_split(args.train_dense, args.train_audit)
    manifest = json.loads(args.train_manifest.read_text())
    fold_map = {
        str(row["video"]): int(row["fold"])
        for row in manifest["expressions"]
    }
    train_features = clip_features(train_split)
    train_clips = train_features["clips"]
    report = {
        "protocol": "fixed_dense_phrase_patch_stats_clip_logistic_v1",
        "feature_names": FEATURE_NAMES,
        "models": {},
    }

    full_models = {}
    for name, ids in FEATURE_SETS.items():
        choices, clip_logits, full_model = run_oof(
            train_clips, fold_map, ids
        )
        metrics = dense.evaluate_choices(
            train_split,
            choices,
            manifest_fold=fold_map,
        )
        valid_clips = [row for row in train_clips if row["label"] >= 0]
        clip_pred = np.asarray(
            [
                clip_logits[(row["key"], row["clip_id"])] > 0
                for row in valid_clips
            ],
            dtype=bool,
        )
        clip_y = np.asarray(
            [row["label"] for row in valid_clips],
            dtype=np.int64,
        )
        clip_logit_array = np.asarray(
            [
                clip_logits[(row["key"], row["clip_id"])]
                for row in valid_clips
            ],
            dtype=np.float32,
        )
        auroc = dense.rank_auroc(clip_logit_array, clip_y)
        full_models[name] = full_model
        report["models"][name] = {
            "train64_oof": {
                k: v for k, v in metrics.items() if k != "per_expression"
            },
            "train64_labeled_clip_auroc_oof": float(auroc),
            "train64_labeled_clip_accuracy": float(
                (clip_pred == (clip_y == 1)).mean()
            ),
            "full_model": {
                k: (
                    v.tolist()
                    if isinstance(v, np.ndarray)
                    else v
                )
                for k, v in full_model.items()
            },
        }
        dense.write_per_expression_csv(
            args.output_dir / f"train64_{name}_oof_per_expression.csv",
            metrics,
        )
        report["models"][name]["full_model_path"] = str(
            args.output_dir / f"train64_{name}_model.npz"
        )
        np.savez(
            args.output_dir / f"train64_{name}_model.npz",
            **{
                k: v
                for k, v in full_model.items()
                if isinstance(v, (np.ndarray, list))
            },
        )

    primary = report["models"]["dense_all"]["train64_oof"]["delta_JF"]
    controls = {
        name: report["models"][name]["train64_oof"]["delta_JF"]
        for name in ("cls_only", "pool_full", "dense_mean")
    }
    primary_ok = primary > 0.0 and all(
        primary > value for value in controls.values()
    )
    report["primary_pregate"] = {
        "dense_all_positive_and_beats_controls": bool(primary_ok),
        "dense_all_delta": primary,
        "control_deltas": controls,
    }

    if not args.skip_dev and primary_ok:
        required = {
            "--dev32-dense": args.dev32_dense,
            "--dev32-audit": args.dev32_audit,
            "--dev64-dense": args.dev64_dense,
            "--dev64-audit": args.dev64_audit,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise RuntimeError(("missing dev arguments", missing))
        full_model = full_models["dense_all"]
        for split_name, dense_path, audit_path in (
            ("dev32", args.dev32_dense, args.dev32_audit),
            ("dev64", args.dev64_dense, args.dev64_audit),
        ):
            split = dense.load_split(dense_path, audit_path)
            features = clip_features(split)
            logits = predict(features["clips"], full_model)
            choices = choices_from_logits(features["clips"], logits)
            metrics = dense.evaluate_choices(split, choices)
            shuffled = clip_features(split, donor_prompts=True)
            shuffled_logits = predict(shuffled["clips"], full_model)
            shuffled_choices = choices_from_logits(
                shuffled["clips"], shuffled_logits
            )
            shuffled_metrics = dense.evaluate_choices(
                split, shuffled_choices
            )
            report["models"]["dense_all"][split_name] = {
                k: v for k, v in metrics.items() if k != "per_expression"
            }
            report["models"]["dense_all"][
                f"{split_name}_shuffled_prompt"
            ] = {
                k: v
                for k, v in shuffled_metrics.items()
                if k != "per_expression"
            }
            dense.write_per_expression_csv(
                args.output_dir
                / f"{split_name}_dense_all_per_expression.csv",
                metrics,
            )
        dev32 = report["models"]["dense_all"]["dev32"]
        dev64 = report["models"]["dense_all"]["dev64"]
        shuf32 = report["models"]["dense_all"]["dev32_shuffled_prompt"]
        shuf64 = report["models"]["dense_all"]["dev64_shuffled_prompt"]
        real_beats_shuffled = (
            dev32["delta_JF"] > shuf32["delta_JF"]
            and dev64["delta_JF"] > shuf64["delta_JF"]
        )
        both_positive = dev32["delta_JF"] > 0 and dev64["delta_JF"] > 0
        report["confirmation_gate"] = {
            "real_beats_shuffled": bool(real_beats_shuffled),
            "both_expression_disjoint_dev_positive": bool(both_positive),
            "dev32_dev64_share_videos": True,
        }
        if real_beats_shuffled and both_positive:
            report["status"] = "DEV_CONFIRMATION_PASSED_EXPRESSION_DISJOINT"
        elif not real_beats_shuffled:
            report["status"] = "DEV_REJECTED_REAL_NOT_BETTER_THAN_SHUFFLED"
        else:
            report["status"] = "DEV_REJECTED_NOT_BOTH_POSITIVE"
    elif not primary_ok:
        report["status"] = "PRIMARY_FAILED_TRAIN_PREGATE"
    else:
        report["status"] = "PRIMARY_PASSED_DEV_NOT_RUN"

    (args.output_dir / "dense_phrase_linear_probe_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "primary_pregate": report["primary_pregate"],
                "models": {
                    name: {
                        "train64_delta": data["train64_oof"]["delta_JF"],
                        "train64_clip_auroc": data[
                            "train64_labeled_clip_auroc_oof"
                        ],
                        "train64_clip_acc": data[
                            "train64_labeled_clip_accuracy"
                        ],
                        "dev32_delta": data.get("dev32", {}).get(
                            "delta_JF"
                        ),
                        "dev64_delta": data.get("dev64", {}).get(
                            "delta_JF"
                        ),
                    }
                    for name, data in report["models"].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
