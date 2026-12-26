#!/usr/bin/env python3
"""Evaluate the frozen multi-domain identity verifier on legal P1 branch masks."""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch


def _load_json(path: Path):
    return json.loads(path.read_text())


def _path_map(root: Path) -> dict[tuple[str, str], Path]:
    reports = root / "reports"
    files = (
        glob.glob(str(reports / "p2_identity_metric_v1/**/tasks.json"), recursive=True)
        + glob.glob(str(reports / "p1_*_v1/tasks.json"))
        + glob.glob(str(reports / "p1_*/tasks.json"))
    )
    result = {}
    for name in files:
        try:
            data = _load_json(Path(name))
        except Exception:
            continue
        if not isinstance(data, list):
            continue
        for item in data:
            if not isinstance(item, dict):
                continue
            if "video" not in item or "exp_id" not in item or "full_path" not in item:
                continue
            path = Path(str(item["full_path"]))
            if not path.is_absolute():
                path = root / path
            if path.exists():
                result.setdefault((str(item["video"]), str(item["exp_id"])), path)
    return result


def _masks(full_path: Path, positions: list[int]) -> np.ndarray:
    with np.load(full_path, allow_pickle=True) as data:
        packed = data["masks"].astype(np.uint8)[positions]
    return np.unpackbits(packed, axis=-1)[..., :96].astype(bool)  # [T,4,96,96]


def _argmax_positive(logits: np.ndarray, positive: np.ndarray) -> float:
    pred = logits.argmax(-1)
    return float(
        np.take_along_axis(
            positive, pred[:, None], axis=1
        )[:, 0].mean()
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/mnt/data0/qiaomai/Documents"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("/mnt/data0/qiaomai/Documents/reports/p3_ctvc_v1/out/mlct_v2_t1_manifest_include529.json"),
    )
    parser.add_argument(
        "--feature-dir",
        type=Path,
        default=Path("/mnt/data0/qiaomai/Documents/reports/p3_ctvc_v1/out/query_candidates_v1"),
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from extract_external_identity_features_v1 import _kinematics
    from train_identity_verifier_v1 import IdentityScorer

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]
    stats = checkpoint["stats"]
    manifest = _load_json(args.manifest)["groups"]
    paths = _path_map(args.root)
    n = len(manifest)
    query_x = np.zeros((n * 2, 4, 1792), dtype=np.float16)
    query_text = np.zeros((n * 2, 768), dtype=np.float16)
    positive = np.zeros((n * 2, 4), dtype=np.uint8)
    best_ious = np.zeros((n * 2, 4), dtype=np.float32)
    quality = np.zeros((n * 2, 4), dtype=np.float32)
    kin = np.zeros((n * 2, 4, 24), dtype=np.float32)
    split = np.zeros(n * 2, dtype="<U8")
    video = np.zeros(n * 2, dtype="<U16")
    for group_id, group in enumerate(manifest):
        path = args.feature_dir / f"group_{int(group['group_id']):04d}.npz"
        if not path.exists():
            # Keep row alignment even if a historical group was dropped.
            continue
        with np.load(path, allow_pickle=True) as data:
            for row in range(2):
                target = 2 * group_id + row
                query_x[target] = data["query_features"][row]
                query_text[target] = data["query_text"][row]
                positive[target] = data["positive_mask"][row]
                best_ious[target] = data["best_ious"][row]
                quality[target] = data["quality_scores"][row]
                split[target] = str(data["split"])
                video[target] = str(data["video"])
                eid = str(data["eid_a"]) if row == 0 else str(data["eid_b"])
                full_path = paths[(str(data["video"]), eid)]
                positions = list(range(int(data["start"]), int(data["end"])))
                masks = _masks(full_path, positions)  # [T,4,96,96]
                kin[target] = _kinematics(masks.transpose(1, 0, 2, 3))

    # Use only rows represented by a feature file.
    present = query_x.any(axis=(1, 2))
    query_x = query_x[present]
    query_text = query_text[present]
    positive = positive[present]
    best_ious = best_ious[present]
    quality = quality[present]
    kin = kin[present]
    split = split[present]
    video = video[present]
    n_rows = len(query_x)
    traj = np.clip(
        (query_x.astype(np.float32) - stats["traj_mean"]) / stats["traj_std"],
        -5,
        5,
    )
    text = np.clip(
        (query_text.astype(np.float32) - stats["text_mean"]) / stats["text_std"],
        -5,
        5,
    )
    kin_n = np.clip(
        (kin - stats["kin_mean"]) / stats["kin_std"],
        -5,
        5,
    )
    if cfg["use_kin"]:
        x = np.concatenate([traj, kin_n], axis=-1).astype(np.float16)
    else:
        x = traj.astype(np.float16)
    x = x[:, None, :, :]
    text = text[:, None, :]
    positive = positive[:, None, :]
    model = IdentityScorer(
        x.shape[-1], text.shape[-1], cfg["d"], cfg["drop"]
    ).cuda()
    model.load_state_dict(checkpoint["model"])
    model.eval()
    device = torch.device("cuda")
    logits = np.full((n_rows, 1, 4), -1e4, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n_rows, 32):
            end = min(n_rows, start + 32)
            xb = torch.from_numpy(x[start:end].astype(np.float32)).to(device)
            tb = torch.from_numpy(text[start:end].astype(np.float32)).to(device)
            logits[start:end] = model(xb, tb).cpu().numpy()
    pred = logits.argmax(-1)  # [N,1]
    selected = np.take_along_axis(positive, pred[..., None], axis=-1)[..., 0]
    selected = selected[:, 0]
    quality_pred = quality.argmax(1)
    q_selected = positive[np.arange(n_rows), 0, quality_pred] > 0
    hard = (positive[:, 0].sum(1) > 0) & ((best_ious < 0.1).any(1))
    # Text shuffle control: same candidate features, another expression's text.
    rng = np.random.default_rng(20261225)
    shuffled = text.copy()
    shuffled[:, 0] = text[rng.permutation(n_rows), 0]
    slog = np.full_like(logits, -1e4)
    with torch.no_grad():
        for start in range(0, n_rows, 32):
            end = min(n_rows, start + 32)
            xb = torch.from_numpy(x[start:end].astype(np.float32)).to(device)
            tb = torch.from_numpy(shuffled[start:end].astype(np.float32)).to(device)
            slog[start:end] = model(xb, tb).cpu().numpy()
    spred = slog.argmax(-1)
    sselected = np.take_along_axis(positive, spred[..., None], axis=-1)[..., 0]
    sselected = sselected[:, 0]
    report = {
        "version": "p1_generalization_v2_legal_branch_identity_eval",
        "checkpoint": str(args.checkpoint),
        "config": cfg,
        "rows": int(n_rows),
        "positive_branch_base_rate": float(positive[:, 0].mean()),
        "quality_baseline_top1_positive": float(q_selected.mean()),
        "identity_top1_positive": float(selected.mean()),
        "random_text_shuffle_top1_positive": float(sselected.mean()),
        "text_dependence_delta": float(selected.mean() - sselected.mean()),
        "hard_conflict_rows": int(hard.sum()),
        "hard_conflict_identity_top1": float(selected[hard].mean()) if hard.any() else None,
        "hard_conflict_quality_top1": float(q_selected[hard].mean()) if hard.any() else None,
        "hard_conflict_base_rate": float(positive[hard, 0].mean()) if hard.any() else None,
        "by_split": {},
    }
    for name in sorted(set(split.tolist())):
        m = split == name
        report["by_split"][name] = {
            "rows": int(m.sum()),
            "positive_branch_base_rate": float(positive[m, 0].mean()),
            "quality_baseline_top1_positive": float(q_selected[m].mean()),
            "identity_top1_positive": float(selected[m].mean()),
            "random_text_shuffle_top1_positive": float(sselected[m].mean()),
            "hard_conflict_rows": int((m & hard).sum()),
            "hard_conflict_base_rate": (
                float(positive[m & hard, 0].mean()) if (m & hard).any() else None
            ),
            "hard_conflict_identity_top1": (
                float(selected[m & hard].mean()) if (m & hard).any() else None
            ),
            "hard_conflict_quality_top1": (
                float(q_selected[m & hard].mean()) if (m & hard).any() else None
            ),
            "hard_conflict_random_text_shuffle": (
                float(sselected[m & hard].mean()) if (m & hard).any() else None
            ),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
