#!/usr/bin/env python3
"""Audit feature-to-utility transfer across candidate pools without fitting."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


ROOT = Path("/mnt/data0/qiaomai/Documents")
REPORTS = ROOT / "reports"
SOURCE_POOL = (
    REPORTS
    / "p2_identity_metric_v1/counterfactual_pool_v4/train_features/pool.npz"
)
TRAIN_KEYS = (
    REPORTS / "G1/local_bundle/raw/train529_tasks.json"
)
TARGET_POOLS = {
    "davis": (
        REPORTS
        / "p1p2_zero_empty_cross_dataset_v1/davis/main/p2/features_v1/"
        "pool.npz"
    ),
    "ytvos": (
        REPORTS
        / "p1p2_zero_empty_cross_dataset_v1/ytvos/main/p2/features_v1/"
        "pool.npz"
    ),
}
TARGET_GRIDS = {
    "davis": (
        REPORTS
        / "p1_candidate_selector_v1/results/cross_static_train529_v1/"
        "davis_base_grid.npz"
    ),
    "ytvos": (
        REPORTS
        / "p1_candidate_selector_v1/results/cross_static_train529_v1/"
        "ytvos_base_grid.npz"
    ),
}


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as z:
        return {key: z[key] for key in z.files}


def _strict_source(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    allowed = {
        (str(item["video"]), str(item["exp_id"]))
        for item in json.loads(TRAIN_KEYS.read_text())
    }
    frame_task = data["frame_task"].astype(np.int64)
    frame_video = data["task_video"][frame_task].astype(str)
    frame_exp = data["task_exp_id"][frame_task].astype(str)
    keep = np.asarray(
        [
            (video, exp) in allowed
            for video, exp in zip(frame_video.tolist(), frame_exp.tolist())
        ],
        dtype=bool,
    )
    out = {
        "x": data["branch_x"][keep].astype(np.float32),
        "y": data["branch_jf"][keep].astype(np.float32),
        "gt_present": data["gt_present"][keep].astype(bool),
        "feature_names": data["feature_names"].astype(str),
    }
    return out


def _target(
    data: dict[str, np.ndarray],
    grid_path: Path,
) -> dict[str, np.ndarray]:
    grid = _load(grid_path)
    lookup = {
        (int(task), int(pos)): index
        for index, (task, pos) in enumerate(
            zip(
                grid["task"].astype(np.int64).tolist(),
                grid["pos"].astype(np.int64).tolist(),
            )
        )
    }
    rows = []
    for task, pos in zip(
        data["frame_task"].astype(np.int64).tolist(),
        data["frame_pos"].astype(np.int64).tolist(),
    ):
        index = lookup.get((task, pos))
        if index is not None:
            rows.append(index)
    row_indices = np.asarray(rows, dtype=np.int64)
    if len(row_indices) != len(grid["task"]):
        raise RuntimeError(
            (
                "target grid alignment mismatch",
                grid_path,
                len(row_indices),
                len(grid["task"]),
            )
        )
    pool_lookup = {
        (int(task), int(pos)): index
        for index, (task, pos) in enumerate(
            zip(
                data["frame_task"].astype(np.int64).tolist(),
                data["frame_pos"].astype(np.int64).tolist(),
            )
        )
    }
    subset = np.asarray(
        [
            pool_lookup[(int(task), int(pos))]
            for task, pos in zip(
                grid["task"].astype(np.int64).tolist(),
                grid["pos"].astype(np.int64).tolist(),
            )
        ],
        dtype=np.int64,
    )
    return {
        "x": data["branch_x"][subset].astype(np.float32),
        "y": grid["branch_jf"].astype(np.float32),
        "feature_names": data["feature_names"].astype(str),
    }


def _pair_tensor(
    data: dict[str, np.ndarray],
    *,
    margin: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = data["x"]
    y = data["y"]
    gain = y[:, 1:] - y[:, 0:1]
    keep = np.abs(gain) > margin
    labels = gain > margin
    diff = x[:, 1:, :] - x[:, 0:1, :]
    # Within-frame contrast across the three alternatives, per feature.
    alt_mean = x[:, 1:, :].mean(axis=1, keepdims=True)
    alt_std = x[:, 1:, :].std(axis=1, keepdims=True)
    z = (x[:, 1:, :] - alt_mean) / (alt_std + 1e-6)
    z_base = (
        x[:, 0:1, :] - alt_mean
    ) / (alt_std + 1e-6)
    return diff, z - z_base, (keep, labels)


def _auc_rows(
    values: np.ndarray,
    keep: np.ndarray,
    labels: np.ndarray,
    names: list[str],
) -> list[dict]:
    rows = []
    for index, name in enumerate(names):
        score = values[..., index][keep]
        target = labels[keep]
        if score.size == 0 or np.unique(target).size < 2:
            auc = float("nan")
        elif np.std(score) < 1e-8:
            auc = 0.5
        else:
            auc = float(roc_auc_score(target, score))
        rows.append(
            {
                "feature_index": index,
                "feature": name,
                "auroc": auc,
                "oriented_auroc": max(auc, 1.0 - auc),
                "sign": 1 if auc >= 0.5 else -1,
            }
        )
    return rows


def _summarize(
    data: dict[str, np.ndarray],
    *,
    use_relative: bool,
) -> list[dict]:
    diff, z_diff, (keep, labels) = _pair_tensor(data, margin=0.5)
    values = z_diff if use_relative else diff
    names = [str(x) for x in data["feature_names"]]
    return _auc_rows(values, keep, labels, names)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    source = _strict_source(_load(SOURCE_POOL))
    target_raw = {
        name: _target(_load(path), TARGET_GRIDS[name])
        for name, path in TARGET_POOLS.items()
    }
    for name, target in target_raw.items():
        if not np.array_equal(
            source["feature_names"], target["feature_names"]
        ):
            raise RuntimeError(("feature order mismatch", name))

    results = {}
    for mode, relative in (("raw_diff", False), ("within_frame_z", True)):
        domains = {"source_train529": _summarize(source, use_relative=relative)}
        for name, target in target_raw.items():
            domains[name] = _summarize(target, use_relative=relative)

        by_name = {}
        for name, rows in domains.items():
            by_name[name] = {row["feature"]: row for row in rows}
        merged = []
        for index, feature in enumerate(source["feature_names"].tolist()):
            item = {"feature_index": index, "feature": str(feature)}
            for name, rows in domains.items():
                row = rows[index]
                item[f"{name}_auroc"] = row["auroc"]
                item[f"{name}_sign"] = row["sign"]
            signs = [item[f"{name}_sign"] for name in domains]
            item["same_sign_all"] = len(set(signs)) == 1
            item["min_oriented_auroc"] = min(
                max(item[f"{name}_auroc"], 1.0 - item[f"{name}_auroc"])
                for name in domains
            )
            item["min_signed_margin"] = min(
                abs(item[f"{name}_auroc"] - 0.5) for name in domains
            )
            merged.append(item)
        merged.sort(
            key=lambda x: (
                x["same_sign_all"],
                x["min_oriented_auroc"],
                x["source_train529_auroc"],
            ),
            reverse=True,
        )
        results[mode] = merged
        csv_path = args.out_dir / f"feature_transfer_{mode}.csv"
        fields = list(merged[0]) if merged else []
        with csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(merged)

    compact = {}
    for mode, rows in results.items():
        same = [row for row in rows if row["same_sign_all"]]
        compact[mode] = {
            "same_sign_features": len(same),
            "top_same_sign": same[:20],
            "top_source": sorted(
                rows,
                key=lambda x: x["source_train529_auroc"],
                reverse=True,
            )[:10],
        }
    (args.out_dir / "feature_transfer_summary.json").write_text(
        json.dumps(compact, indent=2) + "\n"
    )
    print(json.dumps(compact, indent=2), flush=True)


if __name__ == "__main__":
    main()
