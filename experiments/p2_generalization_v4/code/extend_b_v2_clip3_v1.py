#!/usr/bin/env python3
"""Append frozen word/patch CLIP evidence for the marginal B region."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from audit_p2_protocol_v1 import (
    CROSS_ROOT,
    DOC_ROOT,
    MEG_ROOT,
    P2_REPORT_ROOT,
)


REPORT_ROOT = DOC_ROOT / "reports/P2_GENERALIZATION_V4"
IN_TABLE = REPORT_ROOT / "out/b_v2_feature_tables_v3.npz"
OUT_TABLE = REPORT_ROOT / "out/b_v2_feature_tables_v4.npz"
SOURCE_ROOT = REPORT_ROOT / "out/source_root"
DOMAINS = ("train529", "fresh70", "davis", "ytvos")

CLIP3_FEATURES = [
    "clip3:extra_expr_mean",
    "clip3:extra_expr_margin",
    "clip3:extra_expr_peak3",
    "clip3:extra_minus_p1_target_margin",
    "clip3:extra_minus_p1_expr_margin",
    "clip3:extra_minus_always_expr_margin",
    "clip3:extra_minus_p1_only_expr_margin",
    "clip3:extra_target_peak_minus_p1",
    "clip3:union_expr_margin",
]


def main() -> None:
    table = np.load(IN_TABLE, allow_pickle=True)
    payload = {key: table[key] for key in table.files}

    import sys

    sys.path.insert(
        0, str(P2_REPORT_ROOT / "code")
    )
    sys.path.insert(
        0,
        str(
            DOC_ROOT
            / "reports/p1p2_zero_empty_cross_dataset_v1/code"
        ),
    )
    from train_k8_always_policy_v2 import _build_rows

    base = P2_REPORT_ROOT
    pool = (
        base
        / "k8_always_train529_v1/tasks/"
        "cache249_plus_extra200_plus_v3"
    )
    feats = base / "k8_always_train529_v1/features_combined"
    records = json.loads(
        (feats / "train_combined_records.json").read_text()
    )
    source = _build_rows(
        SOURCE_ROOT,
        records,
        pool,
        motion_path=feats / "train_combined_mask_motion.npz",
        clip_path=None,
        dino_evidence_path=feats / "train_combined_dino_evidence.npz",
        patch_memory_path=feats / "train_combined_patch_memory_v1.npz",
        region_quality_path=feats / "train_combined_region_quality_v1.npz",
        nomem_support_path=feats / "train_combined_nomem_support_v1.npz",
        clip_patch_path=feats / "train_combined_clip_patch_v3.npz",
    )
    source_names = [
        str(x) for x in source["feature_names_semantic_b_clip"]
    ]
    source_lookup = {
        (int(t), int(p)): i
        for i, (t, p) in enumerate(
            zip(source["task_id"], source["frame_pos"])
        )
    }

    paths = {
        "train529": None,
        "fresh70": (
            MEG_ROOT
            / "work70x1/main/p2/feature_views_b/feature_views.npz"
        ),
        "davis": (
            CROSS_ROOT
            / "davis/main/p2/feature_views_b/feature_views.npz"
        ),
        "ytvos": (
            CROSS_ROOT
            / "ytvos/main/p2/feature_views_b/feature_views.npz"
        ),
    }
    for domain in DOMAINS:
        task = payload[f"{domain}__task"].astype(np.int64)
        pos = payload[f"{domain}__frame_pos"].astype(np.int64)
        if domain == "train529":
            x_clip = source["x_semantic_b_clip"]
            names = source_names
            rows = np.asarray(
                [source_lookup[(int(t), int(p))] for t, p in zip(task, pos)],
                dtype=np.int64,
            )
        else:
            fv = np.load(paths[domain], allow_pickle=True)
            x_clip = fv["x_semantic_b_clip"]
            names = [
                str(x) for x in fv["feature_names_semantic_b_clip"]
            ]
            lookup = {
                (int(t), int(p)): i
                for i, (t, p) in enumerate(
                    zip(fv["task_id"], fv["frame_pos"])
                )
            }
            rows = np.asarray(
                [lookup[(int(t), int(p))] for t, p in zip(task, pos)],
                dtype=np.int64,
            )
        index = {name: i for i, name in enumerate(names)}
        missing = [name for name in CLIP3_FEATURES if name not in index]
        if missing:
            raise KeyError((domain, missing))
        added = x_clip[rows][
            :, [index[name] for name in CLIP3_FEATURES]
        ].astype(np.float32)
        merged = np.concatenate(
            [payload[f"{domain}__x_v3"], added], axis=1
        ).astype(np.float32)
        merged = np.nan_to_num(
            merged, nan=0.0, posinf=1e6, neginf=-1e6
        )
        payload[f"{domain}__x_v4"] = merged
        print(domain, merged.shape, bool(np.isfinite(merged).all()))

    payload["feature_names_v4"] = np.asarray(
        [str(x) for x in table["feature_names_v3"]] + CLIP3_FEATURES
    )
    np.savez_compressed(OUT_TABLE, **payload)
    print(OUT_TABLE)


if __name__ == "__main__":
    main()
