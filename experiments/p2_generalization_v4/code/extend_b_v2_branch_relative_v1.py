#!/usr/bin/env python3
"""Append source-stable relative branch geometry features to the B-v2 table."""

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
IN_TABLE = REPORT_ROOT / "out/b_v2_feature_tables_v4.npz"
OUT_TABLE = REPORT_ROOT / "out/b_v2_feature_tables_v5.npz"
DOMAINS = ("train529", "fresh70", "davis", "ytvos")

RELATIVE_FEATURES = [
    "branch0_minus_branch1:contain_to_0",
    "branch0_minus_branch1:iou_to_0",
    "branch0_minus_branch1:id_cos_to_0",
    "quality_abs_diff",
    "p1_b1_id_cos",
    "stable_prefix:branch0_minus_branch1:contain_to_0:mean",
    "stable_prefix:branch0_minus_branch1:iou_to_0:mean",
    "stable_prefix:branch0_minus_branch1:id_cos_to_0:mean",
    "stable_prefix:quality_abs_diff:mean",
]


def main() -> None:
    table = np.load(IN_TABLE, allow_pickle=True)
    payload = {key: table[key] for key in table.files}
    paths = {
        "train529": REPORT_ROOT / "out/train529_exact_stable.npz",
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
        data = np.load(paths[domain], allow_pickle=True)
        names = [
            str(x) for x in data["feature_names_semantic_stable"]
        ]
        lookup = {
            (int(t), int(p)): i
            for i, (t, p) in enumerate(
                zip(data["task_id"], data["frame_pos"])
            )
        }
        rows = np.asarray(
            [
                lookup[(int(t), int(p))]
                for t, p in zip(
                    payload[f"{domain}__task"],
                    payload[f"{domain}__frame_pos"],
                )
            ],
            dtype=np.int64,
        )
        index = {name: i for i, name in enumerate(names)}
        missing = [
            name for name in RELATIVE_FEATURES if name not in index
        ]
        if missing:
            raise KeyError((domain, missing))
        added = data["x_semantic_stable"][rows][
            :, [index[name] for name in RELATIVE_FEATURES]
        ].astype(np.float32)
        merged = np.concatenate(
            [payload[f"{domain}__x_v4"], added], axis=1
        ).astype(np.float32)
        payload[f"{domain}__x_v5"] = np.nan_to_num(
            merged, nan=0.0, posinf=1e6, neginf=-1e6
        )
        print(domain, merged.shape, bool(np.isfinite(merged).all()))
    payload["feature_names_v5"] = np.asarray(
        [str(x) for x in table["feature_names_v4"]]
        + RELATIVE_FEATURES
    )
    np.savez_compressed(OUT_TABLE, **payload)
    print(OUT_TABLE)


if __name__ == "__main__":
    main()
