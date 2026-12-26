#!/usr/bin/env python3
"""Append frozen DINO margin and region-support features to the B-v2 table."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from audit_p2_protocol_v1 import CROSS_ROOT, DOC_ROOT, MEG_ROOT, P2_REPORT_ROOT


REPORT_ROOT = DOC_ROOT / "reports/P2_GENERALIZATION_V4"
IN_TABLE = REPORT_ROOT / "out/b_v2_feature_tables.npz"
OUT_TABLE = REPORT_ROOT / "out/b_v2_feature_tables_v2.npz"
DOMAINS = ("train529", "fresh70", "davis", "ytvos")

EXTRA_STABLE = [
    "nomem:nomem_cov_margin",
    "nomem:nomem_iou_margin",
    "region:p1_al_full_cos",
    "region:al_vs_p1_near_frac",
]
DINO_GAIN_DEFS = [
    ("dino_target_max_gain", "always_target_max_m", "p1_target_max_m"),
    ("dino_target_mean_gain", "always_target_mean_m", "p1_target_mean_m"),
    (
        "dino_consensus_max_gain",
        "always_consensus_max_m",
        "p1_consensus_max_m",
    ),
    ("dino_ema_gain", "always_ema_m", "p1_ema_m"),
]
DINO_DIRECT = ["cross_m"]


def main() -> None:
    old = np.load(IN_TABLE, allow_pickle=True)
    payload = {key: old[key] for key in old.files}
    old_names = [str(x) for x in old["feature_names"]]
    all_names = list(old_names) + EXTRA_STABLE + [
        name for name, _, _ in DINO_GAIN_DEFS
    ] + DINO_DIRECT

    paths = {
        "train529": {
            "stable": REPORT_ROOT / "out/train529_exact_stable.npz",
            "dino": (
                P2_REPORT_ROOT
                / "k8_always_train529_v1/features_combined/"
                "train_combined_dino_evidence.npz"
            ),
        },
        "fresh70": {
            "stable": (
                MEG_ROOT
                / "work70x1/main/p2/feature_views_b/"
                "feature_views.npz"
            ),
            "dino": (
                MEG_ROOT
                / "work70x1/main/p2/k8_always/features/"
                "dino_evidence.npz"
            ),
        },
        "davis": {
            "stable": (
                CROSS_ROOT
                / "davis/main/p2/feature_views_b/feature_views.npz"
            ),
            "dino": (
                CROSS_ROOT
                / "davis/main/p2/k8_always/features/"
                "dino_evidence.npz"
            ),
        },
        "ytvos": {
            "stable": (
                CROSS_ROOT
                / "ytvos/main/p2/feature_views_b/feature_views.npz"
            ),
            "dino": (
                CROSS_ROOT
                / "ytvos/main/p2/k8_always/features/"
                "dino_evidence.npz"
            ),
        },
    }

    for domain in DOMAINS:
        task = payload[f"{domain}__task"].astype(np.int64)
        pos = payload[f"{domain}__frame_pos"].astype(np.int64)
        wanted = list(zip(task.tolist(), pos.tolist()))

        stable = np.load(paths[domain]["stable"], allow_pickle=True)
        stable_names = [
            str(x) for x in stable["feature_names_semantic_stable"]
        ]
        stable_lookup = {
            (int(t), int(p)): i
            for i, (t, p) in enumerate(
                zip(
                    stable["task_id"].astype(np.int64),
                    stable["frame_pos"].astype(np.int64),
                )
            )
        }
        stable_rows = np.asarray(
            [stable_lookup[key] for key in wanted], dtype=np.int64
        )
        extra = np.column_stack(
            [
                stable["x_semantic_stable"][
                    stable_rows, stable_names.index(name)
                ]
                for name in EXTRA_STABLE
            ]
        ).astype(np.float32)

        dino = np.load(paths[domain]["dino"], allow_pickle=True)
        dino_names = [
            str(x) for x in dino["feature_names"]
        ]
        dino_lookup = {
            (int(t), int(p)): i
            for i, (t, p) in enumerate(
                zip(
                    dino["frame_task"].astype(np.int64),
                    dino["frame_pos"].astype(np.int64),
                )
            )
        }
        dino_rows = np.asarray(
            [dino_lookup[key] for key in wanted], dtype=np.int64
        )
        features = dino["features"].astype(np.float32)
        index = {name: i for i, name in enumerate(dino_names)}
        dino_values = []
        for name, always_key, p1_key in DINO_GAIN_DEFS:
            dino_values.append(
                features[dino_rows, index[always_key]]
                - features[dino_rows, index[p1_key]]
            )
        for name in DINO_DIRECT:
            dino_values.append(
                features[dino_rows, index[name]]
            )
        added = np.column_stack(
            [extra, *[np.asarray(v) for v in dino_values]]
        ).astype(np.float32)
        added = np.nan_to_num(
            added, nan=0.0, posinf=1e6, neginf=-1e6
        )
        payload[f"{domain}__x_v2"] = np.concatenate(
            [payload[f"{domain}__x"], added], axis=1
        ).astype(np.float32)
        print(
            domain,
            payload[f"{domain}__x_v2"].shape,
            "finite",
            bool(np.isfinite(payload[f"{domain}__x_v2"]).all()),
            flush=True,
        )

    payload["feature_names_v2"] = np.asarray(all_names)
    np.savez_compressed(OUT_TABLE, **payload)
    print(OUT_TABLE)


if __name__ == "__main__":
    main()
