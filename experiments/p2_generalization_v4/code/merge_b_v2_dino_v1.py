#!/usr/bin/env python3
"""Merge causal DINO marginal features into the B-v2 feature table."""

from __future__ import annotations

from pathlib import Path

import numpy as np


DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
ROOT = DOC_ROOT / "reports/P2_GENERALIZATION_V4/out"
DOMAINS = ("train529", "fresh70", "davis", "ytvos")


def main() -> None:
    table = np.load(ROOT / "b_v2_feature_tables_v2.npz", allow_pickle=True)
    dino = np.load(
        ROOT / "b_v2_dino_features.npz", allow_pickle=True
    )
    payload = {key: table[key] for key in table.files}
    names = [
        str(x) for x in table["feature_names_v2"]
    ] + [
        str(x) for x in dino["feature_names_dino"]
    ]
    for domain in DOMAINS:
        x = table[f"{domain}__x_v2"]
        extra = dino[f"{domain}__x_dino"]
        if len(x) != len(extra):
            raise ValueError(
                ("DINO feature alignment mismatch", domain, len(x), len(extra))
            )
        merged = np.concatenate([x, extra], axis=1).astype(np.float32)
        if not np.isfinite(merged).all():
            raise ValueError(("non-finite merged features", domain))
        payload[f"{domain}__x_v3"] = merged
        print(domain, merged.shape)
    payload["feature_names_v3"] = np.asarray(names)
    out = ROOT / "b_v2_feature_tables_v3.npz"
    np.savez_compressed(out, **payload)
    print(out)


if __name__ == "__main__":
    main()
