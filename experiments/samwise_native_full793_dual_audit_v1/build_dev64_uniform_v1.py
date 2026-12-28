#!/usr/bin/env python3
"""Uniform 64-expression validation slice from full793, disjoint from dev32."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path("/mnt/data0/qiaomai/Documents")
META = ROOT / "data/MeViS_v1/valid_u/meta_expressions.json"
DEV32 = ROOT / "reports/upstream_candidate_recovery_v1/samwise_native_full793_dual_audit_v1/dev32_manifest.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--only-list", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--count", type=int, default=64)
    args = ap.parse_args()
    meta = json.loads(META.read_text())["videos"]
    dev32 = json.loads(DEV32.read_text())
    excluded = {
        (str(r["video"]), str(r["exp_id"])) for r in dev32["expressions"]
    }
    universe = []
    for video, info in meta.items():
        for eid, expr in info["expressions"].items():
            if (str(video), str(eid)) in excluded:
                continue
            universe.append(
                {
                    "video": str(video),
                    "exp_id": str(eid),
                    "exp": str(expr["exp"]),
                    "anno_id": [int(x) for x in expr["anno_id"]],
                    "n_frames": len(info["frames"]),
                    "hash": hashlib.sha256(
                        f"{args.seed}|{video}|{eid}".encode()
                    ).hexdigest(),
                }
            )
    universe.sort(key=lambda r: r["hash"])
    selected = universe[: args.count]
    for row in selected:
        row.pop("hash")
    out = {
        "protocol": {
            "name": "samwise_native_full793_dev64_uniform_v1",
            "split": "MeViS full793/valid_u",
            "seed": args.seed,
            "count": args.count,
            "selection": (
                "expression-weighted SHA256 sample after excluding dev32; "
                "no model scores or GT metrics used"
            ),
        },
        "expressions": selected,
    }
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    args.only_list.write_text(
        "".join(f"{r['video']} {r['exp_id']}\n" for r in selected)
    )
    print(
        json.dumps(
            {
                "count": len(selected),
                "videos": len({r["video"] for r in selected}),
                "expression_frames": sum(r["n_frames"] for r in selected),
                "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
