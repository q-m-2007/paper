#!/usr/bin/env python3
"""Freeze a 32-expression development slice of full793 without model scores."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path("/mnt/data0/qiaomai/Documents")
META = ROOT / "data/MeViS_v1/valid_u/meta_expressions.json"


def h(seed: int, side: str, video: str, eid: str) -> str:
    return hashlib.sha256(
        f"{seed}|{side}|{video}|{eid}".encode()
    ).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--only-list", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--count", type=int, default=32)
    args = ap.parse_args()
    meta = json.loads(META.read_text())["videos"]
    anchors = []
    for video, info in meta.items():
        eids = sorted(info["expressions"].keys())
        if not eids:
            continue
        eid = sorted(
            eids, key=lambda e: h(args.seed, "within", video, e)
        )[0]
        expr = info["expressions"][eid]
        anchors.append(
            {
                "video": video,
                "exp_id": str(eid),
                "exp": str(expr["exp"]),
                "anno_id": [int(x) for x in expr["anno_id"]],
                "n_frames": len(info["frames"]),
            }
        )
    anchors.sort(
        key=lambda x: h(args.seed, "video", x["video"], x["exp_id"])
    )
    selected = anchors[: args.count]
    out = {
        "protocol": {
            "name": "samwise_native_full793_dev32_v1",
            "split": "MeViS valid_u/full793 development subset",
            "seed": args.seed,
            "selection": (
                "one deterministic expression per video, then SHA256 order; "
                "no model outputs or GT metrics used"
            ),
            "count": args.count,
            "purpose": (
                "fast proof-of-effect only; remaining expressions are the "
                "confirmation split"
            ),
        },
        "expressions": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    args.only_list.write_text(
        "".join(f"{x['video']} {x['exp_id']}\n" for x in selected)
    )
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(
        json.dumps(
            {
                "count": len(selected),
                "videos": len({x["video"] for x in selected}),
                "expression_frames": sum(x["n_frames"] for x in selected),
                "sha256": digest,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
