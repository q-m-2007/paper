#!/usr/bin/env python3
"""Aggregate per-variant cross-dataset official scores."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    for score_path in sorted(args.root.glob("*/evaluation/score.json")):
        score = json.loads(score_path.read_text())
        rows.append(
            {
                "variant": score_path.parents[1].name,
                "dataset": score["dataset"],
                "J": float(score["j_percent"]),
                "F": float(score["f_percent"]),
                "JF": float(score["jf_percent"]),
            }
        )
    if not rows:
        raise FileNotFoundError(
            f"no */evaluation/score.json under {args.root}"
        )
    rows.sort(key=lambda row: row["variant"])
    baseline = next(
        (row for row in rows if row["variant"] == "adapter_base"),
        None,
    )
    if baseline is not None:
        for row in rows:
            row["dJ"] = row["J"] - baseline["J"]
            row["dF"] = row["F"] - baseline["F"]
            row["dJF"] = row["JF"] - baseline["JF"]
    json_path = args.root / "summary.json"
    csv_path = args.root / "summary.csv"
    json_path.write_text(
        json.dumps(rows, indent=2, ensure_ascii=False) + "\n"
    )
    fields = list(rows[0])
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
