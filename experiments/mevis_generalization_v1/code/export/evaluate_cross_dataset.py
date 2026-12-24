#!/usr/bin/env python3
"""Evaluate exported per-expression PNGs with each dataset's official scorer."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def run_logged(cmd: list[str], log_path: Path, env: dict[str, str] | None = None) -> str:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        cmd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        check=False,
    )
    log_path.write_text(proc.stdout)
    if proc.returncode != 0:
        raise RuntimeError(
            f"evaluation command failed rc={proc.returncode}: {' '.join(cmd)}\n"
            f"see {log_path}"
        )
    return proc.stdout


def parse_davis(text: str) -> tuple[float, float, float]:
    j = float(re.findall(r"^\s*J\s*=\s*([0-9.]+)", text, flags=re.M)[-1])
    f = float(re.findall(r"^\s*F\s*=\s*([0-9.]+)", text, flags=re.M)[-1])
    jf = float(re.findall(r"^\s*J&F\s*=\s*([0-9.]+)", text, flags=re.M)[-1])
    return j, f, jf


def parse_ytvos(text: str) -> tuple[float, float, float]:
    match = re.findall(
        r"J\s*=\s*([0-9.]+)\s+F\s*=\s*([0-9.]+)\s+J&F\s*=\s*([0-9.]+)",
        text,
    )
    if not match:
        raise ValueError("could not parse YTVOS metrics")
    j, f, jf = match[-1]
    return float(j), float(f), float(jf)


def build_davis_anno_predictions(
    data_root: Path,
    pred_root: Path,
    source_root: Path,
    assembled: Path,
) -> None:
    meta = json.loads((data_root / "meta_expressions.json").read_text())["videos"]
    if assembled.exists():
        shutil.rmtree(assembled)
    assembled.mkdir(parents=True)
    palette = Image.open(source_root / "valid/Annotations/blackswan/00000.png").getpalette()

    for video, payload in sorted(meta.items()):
        expressions = payload["expressions"]
        exp_ids = list(expressions.keys())
        if len(exp_ids) % 4 != 0:
            raise ValueError(("DAVIS expression count is not divisible by 4", video, len(exp_ids)))
        frames = payload["frames"]
        for anno_id in range(4):
            out_dir = assembled / f"anno_{anno_id}" / video
            out_dir.mkdir(parents=True, exist_ok=True)
            obj_paths = []
            for obj_idx in range(len(exp_ids) // 4):
                eid = exp_ids[obj_idx * 4 + anno_id]
                obj_paths.append(
                    [pred_root / video / str(eid) / f"{frame}.png" for frame in frames]
                )
            for pos, frame in enumerate(frames):
                out = np.zeros((0, 0), dtype=np.uint8)
                for obj_idx, paths in enumerate(obj_paths):
                    path = paths[pos]
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    with Image.open(path) as image:
                        mask = np.asarray(image) > 0
                    if out.size == 0:
                        out = np.zeros(mask.shape, dtype=np.uint8)
                    elif out.shape != mask.shape:
                        raise ValueError(("DAVIS mask shape mismatch", path, out.shape, mask.shape))
                    # Background score is 0.1 in the baseline assembler, so any
                    # foreground mask wins; ties go to the lowest object index.
                    out[(out == 0) & mask] = obj_idx + 1
                image = Image.fromarray(out)
                image.putpalette(palette)
                image.save(out_dir / f"{frame}.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("davis", "ytvos"), required=True)
    parser.add_argument("--doc-root", type=Path, default=Path("/mnt/data0/qiaomai/Documents"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--pred-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    samwise = args.doc_root / "code/SAMWISE"
    env = os.environ.copy()
    env["SAMWISE_BASE"] = str(args.doc_root)
    env["PYTHONPATH"] = str(samwise) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    if args.dataset == "davis":
        assembled = args.out_dir / "davis_official_predictions"
        build_davis_anno_predictions(
            args.data_root,
            args.pred_root,
            args.doc_root / "data/ref-davis",
            assembled,
        )
        log = run_logged(
            [sys.executable, str(samwise / "experiments/eval_davis_official2.py"), str(assembled)],
            args.out_dir / "davis_official_eval.log",
            env,
        )
        j, f, jf = parse_davis(log)
        payload = {
            "dataset": "Ref-DAVIS17 valid",
            "protocol": "official DAVISEvaluation, four annotator groups",
            "j_percent": j,
            "f_percent": f,
            "jf_percent": jf,
            "assembled_predictions": str(assembled),
            "log": str(args.out_dir / "davis_official_eval.log"),
        }
    else:
        source_root = args.doc_root / "data/ref-youtube-vos-1fps"
        csv_path = args.out_dir / "ytvos_per_expression.csv"
        workers = max(
            1, int(os.environ.get("SAMWISE_YTVOS_EVAL_WORKERS", "1"))
        )
        evaluator = (
            args.doc_root
            / "reports/p1p2_zero_empty_cross_dataset_v1/code/"
            "export/eval_ytvos_official_parallel.py"
        )
        command = [sys.executable, str(evaluator)]
        if evaluator.is_file():
            command.extend(["--samwise-root", str(samwise)])
        else:
            command = [
                sys.executable,
                str(samwise / "experiments/eval_ytvos_official.py"),
            ]
        log = run_logged(
            command
            + [
                "--root",
                str(source_root),
                "--pred",
                str(args.pred_root),
                "--out",
                str(csv_path),
            ]
            + ([ "--workers", str(workers)] if evaluator.is_file() else []),
            args.out_dir / "ytvos_official_eval.log",
            env,
        )
        j, f, jf = parse_ytvos(log)
        with csv_path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        payload = {
            "dataset": "Ref-YouTube-VOS valid 1fps",
            "protocol": "official scorer functions, per-expression, first frame skipped",
            "expressions": len(rows),
            "j_percent": j,
            "f_percent": f,
            "jf_percent": jf,
            "per_expression_csv": str(csv_path),
            "log": str(args.out_dir / "ytvos_official_eval.log"),
        }

    out = args.out_dir / "score.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
