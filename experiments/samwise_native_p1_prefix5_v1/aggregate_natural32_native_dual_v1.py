#!/usr/bin/env python3
"""Aggregate the fixed natural-32 same-history dual-path extraction."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path("/mnt/data0/qiaomai/Documents")
UP = ROOT / "reports/upstream_candidate_recovery_v1"
NATURAL_MANIFEST = (
    UP / "DOT_NATIVE_P1_NATURAL32_MANIFEST_2026-12-28.json"
)
NATURAL_SHA = (
    "a2bfde54e019660061ff51f552c9e9665b2d2f6ea2c2cad06400ae9e975bdada"
)
CHECKPOINT = ROOT / "weights/samwise_mevis.pth"
SAMWISE = ROOT / "code/SAMWISE/models/samwise.py"
CME = ROOT / "code/SAMWISE/models/conditional_memory_encoder.py"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def aggregate_rows(rows: list[dict]) -> dict:
    out = {"frames": len(rows), "branches": {}}
    present = [r for r in rows if r["gt_present"]]
    empty = [r for r in rows if not r["gt_present"]]
    for branch in ("native", "memory", "nomem"):
        identity_rows = [
            r
            for r in present
            if r[f"{branch}_top1_identity_correct"] is not None
        ]
        native_correct = [r for r in rows if float(r["native_j"]) >= 0.5]
        out["branches"][branch] = {
            "j": mean(float(r[f"{branch}_j"]) for r in rows),
            "f": mean(float(r[f"{branch}_f"]) for r in rows),
            "jf": mean(float(r[f"{branch}_jf"]) for r in rows),
            "present_nonempty_rate": mean(
                bool(r[f"{branch}_nonempty"]) for r in present
            ),
            "gt_empty_false_fill": mean(
                bool(r[f"{branch}_nonempty"]) for r in empty
            ),
            "top1_identity_accuracy": (
                mean(
                    bool(r[f"{branch}_top1_identity_correct"])
                    for r in identity_rows
                )
                if identity_rows
                else None
            ),
            "top1_identity_n": len(identity_rows),
            "nomem_correct_on_native_correct": (
                mean(float(r["nomem_j"]) >= 0.5 for r in native_correct)
                if native_correct
                else None
            ),
            "switch_harm_on_native_correct": (
                mean(float(r["nomem_j"]) < 0.5 for r in native_correct)
                if native_correct
                else None
            ),
        }
    out["coverage"] = {
        "gt_present_frames": len(present),
        "gt_empty_frames": len(empty),
        "mean_candidates": mean(float(r["candidate_count"]) for r in rows),
        "good_candidate_frame_rate": mean(
            bool(r["candidate_coverage_good"]) for r in present
        ),
        "gt_empty_any_candidate_rate": mean(
            int(r["candidate_count"]) > 0 for r in empty
        ),
        "gt_empty_candidate_false_fill": mean(
            bool(r["candidate_coverage_good"]) for r in empty
        ),
    }
    out["native_nomem_mask_iou_mean"] = mean(
        float(r["native_nomem_mask_iou"]) for r in rows
    )
    out["frame_oracle_jf"] = mean(
        max(float(r["native_jf"]), float(r["nomem_jf"])) for r in rows
    )
    by_clip = defaultdict(list)
    for row in rows:
        by_clip[(int(row["task"]), int(row["frame_pos"]) // 8)].append(row)
    clip_oracle_values = []
    for clip_rows in by_clip.values():
        native = mean(float(r["native_jf"]) for r in clip_rows)
        nomem = mean(float(r["nomem_jf"]) for r in clip_rows)
        choice = "native" if native >= nomem else "nomem"
        clip_oracle_values.extend(
            float(r[f"{choice}_jf"]) for r in clip_rows
        )
    out["clip_oracle_jf"] = mean(clip_oracle_values)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    input_dir = args.input_dir
    output_dir = args.output_dir or input_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    if sha256(NATURAL_MANIFEST) != NATURAL_SHA:
        raise RuntimeError("natural32 manifest sha256 mismatch")
    manifest = json.loads(NATURAL_MANIFEST.read_text())
    expected_tasks = {str(item["task"]) for item in manifest["tasks"]}
    shard_data = [
        json.loads(path.read_text())
        for path in sorted(input_dir.glob("natural32_shard*.json"))
    ]
    tasks = {}
    for shard in shard_data:
        tasks.update(shard["tasks"])
    if set(tasks) != expected_tasks:
        raise RuntimeError(
            ("natural32 task mismatch", sorted(expected_tasks - set(tasks)))
        )
    roles = {}
    rows_by_role = {role: [] for role in ("real", "neutral", "shuffled")}
    for task_id, report in tasks.items():
        for role in rows_by_role:
            rows_by_role[role].extend(report["roles"][role]["rows"])
    for role, rows in rows_by_role.items():
        roles[role] = aggregate_rows(rows)
    real_delta = {
        "native_jf_real_minus_neutral": (
            roles["real"]["branches"]["native"]["jf"]
            - roles["neutral"]["branches"]["native"]["jf"]
        ),
        "native_jf_real_minus_shuffled": (
            roles["real"]["branches"]["native"]["jf"]
            - roles["shuffled"]["branches"]["native"]["jf"]
        ),
        "nomem_jf_real_minus_neutral": (
            roles["real"]["branches"]["nomem"]["jf"]
            - roles["neutral"]["branches"]["nomem"]["jf"]
        ),
        "nomem_jf_real_minus_shuffled": (
            roles["real"]["branches"]["nomem"]["jf"]
            - roles["shuffled"]["branches"]["nomem"]["jf"]
        ),
    }
    parity_rows = []
    availability_rows = []
    for task_id, report in tasks.items():
        real = report["roles"]["real"]
        parity_rows.append(
            {
                "task": int(task_id),
                "video": report["video"],
                **real["parity"],
            }
        )
        availability_rows.append(
            {
                "task": int(task_id),
                **real["feature_availability"],
            }
        )
    parity_summary = {
        "tasks_checked": len(parity_rows),
        "hook_binary_exact_all": all(
            bool(r["hook_vs_plain_binary_exact"]) for r in parity_rows
        ),
        "hook_bank_digest_exact_all": all(
            bool(r["hook_vs_plain_bank_digest_match"])
            for r in parity_rows
        ),
        "hook_gate_stats_exact_all": all(
            bool(r["hook_vs_plain_gate_stats_match"])
            for r in parity_rows
        ),
        "hook_raw_max_abs_diff": max(
            float(r["hook_vs_plain_raw_max_abs_diff"])
            for r in parity_rows
        ),
        "native_cache_reference_match_all": all(
            bool(r["native_cache_reference_match"]) for r in parity_rows
        ),
        "native_cache_total_pixels": sum(
            int(r["native_cache_total_pixels"]) for r in parity_rows
        ),
        "native_cache_exact_pixels": sum(
            int(r["native_cache_exact_pixels"]) for r in parity_rows
        ),
        "native_cache_equal_frames": sum(
            int(r["native_cache_equal_frames"]) for r in parity_rows
        ),
        "native_cache_mismatch_frames": sum(
            int(r["native_cache_mismatch_frames"]) for r in parity_rows
        ),
        "native_cache_total_frames": sum(
            int(r["native_cache_equal_frames"])
            + int(r["native_cache_mismatch_frames"])
            for r in parity_rows
        ),
        "per_task": parity_rows,
    }
    parity_summary["config_or_inference_pass"] = all(
        [
            parity_summary["hook_binary_exact_all"],
            parity_summary["hook_bank_digest_exact_all"],
            parity_summary["hook_gate_stats_exact_all"],
            parity_summary["hook_raw_max_abs_diff"] <= 1e-5,
        ]
    )
    parity_summary["native_cache_exact_pass"] = bool(
        parity_summary["native_cache_reference_match_all"]
        and parity_summary["native_cache_mismatch_frames"] == 0
    )
    feature_availability = {
        "tasks": len(availability_rows),
        "frames": sum(r["frames"] for r in availability_rows),
        "f0_present_frame_coverage": mean(
            r["f0_present_frame_coverage"] for r in availability_rows
        ),
        "full_tokens_frame_coverage": mean(
            r["full_tokens_frame_coverage"] for r in availability_rows
        ),
        "mask_region_patch_coverage_on_gt_present": mean(
            r["mask_region_patch_coverage_on_gt_present"]
            for r in availability_rows
        ),
        "all_tasks_mask_patch_supported": all(
            bool(r["mask_region_patch_supported"])
            for r in availability_rows
        ),
        "all_tasks_full_cmt_tokens_supported": all(
            bool(r["full_cmt_tokens_supported"])
            for r in availability_rows
        ),
        "f0_shapes": sorted(
            {shape for r in availability_rows for shape in r["f0_shapes"]}
        ),
        "token_shapes": sorted(
            {
                shape
                for r in availability_rows
                for shape in r["full_tokens_shapes"]
            }
        ),
    }
    shard_elapsed = {
        path.stem: json.loads(path.read_text()).get("elapsed_s")
        for path in sorted(input_dir.glob("natural32_shard*.json"))
    }
    status = (
        "COMPLETED_NATURAL32_NO_TRAINING"
        if parity_summary["config_or_inference_pass"]
        and parity_summary["native_cache_exact_pass"]
        else "BLOCKED_ALIGNMENT_OR_PARITY"
    )
    report = {
        "status": status,
        "evidence_class": "B_natural_small_probe_no_training",
        "tasks": len(tasks),
        "frames": sum(
            int(tasks[tid]["frames"]) for tid in tasks
        ),
        "roles": roles,
        "real_control_deltas": real_delta,
        "parity": parity_summary,
        "feature_availability": feature_availability,
        "runtime_per_shard_s": shard_elapsed,
        "historical_references": {
            "source_p1_exact96": 61.26771077677067,
            "native_base_exact96_historical": 60.8104595,
            "source_required": 63.0677108,
            "official_required": 51.5,
        },
        "notes": [
            "Natural-32 is a fixed small no-training probe, not independent "
            "of the full research history and not a generalization claim.",
            "Frame and clip oracles are diagnostics only and are not deployable "
            "J&F results.",
            "Native CME-on cache alignment is verified pixel-wise; the old P1 "
            "61.2677 score is retained only as a historical reference.",
        ],
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    (output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "experiment": "samwise_native_p1_natural32_v1",
                "input_manifest": str(NATURAL_MANIFEST),
                "input_manifest_sha256": NATURAL_SHA,
                "checkpoint_sha256": sha256(CHECKPOINT),
                "samwise_py_sha256": sha256(SAMWISE),
                "conditional_memory_encoder_py_sha256": sha256(CME),
                "collector_sha256": sha256(Path(__file__)),
                "devices": {
                    "shard0": "GPU1",
                    "shard1": "GPU2",
                    "shard2": "GPU3",
                    "gpu0": "untouched (FeVOS)",
                },
                "strict_causal_k8": True,
                "training": False,
                "sealed_sets_untouched": ["valid793", "v4", "extra223", "official"],
                "selection": manifest["selection"],
                "tasks": manifest["tasks"],
            },
            indent=2,
        )
        + "\n"
    )
    all_rows = []
    for role in ("real", "neutral", "shuffled"):
        all_rows.extend(rows_by_role[role])
    with (output_dir / "perframe.jsonl").open("w") as handle:
        for row in all_rows:
            handle.write(json.dumps(row) + "\n")
    log_parts = []
    for path in sorted(input_dir.glob("shard*.log")):
        log_parts.append(f"===== {path.name} =====\n")
        log_parts.append(path.read_text(errors="replace"))
    (output_dir / "run.log").write_text("".join(log_parts))

    lines = []
    for role in ("real", "neutral", "shuffled"):
        for branch in ("native", "memory", "nomem"):
            b = roles[role]["branches"][branch]
            lines.append(
                f"| {role} | {branch} | {b['j']:.4f} | {b['f']:.4f} | "
                f"{b['jf']:.4f} | {b['top1_identity_accuracy']} | "
                f"{b['gt_empty_false_fill']:.4f} |"
            )
    result_md = f"""# Native P1 Natural-32 Same-History Dual-Path Probe

## Verdict

- **Status:** `{status}`
- **Training:** none
- **Tasks / frames:** `{len(tasks)} / {report['frames']}`
- **Evidence class:** B (fixed small natural probe; no threshold fitting)
- **Hook/plain parity:** `{parity_summary['config_or_inference_pass']}`
- **Native cache exact alignment:** `{parity_summary['native_cache_exact_pass']}`
  (`{parity_summary['native_cache_equal_frames']}` equal frames,
  `{parity_summary['native_cache_mismatch_frames']}` mismatches)

## Direct Exact-96 Metrics (Percent)

| Caption | Branch | J | F | J&F | Candidate top1 identity | GT-empty false fill |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

## Controls, Orphans and Safety

- Real − neutral native J&F: `{real_delta['native_jf_real_minus_neutral']:+.4f}`
- Real − shuffled native J&F: `{real_delta['native_jf_real_minus_shuffled']:+.4f}`
- Real − neutral nomem J&F: `{real_delta['nomem_jf_real_minus_neutral']:+.4f}`
- Real − shuffled nomem J&F: `{real_delta['nomem_jf_real_minus_shuffled']:+.4f}`
- Frame oracle J&F (diagnostic): `{roles['real']['frame_oracle_jf']:.4f}`
- Clip oracle J&F (diagnostic): `{roles['real']['clip_oracle_jf']:.4f}`
- Candidate good-frame coverage: `{roles['real']['coverage']['good_candidate_frame_rate']:.4f}`
- Mean candidates/frame: `{roles['real']['coverage']['mean_candidates']:.2f}`
- Native-high-confidence switch harm rate:
  `{roles['real']['branches']['native']['switch_harm_on_native_correct']}`

## Feature Availability

- Shared F0 present coverage: `{feature_availability['f0_present_frame_coverage']:.4f}`
- Full CMT token coverage: `{feature_availability['full_tokens_frame_coverage']:.4f}`
- Mask-region patch coverage on GT-present frames:
  `{feature_availability['mask_region_patch_coverage_on_gt_present']:.4f}`
- F0 shapes: `{feature_availability['f0_shapes']}`
- Full-token shapes: `{feature_availability['token_shapes']}`

Raw NPZ files are under `full/raw/`; every file contains exact GT,
candidate records, memory/no-memory logits/masks/F0/Fm/pointers/text tokens,
and no-hook native outputs where computed. All 32 tasks were retained,
including GT-empty and failure frames.
"""
    (output_dir / "RESULT.md").write_text(result_md)
    print(
        json.dumps(
            {
                "status": status,
                "tasks": len(tasks),
                "frames": report["frames"],
                "real": {
                    role: roles["real"]["branches"][role]
                    for role in ("native", "memory", "nomem")
                },
                "parity": {
                    key: parity_summary[key]
                    for key in (
                        "config_or_inference_pass",
                        "native_cache_exact_pass",
                        "native_cache_mismatch_frames",
                    )
                },
                "feature_availability": feature_availability,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
