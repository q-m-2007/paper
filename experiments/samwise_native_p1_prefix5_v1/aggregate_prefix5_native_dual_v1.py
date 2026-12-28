#!/usr/bin/env python3
"""Aggregate the fixed prefix-5 native SAMWISE dual-path audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


ROOT = Path("/mnt/data0/qiaomai/Documents")
UP = ROOT / "reports/upstream_candidate_recovery_v1"
PREFIX_MANIFEST = UP / "DOT_NATIVE_P1_PREFIX5_MANIFEST_2026-12-28.json"
PREFIX_SHA = "4afd322714ae7b93b0173f81777716fd75a1559bfcb92c6c18d178dc1a48d7c0"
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


def auroc(pos, neg) -> float:
    """Mann-Whitney AUROC with 0.5 credit for ties."""
    pos = list(pos)
    neg = list(neg)
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def target_side(role: str) -> str:
    return "b" if role == "alternate" else "a"


def other_side(role: str) -> str:
    return "a" if role == "alternate" else "b"


def summarize_run(run: dict, role: str) -> dict:
    target_rows = run["target_rows"]
    target = target_side(role)
    other = other_side(role)
    out = {"n_frames": len(target_rows), "branches": {}}
    for branch in ("memory", "nomem", "native"):
        supports_a = [
            float(row[f"{branch}_support_a"]) for row in target_rows
        ]
        supports_b = [
            float(row[f"{branch}_support_b"]) for row in target_rows
        ]
        support_a = mean(supports_a)
        support_b = mean(supports_b)
        support_t = support_a if target == "a" else support_b
        support_o = support_b if target == "a" else support_a
        correct_frames = [
            (row[f"{branch}_support_{target}"]
             > row[f"{branch}_support_{other}"])
            for row in target_rows
        ]
        gt_present = [
            bool(row[f"{branch}_present_{target}"]) for row in target_rows
        ]
        nonempty = [
            bool(row[f"{branch}_nonempty"]) for row in target_rows
        ]
        present_frames = [
            nonempty[i] for i, present in enumerate(gt_present) if present
        ]
        empty_frames = [
            nonempty[i] for i, present in enumerate(gt_present) if not present
        ]
        out["branches"][branch] = {
            "support_a": support_a,
            "support_b": support_b,
            "support_target": support_t,
            "support_other": support_o,
            "oriented_margin": support_t - support_o,
            "clip_identity_correct": bool(support_t > support_o),
            "clip_identity_tie": bool(support_t == support_o),
            "frame_identity_accuracy": mean(correct_frames),
            "candidate_iou_target": mean(
                float(row[f"{branch}_candidate_iou_{target}"])
                for row in target_rows
            ),
            "j": mean(float(row[f"{branch}_j_{target}"]) for row in target_rows),
            "f": mean(float(row[f"{branch}_f_{target}"]) for row in target_rows),
            "jf": mean(
                float(row[f"{branch}_jf_{target}"]) for row in target_rows
            ),
            "gt_present_frames": len(present_frames),
            "present_nonempty_rate": mean(present_frames),
            "gt_empty_frames": len(empty_frames),
            "gt_empty_false_fill": mean(empty_frames),
        }
    return out


def orientation_scores(runs: dict, role: str, branch: str) -> dict:
    run = runs[role]
    rows = run["target_rows"]
    target = target_side(role)
    other = other_side(role)
    score_t = mean(float(r[f"{branch}_support_{target}"]) for r in rows)
    score_o = mean(float(r[f"{branch}_support_{other}"]) for r in rows)
    return {
        "target": score_t,
        "other": score_o,
        "margin": score_t - score_o,
        "correct": bool(score_t > score_o),
        "tie": bool(score_t == score_o),
    }


def parity_summary(all_parity: dict, pair_reports: dict) -> dict:
    values = list(all_parity.values())
    max_raw = max(
        (float(v["hook_vs_plain_raw_max_abs_diff"]) for v in values),
        default=float("inf"),
    )
    primary_cache = [
        v["native_base_cache"]
        for k, v in all_parity.items()
        if k.endswith(":primary")
    ]
    cache_pass = all(
        c is not None
        and c["exact_pixels"] == c["total_pixels"]
        and c["max_pixel_mismatch_frames"] == 0
        for c in primary_cache
    )
    prefix_rows = []
    prefix_complete_binary_fail = []
    prefix_boundary_bank_fail = []
    for pair_id, report in pair_reports.items():
        for role, entries in report.get("prefix_parity", {}).items():
            for prefix, value in entries.items():
                row = {
                    "pair_id": pair_id,
                    "role": role,
                    "prefix": int(prefix),
                    **value,
                }
                prefix_rows.append(row)
                if not value["binary_complete_clip_frames_equal"]:
                    prefix_complete_binary_fail.append(row)
                if (
                    value["boundary"]
                    and not value["bank_complete_frames_equal"]
                ):
                    prefix_boundary_bank_fail.append(row)
    checks = {
        "hook_vs_plain_binary_exact_all": all(
            bool(v["hook_vs_plain_binary_exact"]) for v in values
        ),
        "hook_vs_plain_raw_max_abs_diff": max_raw,
        "hook_vs_plain_raw_within_1e-5": bool(max_raw <= 1e-5),
        "hook_vs_plain_bank_digest_match_all": all(
            bool(v["hook_vs_plain_bank_digest_match"]) for v in values
        ),
        "hook_vs_plain_gate_stats_match_all": all(
            bool(v["hook_vs_plain_gate_stats_match"]) for v in values
        ),
        "cme_decisions_equal_all": all(
            bool(v["cme_decisions_equal"]) for v in values
        ),
        "primary_native_base_cache_exact_all": cache_pass,
        "prefix_complete_clip_binary_match_all": (
            len(prefix_rows) > 0 and not prefix_complete_binary_fail
        ),
        "prefix_complete_boundary_bank_match_all": (
            len(prefix_rows) > 0 and not prefix_boundary_bank_fail
        ),
        "prefix_rows": prefix_rows,
        "prefix_complete_binary_failures": prefix_complete_binary_fail,
        "prefix_boundary_bank_failures": prefix_boundary_bank_fail,
    }
    checks["pass"] = all(
        [
            checks["hook_vs_plain_binary_exact_all"],
            checks["hook_vs_plain_raw_within_1e-5"],
            checks["hook_vs_plain_bank_digest_match_all"],
            checks["hook_vs_plain_gate_stats_match_all"],
            checks["cme_decisions_equal_all"],
            checks["primary_native_base_cache_exact_all"],
            checks["prefix_complete_clip_binary_match_all"],
            checks["prefix_complete_boundary_bank_match_all"],
        ]
    )
    return checks


def parse_runtime(input_dir: Path) -> dict:
    shard_seconds = {}
    for path in sorted(input_dir.glob("shard*.log")):
        elapsed = None
        for line in path.read_text(errors="replace").splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "elapsed_s" in obj and "shard" in obj:
                elapsed = float(obj["elapsed_s"])
        shard_seconds[path.stem] = elapsed
    return {
        "per_shard_elapsed_s": shard_seconds,
        "max_shard_elapsed_s": max(
            (v for v in shard_seconds.values() if v is not None),
            default=None,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    input_dir = args.input_dir
    output_dir = args.output_dir or input_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(PREFIX_MANIFEST.read_text())
    if sha256(PREFIX_MANIFEST) != PREFIX_SHA:
        raise RuntimeError("prefix manifest sha256 mismatch")
    pair_ids = [str(pair["pair_id"]) for pair in manifest["pairs"]]

    shards = [
        json.loads(path.read_text())
        for path in sorted(input_dir.glob("prefix5_shard*.json"))
    ]
    pair_reports = {}
    all_parity = {}
    all_rows = []
    for shard in shards:
        pair_reports.update(shard["pairs"])
        all_parity.update(shard["parity"])
        all_rows.extend(shard["rows"])
    if set(pair_reports) != set(pair_ids):
        raise RuntimeError(
            ("missing or extra pairs", set(pair_ids) - set(pair_reports))
        )
    if len(pair_reports) != 5:
        raise RuntimeError(("expected 5 pairs", len(pair_reports)))

    sequence_summary = {}
    orientation = {}
    for pair_id, report in pair_reports.items():
        sequence_summary[pair_id] = {}
        for role, run in report["caption_runs"].items():
            sequence_summary[pair_id][role] = summarize_run(run, role)

    # Pooled identity evidence over the ten real queries (five primary A,
    # five alternate B), plus matched neutral and shuffled controls.
    pooled = {}
    for branch in ("memory", "nomem", "native"):
        real_pos, real_neg = [], []
        ctrl_pos, ctrl_neg = [], []
        neutral_pos, neutral_neg = [], []
        per_query = {}
        for pair_id in pair_ids:
            runs = pair_reports[pair_id]["caption_runs"]
            per_query[pair_id] = {}
            for role in ("primary", "alternate"):
                real = orientation_scores(runs, role, branch)
                neutral = orientation_scores(
                    {"primary": runs["neutral"]}, "primary", branch
                )
                shuffled = orientation_scores(
                    {"primary": runs["shuffled"]}, "primary", branch
                )
                # For alternate, target side flips from A to B.
                if role == "alternate":
                    for ctrl in (neutral, shuffled):
                        ctrl_target = mean(
                            float(r[f"{branch}_support_b"])
                            for r in runs[
                                "neutral"
                                if ctrl is neutral
                                else "shuffled"
                            ]["target_rows"]
                        )
                        ctrl_other = mean(
                            float(r[f"{branch}_support_a"])
                            for r in runs[
                                "neutral"
                                if ctrl is neutral
                                else "shuffled"
                            ]["target_rows"]
                        )
                        ctrl["target"] = ctrl_target
                        ctrl["other"] = ctrl_other
                        ctrl["margin"] = ctrl_target - ctrl_other
                real_pos.append(real["target"])
                real_neg.append(real["other"])
                ctrl_pos.append(shuffled["target"])
                ctrl_neg.append(shuffled["other"])
                neutral_pos.append(neutral["target"])
                neutral_neg.append(neutral["other"])
                per_query[pair_id][role] = {
                    "real": real,
                    "neutral": neutral,
                    "shuffled": shuffled,
                }
        both_correct = 0
        both_tie = 0
        for pair_id in pair_ids:
            p = per_query[pair_id]["primary"]["real"]
            a = per_query[pair_id]["alternate"]["real"]
            both_correct += int(p["correct"] and a["correct"])
            both_tie += int(p["tie"] or a["tie"])
        pooled[branch] = {
            "real_auroc": auroc(real_pos, real_neg),
            "neutral_oriented_auroc": auroc(neutral_pos, neutral_neg),
            "shuffled_oriented_auroc": auroc(ctrl_pos, ctrl_neg),
            "auroc_shuffle_drop": (
                auroc(real_pos, real_neg)
                - auroc(ctrl_pos, ctrl_neg)
            ),
            "real_query_correct": sum(
                1
                for pair_id in pair_ids
                for role in ("primary", "alternate")
                if per_query[pair_id][role]["real"]["correct"]
            ),
            "real_queries": 10,
            "paired_both_correct": both_correct,
            "paired_both_rate": both_correct / 5.0,
            "paired_both_ties": both_tie,
            "real_mean_oriented_margin": mean(
                per_query[pair_id][role]["real"]["margin"]
                for pair_id in pair_ids
                for role in ("primary", "alternate")
            ),
            "neutral_mean_oriented_margin": mean(
                per_query[pair_id][role]["neutral"]["margin"]
                for pair_id in pair_ids
                for role in ("primary", "alternate")
            ),
            "shuffled_mean_oriented_margin": mean(
                per_query[pair_id][role]["shuffled"]["margin"]
                for pair_id in pair_ids
                for role in ("primary", "alternate")
            ),
            "per_query": per_query,
        }
        orientation[branch] = per_query

    # Complementary rescue table for the primary/alternate real queries.
    rescue = {}
    for pair_id in pair_ids:
        runs = pair_reports[pair_id]["caption_runs"]
        rescue[pair_id] = {}
        for role in ("primary", "alternate"):
            mem = orientation["memory"][pair_id][role]["real"]["correct"]
            nom = orientation["nomem"][pair_id][role]["real"]["correct"]
            rescue[pair_id][role] = (
                "both_correct"
                if mem and nom
                else "memory_only"
                if mem
                else "nomem_only"
                if nom
                else "both_wrong"
            )
    rescue_counts = {
        key: sum(
            1
            for pair in rescue.values()
            for value in pair.values()
            if value == key
        )
        for key in (
            "both_correct",
            "memory_only",
            "nomem_only",
            "both_wrong",
        )
    }

    parity = parity_summary(all_parity, pair_reports)
    nomem = pooled["nomem"]
    directional_gate = {
        "auroc_ge_0.80": bool(nomem["real_auroc"] >= 0.80),
        "shuffle_auroc_drop_ge_0.10": bool(
            nomem["auroc_shuffle_drop"] >= 0.10
        ),
        "paired_both_ge_0.65": bool(nomem["paired_both_rate"] >= 0.65),
    }
    directional_gate["pass"] = all(directional_gate.values())
    t0_t1_pass = bool(parity["pass"])
    natural32_unlocked = bool(t0_t1_pass and directional_gate["pass"])

    runtime = parse_runtime(input_dir)
    aggregate = {
        "status": (
            "PASS_T0_T1_AND_DIRECTIONAL_SIGNAL"
            if natural32_unlocked
            else "PASS_T0_T1_DIRECTIONAL_SIGNAL_NOT_ESTABLISHED"
            if t0_t1_pass
            else "FAIL_T0_T1"
        ),
        "t0_t1_pass": t0_t1_pass,
        "directional_gate": directional_gate,
        "natural32_unlocked": natural32_unlocked,
        "evidence_class": "A_harness_B_directional_only",
        "selection_manifest": str(PREFIX_MANIFEST),
        "selection_manifest_sha256": PREFIX_SHA,
        "pairs": pair_ids,
        "sequence_summary": sequence_summary,
        "pooled_identity_evidence": pooled,
        "rescue_counts_10_real_queries": rescue_counts,
        "rescue_by_query": rescue,
        "parity": parity,
        "runtime": runtime,
        "devices": {
            "shard0": "GPU1",
            "shard1": "GPU2",
            "shard2": "GPU3",
            "shard3": "GPU1",
            "shard4": "GPU2",
            "gpu0": "untouched (FeVOS)",
        },
        "notes": [
            "Five pairs are harness verification plus directional evidence, not "
            "generalization proof.",
            "The no-memory branch self-mask support is not independent evidence; "
            "candidate support and direct mask J/F are reported separately.",
            "Only the primary caption has a matching frozen full-cache reference; "
            "alternates are checked by hook/plain parity.",
        ],
    }
    (output_dir / "report.json").write_text(
        json.dumps(aggregate, indent=2) + "\n"
    )
    (output_dir / "parity.json").write_text(
        json.dumps(
            {
                "t0_t1_pass": t0_t1_pass,
                "checks": parity,
                "all_role_parity": all_parity,
            },
            indent=2,
        )
        + "\n"
    )
    with (output_dir / "perframe.jsonl").open("w") as handle:
        for row in all_rows:
            handle.write(json.dumps(row) + "\n")
    manifest_out = {
        "experiment": "samwise_native_p1_prefix5_v1",
        "created_by": "aggregate_prefix5_native_dual_v1.py",
        "checkpoint": {
            "path": str(CHECKPOINT),
            "sha256": sha256(CHECKPOINT),
        },
        "source": {
            "samwise_py": sha256(SAMWISE),
            "conditional_memory_encoder_py": sha256(CME),
            "collector_py": sha256(Path(__file__)),
        },
        "input_manifest": {
            "path": str(PREFIX_MANIFEST),
            "sha256": PREFIX_SHA,
        },
        "model_config": {
            "anchor_mode": "clip",
            "causal_hsa": 0,
            "text_agg": "mean",
            "text_tokens": 1,
            "text_skip_cls": 0,
            "text_pool": 0,
            "gate_stats": 1,
            "strict_causal_k8": True,
            "training": False,
        },
        "devices": aggregate["devices"],
        "selection": manifest["selection"],
        "pairs": manifest["pairs"],
        "pre_registered_gate": {
            "t0_t1_parity": (
                "binary exact, fp32 max_abs_diff<=1e-5, bank/gate/CME equal, "
                "primary native Base cache exact, complete prefix boundaries equal"
            ),
            "directional_nomem": {
                "real_auroc_min": 0.80,
                "real_minus_shuffled_auroc_min": 0.10,
                "paired_both_min": 0.65,
            },
            "source_p1_exact96": 61.26771077677067,
            "source_required": 63.0677108,
            "official_required": 51.5,
        },
        "commands": [
            "CUDA_VISIBLE_DEVICES=1 python run_prefix5_native_dual_v1.py "
            "--shard-index 0 --shard-count 5 --output-dir full",
            "CUDA_VISIBLE_DEVICES=2 python run_prefix5_native_dual_v1.py "
            "--shard-index 1 --shard-count 5 --output-dir full",
            "CUDA_VISIBLE_DEVICES=3 python run_prefix5_native_dual_v1.py "
            "--shard-index 2 --shard-count 5 --output-dir full",
            "CUDA_VISIBLE_DEVICES=1 python run_prefix5_native_dual_v1.py "
            "--shard-index 3 --shard-count 5 --output-dir full",
            "CUDA_VISIBLE_DEVICES=2 python run_prefix5_native_dual_v1.py "
            "--shard-index 4 --shard-count 5 --output-dir full",
        ],
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest_out, indent=2) + "\n"
    )

    log_parts = []
    for path in sorted(input_dir.glob("shard*.log")):
        log_parts.append(f"===== {path.name} =====\n")
        log_parts.append(path.read_text(errors="replace"))
    (output_dir / "run.log").write_text("".join(log_parts))

    def fmt_table(branch: str) -> str:
        p = pooled[branch]
        return (
            f"| {branch} | {p['real_auroc']:.4f} | "
            f"{p['neutral_oriented_auroc']:.4f} | "
            f"{p['shuffled_oriented_auroc']:.4f} | "
            f"{p['auroc_shuffle_drop']:+.4f} | "
            f"{p['real_query_correct']}/10 | "
            f"{p['paired_both_correct']}/5 "
            f"({p['paired_both_rate']:.2f}) | "
            f"{p['real_mean_oriented_margin']:+.4f} |"
        )

    branch_lines = "\n".join(
        fmt_table(branch) for branch in ("memory", "nomem", "native")
    )
    pair_lines = []
    for pair_id in pair_ids:
        summary = sequence_summary[pair_id]
        primary = summary["primary"]
        alternate = summary["alternate"]
        pair_lines.append(
            f"| {pair_id} | "
            f"{primary['branches']['native']['jf']:.2f} | "
            f"{primary['branches']['nomem']['oriented_margin']:+.4f} | "
            f"{alternate['branches']['nomem']['oriented_margin']:+.4f} | "
            f"{rescue[pair_id]['primary']} / "
            f"{rescue[pair_id]['alternate']} |"
        )
    verdict = (
        "PASS：T0/T1 等价性严格通过，且 nomem 真实文本方向性证据达到预注册门槛。"
        if natural32_unlocked
        else "PASS_T0_T1 / 方向性证据未达门槛：不得自动进入 natural32。"
        if t0_t1_pass
        else "FAIL：T0/T1 等价性未通过。"
    )
    result_md = f"""# Native P1 Prefix-5 Real-History Dual-Path Audit

## Verdict

- **Status:** `{aggregate['status']}`
- **T0/T1 parity:** `{'PASS' if t0_t1_pass else 'FAIL'}`
- **Natural-32 unlock:** `{'YES' if natural32_unlocked else 'NO'}`
- **Evidence class:** A (harness equivalence) + B (five-pair directional evidence only)
- **Runtime:** max shard {runtime['max_shard_elapsed_s']} s

{verdict}

## Identity Evidence

| Branch | Real AUROC | Neutral AUROC | Shuffled AUROC | Real−Shuffle | Real correct | Paired both | Oriented margin |
|---|---:|---:|---:|---:|---:|---:|---:|
{branch_lines}

- Dual-branch rescue over 10 real queries: `{rescue_counts}`.
- Natural-32 gate: `{directional_gate}`.

## Per-Pair Target-Clip Native J&F and Evidence

| Pair | Native J&F | Nomem primary margin | Nomem alternate margin | Rescue |
|---|---:|---:|---:|---|
{chr(10).join(pair_lines)}

## Harness Parity

- Hook vs plain binary mask exact: `{parity['hook_vs_plain_binary_exact_all']}`
- Hook vs plain raw max abs diff: `{parity['hook_vs_plain_raw_max_abs_diff']}`
- Bank digest exact: `{parity['hook_vs_plain_bank_digest_match_all']}`
- Gate stats / CME decisions exact: `{parity['hook_vs_plain_gate_stats_match_all']}` / `{parity['cme_decisions_equal_all']}`
- Primary frozen native Base cache exact: `{parity['primary_native_base_cache_exact_all']}`
- Prefix complete-clip binary exact: `{parity['prefix_complete_clip_binary_match_all']}`
- Prefix boundary bank exact: `{parity['prefix_complete_boundary_bank_match_all']}`

## Scope and Artifacts

- Five pairs are fixed by hash and used only for harness plus directional
  validation; they are not a generalization claim.
- `perframe.jsonl` contains all arrived absolute frames with dual-path
  supports, direct J/F, presence, GT-empty fill, candidate IoU, and
  bank summary.
- `full/raw/*.npz` contains the full-history raw no-hook native output,
  same-forward memory/no-memory logits/masks, shared F0/Fm, text tokens,
  bank tensors, exact GT masks, and candidate masks.
- `manifest.json`, `parity.json`, `report.json`, and `run.log` record
  hashes, commands, devices, gate decisions, and raw shard logs.
"""
    (output_dir / "RESULT.md").write_text(result_md)
    print(json.dumps(
        {
            "status": aggregate["status"],
            "t0_t1_pass": t0_t1_pass,
            "natural32_unlocked": natural32_unlocked,
            "nomem": {
                key: nomem[key]
                for key in (
                    "real_auroc",
                    "neutral_oriented_auroc",
                    "shuffled_oriented_auroc",
                    "auroc_shuffle_drop",
                    "real_query_correct",
                    "paired_both_correct",
                    "paired_both_rate",
                )
            },
            "output_dir": str(output_dir),
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
