#!/usr/bin/env python3
"""Score the frozen zero-fit SAMWISE internal identity-binding MVP."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path("/mnt/data0/qiaomai/Documents")
UP = ROOT / "reports/upstream_candidate_recovery_v1"
EXP_DIR = UP / "samwise_native_identity_binding_small_v1"
MANIFEST = EXP_DIR / "identity_binding_small20_manifest.json"
MANIFEST_SHA = "d0f10a14907dcf5ef23d135e1998a4dcd73488879744620cf04bed1463c6cd60"
CHECKPOINT = ROOT / "weights/samwise_mevis.pth"
SAMWISE = ROOT / "code/SAMWISE/models/samwise.py"
CME = ROOT / "code/SAMWISE/models/conditional_memory_encoder.py"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def binary_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return 1.0 if union == 0 else float(inter / union)


def clip_iou(candidate_masks: np.ndarray, gt: np.ndarray, frame_mask: np.ndarray):
    c = candidate_masks[:, frame_mask]
    g = gt[frame_mask]
    inter = (c & g[None]).sum(axis=(1, 2, 3))
    union = (c | g[None]).sum(axis=(1, 2, 3))
    return inter / np.maximum(union, 1)


def unit_rows(values: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.maximum(denom, 1e-8)


def topk_cosine(values: np.ndarray, tokens_unit: np.ndarray) -> np.ndarray:
    if tokens_unit.shape[0] == 0:
        return np.zeros(values.shape[0], dtype=np.float32)
    values_unit = unit_rows(values)
    sim = values_unit @ tokens_unit.T
    k = min(3, sim.shape[1])
    if k == sim.shape[1]:
        return sim.mean(axis=1)
    return np.partition(sim, sim.shape[1] - k, axis=1)[:, -k:].mean(axis=1)


def _word_indices(valid: np.ndarray) -> np.ndarray:
    valid_idx = np.flatnonzero(valid.astype(bool))
    if len(valid_idx) > 2:
        return valid_idx[1:-1]
    return valid_idx


def _mask_weights(candidate_masks: np.ndarray, size: int) -> torch.Tensor:
    # [K,T,96,96] -> [K,T,size,size], bilinear weights.
    masks = torch.from_numpy(candidate_masks.astype(np.float32))
    k, t, h, w = masks.shape
    return F.interpolate(
        masks.reshape(k * t, 1, h, w),
        size=(size, size),
        mode="bilinear",
        align_corners=False,
    ).reshape(k, t, size, size)


def score_role(
    role_path: Path,
    candidate_masks: np.ndarray,
    weights64: torch.Tensor,
    weights_cmt: torch.Tensor,
    frame_positions: list[int],
) -> dict[str, np.ndarray]:
    with np.load(role_path, allow_pickle=False) as z:
        prompt_tokens = z["prompt_tokens"].astype(np.float32)
        prompt_tokens = unit_rows(prompt_tokens)
        valid = z["valid_tokens"]
        word_idx = _word_indices(valid)
        p_words = prompt_tokens[word_idx]
        cmt_stage = max(
            (
                stage
                for stage in range(3)
                if f"f{frame_positions[0]}_cmt{stage}_post" in z.files
            ),
            key=lambda stage: int(
                z[f"f{frame_positions[0]}_cmt{stage}_post"].shape[0]
            ),
        )
        cmt_spatial = int(
            z[f"f{frame_positions[0]}_cmt{cmt_stage}_post"].shape[0]
        )
        cmt_text = z[f"cmt{cmt_stage}_text"].astype(np.float32)
        cmt_words = unit_rows(cmt_text[word_idx])

        k = candidate_masks.shape[0]
        t = len(frame_positions)
        accum = {
            key: np.zeros(k, dtype=np.float32)
            for key in (
                "s_mem",
                "s_nomem",
                "s_cmt",
                "s_diff",
                "s_cmt_resp",
                "s_mean",
                "support_native",
                "support_memory",
                "support_nomem",
            )
        }
        for ti, frame in enumerate(frame_positions):
            w = weights64[:, ti, :, :].reshape(k, 4096).float()
            denom = w.sum(dim=1, keepdim=True).clamp_min(1e-8)
            mem = torch.from_numpy(
                z[f"f{frame}_memory_pix_feat"].astype(np.float32)
            ).reshape(256, 4096)
            nomem = torch.from_numpy(
                z[f"f{frame}_nomem_pix_feat"].astype(np.float32)
            ).reshape(256, 4096)
            cmt_post = torch.from_numpy(
                z[f"f{frame}_cmt{cmt_stage}_post"].astype(np.float32)
            )
            cmt_pre = torch.from_numpy(
                z[f"f{frame}_cmt{cmt_stage}_pre"].astype(np.float32)
            )
            wc = weights_cmt[:, ti, :, :].reshape(
                k, cmt_spatial
            ).float()
            denom_cmt = wc.sum(dim=1, keepdim=True).clamp_min(1e-8)
            v_mem_sum = w @ mem.T
            v_nomem_sum = w @ nomem.T
            v_cmt_sum = wc @ cmt_post
            v_cmt_pre_sum = wc @ cmt_pre
            v_mem = (v_mem_sum / denom).numpy()
            v_nomem = (v_nomem_sum / denom).numpy()
            v_cmt = (v_cmt_sum / denom_cmt).numpy()
            v_diff = ((v_mem_sum - v_nomem_sum) / denom).numpy()
            v_cmt_resp = (
                (v_cmt_sum - v_cmt_pre_sum) / denom_cmt
            ).numpy()
            accum["s_mem"] += topk_cosine(v_mem, p_words)
            accum["s_nomem"] += topk_cosine(v_nomem, p_words)
            accum["s_cmt"] += topk_cosine(v_cmt, cmt_words)
            accum["s_diff"] += topk_cosine(v_diff, p_words)
            accum["s_cmt_resp"] += topk_cosine(v_cmt_resp, cmt_words)
            mean_mem = mem.mean(dim=1, keepdim=True).T.numpy()
            mean_nomem = nomem.mean(dim=1, keepdim=True).T.numpy()
            mean_cmt = cmt_post.mean(dim=0, keepdim=True).numpy()
            accum["s_mean"] += (
                topk_cosine(mean_mem, p_words)[0]
                + topk_cosine(mean_nomem, p_words)[0]
                + topk_cosine(mean_cmt, cmt_words)[0]
            ) / 3.0
            for branch, key in (
                ("native", "support_native"),
                ("memory", "support_memory"),
                ("nomem", "support_nomem"),
            ):
                if branch == "native":
                    prob = z[f"f{frame}_native_prob96"].astype(
                        np.float32
                    )
                else:
                    prob = z[f"f{frame}_{branch}_prob96"].astype(
                        np.float32
                    )
                w96 = candidate_masks[:, ti].reshape(k, -1).astype(
                    np.float32
                )
                denom96 = w96.sum(axis=1)
                support = (w96 @ prob.reshape(-1)) / np.maximum(
                    denom96, 1e-8
                )
                support[denom96 == 0] = 0.0
                accum[key] += support
        for key in accum:
            accum[key] = accum[key] / float(t)
        accum["internal"] = (
            accum["s_mem"] + accum["s_nomem"] + accum["s_cmt"]
        ) / 3.0
    return accum


def evaluate_method(
    *,
    method: str,
    score_by_pair_role: dict,
    pair_data: dict,
    mode: str,
) -> dict:
    pos_scores, hard_neg_scores, all_neg_scores = [], [], []
    query_rows = []
    paired_top1 = 0
    swap_reverse = 0
    ties = 0
    for pair_id, role_scores in sorted(score_by_pair_role.items()):
        ids = pair_data[pair_id]["ids"]
        id_to_index = {int(oid): i for i, oid in enumerate(ids)}
        pair = pair_data[pair_id]["pair"]
        query_correct = {}
        query_top_ids = {}
        query_scores = {}
        for query_role in ("primary", "alternate"):
            if mode == "real":
                score_role_name = query_role
            elif mode == "swapped":
                score_role_name = (
                    "alternate" if query_role == "primary" else "primary"
                )
            else:
                score_role_name = mode
            scores = role_scores[score_role_name][method]
            target_iou = pair_data[pair_id][f"iou_{query_role}"]
            other_iou = pair_data[pair_id][
                f"iou_{'alternate' if query_role == 'primary' else 'primary'}"
            ]
            positive = target_iou >= 0.5
            hard_negative = (other_iou >= 0.5) & (target_iou < 0.2)
            other_negative = target_iou < 0.2
            pos_scores.extend(scores[positive].tolist())
            hard_neg_scores.extend(scores[hard_negative].tolist())
            all_neg_scores.extend(scores[other_negative].tolist())
            max_score = float(np.max(scores))
            top_indices = np.flatnonzero(scores == max_score)
            ties += int(len(top_indices) > 1)
            top_index = int(np.argmax(scores))
            top_correct = bool(target_iou[top_index] >= 0.5)
            query_correct[query_role] = top_correct
            query_top_ids[query_role] = int(ids[top_index])
            query_scores[query_role] = scores
            for ci, oid in enumerate(ids):
                query_rows.append(
                    {
                        "pair_id": pair_id,
                        "mode": mode,
                        "method": method,
                        "query_role": query_role,
                        "candidate_id": int(oid),
                        "target_iou": float(target_iou[ci]),
                        "other_iou": float(other_iou[ci]),
                        "is_positive": bool(positive[ci]),
                        "is_hard_negative": bool(hard_negative[ci]),
                        "score": float(scores[ci]),
                    }
                )
        paired_top1 += int(
            query_correct["primary"] and query_correct["alternate"]
        )
        a_idx = id_to_index[int(pair["clip"]["candidate_a_object_id"])]
        b_idx = id_to_index[int(pair["clip"]["candidate_b_object_id"])]
        s_primary = query_scores["primary"]
        s_alternate = query_scores["alternate"]
        swap_reverse += int(
            s_primary[a_idx] > s_primary[b_idx]
            and s_alternate[b_idx] > s_alternate[a_idx]
        )
    return {
        "hard_negative_auroc": auroc(
            np.asarray(pos_scores), np.asarray(hard_neg_scores)
        ),
        "all_negative_auroc": auroc(
            np.asarray(pos_scores), np.asarray(all_neg_scores)
        ),
        "positive_count": len(pos_scores),
        "hard_negative_count": len(hard_neg_scores),
        "all_negative_count": len(all_neg_scores),
        "bidirectional_top1_count": paired_top1,
        "bidirectional_top1_rate": paired_top1 / 20.0,
        "swap_reversal_count": swap_reverse,
        "swap_reversal_rate": swap_reverse / 20.0,
        "top1_tie_queries": ties,
        "rows": query_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    input_dir = args.input_dir
    output_dir = args.output_dir or input_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    if sha256(MANIFEST) != MANIFEST_SHA:
        raise RuntimeError("manifest sha mismatch")
    manifest = json.loads(MANIFEST.read_text())
    shard_paths = sorted(input_dir.glob("extract_shard*.json"))
    shard_data = [json.loads(p.read_text()) for p in shard_paths]
    pair_reports = {}
    parity = {}
    for shard in shard_data:
        pair_reports.update(shard["pairs"])
        parity.update(shard["parity"])
    if len(pair_reports) != 20 or len(parity) != 80:
        raise RuntimeError(
            ("incomplete extraction", len(pair_reports), len(parity))
        )
    parity_pass = all(bool(v["pass"]) for v in parity.values())

    pair_data = {}
    score_by_pair_role = {}
    for pair in manifest["pairs"]:
        pair_id = pair["pair_id"]
        report = pair_reports[pair_id]
        with np.load(report["candidate_npz"], allow_pickle=False) as z:
            candidate_ids = z["candidate_ids"].astype(np.int64)
            candidate_masks = z["candidate_masks"].astype(bool)
            frame_positions = z["frame_positions"].astype(int).tolist()
            gt_primary = z["gt_primary"].astype(bool)
            gt_alternate = z["gt_alternate"].astype(bool)
        co_present = (
            gt_primary.reshape(len(frame_positions), -1).any(axis=1)
            & gt_alternate.reshape(len(frame_positions), -1).any(axis=1)
        )
        if not co_present.any():
            raise RuntimeError(("no co-present", pair_id))
        iou_primary = clip_iou(candidate_masks, gt_primary, co_present)
        iou_alternate = clip_iou(candidate_masks, gt_alternate, co_present)
        pair_data[pair_id] = {
            "pair": pair,
            "ids": candidate_ids,
            "iou_primary": iou_primary,
            "iou_alternate": iou_alternate,
            "masks": candidate_masks,
            "frames": frame_positions,
        }
        weights64 = _mask_weights(candidate_masks, 64)
        # The finest CMT map is verified during extraction; smoke showed
        # 128x128 for stage 0. Compute the actual size from the first role.
        with np.load(
            Path(report["roles"]["primary"]["raw_path"]),
            allow_pickle=False,
        ) as z:
            finest = max(
                range(3),
                key=lambda s: int(
                    z[
                        f"f{frame_positions[0]}_cmt{s}_post"
                    ].shape[0]
                ),
            )
            cmt_side = int(
                math.isqrt(
                    int(
                        z[
                            f"f{frame_positions[0]}_cmt{finest}_post"
                        ].shape[0]
                    )
                )
            )
        weights_cmt = _mask_weights(candidate_masks, cmt_side)
        role_scores = {}
        for role in ("primary", "alternate", "neutral", "shuffled"):
            role_path = Path(report["roles"][role]["raw_path"])
            role_scores[role] = score_role(
                role_path,
                candidate_masks,
                weights64,
                weights_cmt,
                frame_positions,
            )
        score_by_pair_role[pair_id] = role_scores

    methods = (
        "internal",
        "s_mem",
        "s_nomem",
        "s_cmt",
        "s_diff",
        "s_cmt_resp",
        "s_mean",
        "support_native",
        "support_memory",
        "support_nomem",
    )
    evaluations = {}
    all_query_rows = []
    for mode in ("real", "swapped", "neutral", "shuffled"):
        evaluations[mode] = {}
        for method in methods:
            result = evaluate_method(
                method=method,
                score_by_pair_role=score_by_pair_role,
                pair_data=pair_data,
                mode=mode,
            )
            all_query_rows.extend(result.pop("rows"))
            evaluations[mode][method] = result

    real = evaluations["real"]["internal"]
    swapped = evaluations["swapped"]["internal"]
    neutral = evaluations["neutral"]["internal"]
    shuffled = evaluations["shuffled"]["internal"]
    support_baselines = {
        name: evaluations["real"][name] for name in (
            "support_native",
            "support_memory",
            "support_nomem",
            "s_mean",
        )
    }
    best_support_name = max(
        ("support_native", "support_memory", "support_nomem"),
        key=lambda n: support_baselines[n]["hard_negative_auroc"],
    )
    comparison_baselines = {
        best_support_name: support_baselines[best_support_name],
        "s_mean": support_baselines["s_mean"],
    }
    comparisons = {}
    for name, base in comparison_baselines.items():
        delta_auc = (
            real["hard_negative_auroc"]
            - base["hard_negative_auroc"]
        )
        delta_top1 = (
            real["bidirectional_top1_rate"]
            - base["bidirectional_top1_rate"]
        )
        comparisons[name] = {
            "delta_auroc": delta_auc,
            "delta_bidirectional_top1": delta_top1,
            "pass": bool(delta_auc >= 0.05 or delta_top1 >= 0.10),
        }
    gate = {
        "real_auroc_ge_0.80": bool(
            real["hard_negative_auroc"] >= 0.80
        ),
        "real_minus_shuffled_auroc_ge_0.10": bool(
            real["hard_negative_auroc"]
            - shuffled["hard_negative_auroc"]
            >= 0.10
        ),
        "swap_reversal_ge_0.80": bool(
            real["swap_reversal_rate"] >= 0.80
        ),
        "bidirectional_top1_ge_0.65": bool(
            real["bidirectional_top1_rate"] >= 0.65
        ),
        "real_gt_swapped": bool(
            real["hard_negative_auroc"]
            > swapped["hard_negative_auroc"]
        ),
        "real_gt_neutral": bool(
            real["hard_negative_auroc"]
            > neutral["hard_negative_auroc"]
        ),
        "baseline_comparison": comparisons,
        "parity_pass": bool(parity_pass),
    }
    gate["pass"] = bool(
        parity_pass
        and gate["real_auroc_ge_0.80"]
        and gate["real_minus_shuffled_auroc_ge_0.10"]
        and gate["swap_reversal_ge_0.80"]
        and gate["bidirectional_top1_ge_0.65"]
        and gate["real_gt_swapped"]
        and gate["real_gt_neutral"]
        and all(c["pass"] for c in comparisons.values())
    )

    report = {
        "status": (
            "PASS_H_IB1_SMALL_SAMPLE"
            if gate["pass"]
            else "FAIL_H_IB1_SMALL_SAMPLE"
        ),
        "evidence_class": (
            "B_mechanism_small_sample_no_training" if gate["pass"]
            else "B_rejects_small_sample_mechanism"
        ),
        "manifest_sha256": MANIFEST_SHA,
        "pairs": 20,
        "real_queries": 40,
        "parity": {
            "role_runs": len(parity),
            "all_pass": parity_pass,
            "max_raw_abs_diff": max(
                float(v["raw_max_abs_diff_all_frames"])
                for v in parity.values()
            ),
        },
        "gate": gate,
        "evaluations": evaluations,
        "best_final_support_baseline": best_support_name,
        "notes": [
            "No model training, threshold fitting, or candidate selection.",
            "S_internal is the pre-registered equal mean of memory, no-memory, "
            "and CMT mask-region top-3 text-token cosine scores.",
            "GT is used only for diagnostic pair construction and post-hoc "
            "identity labels; it never enters the internal score.",
        ],
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    (output_dir / "parity.json").write_text(
        json.dumps(parity, indent=2) + "\n"
    )
    with (output_dir / "perframe.jsonl").open("w") as handle:
        for row in all_query_rows:
            handle.write(json.dumps(row) + "\n")
    with (output_dir / "per_expression.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "pair_id",
                "mode",
                "method",
                "query_role",
                "candidate_id",
                "target_iou",
                "other_iou",
                "is_positive",
                "is_hard_negative",
                "score",
            ],
        )
        writer.writeheader()
        writer.writerows(all_query_rows)

    manifest_out = {
        "experiment": "samwise_native_identity_binding_small_v1",
        "manifest": str(MANIFEST),
        "manifest_sha256": MANIFEST_SHA,
        "checkpoint_sha256": sha256(CHECKPOINT),
        "samwise_py_sha256": sha256(SAMWISE),
        "cme_py_sha256": sha256(CME),
        "scorer_sha256": sha256(Path(__file__)),
        "devices": {"GPU0": "untouched", "authorized": ["GPU1", "GPU2", "GPU3"]},
        "strict_causal_k8": True,
        "training": False,
        "sealed_sets_untouched": ["valid793", "v4", "extra223", "official"],
        "gate": gate,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest_out, indent=2) + "\n"
    )
    log_parts = []
    for path in sorted(input_dir.glob("shard*.log")):
        log_parts.append(f"===== {path.name} =====\n")
        log_parts.append(path.read_text(errors="replace"))
    (output_dir / "run.log").write_text("".join(log_parts))

    def metric_line(mode: str) -> str:
        x = evaluations[mode]["internal"]
        return (
            f"| {mode} | {x['hard_negative_auroc']:.4f} | "
            f"{x['swap_reversal_rate']:.2f} | "
            f"{x['bidirectional_top1_count']}/20 "
            f"({x['bidirectional_top1_rate']:.2f}) |"
        )

    component_lines = "\n".join(
        f"| {name} | "
        f"{evaluations['real'][name]['hard_negative_auroc']:.4f} | "
        f"{evaluations['real'][name]['swap_reversal_rate']:.2f} | "
        f"{evaluations['real'][name]['bidirectional_top1_count']}/20 |"
        for name in (
            "internal", "s_mem", "s_nomem", "s_cmt",
            "s_diff", "s_cmt_resp", best_support_name, "s_mean",
        )
    )
    result_md = f"""# SAMWISE Internal Identity-Binding Small-Sample MVP

## 本轮结论

- 状态：`{report['status']}`，产出类型 B（小样本机制判别，不是收益或泛化结果）。
- 固定 20 对 / 40 条真实查询，video-disjoint，无训练、无阈值搜索。
- Hook/plain parity：`{len(parity)}/80` 个 role-run
  `{'全部通过' if parity_pass else '存在失败'}`；最大 raw 差
  `{report['parity']['max_raw_abs_diff']:.6g}`。
- `S_internal` hard-negative AUROC=`{real['hard_negative_auroc']:.4f}`，
  real−shuffled=`{real['hard_negative_auroc']-shuffled['hard_negative_auroc']:+.4f}`，
  swap reversal=`{real['swap_reversal_count']}/20`，
  bidirectional top-1=`{real['bidirectional_top1_count']}/20`。
- 当前最优经过验证的可比成绩未改变：源 P1 exact96=`61.2677108`，
  目标 `>=63.0677`，官方目标 `>=51.5`；尚差实际 +1.8 与外域确认。

## 控制与对照

| Mode | Hard-neg AUROC | Swap reversal | Bidirectional top1 |
|---|---:|---:|---:|
{metric_line('real')}
{metric_line('swapped')}
{metric_line('neutral')}
{metric_line('shuffled')}

## 分量与匹配基线（real）

| Method | Hard-neg AUROC | Swap reversal | Bidirectional top1 |
|---|---:|---:|---:|
{component_lines}

## 判定

预注册门禁：`{'PASS' if gate['pass'] else 'FAIL'}`。
{json.dumps(gate, ensure_ascii=False, indent=2)}

本轮只检验当前内部表示是否具备候选级文本身份信号；即使通过也不等于
已经得到 +1.8 J&F。未通过则关闭该 score 实现，不搜权重或阈值。
原始 feature NPZ 保存在服务器 `raw/`，逐候选结果在 `perframe.jsonl`，
parity 明细在 `parity.json`。
"""
    (output_dir / "RESULT.md").write_text(result_md)
    print(
        json.dumps(
            {
                "status": report["status"],
                "gate": gate,
                "real_internal": real,
                "controls": {
                    mode: evaluations[mode]["internal"]
                    for mode in ("swapped", "neutral", "shuffled")
                },
                "components": {
                    method: evaluations["real"][method]
                    for method in (
                        "s_mem", "s_nomem", "s_cmt", "s_diff",
                        "s_cmt_resp", best_support_name, "s_mean",
                    )
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
