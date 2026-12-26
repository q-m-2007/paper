#!/usr/bin/env python3
"""Read-only diagnosis of why the frozen P2-B branch fails cross-domain."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audit_p2_protocol_v1 import (
    B_THRESHOLD,
    CROSS_ROOT,
    GATE_A,
    GATE_B,
    MEG_ROOT,
    MODEL_B,
    P2_REPORT_ROOT,
    feature_group,
    hgb_model,
    predict_b_model,
    predict_gate,
    safe_auc,
)


DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
REPORT_ROOT = DOC_ROOT / "reports/P2_GENERALIZATION_V4"
ACTION_CACHE = REPORT_ROOT / "out/action_records.npz"
SOURCE_EXACT = REPORT_ROOT / "out/train529_exact_stable.npz"
SOURCE_DELTAS = (
    P2_REPORT_ROOT
    / "supported_always_policy_v1/train_frame_deltas.npz"
)
SOURCE_TASKS = (
    P2_REPORT_ROOT
    / "k8_always_train529_v1/tasks/"
    "cache249_plus_extra200_plus_v3/tasks.json"
)
OUT = REPORT_ROOT / "out/b_failure_diagnosis.json"
SEED = 20261226
DOMAINS = ("train529", "fresh70", "davis", "ytvos")


def load_action_records() -> dict[str, dict]:
    z = np.load(ACTION_CACHE, allow_pickle=True)
    output = {}
    for domain in DOMAINS:
        prefix = f"{domain}__"
        output[domain] = {
            key[len(prefix) :]: z[key]
            for key in z.files
            if key.startswith(prefix)
        }
    return output


def video_fold(video: str) -> int:
    digest = hashlib.sha256(
        f"samwise-p2-counterfactual-v1|{video}".encode()
    ).hexdigest()
    return int(digest[:8], 16) % 5


def source_b_pool() -> dict:
    exact = np.load(SOURCE_EXACT, allow_pickle=True)
    deltas = np.load(SOURCE_DELTAS, allow_pickle=True)
    tasks = json.loads(SOURCE_TASKS.read_text())
    if not (
        np.array_equal(exact["task_id"], deltas["task_id"])
        and np.array_equal(exact["frame_pos"], deltas["frame_pos"])
    ):
        raise ValueError("source exact/delta alignment mismatch")

    x = exact["x_semantic_stable"].astype(np.float32)
    b_mask = deltas["always_nonempty"].astype(bool) & (
        deltas["p1_nonempty"].astype(bool)
    )
    selected = deltas["b_selected"].astype(bool)
    if np.any(selected & ~b_mask):
        raise ValueError("selected B outside B candidate mask")
    gain = exact["gain_union"].astype(np.float32)
    task = exact["task_id"].astype(np.int64)
    pos = exact["frame_pos"].astype(np.int64)
    video_by_task = [str(t["video"]) for t in tasks]
    fold = np.asarray(
        [video_fold(video_by_task[int(t)]) for t in task],
        dtype=np.int8,
    )

    b_model = joblib.load(MODEL_B)
    score = np.zeros(len(x), dtype=np.float32)
    for f, models in enumerate(b_model["c15"]["p_models"]):
        mask = fold == f
        score[mask] = models.predict_proba(x[mask])[:, 1]

    rng = np.random.default_rng(SEED)
    negatives = np.flatnonzero(b_mask & ~selected)
    if len(negatives) > 2000:
        negatives = np.sort(
            rng.choice(negatives, size=2000, replace=False)
        )
    pool_rows = np.concatenate(
        [np.flatnonzero(selected), negatives]
    )
    return {
        "rows": pool_rows,
        "x": x[pool_rows],
        "gain": gain[pool_rows],
        "task": task[pool_rows],
        "frame_pos": pos[pool_rows],
        "video": np.asarray(
            [video_by_task[int(t)] for t in task[pool_rows]]
        ),
        "selected": selected[pool_rows],
        "head_score": score[pool_rows],
        "task_frames": np.bincount(
            task, minlength=len(tasks)
        ).astype(np.float32),
        "candidate_count": int(b_mask.sum()),
        "selected_count": int(selected.sum()),
        "all_scores": score[b_mask],
    }


def domain_b_pool(domain: str, record: dict, b_model, gate_b) -> dict:
    mask = record["category"] == 1
    rows = np.flatnonzero(mask)
    x_b = record["x_b"][rows]
    x_gate = record["x_gate"][rows]
    head = predict_b_model(b_model, x_b)
    gate = predict_gate(gate_b, x_gate)
    selected = record["selected_orig"].astype(bool)[rows]
    return {
        "rows": rows,
        "x": x_b,
        "x_gate": x_gate,
        "gain": record["gain"].astype(np.float32)[rows],
        "task": record["task"].astype(np.int64)[rows],
        "frame_pos": record["frame_pos"].astype(np.int64)[rows],
        "video": record["video"].astype(str)[rows],
        "selected": selected,
        "head_score": head,
        "gate_score": gate,
        "task_frames": record["task_frames"].astype(np.float32),
        "all_scores": None,
    }


def component_summary(pool: dict, gate_threshold: float) -> dict:
    sel = pool["selected"]
    gain = pool["gain"]
    head = pool["head_score"]
    gate = pool.get("gate_score")
    n = int(sel.sum())
    selected_gain = gain[sel]
    selected_head = head[sel]
    contrib = (
        selected_gain.astype(np.float64)
        / pool["task_frames"][pool["task"][sel]]
    )
    positive = contrib[contrib > 0]
    negative = contrib[contrib < 0]
    worst1 = (
        float(np.sort(negative)[: max(1, int(0.01 * len(negative)))].sum()
        / max(1e-12, float(np.abs(negative).sum())))
        if len(negative)
        else 0.0
    )
    worst5 = (
        float(np.sort(negative)[: max(1, int(0.05 * len(negative)))].sum()
        / max(1e-12, float(np.abs(negative).sum())))
        if len(negative)
        else 0.0
    )
    out = {
        "candidate_count": int(pool.get("candidate_count", len(pool["gain"]))),
        "head_selected": n,
        "selected_fraction": (
            float(n / max(1, pool["candidate_count"]))
        ),
        "gain_mean": float(selected_gain.mean()),
        "gain_median": float(np.median(selected_gain)),
        "gain_p10": float(np.quantile(selected_gain, 0.1)),
        "gain_p90": float(np.quantile(selected_gain, 0.9)),
        "positive_rate": float((selected_gain > 0).mean()),
        "harm5_rate": float((selected_gain <= -5).mean()),
        "harm10_rate": float((selected_gain <= -10).mean()),
        "head_score_p10": float(np.quantile(selected_head, 0.1)),
        "head_score_p50": float(np.quantile(selected_head, 0.5)),
        "head_score_p90": float(np.quantile(selected_head, 0.9)),
        "head_auroc_selected": safe_auc(
            (selected_gain > 0).astype(np.int8), selected_head
        ),
        "head_auroc_measured_pool": safe_auc(
            (gain > 0).astype(np.int8), head
        ),
        "positive_contribution": float(positive.sum()),
        "negative_contribution": float(negative.sum()),
        "net_contribution": float(contrib.sum()),
        "worst1pct_negative_share": worst1,
        "worst5pct_negative_share": worst5,
    }
    if pool.get("all_scores") is not None:
        all_scores = pool["all_scores"]
        out.update(
            {
                "all_candidate_head_p10": float(
                    np.quantile(all_scores, 0.1)
                ),
                "all_candidate_head_p50": float(
                    np.quantile(all_scores, 0.5)
                ),
                "all_candidate_head_p90": float(
                    np.quantile(all_scores, 0.9)
                ),
            }
        )
    else:
        out.update(
            {
                "all_candidate_head_p10": float(
                    np.quantile(head, 0.1)
                ),
                "all_candidate_head_p50": float(
                    np.quantile(head, 0.5)
                ),
                "all_candidate_head_p90": float(
                    np.quantile(head, 0.9)
                ),
            }
        )
    if gate is not None:
        gate_sel = gate[sel]
        keep = gate_sel >= gate_threshold
        out.update(
            {
                "gate_threshold": gate_threshold,
                "gate_keep_rate": float(keep.mean()),
                "gate_score_p10": float(np.quantile(gate_sel, 0.1)),
                "gate_score_p50": float(np.quantile(gate_sel, 0.5)),
                "gate_score_p90": float(np.quantile(gate_sel, 0.9)),
                "gate_auroc_selected": safe_auc(
                    (selected_gain > 0).astype(np.int8), gate_sel
                ),
                "gate_kept_gain_mean": float(
                    selected_gain[keep].mean()
                ),
                "gate_rejected_gain_mean": (
                    float(selected_gain[~keep].mean())
                    if (~keep).any()
                    else None
                ),
            }
        )
    return out


def calibration_table(pool: dict, feature_names: list[str]) -> dict:
    score = pool["head_score"]
    gain = pool["gain"]
    selected = pool["selected"]
    edges = [0.0, B_THRESHOLD, 0.55, 0.65, 0.75, 1.01]
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (score >= lo) & (score < hi)
        rows.append(
            {
                "range": [lo, hi],
                "n": int(mask.sum()),
                "selected_rate": (
                    float(selected[mask].mean()) if mask.any() else None
                ),
                "positive_rate": (
                    float((gain[mask] > 0).mean())
                    if mask.any()
                    else None
                ),
                "gain_mean": (
                    float(gain[mask].mean()) if mask.any() else None
                ),
            }
        )
    return rows


def selected_feature_stats(pool: dict, names: list[str]) -> dict:
    sel = pool["selected"]
    x = pool["x"][sel]
    gain = pool["gain"][sel]
    family_cols = defaultdict(list)
    for i, name in enumerate(names):
        family_cols[feature_group(name)].append(i)
    y = (gain > 0).astype(np.int8)
    aucs = {}
    means = {}
    for i, name in enumerate(names):
        aucs[name] = safe_auc(y, x[:, i])
        means[name] = [float(np.mean(x[:, i])), float(np.std(x[:, i]))]
    family = {}
    for group, cols in sorted(family_cols.items()):
        vals = [
            abs(aucs[names[i]] - 0.5)
            for i in cols
            if aucs[names[i]] is not None
        ]
        family[group] = {
            "features": len(cols),
            "best_outcome_auc": (
                float(0.5 + max(vals)) if vals else None
            ),
        }
    return {
        "aucs": aucs,
        "means": means,
        "families": family,
    }


def logistic_family_probe(
    source: dict,
    target: dict,
    names: list[str],
) -> dict:
    source_mask = source["selected"]
    x_s = source["x"][source_mask]
    y_s = (source["gain"][source_mask] > 0).astype(np.int8)
    groups_s = source["video"][source_mask]
    target_mask = target["selected"]
    x_t = target["x"][target_mask]
    y_t = (target["gain"][target_mask] > 0).astype(np.int8)

    cols_by_group = defaultdict(list)
    for i, name in enumerate(names):
        cols_by_group[feature_group(name)].append(i)
    output = {}
    for group, cols in sorted(cols_by_group.items()):
        oof = np.zeros(len(y_s), dtype=np.float32)
        target_score = np.zeros(len(y_t), dtype=np.float32)
        for fold, (fit, val) in enumerate(
            GroupKFold(n_splits=5).split(x_s, y_s, groups_s)
        ):
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=0.2,
                    max_iter=2000,
                    class_weight="balanced",
                    solver="lbfgs",
                ),
            )
            model.fit(x_s[fit][:, cols], y_s[fit])
            oof[val] = model.predict_proba(x_s[val][:, cols])[:, 1]
            target_score += model.predict_proba(x_t[:, cols])[:, 1] / 5.0
        output[group] = {
            "source_oof_auroc": safe_auc(y_s, oof),
            "target_selected_auroc": safe_auc(y_t, target_score),
        }
    return output


def feature_drift(
    source_stats: dict,
    target_stats: dict,
    target_name: str,
) -> dict:
    smds = {}
    for name, (sm, ss) in source_stats["means"].items():
        tm, _ = target_stats["means"][name]
        smds[name] = abs(tm - sm) / max(ss, 1e-6)
    top = sorted(smds.items(), key=lambda kv: kv[1], reverse=True)[:20]
    source_auc = source_stats["aucs"]
    target_auc = target_stats["aucs"]
    flips = []
    for name in source_auc:
        sa = source_auc[name]
        ta = target_auc[name]
        if sa is None or ta is None:
            continue
        if abs(sa - 0.5) >= 0.05 and abs(ta - 0.5) >= 0.05 and (
            (sa - 0.5) * (ta - 0.5) < 0
        ):
            flips.append(
                {
                    "feature": name,
                    "source_auc": sa,
                    "target_auc": ta,
                    "abs_smd": smds[name],
                }
            )
    flips.sort(
        key=lambda row: max(
            abs(row["source_auc"] - 0.5),
            abs(row["target_auc"] - 0.5),
        ),
        reverse=True,
    )
    source_strong = sorted(
        [
            (name, auc)
            for name, auc in source_auc.items()
            if auc is not None
        ],
        key=lambda kv: abs(kv[1] - 0.5),
        reverse=True,
    )[:20]
    return {
        "top_abs_smd": [
            {"feature": name, "abs_smd": value}
            for name, value in top
        ],
        "source_strongest_features": [
            {
                "feature": name,
                "source_auc": auc,
                "target_auc": target_auc[name],
                "abs_smd": smds[name],
            }
            for name, auc in source_strong
        ],
        "sign_flip_count": len(flips),
        "top_sign_flips": flips[:20],
    }


def bucket_breakdown(
    pool: dict,
    feature_names: list[str],
    cutpoints: dict[str, list[float]],
) -> list[dict]:
    sel = pool["selected"]
    x = pool["x"][sel]
    gain = pool["gain"][sel]
    index = {name: i for i, name in enumerate(feature_names)}
    rows = []
    for feature, edges in cutpoints.items():
        values = x[:, index[feature]]
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (values >= lo) & (values < hi)
            rows.append(
                {
                    "feature": feature,
                    "range": [lo, hi],
                    "n": int(mask.sum()),
                    "positive_rate": (
                        float((gain[mask] > 0).mean())
                        if mask.any()
                        else None
                    ),
                    "harm5_rate": (
                        float((gain[mask] <= -5).mean())
                        if mask.any()
                        else None
                    ),
                    "gain_mean": (
                        float(gain[mask].mean()) if mask.any() else None
                    ),
                }
            )
    return rows


def main() -> None:
    actions = load_action_records()
    gate_a = joblib.load(GATE_A)
    gate_b = joblib.load(GATE_B)
    b_model = joblib.load(MODEL_B)
    gate_names = [str(x) for x in gate_a["common_features"]]
    probe = np.load(
        DOC_ROOT
        / "reports/mevis_generalization_v1/work70x1/"
        "main/p2/feature_views_b/feature_views.npz",
        allow_pickle=True,
    )
    b_names = [
        str(x) for x in probe["feature_names_semantic_stable"]
    ]

    source_pool = source_b_pool()
    source_action = actions["train529"]
    source_b_mask = (
        (source_action["category"] == 1)
        & source_action["selected_orig"].astype(bool)
    )
    x_gate_s = source_action["x_gate"][source_b_mask]
    y_gate_s = source_action["gain"][source_b_mask]
    video_gate_s = source_action["video"][source_b_mask]
    gate_oof = np.zeros(len(y_gate_s), dtype=np.float32)
    for fold, (fit, val) in enumerate(
        GroupKFold(n_splits=5).split(
            x_gate_s, y_gate_s, video_gate_s
        )
    ):
        model = hgb_model(2100 + fold)
        model.fit(x_gate_s[fit], y_gate_s[fit])
        gate_oof[val] = model.predict(x_gate_s[val])
    gate_lookup = {
        (int(t), int(p)): float(score)
        for t, p, score in zip(
            source_action["task"][source_b_mask],
            source_action["frame_pos"][source_b_mask],
            gate_oof,
        )
    }
    gate_x_lookup = {
        (int(t), int(p)): row
        for t, p, row in zip(
            source_action["task"][source_b_mask],
            source_action["frame_pos"][source_b_mask],
            x_gate_s,
        )
    }
    source_pool["x_gate"] = np.full(
        (len(source_pool["gain"]), len(gate_names)),
        np.nan,
        dtype=np.float32,
    )
    source_pool["x_gate"][source_pool["selected"]] = np.stack(
        [
            gate_x_lookup[(int(t), int(p))]
            for t, p in zip(
                source_pool["task"][source_pool["selected"]],
                source_pool["frame_pos"][source_pool["selected"]],
            )
        ]
    ).astype(np.float32)
    source_pool["gate_score"] = np.full(
        len(source_pool["gain"]), np.nan, dtype=np.float32
    )
    source_pool["gate_score"][source_pool["selected"]] = np.asarray(
        [
            gate_lookup[(int(t), int(p))]
            for t, p in zip(
                source_pool["task"][source_pool["selected"]],
                source_pool["frame_pos"][source_pool["selected"]],
            )
        ],
        dtype=np.float32,
    )
    pools = {
        "train529": source_pool,
        "fresh70": domain_b_pool(
            "fresh70", actions["fresh70"], b_model, gate_b
        ),
        "davis": domain_b_pool(
            "davis", actions["davis"], b_model, gate_b
        ),
        "ytvos": domain_b_pool(
            "ytvos", actions["ytvos"], b_model, gate_b
        ),
    }
    feature_paths = {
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
    for domain, path in feature_paths.items():
        fv = np.load(path, allow_pickle=True)
        p2 = np.load(path.parent.parent / "p2_actions.npz", allow_pickle=True)
        b_mask = fv["p1_nonempty"].astype(bool) & fv[
            "always_nonempty"
        ].astype(bool)
        pools[domain]["candidate_count"] = int(b_mask.sum())
        pools[domain]["all_scores"] = p2["p2_b_score"].astype(
            np.float32
        )[b_mask]

    gate_threshold = float(gate_b["threshold"])
    summaries = {
        domain: component_summary(pool, gate_threshold)
        for domain, pool in pools.items()
    }
    calibration = {
        domain: calibration_table(pool, gate_names)
        for domain, pool in pools.items()
    }

    selected_action_records = {}
    for domain in DOMAINS:
        rec = actions[domain]
        m = (rec["category"] == 1) & rec["selected_orig"].astype(bool)
        selected_action_records[domain] = {
            "x": rec["x_b"][m],
            "gain": rec["gain"][m],
            "video": rec["video"][m],
        }
    source_selected = selected_action_records["train529"]
    source_selected["selected"] = np.ones(
        len(source_selected["gain"]), dtype=bool
    )
    # Source head score must be OOF, not in-sample ensemble mean.
    src_sel = source_pool["selected"]
    source_selected["head_oof"] = source_pool["head_score"][src_sel]

    stats = {}
    for domain in DOMAINS:
        rec = selected_action_records[domain]
        stats[domain] = selected_feature_stats(
            {
                "x": rec["x"],
                "gain": rec["gain"],
                "selected": np.ones(len(rec["gain"]), dtype=bool),
            },
            b_names,
        )

    drift = {
        target: feature_drift(stats["train529"], stats[target], target)
        for target in ("fresh70", "davis", "ytvos")
    }

    family_probes = {}
    for target in ("fresh70", "davis", "ytvos"):
        rec = selected_action_records[target]
        family_probes[target] = logistic_family_probe(
            source_selected,
            {
                "x": rec["x"],
                "gain": rec["gain"],
                "video": rec["video"],
                "selected": np.ones(len(rec["gain"]), dtype=bool),
            },
            b_names,
        )

    cutpoints = {
        "correct_prob": [0.0, 0.5, 0.65, 0.8, 1.01],
        "iou": [0.0, 0.2, 0.5, 0.8, 1.01],
        "quality_diff": [-1e9, 0.0, 1e9],
        "union_over_p1": [0.0, 1.2, 1.5, 2.0, 1e9],
    }
    buckets = {
        domain: bucket_breakdown(pool, b_names, cutpoints)
        for domain, pool in pools.items()
    }

    # Action contribution by source-defined quality/IoU buckets.
    report = {
        "version": "p2-b-failure-diagnosis-v1",
        "head_threshold": B_THRESHOLD,
        "gate_threshold": gate_threshold,
        "summaries": summaries,
        "calibration": calibration,
        "feature_drift": drift,
        "family_logistic_probe": family_probes,
        "failure_buckets": buckets,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(
        {
            "summaries": summaries,
            "calibration_davis": calibration["davis"],
            "calibration_ytvos": calibration["ytvos"],
            "family_logistic_probe": family_probes,
            "drift_ytvos": drift["ytvos"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
