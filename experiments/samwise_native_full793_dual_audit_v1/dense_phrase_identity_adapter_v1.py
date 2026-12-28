#!/usr/bin/env python3
"""Train a small causal phrase-to-instance scorer over dense SAMWISE patches."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


PROMPT_KEYS = ("cls", "full")
VISUAL_KEYS = ("pool", "dense")
MODEL_NAMES = [
    "zero_shot_full",
    "pool_cls",
    "pool_full",
    "dense_cls",
    "dense_full",
]


def _packed_masks(packed: np.ndarray) -> np.ndarray:
    bits = np.unpackbits(packed, axis=1)[:, : 96 * 96]
    return bits.reshape(len(packed), 96, 96).astype(bool)


def load_perframe(audit_root: Path) -> dict[str, list[dict]]:
    by_key: dict[str, list[dict]] = defaultdict(list)
    paths = sorted(audit_root.glob("shard*_perframe.jsonl"))
    if not paths:
        raise RuntimeError(("no perframe jsonl", str(audit_root)))
    for path in paths:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = f"{row['video']}__{row['exp_id']}"
            by_key[key].append(row)
    for key, rows in by_key.items():
        rows.sort(key=lambda row: int(row["frame"]))
        if [int(row["frame"]) for row in rows] != list(range(len(rows))):
            raise RuntimeError(("non-contiguous frames", key))
    return dict(by_key)


def _row_label(row: dict) -> tuple[bool, int]:
    conflict = float(row["m_l_mask_iou96"]) < 0.5
    if not conflict:
        return False, -1
    m_ok = float(row["m_J"]) >= 50.0
    l_ok = float(row["l_J"]) >= 50.0
    if m_ok and not l_ok:
        return True, 0
    if l_ok and not m_ok:
        return True, 1
    return True, -1


def load_split(dense_root: Path, audit_root: Path) -> dict:
    rows_by_key = load_perframe(audit_root)
    expressions = {}
    max_prompt_len = 0
    for path in sorted((dense_root / "expressions").glob("*.npz")):
        key = path.stem
        if key not in rows_by_key:
            raise RuntimeError(("dense key without perframe rows", str(path)))
        rows = rows_by_key[key]
        with np.load(path) as data, np.load(
            audit_root / "expressions" / path.name
        ) as masks:
            frame_ids = data["frame_ids"]
            if not np.array_equal(frame_ids, np.arange(len(rows))):
                raise RuntimeError(("frame id mismatch", key))
            m_patches = data["m_patches"].astype(np.float16)
            l_patches = data["l_patches"].astype(np.float16)
            prompt_all = data["prompt_tokens"].astype(np.float16)
            valid_all = data["valid_tokens"].astype(bool)
            m96 = _packed_masks(masks["m96_packed"])
            l96 = _packed_masks(masks["l96_packed"])
            native96 = _packed_masks(masks["native96_packed"])

        clips = []
        for clip_id in sorted(set(int(x) // 8 for x in frame_ids)):
            local = np.asarray(
                [
                    i
                    for i, row in enumerate(rows)
                    if int(row["frame"]) // 8 == clip_id
                ],
                dtype=np.int64,
            )
            conflict = np.asarray(
                [_row_label(rows[i])[0] for i in local], dtype=bool
            )
            labels = np.asarray(
                [_row_label(rows[i])[1] for i in local], dtype=np.int64
            )
            local_conflict = np.where(conflict)[0]
            if len(local) == 0:
                continue
            first_prompt = prompt_all[local[0]]
            first_valid = valid_all[local[0]]
            for i in local[1:]:
                if not np.array_equal(prompt_all[i], first_prompt):
                    raise RuntimeError(("prompt changed within clip", key, clip_id))
                if not np.array_equal(valid_all[i], first_valid):
                    raise RuntimeError(("valid changed within clip", key, clip_id))
            max_prompt_len = max(max_prompt_len, first_prompt.shape[0])
            clips.append(
                {
                    "clip_id": int(clip_id),
                    "local": local,
                    "conflict": conflict,
                    "labels": labels,
                    "conflict_local": local_conflict,
                    "m_patches": m_patches[local],
                    "l_patches": l_patches[local],
                    "prompt": first_prompt.astype(np.float32),
                    "prompt_valid": first_valid,
                }
            )
        expressions[key] = {
            "key": key,
            "video": str(rows[0]["video"]),
            "exp_id": str(rows[0]["exp_id"]),
            "rows": rows,
            "clips": clips,
            "m96": m96,
            "l96": l96,
            "native96": native96,
        }
    missing_rows = sorted(set(rows_by_key) - set(expressions))
    if missing_rows:
        raise RuntimeError(("missing dense expressions", missing_rows))
    return {"expressions": expressions, "max_prompt_len": max_prompt_len}


def _pad_prompt(
    prompt: np.ndarray,
    valid: np.ndarray,
    max_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    length = min(int(prompt.shape[0]), max_len)
    tokens = torch.zeros((max_len, 256), dtype=torch.float32)
    mask = torch.zeros((max_len,), dtype=torch.bool)
    tokens[:length] = torch.from_numpy(prompt[:length].astype(np.float32))
    mask[:length] = torch.from_numpy(valid[:length].astype(bool))
    return tokens, mask


def _donor_mapping(
    expressions: dict,
    allowed_videos: set[str] | None = None,
) -> dict[str, str]:
    keys = sorted(
        key
        for key, expr in expressions.items()
        if allowed_videos is None or expr["video"] in allowed_videos
    )
    videos = [expressions[key]["video"] for key in keys]
    donors = {}
    for index, key in enumerate(keys):
        donor = None
        for step in range(1, len(keys)):
            candidate = keys[(index + step) % len(keys)]
            if videos[(index + step) % len(keys)] != videos[index]:
                donor = candidate
                break
        donors[key] = donor or keys[(index + 1) % len(keys)]
    return donors


def _clip_prompt(
    expressions: dict,
    key: str,
    clip_id: int,
    max_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    clips = expressions[key]["clips"]
    clip = next((c for c in clips if c["clip_id"] == clip_id), clips[0])
    return _pad_prompt(clip["prompt"], clip["prompt_valid"], max_len)


class PhraseInstanceScorer(nn.Module):
    def __init__(
        self,
        dim: int = 32,
        project: bool = True,
        token_gate: bool = True,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.project = project
        self.dim = dim if project else 256
        self.token_gate = token_gate and project
        if project:
            self.patch_proj = nn.Linear(256, dim, bias=False)
            self.prompt_proj = nn.Linear(256, dim, bias=False)
            self.drop = nn.Dropout(dropout)
            self.gate = nn.Linear(dim, 1, bias=False)
        else:
            self.patch_proj = nn.Identity()
            self.prompt_proj = nn.Identity()
            self.drop = nn.Identity()
            self.gate = None

    def forward(
        self,
        patches: torch.Tensor,
        prompt: torch.Tensor,
        prompt_valid: torch.Tensor,
    ) -> torch.Tensor:
        if patches.ndim != 3 or prompt.ndim != 3:
            raise RuntimeError(("scorer shape", patches.shape, prompt.shape))
        patch_valid = patches.abs().sum(dim=-1) > 1e-7
        has_patch = patch_valid.any(dim=1)
        k = self.drop(self.patch_proj(patches))
        q = self.drop(self.prompt_proj(prompt))
        k = F.normalize(k, dim=-1, eps=1e-6)
        q = F.normalize(q, dim=-1, eps=1e-6)
        sim = torch.einsum(
            "bld,bpd->blp", q, k
        ) / math.sqrt(float(self.dim))
        sim = sim.masked_fill(
            ~patch_valid[:, None, :], -1e4
        )
        max_sim = sim.max(dim=-1).values
        attn = torch.softmax(sim, dim=-1)
        context = attn @ k
        context = F.normalize(context, dim=-1, eps=1e-6)
        aligned = (q * context).sum(dim=-1)
        token_score = 0.5 * (aligned + max_sim)
        if self.token_gate:
            gate_logits = self.gate(q).squeeze(-1)
            gate_logits = gate_logits.masked_fill(~prompt_valid, -1e4)
            weights = torch.softmax(gate_logits, dim=-1)
            weights = weights * prompt_valid.float()
            denom = weights.sum(dim=-1).clamp_min(1e-6)
            score = (weights * token_score).sum(dim=-1) / denom
        else:
            weights = prompt_valid.float()
            denom = weights.sum(dim=-1).clamp_min(1.0)
            score = (token_score * weights).sum(dim=-1) / denom
        return score * has_patch.float()


def _visual_variant(
    dense: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    if mode == "dense":
        return dense
    valid = dense.abs().sum(dim=-1) > 1e-7
    denom = valid.sum(dim=1, keepdim=True).clamp_min(1)
    pooled = (dense * valid[:, :, None].float()).sum(dim=1) / denom.float()
    return pooled[:, None, :]


def _prompt_variant(
    prompt: torch.Tensor,
    valid: torch.Tensor,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if mode == "full":
        return prompt, valid
    return prompt[:, :1], valid[:, :1]


def _score_variant(
    model: PhraseInstanceScorer,
    m_patches: torch.Tensor,
    l_patches: torch.Tensor,
    prompt: torch.Tensor,
    valid: torch.Tensor,
    visual_mode: str,
    prompt_mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    visual_m = _visual_variant(m_patches, visual_mode)
    visual_l = _visual_variant(l_patches, visual_mode)
    prompt_v, valid_v = _prompt_variant(prompt, valid, prompt_mode)
    return (
        model(visual_m, prompt_v, valid_v),
        model(visual_l, prompt_v, valid_v),
    )


def _build_split_flat(
    split: dict,
    *,
    subset_keys: list[str] | None = None,
    max_len: int,
    donor_prompts: bool = False,
) -> dict:
    expressions = split["expressions"]
    keys = sorted(subset_keys or expressions.keys())
    donors = _donor_mapping(expressions)
    m_list, l_list, p_list, v_list = [], [], [], []
    clip_records = []
    labels = []
    clip_ids = []
    clip_label_list = []
    clip_video = []
    clip_to_global = {}
    offset = 0
    for key in keys:
        expr = expressions[key]
        donor_key = donors[key]
        for clip in expr["clips"]:
            local = clip["conflict_local"]
            if len(local) == 0:
                continue
            m_list.append(clip["m_patches"][local].astype(np.float32))
            l_list.append(clip["l_patches"][local].astype(np.float32))
            if donor_prompts:
                prompt, valid = _clip_prompt(
                    expressions, donor_key, clip["clip_id"], max_len
                )
            else:
                prompt, valid = _pad_prompt(
                    clip["prompt"], clip["prompt_valid"], max_len
                )
            n = len(local)
            p_list.append(prompt[None].expand(n, -1, -1).clone())
            v_list.append(valid[None].expand(n, -1).clone())
            frame_labels = clip["labels"][local]
            labels.append(frame_labels)
            global_clip = len(clip_records)
            clip_to_global[(key, clip["clip_id"])] = global_clip
            clip_records.append(
                {
                    "key": key,
                    "clip_id": int(clip["clip_id"]),
                    "start": offset,
                    "end": offset + n,
                    "local": local,
                    "labels": frame_labels,
                }
            )
            labeled = frame_labels[frame_labels >= 0]
            if len(labeled):
                nm = int((labeled == 0).sum())
                nl = int((labeled == 1).sum())
                clip_y = 0 if nm > nl else 1 if nl > nm else -1
            else:
                clip_y = -1
            clip_label_list.append(clip_y)
            clip_ids.extend([global_clip] * n)
            clip_video.append(expr["video"])
            offset += n
    if not m_list:
        raise RuntimeError("empty flat split")
    return {
        "keys": keys,
        "m_patches": torch.from_numpy(np.concatenate(m_list, axis=0)),
        "l_patches": torch.from_numpy(np.concatenate(l_list, axis=0)),
        "prompt": torch.from_numpy(np.concatenate(p_list, axis=0)),
        "prompt_valid": torch.from_numpy(np.concatenate(v_list, axis=0)),
        "labels": torch.from_numpy(np.concatenate(labels, axis=0)),
        "frame_clip": torch.tensor(clip_ids, dtype=torch.long),
        "clip_labels": torch.tensor(clip_label_list, dtype=torch.long),
        "clips": clip_records,
        "clip_to_global": clip_to_global,
        "clip_videos": clip_video,
    }


def _fold_clip_frame_weights(
    flat: dict,
    videos: set[str],
    max_len: int,
    expressions: dict,
    donors: dict[str, str],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    video_mask = np.asarray(
        [
            expressions[clip["key"]]["video"] in videos
            for clip in flat["clips"]
            for _ in range(clip["end"] - clip["start"])
        ],
        dtype=bool,
    )
    label_mask = flat["labels"].numpy() >= 0
    selected = torch.from_numpy(video_mask & label_mask)
    clip_weights = []
    clip_inverse = []
    donor_tokens = []
    donor_valid = []
    for clip in flat["clips"]:
        n = clip["end"] - clip["start"]
        if expressions[clip["key"]]["video"] in videos:
            labeled = int((clip["labels"] >= 0).sum())
            weight = 1.0 / max(labeled, 1)
            clip_inverse.extend([weight] * n)
        else:
            clip_inverse.extend([0.0] * n)
        if expressions[clip["key"]]["video"] in videos:
            donor_key = donors[clip["key"]]
            donor_prompt, donor_mask = _clip_prompt(
                expressions, donor_key, clip["clip_id"], max_len
            )
        else:
            donor_prompt = torch.zeros((max_len, 256), dtype=torch.float32)
            donor_mask = torch.zeros((max_len,), dtype=torch.bool)
        donor_tokens.append(donor_prompt[None].expand(n, -1, -1).clone())
        donor_valid.append(donor_mask[None].expand(n, -1).clone())
    return (
        selected,
        torch.tensor(clip_inverse, dtype=torch.float32),
        torch.cat(donor_tokens, dim=0),
        torch.cat(donor_valid, dim=0),
    )


def fit_model(
    flat: dict,
    selected: torch.Tensor,
    frame_reliability: torch.Tensor,
    donor_prompt: torch.Tensor,
    donor_valid: torch.Tensor,
    *,
    visual_mode: str,
    prompt_mode: str,
    seed: int,
    device: torch.device,
    epochs: int = 70,
) -> PhraseInstanceScorer:
    torch.manual_seed(seed)
    model = PhraseInstanceScorer(
        dim=32, project=True, token_gate=True, dropout=0.15
    ).to(device)
    if not bool(selected.any()):
        raise RuntimeError("no labeled selected frames")
    m = flat["m_patches"][selected].to(device)
    l = flat["l_patches"][selected].to(device)
    p = flat["prompt"][selected].to(device)
    valid = flat["prompt_valid"][selected].to(device)
    shuf_p = donor_prompt[selected].to(device)
    shuf_valid = donor_valid[selected].to(device)
    labels = flat["labels"][selected].to(device)
    reliability = frame_reliability[selected].to(device)
    if bool((labels < 0).any()):
        raise RuntimeError("unlabeled frame in fit set")
    nm = max(int((labels == 0).sum()), 1)
    nl = max(int((labels == 1).sum()), 1)
    pos_weight = torch.tensor(float(nm) / float(nl), device=device)
    reliability = reliability / reliability.mean().clamp_min(1e-6)
    clip_local = flat["frame_clip"][selected].to(device)
    _, clip_inverse = torch.unique(
        clip_local, return_inverse=True
    )
    num_clips = int(clip_inverse.max().item()) + 1
    clip_y = torch.full((num_clips,), -1, dtype=torch.long, device=device)
    clip_counts = torch.zeros(num_clips, device=device)
    clip_sums = torch.zeros(num_clips, device=device)
    for i in range(num_clips):
        entries = torch.where(clip_inverse == i)[0]
        yy = labels[entries]
        nm_i = int((yy == 0).sum())
        nl_i = int((yy == 1).sum())
        clip_y[i] = 0 if nm_i > nl_i else 1 if nl_i > nm_i else -1
        clip_sums[i] = float(entries.numel())
    clip_mask = clip_y >= 0
    clip_pos_weight = torch.tensor(
        float(max(int((clip_y == 0).sum()), 1))
        / float(max(int((clip_y == 1).sum()), 1)),
        device=device,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.004, weight_decay=0.02
    )
    scale = 10.0
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        m_v = _visual_variant(m, visual_mode)
        l_v = _visual_variant(l, visual_mode)
        p_v, valid_v = _prompt_variant(p, valid, prompt_mode)
        sm = model(m_v, p_v, valid_v)
        sl = model(l_v, p_v, valid_v)
        logit = (sl - sm) * scale
        loss_frame = F.binary_cross_entropy_with_logits(
            logit,
            labels.float(),
            pos_weight=pos_weight,
            reduction="none",
        )
        loss_frame = (loss_frame * reliability).mean()
        clip_logit = torch.zeros(num_clips, device=device)
        clip_logit = clip_logit.index_add(
            0, clip_inverse, logit
        ) / torch.clamp(clip_sums, min=1.0)
        loss_clip = F.binary_cross_entropy_with_logits(
            clip_logit[clip_mask] * 2.0,
            clip_y[clip_mask].float(),
            pos_weight=clip_pos_weight,
        )
        correct_patch = torch.where(
            labels[:, None, None] == 1, l, m
        )
        correct_visual = _visual_variant(correct_patch, visual_mode)
        shuf_visual_prompt, shuf_valid_v = _prompt_variant(
            shuf_p, shuf_valid, prompt_mode
        )
        real_correct = torch.where(labels == 1, sl, sm)
        shuf_correct = model(
            correct_visual, shuf_visual_prompt, shuf_valid_v
        )
        loss_text = F.softplus(
            -(real_correct - shuf_correct)
        ).mean()
        loss = loss_frame + 0.5 * loss_clip + 0.25 * loss_text
        loss.backward()
        optimizer.step()
    model.eval()
    return model


@torch.no_grad()
def score_flat(
    model: PhraseInstanceScorer,
    flat: dict,
    *,
    visual_mode: str,
    prompt_mode: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    return _score_variant(
        model,
        flat["m_patches"].to(device),
        flat["l_patches"].to(device),
        flat["prompt"].to(device),
        flat["prompt_valid"].to(device),
        visual_mode,
        prompt_mode,
    )


def choose_clips(
    flat: dict,
    s_m: torch.Tensor,
    s_l: torch.Tensor,
) -> dict[tuple[str, int], bool]:
    delta = (s_l - s_m).detach().cpu().numpy()
    choices = {}
    for clip_index, clip in enumerate(flat["clips"]):
        sl = delta[clip["start"]:clip["end"]]
        choices[(clip["key"], clip["clip_id"])] = bool(sl.mean() > 0.0)
    return choices


def rank_auroc(score: np.ndarray, label: np.ndarray) -> float:
    label = label.astype(np.int64)
    pos = label == 1
    neg = label == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    sorted_score = score[order]
    ranks = np.empty(len(score), dtype=np.float64)
    i = 0
    while i < len(score):
        j = i + 1
        while j < len(score) and sorted_score[j] == sorted_score[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    n_pos = float(pos.sum())
    n_neg = float(neg.sum())
    return float(
        (ranks[pos].sum() - n_pos * (n_pos + 1.0) / 2.0)
        / (n_pos * n_neg)
    )


def bootstrap_ci(
    deltas: np.ndarray,
    *,
    samples: int = 5000,
    seed: int = 0,
) -> list[float]:
    rng = np.random.default_rng(seed)
    picks = rng.integers(
        0, len(deltas), size=(samples, len(deltas))
    )
    means = deltas[picks].mean(axis=1)
    return [
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
    ]


def write_per_expression_csv(
    path: Path,
    metrics: dict,
) -> None:
    rows = metrics["per_expression"]
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_choices(
    split: dict,
    choices: dict[tuple[str, int], bool],
    *,
    subset_keys: list[str] | None = None,
    manifest_fold: dict[str, int] | None = None,
) -> dict:
    expressions = split["expressions"]
    keys = sorted(subset_keys or expressions.keys())
    per_expression = []
    conflict_total = 0
    conflict_changed = 0
    flip_total = 0
    selected_l = 0
    for key in keys:
        expr = expressions[key]
        rows = expr["rows"]
        n = len(rows)
        j = np.asarray([float(r["native_J"]) for r in rows])
        f = np.asarray([float(r["native_F"]) for r in rows])
        chosen = [i for i in range(n)]
        chosen_source = ["native"] * n
        for clip in expr["clips"]:
            if len(clip["conflict_local"]) == 0:
                continue
            choose_l = choices[(key, clip["clip_id"])]
            for local_index in clip["conflict_local"]:
                frame = int(clip["local"][local_index])
                row = rows[frame]
                if choose_l:
                    j[frame] = float(row["l_J"])
                    f[frame] = float(row["l_F"])
                    source = "L"
                    packed = expr["l96"][frame]
                else:
                    j[frame] = float(row["m_J"])
                    f[frame] = float(row["m_F"])
                    source = "M"
                    packed = expr["m96"][frame]
                changed = not np.array_equal(
                    packed, expr["native96"][frame]
                )
                conflict_total += 1
                conflict_changed += int(changed)
                flip_total += int(changed)
                selected_l += int(choose_l)
                chosen[frame] = frame
                chosen_source[frame] = source
        n_j = float(np.mean([float(r["native_J"]) for r in rows]))
        n_f = float(np.mean([float(r["native_F"]) for r in rows]))
        p_j = float(j.mean())
        p_f = float(f.mean())
        native_jf = 0.5 * (n_j + n_f)
        policy_jf = 0.5 * (p_j + p_f)
        per_expression.append(
            {
                "key": key,
                "video": expr["video"],
                "exp_id": expr["exp_id"],
                "n_frames": n,
                "native_JF": native_jf,
                "policy_JF": policy_jf,
                "delta_JF": policy_jf - native_jf,
                "fold": manifest_fold.get(expr["video"]) if manifest_fold else None,
                "conflict_frames": int(sum(len(c["conflict_local"]) for c in expr["clips"])),
                "selected_L_conflicts": int(
                    sum(
                        1
                        for clip in expr["clips"]
                        for _ in clip["conflict_local"]
                        if choices[(key, clip["clip_id"])]
                    )
                ),
            }
        )
    deltas = np.asarray([row["delta_JF"] for row in per_expression])
    folds = {}
    if manifest_fold:
        for fold in range(5):
            values = [
                row["delta_JF"]
                for row in per_expression
                if row["fold"] == fold
            ]
            if values:
                folds[str(fold)] = float(np.mean(values))
    lengths = np.asarray([row["n_frames"] for row in per_expression])
    edges = np.quantile(lengths, [0.25, 0.5, 0.75])
    quartiles = np.digitize(lengths, edges)
    length_deltas = {}
    for bucket in sorted(set(quartiles)):
        values = deltas[quartiles == bucket]
        length_deltas[str(int(bucket))] = float(np.mean(values))
    total_frames = sum(row["n_frames"] for row in per_expression)
    return {
        "n_expressions": len(per_expression),
        "n_frames": total_frames,
        "native_JF": float(
            np.mean([row["native_JF"] for row in per_expression])
        ),
        "policy_JF": float(
            np.mean([row["policy_JF"] for row in per_expression])
        ),
        "delta_JF": float(deltas.mean()),
        "bootstrap_95ci": bootstrap_ci(deltas),
        "wins": int((deltas > 1e-9).sum()),
        "losses": int((deltas < -1e-9).sum()),
        "ties": int((np.abs(deltas) <= 1e-9).sum()),
        "worst_expression_delta": float(deltas.min()),
        "best_expression_delta": float(deltas.max()),
        "fold_delta_JF": folds,
        "worst_fold_delta": float(min(folds.values())) if folds else None,
        "length_quartile_delta_JF": length_deltas,
        "worst_length_quartile_delta": float(min(length_deltas.values())),
        "conflict_frames": conflict_total,
        "conflict_flip_rate": (
            conflict_changed / conflict_total if conflict_total else 0.0
        ),
        "all_frame_flip_rate": (
            flip_total / total_frames if total_frames else 0.0
        ),
        "selected_L_rate_conflict": (
            selected_l / conflict_total if conflict_total else 0.0
        ),
        "per_expression": per_expression,
    }


def _mode_parts(mode: str) -> tuple[str, str]:
    visual, prompt = mode.split("_", 1)
    return visual, prompt


def fit_mode_fold(
    flat: dict,
    *,
    train_videos: set[str],
    max_len: int,
    expressions: dict,
    visual_mode: str,
    prompt_mode: str,
    seed: int,
    device: torch.device,
) -> PhraseInstanceScorer:
    donors = _donor_mapping(expressions, allowed_videos=train_videos)
    selected, reliability, donor_prompt, donor_valid = _fold_clip_frame_weights(
        flat, train_videos, max_len, expressions, donors
    )
    return fit_model(
        flat,
        selected,
        reliability,
        donor_prompt,
        donor_valid,
        visual_mode=visual_mode,
        prompt_mode=prompt_mode,
        seed=seed,
        device=device,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dense", type=Path, required=True)
    ap.add_argument("--train-audit", type=Path, required=True)
    ap.add_argument("--train-manifest", type=Path, required=True)
    ap.add_argument("--dev32-dense", type=Path)
    ap.add_argument("--dev32-audit", type=Path)
    ap.add_argument("--dev64-dense", type=Path)
    ap.add_argument("--dev64-audit", type=Path)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--skip-dev", action="store_true")
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.set_num_threads(4 if device.type == "cpu" else 1)

    train_split = load_split(args.train_dense, args.train_audit)
    train_expr = train_split["expressions"]
    manifest = json.loads(args.train_manifest.read_text())
    fold_map = {
        str(row["video"]): int(row["fold"])
        for row in manifest["expressions"]
    }
    train_flat = _build_split_flat(
        train_split, max_len=train_split["max_prompt_len"]
    )
    report = {
        "protocol": "strict_causal_K8_clip_level_dense_phrase_identity",
        "models": {},
        "train64_manifest_expressions": len(manifest["expressions"]),
    }
    trained_models: dict[str, list[PhraseInstanceScorer]] = {}

    # Zero-shot raw cosine baseline, no training.
    raw_model = PhraseInstanceScorer(
        project=False, token_gate=False
    ).to(device)
    raw_model.eval()
    sm0, sl0 = score_flat(
        raw_model,
        train_flat,
        visual_mode="dense",
        prompt_mode="full",
        device=device,
    )
    train_choices0 = choose_clips(train_flat, sm0, sl0)
    train_metrics0 = evaluate_choices(
        train_split,
        train_choices0,
        manifest_fold=fold_map,
    )
    valid = train_flat["labels"] >= 0
    auroc0 = rank_auroc(
        (sl0 - sm0).cpu().numpy()[valid.numpy()],
        train_flat["labels"].numpy()[valid.numpy()],
    )
    report["models"]["zero_shot_full"] = {
        "train64_oof_or_full": {
            k: v
            for k, v in train_metrics0.items()
            if k != "per_expression"
        },
        "train64_conflict_frame_auroc": auroc0,
    }
    write_per_expression_csv(
        args.output_dir / "train64_zero_shot_full_per_expression.csv",
        train_metrics0,
    )

    # Strict video-grouped five-fold OOF on train64.
    for mode in ("pool_cls", "pool_full", "dense_cls", "dense_full"):
        visual_mode, prompt_mode = _mode_parts(mode)
        oof_sm = torch.zeros(len(train_flat["labels"]))
        oof_sl = torch.zeros(len(train_flat["labels"]))
        fold_reports = {}
        for fold in range(5):
            train_videos = {
                video for video, value in fold_map.items() if value != fold
            }
            val_keys = [
                key
                for key, expr in train_expr.items()
                if fold_map[expr["video"]] == fold
            ]
            val_mask = np.asarray(
                [
                    expressions_video in {train_expr[key]["video"] for key in val_keys}
                    for expressions_video in [
                        train_expr[clip["key"]]["video"]
                        for clip in train_flat["clips"]
                        for _ in range(clip["end"] - clip["start"])
                    ]
                ],
                dtype=bool,
            )
            seed_s_m = []
            seed_s_l = []
            for seed in args.seeds:
                model = fit_mode_fold(
                    train_flat,
                    train_videos=train_videos,
                    max_len=train_split["max_prompt_len"],
                    expressions=train_expr,
                    visual_mode=visual_mode,
                    prompt_mode=prompt_mode,
                    seed=seed,
                    device=device,
                )
                sm, sl = score_flat(
                    model,
                    train_flat,
                    visual_mode=visual_mode,
                    prompt_mode=prompt_mode,
                    device=device,
                )
                seed_s_m.append(sm.cpu())
                seed_s_l.append(sl.cpu())
            mean_sm = torch.stack(seed_s_m).mean(dim=0)
            mean_sl = torch.stack(seed_s_l).mean(dim=0)
            val_t = torch.from_numpy(val_mask)
            oof_sm[val_t] = mean_sm[val_t]
            oof_sl[val_t] = mean_sl[val_t]
            choices = choose_clips(train_flat, oof_sm, oof_sl)
            fold_reports[str(fold)] = evaluate_choices(
                train_split,
                choices,
                subset_keys=val_keys,
                manifest_fold=fold_map,
            )
        choices = choose_clips(train_flat, oof_sm, oof_sl)
        oof_metrics = evaluate_choices(
            train_split, choices, manifest_fold=fold_map
        )
        valid = train_flat["labels"] >= 0
        auroc = rank_auroc(
            (oof_sl - oof_sm).numpy()[valid.numpy()],
            train_flat["labels"].numpy()[valid.numpy()],
        )
        report["models"][mode] = {
            "train64_oof": {
                k: v for k, v in oof_metrics.items() if k != "per_expression"
            },
            "train64_conflict_frame_auroc": auroc,
            "folds": {
                fold: {
                    k: v
                    for k, v in data.items()
                    if k != "per_expression"
                }
                for fold, data in fold_reports.items()
            },
        }
        write_per_expression_csv(
            args.output_dir / f"train64_{mode}_oof_per_expression.csv",
            oof_metrics,
        )

    primary_ok = (
        report["models"]["dense_full"]["train64_oof"]["delta_JF"] > 0.0
        and report["models"]["dense_full"]["train64_oof"]["delta_JF"]
        > report["models"]["zero_shot_full"]["train64_oof_or_full"][
            "delta_JF"
        ]
        and report["models"]["dense_full"]["train64_oof"]["delta_JF"]
        > report["models"]["pool_full"]["train64_oof"]["delta_JF"]
        and report["models"]["dense_full"]["train64_oof"]["delta_JF"]
        > report["models"]["dense_cls"]["train64_oof"]["delta_JF"]
        and report["models"]["dense_full"]["train64_oof"]["delta_JF"]
        > report["models"]["pool_cls"]["train64_oof"]["delta_JF"]
    )
    report["primary_pregate"] = {
        "dense_full_beats_controls_on_train64_oof": bool(primary_ok),
        "rule": (
            "dense_full train64 OOF delta > 0 and strictly beats "
            "zero_shot_full, pool_cls, pool_full, and dense_cls"
        ),
    }

    # Development confirmation is unlocked only after the train-OOF pregate.
    if not args.skip_dev and primary_ok:
        required_dev = {
            "--dev32-dense": args.dev32_dense,
            "--dev32-audit": args.dev32_audit,
            "--dev64-dense": args.dev64_dense,
            "--dev64-audit": args.dev64_audit,
        }
        missing_dev = [name for name, value in required_dev.items() if value is None]
        if missing_dev:
            raise RuntimeError(("missing confirmation arguments", missing_dev))
        trained_models["dense_full"] = []
        for seed in args.seeds:
            trained_models["dense_full"].append(
                fit_mode_fold(
                    train_flat,
                    train_videos=set(fold_map),
                    max_len=train_split["max_prompt_len"],
                    expressions=train_expr,
                    visual_mode="dense",
                    prompt_mode="full",
                    seed=seed,
                    device=device,
                )
            )
        for split_name, dense_path, audit_path in (
            ("dev32", args.dev32_dense, args.dev32_audit),
            ("dev64", args.dev64_dense, args.dev64_audit),
        ):
            split = load_split(dense_path, audit_path)
            flat = _build_split_flat(
                split, max_len=split["max_prompt_len"]
            )
            shuffled_flat = _build_split_flat(
                split,
                max_len=split["max_prompt_len"],
                donor_prompts=True,
            )
            seed_sm, seed_sl = [], []
            for model in trained_models["dense_full"]:
                sm, sl = score_flat(
                    model,
                    flat,
                    visual_mode="dense",
                    prompt_mode="full",
                    device=device,
                )
                seed_sm.append(sm.cpu())
                seed_sl.append(sl.cpu())
            mean_sm = torch.stack(seed_sm).mean(dim=0)
            mean_sl = torch.stack(seed_sl).mean(dim=0)
            choices = choose_clips(flat, mean_sm, mean_sl)
            metrics = evaluate_choices(split, choices)

            shuf_sm, shuf_sl = [], []
            for model in trained_models["dense_full"]:
                sm, sl = score_flat(
                    model,
                    shuffled_flat,
                    visual_mode="dense",
                    prompt_mode="full",
                    device=device,
                )
                shuf_sm.append(sm.cpu())
                shuf_sl.append(sl.cpu())
            shuf_choices = choose_clips(
                shuffled_flat,
                torch.stack(shuf_sm).mean(dim=0),
                torch.stack(shuf_sl).mean(dim=0),
            )
            shuffled_metrics = evaluate_choices(split, shuf_choices)
            disagreement = np.mean(
                [
                    choices[key] != shuf_choices[key]
                    for key in choices
                ]
            )
            valid = flat["labels"] >= 0
            auroc = rank_auroc(
                (mean_sl - mean_sm).numpy()[valid.numpy()],
                flat["labels"].numpy()[valid.numpy()],
            )
            report["models"]["dense_full"][split_name] = {
                k: v for k, v in metrics.items() if k != "per_expression"
            }
            write_per_expression_csv(
                args.output_dir / f"{split_name}_dense_full_per_expression.csv",
                metrics,
            )
            report["models"]["dense_full"][
                f"{split_name}_conflict_frame_auroc"
            ] = auroc
            report["models"]["dense_full"][
                f"{split_name}_shuffled_prompt"
            ] = {
                k: v
                for k, v in shuffled_metrics.items()
                if k != "per_expression"
            }
            report["models"]["dense_full"][
                f"{split_name}_shuffled_choice_disagreement"
            ] = float(disagreement)

    if not primary_ok:
        report["status"] = "PRIMARY_FAILED_TRAIN_PREGATE"
    elif args.skip_dev:
        report["status"] = "PRIMARY_PASSED_DEV_NOT_RUN"
    else:
        dev32 = report["models"]["dense_full"]["dev32"]
        dev64 = report["models"]["dense_full"]["dev64"]
        shuf32 = report["models"]["dense_full"]["dev32_shuffled_prompt"]
        shuf64 = report["models"]["dense_full"]["dev64_shuffled_prompt"]
        real_beats_shuffled = (
            dev32["delta_JF"] > shuf32["delta_JF"]
            and dev64["delta_JF"] > shuf64["delta_JF"]
        )
        dev_both_positive = (
            dev32["delta_JF"] > 0.0 and dev64["delta_JF"] > 0.0
        )
        report["confirmation_gate"] = {
            "real_beats_shuffled_on_both_dev": bool(real_beats_shuffled),
            "both_expression_disjoint_dev_positive": bool(dev_both_positive),
            "dev32_dev64_share_videos": True,
            "interpretation": (
                "dev64 is expression-disjoint from dev32 but shares 17 videos; "
                "this is not an independent video-level confirmation"
            ),
        }
        if real_beats_shuffled and dev_both_positive:
            report["status"] = "DEV_CONFIRMATION_PASSED_EXPRESSION_DISJOINT"
        elif not real_beats_shuffled:
            report["status"] = "DEV_REJECTED_REAL_NOT_BETTER_THAN_SHUFFLED"
        else:
            report["status"] = "DEV_REJECTED_NOT_BOTH_POSITIVE"
    (args.output_dir / "dense_phrase_identity_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "primary_pregate": report["primary_pregate"],
                "models": {
                    name: {
                        "train64_delta": data.get("train64_oof", {}).get(
                            "delta_JF"
                        ),
                        "train64_auroc": data.get(
                            "train64_conflict_frame_auroc"
                        ),
                        "dev32_delta": data.get("dev32", {}).get(
                            "delta_JF"
                        ),
                        "dev64_delta": data.get("dev64", {}).get(
                            "delta_JF"
                        ),
                    }
                    for name, data in report["models"].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
