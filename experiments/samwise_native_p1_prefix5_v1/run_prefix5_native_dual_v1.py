#!/usr/bin/env python3
"""Native SAMWISE true-history memory/no-memory audit for prefix5."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SAMWISE_ANCHOR_MODE", "clip")
os.environ.setdefault("SAMWISE_CAUSAL_HSA", "0")
os.environ.setdefault("SAMWISE_TEXT_AGG", "mean")
os.environ.setdefault("SAMWISE_TEXT_TOKENS", "1")
os.environ.setdefault("SAMWISE_TEXT_SKIP_CLS", "0")
os.environ.setdefault("SAMWISE_TEXT_POOL", "0")
os.environ.setdefault("HF_HOME", "/mnt/data0/qiaomai/Documents/cache/hf")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault(
    "GPT2_BPE_DIR",
    "/mnt/data0/qiaomai/Documents/assets/gpt2_bpe",
)
os.environ["SAMWISE_GATE_STATS"] = "1"

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path("/mnt/data0/qiaomai/Documents")
REPORTS = ROOT / "reports"
UP = REPORTS / "upstream_candidate_recovery_v1"
P2 = REPORTS / "p2_identity_metric_v1"
M0_DIR = UP / "samwise_multisem_prompt_v1"
sys.path.insert(0, str(M0_DIR))
sys.path.insert(0, str(P2 / "code"))

import run_m0_multisem_prompt_probe_v1 as m0  # noqa: E402
import run_m1_multisem_prompt_train_v2 as m1  # noqa: E402
from fast_patch_metrics_v1 import score_masks_fast  # noqa: E402


PREFIX_MANIFEST = UP / "DOT_NATIVE_P1_PREFIX5_MANIFEST_2026-12-28.json"
PREFIX_SHA = "4afd322714ae7b93b0173f81777716fd75a1559bfcb92c6c18d178dc1a48d7c0"
TASK_MANIFEST = P2 / "k8_always_train529_v1/tasks/cache249_plus_extra200_plus_v3/tasks.json"
META = ROOT / "data/MeViS_v1/train/meta_expressions.json"
MASK_DICT = ROOT / "data/MeViS_v1/train/mask_dict.json"
TRACK_DIR = UP / "clip_reseed_full529_sorted_union_v1"

STATE_ATTRS = (
    "_last_pix_feat",
    "_last_no_mem_feat",
    "_stc_prev",
    "_ssa_prev",
    "_gpcs_feat",
    "_gpcs_hr",
    "_move_score_nomem",
    "_last_text_state_payload",
    "_oracle_last",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_digest(value) -> str:
    digest = hashlib.sha256()
    if torch.is_tensor(value):
        array = value.detach().float().cpu().numpy()
        digest.update(str(array.shape).encode())
        digest.update(np.ascontiguousarray(array).tobytes())
    elif isinstance(value, np.ndarray):
        digest.update(str(value.shape).encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    else:
        digest.update(repr(value).encode())
    return digest.hexdigest()


def _flatten_entry(value, prefix=""):
    out = {}
    if torch.is_tensor(value):
        out[prefix or "tensor"] = value.detach().float().cpu().half().numpy()
    elif isinstance(value, np.ndarray):
        out[prefix or "array"] = value
    elif isinstance(value, dict):
        for key, item in value.items():
            out.update(_flatten_entry(item, f"{prefix}/{key}" if prefix else str(key)))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            out.update(_flatten_entry(item, f"{prefix}/{index}" if prefix else str(index)))
    else:
        out[prefix or "value"] = np.asarray([value])
    return out


def _entry_summary(entry: dict) -> dict:
    keys = sorted(entry.keys())
    fields = {
        key: {
            "type": type(value).__name__,
            "shape": (
                tuple(value.shape)
                if torch.is_tensor(value) or isinstance(value, np.ndarray)
                else None
            ),
            "digest": _tensor_digest(value),
        }
        for key, value in entry.items()
    }
    return {
        "keys": keys,
        "digest": hashlib.sha256(
            json.dumps(fields, sort_keys=True).encode()
        ).hexdigest(),
        "fields": fields,
        "obj_ptr_digest": fields.get("obj_ptr", {}).get("digest"),
        "maskmem_features_digest": fields.get("maskmem_features", {}).get("digest"),
        "maskmem_pos_enc_digest": fields.get("maskmem_pos_enc", {}).get("digest"),
    }


def _raw_mask_logits(output):
    if output is None or getattr(output, "masks", None) is None:
        return None
    value = output.masks.detach().float()
    if value.ndim == 4:
        value = value[0]
    if value.ndim == 3:
        value = value[0]
    if value.ndim != 2:
        raise RuntimeError(("raw mask shape", tuple(value.shape)))
    return value


def _logits_to_96(logits: torch.Tensor, threshold: float = 0.0):
    logits = logits.detach().float()
    logits96 = F.interpolate(
        logits[None, None],
        size=(96, 96),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    prob = torch.sigmoid(logits96).cpu().numpy()
    # Match prior collect.py path: threshold at native postprocessed
    # resolution, then nearest-resize the binary mask to 96.
    binary_native = logits > threshold
    binary96 = (
        F.interpolate(
            binary_native[None, None].float(),
            size=(96, 96),
            mode="nearest",
        )[0, 0]
        > 0.5
    ).cpu().numpy()
    return prob.astype(np.float32), binary96


def _pred_logits(out: dict) -> torch.Tensor:
    raw = out["pred_masks"].detach().float()
    if raw.ndim == 4:
        raw = raw[:, 0]
    if raw.ndim == 5:
        raw = raw[:, 0, 0]
    return raw


def _normalize_image_output(out: dict):
    raw = _pred_logits(out)
    probs = []
    binaries = []
    for index in range(raw.shape[0]):
        p96, b96 = _logits_to_96(raw[index])
        probs.append(p96)
        binaries.append(b96)
    return raw.cpu().numpy(), np.stack(probs), np.stack(binaries)


def _snapshot_model_state(model):
    had = {}
    values = {}
    for name in STATE_ATTRS:
        had[name] = hasattr(model, name)
        if had[name]:
            values[name] = getattr(model, name)
    bank_before = tuple(sorted(model.memory_bank.keys()))
    return had, values, bank_before


def _restore_model_state(model, snapshot):
    had, values, bank_before = snapshot
    for name in STATE_ATTRS:
        if had[name]:
            setattr(model, name, values[name])
        elif hasattr(model, name):
            delattr(model, name)
    if tuple(sorted(model.memory_bank.keys())) != bank_before:
        raise RuntimeError("observation no_mem changed memory_bank keys")


def _reset(model):
    m0.reset_state(model)
    model._gate_stats = [0, 0]
    model._last_audit_frame = None


class DualCapture:
    def __init__(self, model, *, target_start: int, target_end: int):
        self.model = model
        self.target_start = int(target_start)
        self.target_end = int(target_end)
        self.frames = {}
        self.decisions = {}
        self.cme_logits = {}
        self.cmb_entries = {}
        self.full_tokens = {}
        self.valid_tokens = {}
        self.original = {}
        self.hook = None

    def _record(self, branch: str, memory_idx: int, output, *, observed_only: bool):
        frame = int(memory_idx)
        row = self.frames.setdefault(frame, {})
        raw_logits = _raw_mask_logits(output)
        objective = (
            output.object_score_logits.detach().cpu()
            if output.object_score_logits is not None
            else None
        )
        row[branch] = {
            "observed_only": bool(observed_only),
            "obj_ptr": (
                output.obj_ptr.detach().cpu().float()
                if output.obj_ptr is not None
                else None
            ),
            "early_obj_ptr": (
                output.early_obj_ptr.detach().cpu().float()
                if output.early_obj_ptr is not None
                else None
            ),
            "object_score": objective,
            "ious": (
                output.ious.detach().cpu().float()
                if output.ious is not None
                else None
            ),
            "raw_logits": raw_logits.detach().cpu() if raw_logits is not None else None,
            "high_logits": (
                output.high_res_masks.detach().float().cpu()
                if output.high_res_masks is not None
                else None
            ),
            "low_logits": (
                output.low_res_masks.detach().float().cpu()
                if output.low_res_masks is not None
                else None
            ),
        }
        row[branch]["feature_f0"] = getattr(self, "_f0", None)
        row[branch]["feature_fm"] = (
            output.pix_feat_with_mem.detach().float().cpu()
            if output.pix_feat_with_mem is not None
            else None
        )
        row[branch]["state"] = getattr(self, "_state", None)
        if raw_logits is not None:
            p96, b96 = _logits_to_96(raw_logits)
            row[branch]["prob96"] = p96
            row[branch]["binary96"] = b96

    def __enter__(self):
        model = self.model
        self.original["early"] = model._early_fusion_stage
        self.original["w"] = model.compute_decoder_out_w_mem
        self.original["n"] = model.compute_decoder_out_no_mem
        self.original["cmb"] = model.compute_memory_bank_dict
        self.original["apply"] = model.apply_decision
        original_early = self.original["early"]
        original_w = self.original["w"]
        original_n = self.original["n"]
        original_cmb = self.original["cmb"]
        original_apply = self.original["apply"]
        self._pending = {}
        self._will_native = {}
        self._orig_n = original_n

        def cme_hook(module, _inputs, output):
            frame = getattr(model, "_last_audit_frame", None)
            if frame is not None:
                self.cme_logits[int(frame)] = output.detach().float().cpu()

        def early_wrapper(T, samples, txt, attention_mask):
            vis, state, full = original_early(
                T, samples, txt, attention_mask
            )
            # Clip-level full adapted text tokens, kept for feature audit.
            self._clip_full_tokens = (
                full.detach().float().cpu()
                if torch.is_tensor(full)
                else None
            )
            self._clip_valid_tokens = (
                (~attention_mask).detach().bool().cpu()
                if torch.is_tensor(attention_mask)
                else None
            )
            return vis, state, full

        def w_wrapper(
            backbone_out,
            idx,
            memory_idx,
            memory_bank,
            motion=None,
        ):
            out = original_w(
                backbone_out,
                idx,
                memory_idx,
                memory_bank,
                motion=motion,
            )
            model._last_audit_frame = int(memory_idx)
            self._pending[int(memory_idx)] = out
            current = backbone_out.get_current_feats(idx)
            self._f0 = (
                current[-1].detach().float().cpu()
                if current
                else None
            )
            self._state = (
                backbone_out.state[idx].detach().float().cpu()
                if backbone_out.state is not None
                else None
            )
            self._record("memory", int(memory_idx), out, observed_only=False)
            self.full_tokens[int(memory_idx)] = getattr(
                self, "_clip_full_tokens", None
            )
            self.valid_tokens[int(memory_idx)] = getattr(
                self, "_clip_valid_tokens", None
            )
            will_native = bool(
                model.use_cme_head
                and os.environ.get("SAMWISE_ORACLE_DISABLE_CME", "0")
                != "1"
                and memory_idx - model.last_frame_cme_applied
                >= model.cme_decision_window - 1
                and memory_idx > model.cme_decision_window
            )
            self._will_native[int(memory_idx)] = will_native
            if not will_native:
                snapshot = _snapshot_model_state(model)
                with torch.inference_mode():
                    observed = original_n(
                        backbone_out, idx, motion=motion
                    )
                self._record(
                    "nomem",
                    int(memory_idx),
                    observed,
                    observed_only=True,
                )
                self._compute_observation_cme(
                    int(memory_idx), out, observed
                )
                _restore_model_state(model, snapshot)
            return out

        def n_wrapper(backbone_out, idx, motion=None):
            out = original_n(backbone_out, idx, motion=motion)
            frame = getattr(model, "_last_audit_frame", None)
            if frame is not None:
                self._record(
                    "nomem", int(frame), out, observed_only=False
                )
            return out

        def cmb_wrapper(
            decoder_out,
            current_vision_feats,
            feat_sizes,
            memory_idx=None,
        ):
            entry = original_cmb(
                decoder_out,
                current_vision_feats,
                feat_sizes,
                memory_idx=memory_idx,
            )
            if memory_idx is not None:
                self.cmb_entries[int(memory_idx)] = entry
            return entry

        def apply_wrapper(*args, **kwargs):
            result = original_apply(*args, **kwargs)
            frame = getattr(model, "_last_audit_frame", None)
            if frame is not None:
                self.decisions[int(frame)] = True
            return result

        model._early_fusion_stage = early_wrapper
        model.compute_decoder_out_w_mem = w_wrapper
        model.compute_decoder_out_no_mem = n_wrapper
        model.compute_memory_bank_dict = cmb_wrapper
        model.apply_decision = apply_wrapper
        self.hook = model.conditional_memory_encoder.register_forward_hook(
            cme_hook
        )
        return self

    def _compute_observation_cme(self, frame: int, memory, nomem):
        if frame in self.cme_logits:
            return
        if (
            memory.obj_ptr is None
            or nomem.early_obj_ptr is None
        ):
            return
        with torch.inference_mode():
            logits = self.model.conditional_memory_encoder(
                memory.obj_ptr.detach(),
                nomem.early_obj_ptr.detach(),
            )
        self.cme_logits[int(frame)] = logits.detach().float().cpu()

    def __exit__(self, exc_type, exc, tb):
        model = self.model
        model._early_fusion_stage = self.original["early"]
        model.compute_decoder_out_w_mem = self.original["w"]
        model.compute_decoder_out_no_mem = self.original["n"]
        model.compute_memory_bank_dict = self.original["cmb"]
        model.apply_decision = self.original["apply"]
        if self.hook is not None:
            self.hook.remove()
            self.hook = None
        return False


def _entry_from_bank(model, frame: int):
    entry = model.memory_bank.get(int(frame))
    return _entry_summary(entry) if entry is not None else None


def _run_sequence(
    model,
    *,
    video: str,
    exp_id: str,
    caption: str,
    prefix_end: int,
    target_start: int | None,
    target_end: int | None,
    capture: bool,
    store_raw: bool,
):
    meta = json.loads(META.read_text())["videos"]
    info = meta[video]
    from datasets.transform_utils import VideoEvalDataset

    dataset = VideoEvalDataset(
        str(m0.DATA_ROOT / "JPEGImages" / video),
        info["frames"],
        max_size=1024,
    )
    _reset(model)
    frame_records = {}
    raw_final = {}
    bank_summaries = {}
    bank_raw = {}
    gate_stats = {}
    capture_obj = (
        DualCapture(
            model,
            target_start=int(target_start),
            target_end=int(target_end),
        )
        if capture
        else contextlib.nullcontext()
    )
    with capture_obj as cap:
        for start in range(0, int(prefix_end), 8):
            end = min(int(prefix_end), start + 8)
            images = torch.stack(
                [dataset[pos][0] for pos in range(start, end)]
            ).cuda()
            target = {
                "vid": video,
                "eid": str(exp_id),
                "frame_ids": list(range(start, end)),
                "size": torch.as_tensor(
                    images.shape[-2:], device=images.device
                ),
            }
            with torch.inference_mode():
                output = model([images], [caption], [target])
            raw, probs, binaries = _normalize_image_output(output)
            for local, frame in enumerate(range(start, end)):
                frame_records[int(frame)] = {
                    "final_prob96": probs[local],
                    "final_binary96": binaries[local],
                    "final_nonempty": bool(binaries[local].any()),
                }
                if store_raw:
                    raw_final[int(frame)] = raw[local].copy()
            for frame in range(start, end):
                bank_summaries[int(frame)] = _entry_from_bank(
                    model, frame
                )
                if store_raw:
                    entry = model.memory_bank.get(int(frame))
                    if entry is not None:
                        bank_raw[int(frame)] = entry
            gate_stats[str(start)] = list(
                getattr(model, "_gate_stats", [0, 0])
            )
            if capture:
                for frame in range(start, end):
                    if frame in cap.frames:
                        frame_records[frame]["capture"] = cap.frames[frame]
                    if frame in cap.cme_logits:
                        frame_records[frame]["cme_logits"] = (
                            cap.cme_logits[frame].numpy()
                        )
                    if frame in cap.decisions:
                        frame_records[frame]["cme_applied"] = True
                    elif frame in cap._will_native:
                        frame_records[frame]["cme_applied"] = False
                    if frame in cap.cmb_entries:
                        frame_records[frame]["bank_entry"] = _entry_summary(
                            cap.cmb_entries[frame]
                        )
                    else:
                        frame_records[frame]["bank_entry"] = bank_summaries[frame]
                    if frame in cap.full_tokens:
                        frame_records[frame]["full_tokens"] = cap.full_tokens[frame]
                        frame_records[frame]["valid_tokens"] = cap.valid_tokens[frame]
            del output, raw, probs, binaries, images
            torch.cuda.empty_cache()
    return {
        "frames": frame_records,
        "bank": bank_summaries,
        "bank_raw": bank_raw,
        "gate_stats": gate_stats,
        "raw_final": raw_final,
        "capture": cap if capture else None,
    }


def _candidate_support(prob96, binary96, mask):
    if not mask.any():
        return 0.0, 0.0
    support = float(prob96[mask].mean())
    inter = int((binary96 & mask).sum())
    union = int((binary96 | mask).sum())
    iou = 1.0 if union == 0 else float(inter / union)
    return support, iou


def _frame_gt_metrics(
    gt_a: np.ndarray,
    gt_b: np.ndarray,
    mask: np.ndarray,
) -> dict:
    if gt_a is None:
        gt_a = np.zeros((96, 96), dtype=bool)
    if gt_b is None:
        gt_b = np.zeros((96, 96), dtype=bool)
    ja, fa, jfa = score_masks_fast(gt_a, mask[None])
    jb, fb, jfb = score_masks_fast(gt_b, mask[None])
    return {
        "j_a": float(ja[0]),
        "f_a": float(fa[0]),
        "jf_a": float(jfa[0]),
        "j_b": float(jb[0]),
        "f_b": float(fb[0]),
        "jf_b": float(jfb[0]),
        "present_a": bool(gt_a.any()),
        "present_b": bool(gt_b.any()),
        "nonempty": bool(mask.any()),
    }


def _target_metrics(
    *,
    frames: dict,
    pair: dict,
    caption_role: str,
    frame_start: int,
    frame_end: int,
    masks_a: np.ndarray,
    masks_b: np.ndarray,
    gt_a: np.ndarray,
    gt_b: np.ndarray,
) -> list[dict]:
    rows = []
    for frame in range(int(frame_start), int(frame_end)):
        if frame not in frames:
            continue
        rec = frames[frame]
        masks = {
            "memory": rec.get("capture", {}).get("memory"),
            "nomem": rec.get("capture", {}).get("nomem"),
            "native": {
                "prob96": rec.get("final_prob96"),
                "binary96": rec.get("final_binary96"),
            },
        }
        row = {
            "frame_pos": frame,
            "caption_role": caption_role,
            "candidate_present_a": bool(masks_a[frame].any()),
            "candidate_present_b": bool(masks_b[frame].any()),
        }
        for branch, value in masks.items():
            if value is None:
                continue
            if branch == "native":
                prob96 = value["prob96"]
                binary96 = value["binary96"]
            else:
                if "prob96" not in value or "binary96" not in value:
                    continue
                prob96 = value["prob96"]
                binary96 = value["binary96"]
            support_a, iou_candidate_a = _candidate_support(
                prob96, binary96, masks_a[frame]
            )
            support_b, iou_candidate_b = _candidate_support(
                prob96, binary96, masks_b[frame]
            )
            metrics = _frame_gt_metrics(
                gt_a[frame], gt_b[frame], binary96
            )
            row[f"{branch}_support_a"] = support_a
            row[f"{branch}_support_b"] = support_b
            row[f"{branch}_candidate_iou_a"] = iou_candidate_a
            row[f"{branch}_candidate_iou_b"] = iou_candidate_b
            for key, metric in metrics.items():
                row[f"{branch}_{key}"] = metric
        if "cme_logits" in rec:
            logits = np.asarray(rec["cme_logits"]).reshape(-1)
            if logits.size != 2:
                raise RuntimeError(("unexpected CME logits shape", logits.shape))
            row["cme_logit_margin"] = float(logits[1] - logits[0])
            row["cme_p_nomem"] = float(
                np.exp(logits[1] - logits.max())
                / np.exp(logits - logits.max()).sum()
            )
        row["cme_applied"] = bool(rec.get("cme_applied", False))
        row["bank_entry"] = rec.get("bank_entry")
        rows.append(row)
    return rows


def _save_raw(
    path: Path,
    *,
    cap: DualCapture,
    frames: dict,
    plain: dict,
    frame_end: int,
    pair: dict,
    caption_role: str,
    gt_a: np.ndarray,
    gt_b: np.ndarray,
    masks_a: np.ndarray,
    masks_b: np.ndarray,
):
    arrays = {}
    for frame in range(int(frame_end)):
        rec = frames.get(frame, {})
        c = rec.get("capture", {})
        for branch in ("memory", "nomem"):
            value = c.get(branch)
            if value is None:
                continue
            for key in (
                "prob96",
                "binary96",
                "raw_logits",
                "high_logits",
                "low_logits",
                "obj_ptr",
                "early_obj_ptr",
                "feature_f0",
                "feature_fm",
                "state",
            ):
                item = value.get(key)
                if item is None:
                    continue
                if torch.is_tensor(item):
                    item = item.detach().float().cpu().numpy()
                arrays[f"f{frame}_{branch}_{key}"] = np.asarray(item)
        if "cme_logits" in rec:
            arrays[f"f{frame}_cme_logits"] = np.asarray(rec["cme_logits"])
        if "full_tokens" in rec and rec["full_tokens"] is not None:
            arrays[f"f{frame}_full_tokens"] = np.asarray(rec["full_tokens"])
        if "valid_tokens" in rec and rec["valid_tokens"] is not None:
            arrays[f"f{frame}_valid_tokens"] = np.asarray(rec["valid_tokens"])
        if "bank_entry" in rec and rec["bank_entry"] is not None:
            arrays[f"f{frame}_bank_entry_digest"] = np.asarray(
                rec["bank_entry"]["digest"]
            )
        plain_rec = plain["frames"].get(frame, {})
        if "final_prob96" in plain_rec:
            arrays[f"f{frame}_native_prob96"] = np.asarray(
                plain_rec["final_prob96"], dtype=np.float32
            )
            arrays[f"f{frame}_native_binary96"] = np.asarray(
                plain_rec["final_binary96"], dtype=bool
            )
        if frame in plain.get("raw_final", {}):
            arrays[f"f{frame}_native_raw_logits"] = np.asarray(
                plain["raw_final"][frame], dtype=np.float32
            )
        # Self-contained exact-96 labels and candidate masks.
        arrays[f"f{frame}_gt_a"] = np.asarray(gt_a[frame], dtype=bool)
        arrays[f"f{frame}_gt_b"] = np.asarray(gt_b[frame], dtype=bool)
        arrays[f"f{frame}_candidate_a"] = np.asarray(
            masks_a[frame], dtype=bool
        )
        arrays[f"f{frame}_candidate_b"] = np.asarray(
            masks_b[frame], dtype=bool
        )
        # Save the authoritative no-hook bank fields.
        entry = plain.get("bank_raw", {}).get(frame)
        if entry is None and cap is not None:
            entry = cap.cmb_entries.get(frame)
        if entry is None:
            continue
        for key, value in _flatten_entry(entry).items():
            arrays[f"bank_f{frame}_{key}"] = value
    np.savez(path, **arrays)


def _meta_args():
    return json.loads(META.read_text())["videos"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit-pairs", type=int, default=0)
    parser.add_argument("--skip-prefix", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=m0.DEFAULT_CKPT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "raw").mkdir(exist_ok=True)

    if _sha256(PREFIX_MANIFEST) != PREFIX_SHA:
        raise RuntimeError("prefix manifest sha256 mismatch")
    visible = [
        x.strip()
        for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if x.strip()
    ]
    if not visible or any(x not in {"1", "2", "3"} for x in visible):
        raise RuntimeError("use only physical GPU 1/2/3")
    torch.cuda.set_device(0)
    torch.set_num_threads(3)
    torch.manual_seed(20261228)
    np.random.seed(20261228)
    os.chdir(str(ROOT / "code/SAMWISE"))
    sys.path.insert(0, str(ROOT / "code/SAMWISE"))
    manifest = json.loads(PREFIX_MANIFEST.read_text())
    pairs = list(manifest["pairs"])
    selected = list(enumerate(pairs))[args.shard_index :: args.shard_count]
    if args.limit_pairs:
        selected = selected[: args.limit_pairs]
    task_specs = json.loads(TASK_MANIFEST.read_text())
    meta = json.loads(META.read_text())["videos"]
    mask_dict = json.loads(MASK_DICT.read_text())
    model = m0.load_samwise(args.checkpoint, "cuda")
    model._dump_conf = False
    started = time.monotonic()
    all_parity = {}
    all_rows = []
    all_pair_reports = {}

    for pair_order, (manifest_index, pair) in enumerate(selected):
        video = str(pair["video"])
        task_index = int(pair["task"])
        info = meta[video]
        clip = pair["clip"]
        start, end = int(clip["start"]), int(clip["end"])
        # Frozen full-video cache used for native Base parity.
        task_spec = task_specs[task_index]
        ref_path = Path(task_spec["full_path"])
        with np.load(ref_path, allow_pickle=True) as ref:
            ref_masks = np.unpackbits(
                np.asarray(ref["masks"], dtype=np.uint8), axis=-1
            ).reshape(-1, 4, 96, 96).astype(bool)
        task_masks, mask_meta = m0.load_task_masks(
            TRACK_DIR,
            task_index,
            len(info["frames"]),
            online_clip=int(clip.get("clip"))
            if clip.get("clip") is not None
            else None,
        )
        obj_a = int(clip["candidate_a_object_id"])
        obj_b = int(clip["candidate_b_object_id"])
        if obj_a not in task_masks or obj_b not in task_masks:
            raise RuntimeError(("missing candidates", pair["pair_id"]))
        masks_a = task_masks[obj_a]
        masks_b = task_masks[obj_b]
        gt_a = np.stack(
            [
                m1.decode_gt96(mask_dict, str(pair["primary"]["anno_id"]), pos)
                for pos in range(len(info["frames"]))
            ],
            axis=0,
        )
        gt_b = np.stack(
            [
                m1.decode_gt96(mask_dict, str(pair["alternate"]["anno_id"]), pos)
                for pos in range(len(info["frames"]))
            ],
            axis=0,
        )
        captions = {
            "primary": str(pair["primary"]["expression"]),
            "alternate": str(pair["alternate"]["expression"]),
            "neutral": "object",
            "shuffled": str(
                pairs[(manifest_index + 1) % len(pairs)]["primary"]["expression"]
            ),
        }
        pair_report = {
            "pair_id": pair["pair_id"],
            "task": task_index,
            "video": video,
            "clip": [start, end],
            "reference_full_cache": str(ref_path),
            "caption_runs": {},
            "prefix_parity": {},
        }
        for role, caption in captions.items():
            exp_id = str(
                pair["primary"]["exp_id"]
                if role != "alternate"
                else pair["alternate"]["exp_id"]
            )
            full_path = args.output_dir / "raw" / (
                f"task{task_index:04d}_{role}_prefix{end}.npz"
            )
            captured = _run_sequence(
                model,
                video=video,
                exp_id=exp_id,
                caption=caption,
                prefix_end=end,
                target_start=start,
                target_end=end,
                capture=True,
                store_raw=True,
            )
            plain = _run_sequence(
                model,
                video=video,
                exp_id=exp_id,
                caption=caption,
                prefix_end=end,
                target_start=start,
                target_end=end,
                capture=False,
                store_raw=True,
            )
            # Hook vs plain output/bank/gate parity.
            hook_bin = {
                f: r["final_binary96"] for f, r in captured["frames"].items()
            }
            plain_bin = {
                f: r["final_binary96"] for f, r in plain["frames"].items()
            }
            if set(hook_bin) != set(plain_bin):
                raise RuntimeError(("frame set parity", pair["pair_id"], role))
            bin_match = all(
                np.array_equal(hook_bin[f], plain_bin[f])
                for f in hook_bin
            )
            raw_diff = 0.0
            for frame in set(captured["raw_final"]) & set(plain["raw_final"]):
                raw_diff = max(
                    raw_diff,
                    float(
                        np.max(
                            np.abs(
                                captured["raw_final"][frame]
                                - plain["raw_final"][frame]
                            )
                        )
                    ),
                )
            gate_equal = captured["gate_stats"] == plain["gate_stats"]
            bank_equal = all(
                captured["bank"].get(f, {}).get("digest")
                == plain["bank"].get(f, {}).get("digest")
                for f in set(captured["bank"]) | set(plain["bank"])
            )
            hook_applied_count = int(
                sum(
                    bool(row.get("cme_applied", False))
                    for row in captured["frames"].values()
                )
            )
            plain_last_gate = list(plain["gate_stats"].values())[-1]
            gate_counts_match = {
                key: captured["gate_stats"].get(key)
                == plain["gate_stats"].get(key)
                for key in set(captured["gate_stats"]) | set(plain["gate_stats"])
            }
            # Native Base cache parity on target clip (branch 0).
            cache_parity = None
            cache_reference_match = (
                role == "primary"
                and str(task_spec.get("exp_id", exp_id)) == str(exp_id)
            )
            if cache_reference_match:
                ref_clip = ref_masks[start:end, 0]
                ours = np.stack(
                    [plain_bin[f] for f in range(start, end)]
                )
                cache_parity = {
                    "frames": int(end - start),
                    "exact_pixels": int(np.sum(ours == ref_clip)),
                    "total_pixels": int(ours.size),
                    "equal_frames": int(
                        np.sum(np.all(ours == ref_clip, axis=(1, 2)))
                    ),
                    "max_pixel_mismatch_frames": int(
                        np.sum(np.any(ours != ref_clip, axis=(1, 2)))
                    ),
                }
            role_parity = {
                "hook_vs_plain_binary_exact": bool(bin_match),
                "hook_vs_plain_raw_max_abs_diff": float(raw_diff),
                "hook_vs_plain_gate_stats_match": gate_equal,
                "hook_vs_plain_bank_digest_match": bool(bank_equal),
                "hook_vs_plain_gate_counts_by_clip": gate_counts_match,
                "hook_applied_count": hook_applied_count,
                "plain_last_gate_count": int(plain_last_gate[0]),
                "plain_last_gate_switches": int(plain_last_gate[1]),
                "cme_decisions_equal": bool(
                    hook_applied_count == int(plain_last_gate[1])
                    and captured["gate_stats"] == plain["gate_stats"]
                ),
                "native_base_cache": cache_parity,
                "native_base_cache_reference_exp_id": str(
                    task_spec.get("exp_id", "")
                ),
                "native_base_cache_reference_match": bool(
                    cache_reference_match
                ),
            }
            all_parity[f"{pair['pair_id']}:{role}"] = role_parity
            frame_rows = _target_metrics(
                frames=captured["frames"],
                pair=pair,
                caption_role=role,
                frame_start=0,
                frame_end=end,
                masks_a=masks_a,
                masks_b=masks_b,
                gt_a=gt_a,
                gt_b=gt_b,
            )
            frame_rows_by_pos = {
                int(item["frame_pos"]): item for item in frame_rows
            }
            # Store compact absolute-frame JSON for the complete arrived
            # history. All rows carry dual-path candidates, labels and
            # native output; is_target_clip marks the pre-registered clip.
            for frame in range(end):
                rec = captured["frames"].get(frame, {})
                plain_bank = plain["bank"].get(frame)
                row = {
                    "pair_id": pair["pair_id"],
                    "task": task_index,
                    "video": video,
                    "caption_role": role,
                    "frame_pos": frame,
                    "is_target_clip": bool(start <= frame < end),
                    "capture_present": bool(rec),
                    "cme_applied": bool(rec.get("cme_applied", False)),
                    "bank_entry_digest": (
                        plain_bank.get("digest")
                        if plain_bank is not None
                        else None
                    ),
                    "bank_entry": plain_bank,
                }
                frow = frame_rows_by_pos.get(frame)
                if frow is not None:
                    row.update(
                        {
                            k: v
                            for k, v in frow.items()
                            if k
                            not in {
                                "frame_pos",
                                "caption_role",
                                "bank_entry",
                            }
                        }
                    )
                all_rows.append(row)
            _save_raw(
                full_path,
                cap=captured["capture"],
                frames=captured["frames"],
                plain=plain,
                frame_end=end,
                pair=pair,
                caption_role=role,
                gt_a=gt_a,
                gt_b=gt_b,
                masks_a=masks_a,
                masks_b=masks_b,
            )
            pair_report["caption_runs"][role] = {
                "caption": caption,
                "parity": role_parity,
                "frame_rows": frame_rows,
                "target_rows": [
                    row
                    for row in frame_rows
                    if start <= int(row["frame_pos"]) < end
                ],
                "raw_file": str(full_path),
                "gate_stats": captured["gate_stats"],
            }
            if not args.skip_prefix and role in ("primary", "alternate"):
                prefixes = {
                    8,
                    16,
                    24,
                    start,
                    max(0, end - 4),
                    end,
                }
                for prefix in sorted(p for p in prefixes if p > 0 and p <= end):
                    short = _run_sequence(
                        model,
                        video=video,
                        exp_id=exp_id,
                        caption=caption,
                        prefix_end=prefix,
                        target_start=None,
                        target_end=None,
                        capture=False,
                        store_raw=False,
                    )
                    # Compare complete-history native outputs/banks on
                    # already-arrived frames; inside a partial last clip,
                    # bidirectional clip context may legitimately differ.
                    boundary = prefix % 8 == 0 or prefix == end
                    compare_end = prefix if boundary else prefix - (prefix % 8)
                    binary_all_equal = all(
                        np.array_equal(
                            plain["frames"][f]["final_binary96"],
                            short["frames"][f]["final_binary96"],
                        )
                        for f in range(prefix)
                    )
                    binary_complete_equal = all(
                        np.array_equal(
                            plain["frames"][f]["final_binary96"],
                            short["frames"][f]["final_binary96"],
                        )
                        for f in range(compare_end)
                    )
                    bank_equal_prefix = all(
                        plain["bank"].get(f, {}).get("digest")
                        == short["bank"].get(f, {}).get("digest")
                        for f in range(prefix)
                    )
                    pair_report["prefix_parity"].setdefault(role, {})[
                        str(prefix)
                    ] = {
                        "boundary": bool(boundary),
                        "compared_frames": int(compare_end),
                        "binary_all_arrived_frames_equal": bool(
                            binary_all_equal
                        ),
                        "binary_complete_clip_frames_equal": bool(
                            binary_complete_equal
                        ),
                        "bank_complete_frames_equal": bool(bank_equal_prefix),
                        "gate_stats": short["gate_stats"],
                    }
                    del short
                    torch.cuda.empty_cache()
            del captured, plain
            torch.cuda.empty_cache()

        all_pair_reports[pair["pair_id"]] = pair_report
        print(
            json.dumps(
                {
                    "pair": pair["pair_id"],
                    "done": pair_order + 1,
                    "total": len(selected),
                    "elapsed_s": round(time.monotonic() - started, 2),
                }
            ),
            flush=True,
        )

    suffix = f"shard{args.shard_index}"
    (args.output_dir / f"prefix5_{suffix}.json").write_text(
        json.dumps(
            {
                "shard": args.shard_index,
                "pairs": all_pair_reports,
                "parity": all_parity,
                "rows": all_rows,
            },
            indent=2,
        )
        + "\n"
    )
    with (args.output_dir / f"perframe_{suffix}.jsonl").open("w") as handle:
        for row in all_rows:
            handle.write(json.dumps(row) + "\n")
    print(
        json.dumps(
            {
                "shard": args.shard_index,
                "pairs": len(all_pair_reports),
                "rows": len(all_rows),
                "output": str(args.output_dir / f"prefix5_{suffix}.json"),
                "elapsed_s": round(time.monotonic() - started, 2),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
