#!/usr/bin/env python3
"""Read-only full793 same-forward native/M/L SAMWISE audit."""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.machinery
import importlib.util
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_HOME", "/mnt/data0/qiaomai/Documents/cache/hf")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault(
    "GPT2_BPE_DIR", "/mnt/data0/qiaomai/Documents/assets/gpt2_bpe"
)
os.environ["SAMWISE_GATE_STATS"] = "1"
os.environ["SAMWISE_ANCHOR_MODE"] = "clip"
os.environ.setdefault("SAMWISE_TEXT_TOKENS", "1")
os.environ["SAMWISE_TEXT_SKIP_CLS"] = "0"
os.environ["SAMWISE_TEXT_POOL"] = "0"

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from pycocotools import mask as cocomask  # noqa: E402


ROOT = Path("/mnt/data0/qiaomai/Documents")
CODE = ROOT / "code/SAMWISE"
DATA = ROOT / "data/MeViS_v1/valid_u"
WEIGHT = ROOT / "weights/samwise_mevis.pth"
BASELINE_SNAPSHOT = CODE / "models/samwise.py.bak_causalprompt_20261207"
BASELINE_SNAPSHOT_SHA = (
    "c90f62e4be64c45fc0d304dc1563b32793bc29c1c68771d6dde4f3126f03a928"
)
REFERENCE = {
    "n_expr": 793,
    "n_expression_frames": 49836,
    "J": 53.78649791927909,
    "F": 60.31652978104045,
    "JF": 57.051513850159765,
}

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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _plane(logits: torch.Tensor) -> torch.Tensor:
    value = logits.detach().float()
    while value.ndim > 2 or (value.ndim == 2 and value.shape[0] == 1):
        if value.ndim == 2:
            break
        if value.shape[0] != 1:
            raise RuntimeError(("non-singleton mask tensor", tuple(value.shape)))
        value = value[0]
    if value.ndim != 2:
        raise RuntimeError(("mask plane shape", tuple(value.shape)))
    return value


def _binary_original(
    logits: torch.Tensor, oh: int, ow: int, threshold: float
) -> tuple[np.ndarray, np.ndarray, float]:
    plane = _plane(logits)
    up = F.interpolate(
        plane[None, None],
        size=(int(oh), int(ow)),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    prob = torch.sigmoid(up)
    bin_tensor = prob > float(threshold)
    binary = bin_tensor.cpu().numpy().astype(bool)
    confidence = (
        float(prob[bin_tensor].mean().cpu())
        if bool(bin_tensor.any())
        else 0.0
    )
    p96 = F.interpolate(
        plane[None, None],
        size=(96, 96),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    logits96 = p96.cpu().numpy()
    b96_native = plane > 0
    b96 = (
        F.interpolate(
            b96_native[None, None].float(),
            size=(96, 96),
            mode="nearest",
        )[0, 0]
        > 0.5
    ).cpu().numpy().astype(bool)
    return binary, b96, confidence


def _snapshot_state(model):
    had, values = {}, {}
    for name in STATE_ATTRS:
        had[name] = hasattr(model, name)
        if had[name]:
            values[name] = getattr(model, name)
    return {
        "had": had,
        "values": values,
        "bank_keys": tuple(sorted(model.memory_bank.keys())),
        "last_frame_cme_applied": int(model.last_frame_cme_applied),
    }


def _restore_state(model, snapshot) -> None:
    for name in STATE_ATTRS:
        if snapshot["had"][name]:
            setattr(model, name, snapshot["values"][name])
        elif hasattr(model, name):
            delattr(model, name)
    if tuple(sorted(model.memory_bank.keys())) != snapshot["bank_keys"]:
        raise RuntimeError("observed no-memory branch changed memory_bank keys")
    model.last_frame_cme_applied = snapshot["last_frame_cme_applied"]


class ControlledMemoryBank(dict):
    """Causal consensus-write wrapper around SAMWISE's native bank dict."""

    def __init__(self, owner, initial=None):
        super().__init__()
        self._owner = owner
        if initial:
            for key, value in initial.items():
                super().__setitem__(key, value)

    def __setitem__(self, key, value):
        owner = self._owner
        mode = getattr(owner, "_cmc_mode", "none")
        if mode == "skip_conflict":
            frames = getattr(owner, "_audit_clip_frames", None)
            idx = int(key)
            if frames is not None and 0 <= idx < len(frames):
                abs_frame = int(frames[idx])
            else:
                abs_frame = idx
            allow = getattr(owner, "_cmc_allow_writes", {}).get(
                abs_frame, True
            )
            if not allow:
                owner._cmc_skipped_writes = (
                    int(getattr(owner, "_cmc_skipped_writes", 0)) + 1
                )
                return
        super().__setitem__(key, value)


def install_cmc_memory_bank(model, mode: str) -> None:
    model._cmc_mode = str(mode)
    model._cmc_allow_writes = {}
    model._cmc_skipped_writes = 0
    if mode == "none" or isinstance(model.memory_bank, ControlledMemoryBank):
        return
    base_class = model.__class__

    class CMCControlledModel(base_class):
        def __setattr__(self, name, value):
            if (
                name == "memory_bank"
                and isinstance(value, dict)
                and not isinstance(value, ControlledMemoryBank)
            ):
                value = ControlledMemoryBank(self, value)
            super().__setattr__(name, value)

    model.__class__ = CMCControlledModel
    model.memory_bank = ControlledMemoryBank(model, model.memory_bank)


def load_baseline_model(device: str = "cuda"):
    import opts
    from util.misc import on_load_checkpoint

    parser = opts.get_args_parser()
    parser.set_defaults(
        resume=str(WEIGHT),
        device=device,
        max_size=1024,
        eval_clip_window=8,
        num_workers=0,
        threshold=0.5,
        mevis_path=str(ROOT / "data/MeViS_v1"),
        split="valid_u",
        HSA=True,
        HSA_patch_size=[8, 4, 2],
        use_cme_head=True,
        gate_bias=0.0,
        switch_mem="reweight",
        reweight_scale=10.0,
        cme_decision_window=4,
        gate_ema=0.9,
        hard_kappa=3.0,
        hard_beta=1.0,
        hard_target=8.0,
        union_tau=0.0,
        silh_ema=0.0,
        silh_theta=0.0,
        silh_alpha=4.0,
        mem_tau=0.0,
        mem_fps=0.0,
        purge_every=0,
        purge_keep=1,
        fix_lowres_switch=False,
        gate_lr_ckpt="",
        gate_lr_bias=0.0,
        gate_temp=1.0,
        stc=False,
        ssa=False,
        ssa_ckpt="",
        move=False,
        move_where="both",
        move_G=32,
        move_gamma=1.0,
        motion_prompt=False,
        move_K=4,
        move_K2=2,
        flow_dir=None,
        gpcs=False,
        gpcs_G=6,
        gpcs_multimask=3,
        gpcs_tau=0.5,
        gpcs_margin=0.0,
        gpcs_win=1,
        gpcs_win_decay=0.0,
        gpcs_brake=False,
        gpcs_iou0_thr=0.0,
        gpcs_set=False,
    )
    args, _ = parser.parse_known_args([])

    module_name = "models.samwise_native_baseline_snapshot"
    loader = importlib.machinery.SourceFileLoader(
        module_name, str(BASELINE_SNAPSHOT)
    )
    spec = importlib.util.spec_from_loader(module_name, loader)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load baseline snapshot module")
    baseline_module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = baseline_module
    spec.loader.exec_module(baseline_module)

    with torch.serialization.safe_globals([argparse.Namespace]):
        model = baseline_module.build_samwise(args).to(device)
    ckpt = torch.load(str(WEIGHT), map_location="cpu", weights_only=False)
    state = ckpt["model"]
    if list(state.keys())[0].startswith("module."):
        state = {k.removeprefix("module."): v for k, v in state.items()}
    ckpt = on_load_checkpoint(model, {"model": state})
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()
    return model, args


class DualObserver:
    def __init__(self, model, rescore_candidates=False):
        self.model = model
        self.masks: dict[int, dict] = {}
        self.meta: dict[int, dict] = {}
        self.native_cme_frames: set[int] = set()
        self.observed_l_frames: set[int] = set()
        self.applied_frames: set[int] = set()
        self.cme_logits: dict[int, np.ndarray] = {}
        self.originals = {}
        self.hook = None
        self._in_observation = False
        self.clip_full_gpu = None
        self.clip_valid_cpu = None
        self.rescore_candidates = bool(rescore_candidates)

    def _capture(self, branch: str, frame: int, output) -> None:
        if output is None or output.masks is None:
            raise RuntimeError(("missing branch mask", branch, frame))
        # Clone before any later in-place CME modification.
        self.masks.setdefault(int(frame), {})[branch] = (
            output.masks.detach().float().clone()
        )
        if output.pix_feat_with_mem is not None:
            self.masks[int(frame)][f"{branch}_pix"] = (
                output.pix_feat_with_mem.detach().float().clone()
            )
        meta = self.meta.setdefault(int(frame), {})
        for name in ("obj_ptr", "early_obj_ptr"):
            value = getattr(output, name, None)
            meta[f"{branch}_{name}"] = (
                value.detach().float().cpu().reshape(-1).numpy()
                if value is not None
                else None
            )
        try:
            meta[f"{branch}_obj_score"] = (
                float(output.object_score_logits.detach().float().mean().cpu())
                if output.object_score_logits is not None
                else None
            )
        except Exception:
            meta[f"{branch}_obj_score"] = None
        try:
            meta[f"{branch}_iou_pred"] = (
                float(output.ious.detach().float().mean().cpu())
                if output.ious is not None
                else None
            )
        except Exception:
            meta[f"{branch}_iou_pred"] = None
        if branch == "l" and "m" in self.masks.get(int(frame), {}):
            m_mask = _plane(self.masks[int(frame)]["m"]) > 0
            l_mask = _plane(output.masks) > 0
            inter = int((m_mask & l_mask).sum().item())
            union = int((m_mask | l_mask).sum().item())
            iou = 1.0 if union == 0 else float(inter / union)
            meta["cmc_agree_iou"] = iou
            self.model._cmc_allow_writes[int(frame)] = bool(
                iou >= 0.5 or union == 0
            )

    def __enter__(self):
        model = self.model
        if not hasattr(model, "_cmc_allow_writes"):
            model._cmc_allow_writes = {}
        self.originals = {
            "w": model.compute_decoder_out_w_mem,
            "n": model.compute_decoder_out_no_mem,
            "apply": model.apply_decision,
            "early": model._early_fusion_stage,
        }
        original_w = self.originals["w"]
        original_n = self.originals["n"]
        original_apply = self.originals["apply"]
        original_early = self.originals["early"]

        def early_wrapper(T, samples, txt, attention_mask):
            vis, state, full = original_early(
                T, samples, txt, attention_mask
            )
            self.clip_full_gpu = (
                full.detach() if torch.is_tensor(full) else None
            )
            self.clip_valid_cpu = (
                (~attention_mask).detach().bool().cpu()
                if torch.is_tensor(attention_mask)
                else None
            )
            return vis, state, full

        def w_wrapper(
            backbone_out, idx, memory_idx, memory_bank, motion=None
        ):
            out = original_w(
                backbone_out,
                idx,
                memory_idx,
                memory_bank,
                motion=motion,
            )
            clip_frames = getattr(model, "_audit_clip_frames", None)
            current_feats = backbone_out.get_current_feats(idx)
            f0 = current_feats[-1].detach().float().clone()
            local_index = int(idx)
            if (
                clip_frames is not None
                and 0 <= local_index < len(clip_frames)
            ):
                audit_frame = int(clip_frames[local_index])
            else:
                audit_frame = int(memory_idx)
            # The original baseline uses relative memory_idx=0 for T==1.
            # Preserve that behavior for the model, but key observations by
            # the real absolute frame id in the current clip.
            self.masks.setdefault(audit_frame, {})["_raw_f0"] = f0
            model._last_audit_frame = audit_frame
            self._capture("m", audit_frame, out)
            state = backbone_out.state[idx]
            if torch.is_tensor(state):
                with torch.no_grad():
                    state_f = state.detach().float()
                    if state_f.ndim <= 1:
                        text_in = state_f.reshape(1, -1)
                        prompt = model.sam.sam_prompt_encoder._embed_text(
                            text_in
                        ).reshape(-1)
                    else:
                        text_in = state_f.reshape(
                            1, *state_f.shape
                        )
                        prompt = (
                            model.sam.sam_prompt_encoder._embed_text(text_in)
                            .mean(dim=1)
                            .reshape(-1)
                        )
                self.meta[audit_frame]["prompt_cls"] = (
                    prompt.detach()
                    .float()
                    .cpu()
                    .reshape(-1)
                    .numpy()
                )
            will_call_native_n = bool(
                model.use_cme_head
                and memory_idx - model.last_frame_cme_applied
                >= model.cme_decision_window - 1
                and memory_idx > model.cme_decision_window
            )
            if will_call_native_n:
                self.native_cme_frames.add(audit_frame)
            observed = None
            if (not will_call_native_n) or self.rescore_candidates:
                snapshot = _snapshot_state(model)
                self._in_observation = True
                try:
                    with torch.no_grad():
                        observed = original_n(
                            backbone_out, idx, motion=motion
                        )
                    if not will_call_native_n:
                        self._capture("l", audit_frame, observed)
                        self.observed_l_frames.add(audit_frame)
                finally:
                    self._in_observation = False
                _restore_state(model, snapshot)
            if self.rescore_candidates and observed is not None:
                with torch.no_grad():
                    high_res = backbone_out.get_high_res_features(
                        current_feats
                    )
                    pix_nomem = (
                        current_feats[-1] + model.sam.no_mem_embed
                    ).permute(1, 2, 0).view(1, 256, 64, 64)
                    text_cls = backbone_out.state[idx:idx + 1]

                    def rescore(candidate):
                        result = model.sam._forward_sam_heads(
                            backbone_features=pix_nomem,
                            text_inputs=text_cls,
                            mask_inputs=candidate.low_res_masks,
                            high_res_features=high_res,
                            multimask_output=False,
                        )
                        a = candidate.low_res_masks > 0
                        b = result.low_res_masks > 0
                        inter = int((a & b).sum().item())
                        union = int((a | b).sum().item())
                        rec_iou = 1.0 if union == 0 else inter / union
                        delta = float(
                            (
                                torch.sigmoid(
                                    result.low_res_masks.float()
                                )
                                - torch.sigmoid(
                                    candidate.low_res_masks.float()
                                )
                            )
                            .abs()
                            .mean()
                            .item()
                        )
                        return {
                            "rec_iou": rec_iou,
                            "delta": delta,
                            "iou_pred": (
                                float(result.ious.mean().item())
                                if result.ious is not None
                                else 0.0
                            ),
                            "obj_score": (
                                float(
                                    result.object_score_logits.mean().item()
                                )
                                if result.object_score_logits is not None
                                else 0.0
                            ),
                        }

                    for branch, candidate in (
                        ("m", out),
                        ("l", observed),
                    ):
                        values = rescore(candidate)
                        for name, value in values.items():
                            self.meta.setdefault(audit_frame, {})[
                                f"rescore_{branch}_{name}"
                            ] = value
            return out

        def n_wrapper(backbone_out, idx, motion=None):
            out = original_n(backbone_out, idx, motion=motion)
            frame = getattr(model, "_last_audit_frame", None)
            if frame is not None:
                self._capture("l", int(frame), out)
            return out

        def apply_wrapper(*args, **kwargs):
            frame = getattr(model, "_last_audit_frame", None)
            if frame is not None:
                self.applied_frames.add(int(frame))
            return original_apply(*args, **kwargs)

        def cme_hook(_module, _inputs, output):
            frame = getattr(model, "_last_audit_frame", None)
            if frame is not None and not self._in_observation:
                self.cme_logits[int(frame)] = (
                    output.detach().float().cpu().reshape(-1).numpy()
                )

        model.compute_decoder_out_w_mem = w_wrapper
        model.compute_decoder_out_no_mem = n_wrapper
        model.apply_decision = apply_wrapper
        model._early_fusion_stage = early_wrapper
        self.hook = model.conditional_memory_encoder.register_forward_hook(
            cme_hook
        )
        return self

    def pop_clip(self, frames: list[int], oh: int, ow: int, threshold: float):
        def pool(feat, weight):
            if feat is None:
                return None
            value = feat
            if value.ndim == 4:
                if value.shape[0] != 1:
                    raise RuntimeError(("pool batch shape", tuple(value.shape)))
                value = value[0]
            if value.ndim != 3:
                raise RuntimeError(("pool feature shape", tuple(value.shape)))
            denom = float(weight.sum().item())
            if denom <= 1e-8:
                return np.zeros(256, dtype=np.float32)
            return (
                (value * weight[None]).sum(dim=(1, 2)) / denom
            ).detach().cpu().numpy()

        def cosine(a, b):
            if a is None or b is None:
                return 0.0
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            return 0.0 if denom <= 1e-8 else float(np.dot(a, b) / denom)

        def grid_patches(f0, weight):
            if f0 is None:
                return np.zeros((64, 256), dtype=np.float32)
            value = f0.detach().float()
            if value.ndim == 3 and value.shape[1] == 1:
                value = value[:, 0, :]
            elif value.ndim == 3 and value.shape[0] == 1:
                value = value[0]
            if value.ndim != 2 or value.shape[1] != 256:
                raise RuntimeError(("grid feature shape", tuple(value.shape)))
            side = int(math.isqrt(value.shape[0]))
            if side * side != value.shape[0]:
                raise RuntimeError(("non-square grid", value.shape[0]))
            feat = value.reshape(side, side, 256)
            feat64 = F.interpolate(
                feat.permute(2, 0, 1)[None],
                size=(64, 64),
                mode="bilinear",
                align_corners=False,
            )[0].permute(1, 2, 0)
            patches = []
            for gy in range(8):
                for gx in range(8):
                    wc = weight[
                        gy * 8:(gy + 1) * 8,
                        gx * 8:(gx + 1) * 8,
                    ]
                    fc = feat64[
                        gy * 8:(gy + 1) * 8,
                        gx * 8:(gx + 1) * 8,
                        :,
                    ]
                    denom = float(wc.sum().item())
                    if denom <= 1e-8:
                        patches.append(
                            torch.zeros(
                                256,
                                device=value.device,
                                dtype=value.dtype,
                            )
                        )
                    else:
                        patches.append(
                            (fc * wc[:, :, None]).sum(dim=(0, 1))
                            / denom
                        )
            return torch.stack(patches, dim=0).cpu().numpy().astype(
                np.float32
            )

        out = {}
        for frame in frames:
            data = self.masks.pop(frame)
            m_full, m96, m_conf = _binary_original(
                data["m"], oh, ow, threshold
            )
            l_full, l96, l_conf = _binary_original(
                data["l"], oh, ow, threshold
            )
            wm = F.interpolate(
                torch.from_numpy(m96).float()[None, None],
                size=(64, 64),
                mode="bilinear",
                align_corners=False,
            )[0, 0].cuda()
            wl = F.interpolate(
                torch.from_numpy(l96).float()[None, None],
                size=(64, 64),
                mode="bilinear",
                align_corners=False,
            )[0, 0].cuda()
            mpix = data.get("m_pix")
            npix = data.get("l_pix")
            m_M = pool(mpix, wm)
            m_L = pool(mpix, wl)
            n_M = pool(npix, wm)
            n_L = pool(npix, wl)
            raw_f0 = data.get("_raw_f0")
            m_patches = grid_patches(raw_f0, wm)
            l_patches = grid_patches(raw_f0, wl)
            meta = self.meta.pop(frame, {})
            meta.update(
                {
                    "cos_mem_own_nomem_own": cosine(m_M, n_L),
                    "cos_memM_vs_memL": cosine(m_M, m_L),
                    "cos_nomemM_vs_nomemL": cosine(n_M, n_L),
                    "cos_memM_vs_nomemM": cosine(m_M, n_M),
                    "cos_memL_vs_nomemL": cosine(m_L, n_L),
                }
            )
            meta["cmc_write_allowed"] = bool(
                self.model._cmc_allow_writes.get(frame, True)
            )
            out[frame] = {
                "m_full": m_full,
                "l_full": l_full,
                "m96": m96,
                "l96": l96,
                "m_confidence": m_conf,
                "l_confidence": l_conf,
                "meta": meta,
                "pooled_vectors": {
                    "m_mem": m_M,
                    "m_nomem": n_M,
                    "l_mem": m_L,
                    "l_nomem": n_L,
                    "m_patches": m_patches,
                    "l_patches": l_patches,
                },
            }
        return out

    def __exit__(self, exc_type, exc, tb):
        model = self.model
        model.compute_decoder_out_w_mem = self.originals["w"]
        model.compute_decoder_out_no_mem = self.originals["n"]
        model.apply_decision = self.originals["apply"]
        model._early_fusion_stage = self.originals["early"]
        if self.hook is not None:
            self.hook.remove()
            self.hook = None
        return False

    def clip_prompt_tokens(self):
        if self.clip_full_gpu is None or self.clip_valid_cpu is None:
            return None, None
        with torch.no_grad():
            prompt = self.model.sam.sam_prompt_encoder._embed_text(
                self.clip_full_gpu.float()
            )
        if prompt.ndim != 3:
            raise RuntimeError(("clip prompt shape", tuple(prompt.shape)))
        if prompt.shape[0] == 1:
            prompt = prompt[0]
        elif prompt.shape[1] == 1:
            prompt = prompt[:, 0]
        else:
            raise RuntimeError(("clip prompt batch", tuple(prompt.shape)))
        valid = self.clip_valid_cpu
        if valid.ndim == 2 and valid.shape[0] == 1:
            valid = valid[0]
        return (
            prompt.detach().float().cpu().half().numpy(),
            valid.numpy().astype(bool),
        )


def _decode_gt_full(mask_dict, anno_ids: list, frame: int, oh: int, ow: int):
    gt = np.zeros((int(oh), int(ow)), dtype=bool)
    for anno_id in anno_ids:
        rle = mask_dict[str(anno_id)][frame]
        if rle is not None:
            gt |= cocomask.decode(rle).astype(bool)
    return gt


def _mask96(mask: np.ndarray) -> np.ndarray:
    return cv2.resize(
        mask.astype(np.uint8),
        (96, 96),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)


def _pack96(masks: list[np.ndarray]) -> np.ndarray:
    arr = np.stack(masks, axis=0).reshape(len(masks), -1)
    return np.packbits(arr.astype(np.uint8), axis=-1)


def _weighted_frame_oracle(
    frame_jf: dict[str, np.ndarray],
    n: int,
    clip_size: int = 8,
):
    frame_best = np.maximum.reduce(
        [frame_jf["m"], frame_jf["l"], frame_jf["native"]]
    )
    clip_values = []
    clip_choices = []
    for start in range(0, n, clip_size):
        end = min(n, start + clip_size)
        means = {
            key: float(frame_jf[key][start:end].mean())
            for key in ("m", "l", "native")
        }
        choice = max(means, key=means.get)
        clip_choices.append(choice)
        clip_values.extend([means[choice]] * (end - start))
    return {
        "frame_oracle_jf": float(frame_best.mean()),
        "clip_oracle_jf": float(np.mean(clip_values)),
        "clip_choices": clip_choices,
    }


def _video_assignments(meta: dict, shard_index: int, shard_count: int):
    video_work = []
    for video, info in meta.items():
        n_frames = len(info["frames"])
        n_expr = len(info["expressions"])
        video_work.append((n_frames * n_expr, video))
    video_work.sort(key=lambda pair: (-pair[0], pair[1]))
    loads = [0] * shard_count
    assigned = [[] for _ in range(shard_count)]
    for work, video in video_work:
        idx = min(range(shard_count), key=lambda i: loads[i])
        assigned[idx].append(video)
        loads[idx] += work
    return assigned[shard_index], loads[shard_index]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit-expressions", type=int, default=0)
    parser.add_argument("--only-list", type=Path, default=None)
    parser.add_argument("--split", default="valid_u", choices=["train", "valid_u"])
    parser.add_argument(
        "--cmc-mode",
        default="none",
        choices=["none", "skip_conflict"],
    )
    parser.add_argument("--text-tokens", type=int, default=1)
    parser.add_argument("--text-skip-cls", action="store_true")
    parser.add_argument("--text-pool", action="store_true")
    parser.add_argument("--rescore-candidates", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    os.environ["SAMWISE_TEXT_TOKENS"] = str(max(1, args.text_tokens))
    os.environ["SAMWISE_TEXT_SKIP_CLS"] = (
        "1" if args.text_skip_cls else "0"
    )
    os.environ["SAMWISE_TEXT_POOL"] = "1" if args.text_pool else "0"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "expressions").mkdir(exist_ok=True)

    visible = [
        x.strip()
        for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if x.strip()
    ]
    if not visible or any(x not in {"1", "2", "3"} for x in visible):
        raise RuntimeError("use only physical GPU 1/2/3")
    if sha256(BASELINE_SNAPSHOT) != BASELINE_SNAPSHOT_SHA:
        raise RuntimeError("baseline samwise snapshot sha mismatch")

    sys.path.insert(0, str(CODE))
    os.chdir(str(CODE))
    import opts  # noqa: F401
    from datasets.transform_utils import VideoEvalDataset
    from tools.metrics import db_eval_boundary, db_eval_iou

    torch.manual_seed(0)
    np.random.seed(0)
    torch.cuda.set_device(0)
    torch.set_num_threads(3)
    data_dir = ROOT / "data/MeViS_v1" / args.split
    meta = json.loads((data_dir / "meta_expressions.json").read_text())["videos"]
    mask_dict = json.loads((data_dir / "mask_dict.json").read_text())

    allowed = None
    if args.only_list is not None:
        allowed = defaultdict(set)
        for line in args.only_list.read_text().splitlines():
            pieces = line.split()
            if len(pieces) >= 2:
                allowed[pieces[0]].add(str(pieces[1]))
    work_meta = {
        video: {
            "frames": info["frames"],
            "expressions": {
                eid: value
                for eid, value in info["expressions"].items()
                if allowed is None or eid in allowed.get(video, set())
            },
        }
        for video, info in meta.items()
        if allowed is None or video in allowed
    }
    video_list, assigned_work = _video_assignments(
        work_meta, args.shard_index, args.shard_count
    )
    tasks = []
    for video in video_list:
        info = meta[video]
        for eid, expression in info["expressions"].items():
            if allowed is not None and eid not in allowed.get(video, set()):
                continue
            tasks.append(
                {
                    "video": video,
                    "eid": str(eid),
                    "exp": str(expression["exp"]),
                    "anno_id": [int(x) for x in expression["anno_id"]],
                }
            )
    if args.limit_expressions:
        tasks = tasks[: args.limit_expressions]

    model, model_args = load_baseline_model("cuda")
    install_cmc_memory_bank(model, args.cmc_mode)
    model._gate_stats = [0, 0]
    started = time.monotonic()
    expr_rows = []
    frame_rows = []
    video_cache = {}

    for task_no, task in enumerate(tasks):
        video, eid, exp, anno_ids = (
            task["video"],
            task["eid"],
            task["exp"],
            task["anno_id"],
        )
        frames = meta[video]["frames"]
        n_frames = len(frames)
        if video not in video_cache:
            video_cache.clear()
            dataset = VideoEvalDataset(
                str(data_dir / "JPEGImages" / video),
                frames,
                max_size=int(model_args.max_size),
            )
            video_cache[video] = (
                [dataset[index][0] for index in range(n_frames)],
                int(dataset.origin_h),
                int(dataset.origin_w),
            )
        image_list, oh, ow = video_cache[video]

        # Force expression reset exactly as the baseline forward does when
        # frame_ids starts at 0.
        captured_masks = {}
        if hasattr(model, "memory_bank"):
            model.memory_bank = {}
            model.last_frame_cme_applied = 0
        captures = {
            "m_full": [],
            "l_full": [],
            "native_full": [],
            "m96": [],
            "l96": [],
            "native96": [],
            "m_conf": [],
            "l_conf": [],
            "native_conf": [],
            "gt96": [],
        }
        frame_meta = {}
        pooled_frames = {
            "m_mem": [],
            "m_nomem": [],
            "l_mem": [],
            "l_nomem": [],
            "prompt_cls": [],
        }
        obs = DualObserver(
            model, rescore_candidates=args.rescore_candidates
        )
        with obs:
            for start in range(0, n_frames, 8):
                end = min(n_frames, start + 8)
                images = torch.stack(image_list[start:end]).cuda()
                target = {
                    "size": torch.as_tensor(
                        images.shape[-2:], device=images.device
                    ),
                    "frame_ids": list(range(start, end)),
                    "vid": video,
                    "eid": eid,
                }
                model._audit_clip_frames = list(range(start, end))
                with torch.no_grad():
                    output = model([images], [exp], [target])
                native = output["pred_masks"]
                if native.ndim == 4:
                    native = native.squeeze(1)
                elif native.ndim != 3:
                    raise RuntimeError(("native mask shape", tuple(native.shape)))
                frame_list = list(range(start, end))
                for local, frame in enumerate(frame_list):
                    native_full, native96, native_conf = _binary_original(
                        native[local], oh, ow, args.threshold
                    )
                    captured_masks[frame] = {
                        "native_full": native_full,
                        "native96": native96,
                        "native_conf": native_conf,
                    }
                clip_capture = obs.pop_clip(
                    frame_list, oh, ow, args.threshold
                )
                for frame in frame_list:
                    captured_masks[frame]["m_full"] = clip_capture[frame][
                        "m_full"
                    ]
                    captured_masks[frame]["m96"] = clip_capture[frame]["m96"]
                    captured_masks[frame]["l_full"] = clip_capture[frame][
                        "l_full"
                    ]
                    captured_masks[frame]["l96"] = clip_capture[frame]["l96"]
                    captured_masks[frame]["m_conf"] = clip_capture[frame][
                        "m_confidence"
                    ]
                    captured_masks[frame]["l_conf"] = clip_capture[frame][
                        "l_confidence"
                    ]
                    frame_meta[frame] = clip_capture[frame]["meta"]
                    vectors = clip_capture[frame]["pooled_vectors"]
                    for name in ("m_mem", "m_nomem", "l_mem", "l_nomem"):
                        pooled_frames[name].append(vectors[name])
                    prompt_cls = frame_meta[frame].get("prompt_cls")
                    pooled_frames["prompt_cls"].append(
                        prompt_cls
                        if prompt_cls is not None
                        else np.zeros(256, dtype=np.float32)
                    )
                del output, native, images, clip_capture
                torch.cuda.empty_cache()

        gts = []
        for frame in range(n_frames):
            gts.append(_decode_gt_full(mask_dict, anno_ids, frame, oh, ow))
            captures["gt96"].append(_mask96(gts[-1]))
            for branch in ("m", "l", "native"):
                captures[f"{branch}_full"].append(
                    captured_masks[frame][f"{branch}_full"]
                )
                captures[f"{branch}96"].append(
                    captured_masks[frame][f"{branch}96"]
                )
            captures["m_conf"].append(captured_masks[frame]["m_conf"])
            captures["l_conf"].append(captured_masks[frame]["l_conf"])
            captures["native_conf"].append(
                captured_masks[frame]["native_conf"]
            )
        gt_arr = np.stack(gts)
        branch_metrics = {}
        for branch in ("m", "l", "native"):
            pred_arr = np.stack(captures[f"{branch}_full"])
            j_vec = db_eval_iou(gt_arr, pred_arr)
            f_vec = db_eval_boundary(gt_arr, pred_arr)
            jf_vec = 0.5 * (j_vec + f_vec) * 100.0
            branch_metrics[branch] = {
                "j_vec": j_vec,
                "f_vec": f_vec,
                "jf_vec": jf_vec,
                "J": float(j_vec.mean() * 100.0),
                "F": float(f_vec.mean() * 100.0),
                "JF": float(jf_vec.mean()),
            }
        frame_oracle = _weighted_frame_oracle(
            {b: branch_metrics[b]["jf_vec"] for b in ("m", "l", "native")},
            n_frames,
        )
        expr_oracle = max(
            branch_metrics[b]["JF"] for b in ("m", "l", "native")
        )

        gt_present = gt_arr.reshape(n_frames, -1).any(axis=1)
        gt_area = gt_arr.reshape(n_frames, -1).sum(axis=1)
        area_total = float(oh * ow)
        correct = {
            b: branch_metrics[b]["j_vec"] >= 0.5
            for b in ("m", "l", "native")
        }
        nonempty = {
            b: np.stack(captures[f"{b}_full"]).reshape(n_frames, -1).any(axis=1)
            for b in ("m", "l", "native")
        }
        m_l_iou96 = []
        for frame in range(n_frames):
            a, b = captures["m96"][frame], captures["l96"][frame]
            inter = int((a & b).sum())
            union = int((a | b).sum())
            m_l_iou96.append(1.0 if union == 0 else inter / union)
        m_l_iou96 = np.asarray(m_l_iou96)
        native_m_exact = sum(
            np.array_equal(
                captures["native96"][frame], captures["m96"][frame]
            )
            for frame in range(n_frames)
        )

        expr_record = {
            "video": video,
            "exp_id": eid,
            "exp": exp,
            "anno_id": anno_ids,
            "n_frames": n_frames,
            "J_m": branch_metrics["m"]["J"],
            "F_m": branch_metrics["m"]["F"],
            "JF_m": branch_metrics["m"]["JF"],
            "J_l": branch_metrics["l"]["J"],
            "F_l": branch_metrics["l"]["F"],
            "JF_l": branch_metrics["l"]["JF"],
            "J_native": branch_metrics["native"]["J"],
            "F_native": branch_metrics["native"]["F"],
            "JF_native": branch_metrics["native"]["JF"],
            "oracle_expression_jf": expr_oracle,
            "oracle_frame_jf": frame_oracle["frame_oracle_jf"],
            "oracle_clip_jf": frame_oracle["clip_oracle_jf"],
            "clip_choices": frame_oracle["clip_choices"],
            "gt_present_frames": int(gt_present.sum()),
            "gt_empty_frames": int((~gt_present).sum()),
            "m_correct_j05": int(correct["m"].sum()),
            "l_correct_j05": int(correct["l"].sum()),
            "both_correct_j05": int(
                (correct["m"] & correct["l"]).sum()
            ),
            "m_only_j05": int((correct["m"] & ~correct["l"]).sum()),
            "l_only_j05": int((~correct["m"] & correct["l"]).sum()),
            "both_wrong_j05": int((~correct["m"] & ~correct["l"]).sum()),
            "gt_empty_fill_m": int((nonempty["m"] & ~gt_present).sum()),
            "gt_empty_fill_l": int((nonempty["l"] & ~gt_present).sum()),
            "gt_empty_fill_native": int(
                (nonempty["native"] & ~gt_present).sum()
            ),
            "native_m_exact96_frames": int(native_m_exact),
            "cme_invoked_frames": int(
                sum(f in obs.native_cme_frames for f in range(n_frames))
            ),
            "cme_applied_frames": int(
                sum(f in obs.applied_frames for f in range(n_frames))
            ),
            "observed_l_frames": int(
                sum(f in obs.observed_l_frames for f in range(n_frames))
            ),
        }
        expr_rows.append(expr_record)

        expr_npz = args.output_dir / "expressions" / (
            f"{video}__{eid}.npz"
        )
        cme_margin = np.full(n_frames, np.nan, dtype=np.float32)
        for frame in range(n_frames):
            if frame in obs.cme_logits:
                logits = obs.cme_logits[frame]
                if len(logits) >= 2:
                    cme_margin[frame] = float(logits[1] - logits[0])
        np.savez(
            expr_npz,
            frame_ids=np.arange(n_frames, dtype=np.int64),
            gt96_packed=_pack96(captures["gt96"]),
            m96_packed=_pack96(captures["m96"]),
            l96_packed=_pack96(captures["l96"]),
            native96_packed=_pack96(captures["native96"]),
            cme_margin=cme_margin,
            cme_invoked=np.asarray(
                [f in obs.native_cme_frames for f in range(n_frames)],
                dtype=bool,
            ),
            cme_applied=np.asarray(
                [f in obs.applied_frames for f in range(n_frames)],
                dtype=bool,
            ),
            m_obj_ptr=np.stack(
                [
                    (
                        frame_meta[f]["m_obj_ptr"]
                        if frame_meta[f].get("m_obj_ptr") is not None
                        else np.zeros(256, dtype=np.float32)
                    )
                    for f in range(n_frames)
                ]
            ).astype(np.float32),
            l_obj_ptr=np.stack(
                [
                    (
                        frame_meta[f]["l_obj_ptr"]
                        if frame_meta[f].get("l_obj_ptr") is not None
                        else np.zeros(256, dtype=np.float32)
                    )
                    for f in range(n_frames)
                ]
            ).astype(np.float32),
            m_early_obj_ptr=np.stack(
                [
                    (
                        frame_meta[f]["m_early_obj_ptr"]
                        if frame_meta[f].get("m_early_obj_ptr") is not None
                        else np.zeros(256, dtype=np.float32)
                    )
                    for f in range(n_frames)
                ]
            ).astype(np.float32),
            l_early_obj_ptr=np.stack(
                [
                    (
                        frame_meta[f]["l_early_obj_ptr"]
                        if frame_meta[f].get("l_early_obj_ptr") is not None
                        else np.zeros(256, dtype=np.float32)
                    )
                    for f in range(n_frames)
                ]
            ).astype(np.float32),
            m_mem_pooled=np.stack(pooled_frames["m_mem"]).astype(
                np.float32
            ),
            m_nomem_pooled=np.stack(pooled_frames["m_nomem"]).astype(
                np.float32
            ),
            l_mem_pooled=np.stack(pooled_frames["l_mem"]).astype(
                np.float32
            ),
            l_nomem_pooled=np.stack(pooled_frames["l_nomem"]).astype(
                np.float32
            ),
            prompt_cls=np.stack(pooled_frames["prompt_cls"]).astype(
                np.float32
            ),
        )

        for frame in range(n_frames):
            meta_row = frame_meta.get(frame, {})
            row = {
                "video": video,
                "exp_id": eid,
                "exp": exp,
                "frame": frame,
                "n_frames": n_frames,
                "gt_present": bool(gt_present[frame]),
                "gt_area": int(gt_area[frame]),
                "gt_area_frac": float(gt_area[frame] / area_total),
                "m_J": float(branch_metrics["m"]["j_vec"][frame] * 100.0),
                "m_F": float(branch_metrics["m"]["f_vec"][frame] * 100.0),
                "m_JF": float(branch_metrics["m"]["jf_vec"][frame]),
                "l_J": float(branch_metrics["l"]["j_vec"][frame] * 100.0),
                "l_F": float(branch_metrics["l"]["f_vec"][frame] * 100.0),
                "l_JF": float(branch_metrics["l"]["jf_vec"][frame]),
                "native_J": float(
                    branch_metrics["native"]["j_vec"][frame] * 100.0
                ),
                "native_F": float(
                    branch_metrics["native"]["f_vec"][frame] * 100.0
                ),
                "native_JF": float(
                    branch_metrics["native"]["jf_vec"][frame]
                ),
                "m_nonempty": bool(nonempty["m"][frame]),
                "l_nonempty": bool(nonempty["l"][frame]),
                "native_nonempty": bool(nonempty["native"][frame]),
                "m96_area_frac": float(
                    captures["m96"][frame].mean()
                ),
                "l96_area_frac": float(
                    captures["l96"][frame].mean()
                ),
                "native96_area_frac": float(
                    captures["native96"][frame].mean()
                ),
                "m_confidence": float(captures["m_conf"][frame]),
                "l_confidence": float(captures["l_conf"][frame]),
                "native_confidence": float(
                    captures["native_conf"][frame]
                ),
                "m_l_mask_iou96": float(m_l_iou96[frame]),
                "m_obj_score": meta_row.get("m_obj_score"),
                "l_obj_score": meta_row.get("l_obj_score"),
                "m_iou_pred": meta_row.get("m_iou_pred"),
                "l_iou_pred": meta_row.get("l_iou_pred"),
                "rescore_m_rec_iou": meta_row.get(
                    "rescore_m_rec_iou"
                ),
                "rescore_l_rec_iou": meta_row.get(
                    "rescore_l_rec_iou"
                ),
                "rescore_m_delta": meta_row.get("rescore_m_delta"),
                "rescore_l_delta": meta_row.get("rescore_l_delta"),
                "rescore_m_iou_pred": meta_row.get(
                    "rescore_m_iou_pred"
                ),
                "rescore_l_iou_pred": meta_row.get(
                    "rescore_l_iou_pred"
                ),
                "rescore_m_obj_score": meta_row.get(
                    "rescore_m_obj_score"
                ),
                "rescore_l_obj_score": meta_row.get(
                    "rescore_l_obj_score"
                ),
                "cos_mem_own_nomem_own": meta_row.get(
                    "cos_mem_own_nomem_own"
                ),
                "cos_memM_vs_memL": meta_row.get("cos_memM_vs_memL"),
                "cos_nomemM_vs_nomemL": meta_row.get(
                    "cos_nomemM_vs_nomemL"
                ),
                "cos_memM_vs_nomemM": meta_row.get(
                    "cos_memM_vs_nomemM"
                ),
                "cos_memL_vs_nomemL": meta_row.get(
                    "cos_memL_vs_nomemL"
                ),
                "cme_invoked": bool(frame in obs.native_cme_frames),
                "cme_margin": (
                    float(cme_margin[frame])
                    if np.isfinite(cme_margin[frame])
                    else None
                ),
                "cme_applied": bool(frame in obs.applied_frames),
                "observed_l": bool(frame in obs.observed_l_frames),
                "cmc_agree_iou": meta_row.get("cmc_agree_iou"),
                "cmc_write_allowed": meta_row.get("cmc_write_allowed"),
                "m_correct_j05": bool(correct["m"][frame]),
                "l_correct_j05": bool(correct["l"][frame]),
                "native_correct_j05": bool(correct["native"][frame]),
            }
            frame_rows.append(row)

        del captures, captured_masks, gts, gt_arr
        if (task_no + 1) % 10 == 0 or task_no + 1 == len(tasks):
            print(
                json.dumps(
                    {
                        "shard": args.shard_index,
                        "done": task_no + 1,
                        "total": len(tasks),
                        "last": f"{video}__{eid}",
                        "native_JF": expr_record["JF_native"],
                        "elapsed_s": round(time.monotonic() - started, 2),
                    }
                ),
                flush=True,
            )
        torch.cuda.empty_cache()

    suffix = f"shard{args.shard_index}"
    expr_csv = args.output_dir / f"{suffix}_expressions.csv"
    if expr_rows:
        fields = [
            "video",
            "exp_id",
            "exp",
            "anno_id",
            "n_frames",
            "J_m",
            "F_m",
            "JF_m",
            "J_l",
            "F_l",
            "JF_l",
            "J_native",
            "F_native",
            "JF_native",
            "oracle_expression_jf",
            "oracle_frame_jf",
            "oracle_clip_jf",
            "clip_choices",
            "gt_present_frames",
            "gt_empty_frames",
            "m_correct_j05",
            "l_correct_j05",
            "both_correct_j05",
            "m_only_j05",
            "l_only_j05",
            "both_wrong_j05",
            "gt_empty_fill_m",
            "gt_empty_fill_l",
            "gt_empty_fill_native",
            "native_m_exact96_frames",
            "cme_invoked_frames",
            "cme_applied_frames",
            "observed_l_frames",
        ]
        with expr_csv.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in expr_rows:
                out_row = dict(row)
                out_row["anno_id"] = json.dumps(
                    row["anno_id"], separators=(",", ":")
                )
                out_row["clip_choices"] = "".join(
                    {"m": "M", "l": "L", "native": "N"}[x]
                    for x in row["clip_choices"]
                )
                writer.writerow(out_row)
    frame_jsonl = args.output_dir / f"{suffix}_perframe.jsonl"
    with frame_jsonl.open("w") as handle:
        for row in frame_rows:
            handle.write(json.dumps(row) + "\n")

    summary = {
        "shard": args.shard_index,
        "shard_count": args.shard_count,
        "text_tokens": max(1, args.text_tokens),
        "text_skip_cls": bool(args.text_skip_cls),
        "text_pool": bool(args.text_pool),
        "videos_assigned": video_list,
        "assigned_work": int(assigned_work),
        "expressions": len(expr_rows),
        "expression_frames": len(frame_rows),
        "elapsed_s": round(time.monotonic() - started, 2),
        "expression_csv": str(expr_csv),
        "perframe_jsonl": str(frame_jsonl),
    }
    (args.output_dir / f"{suffix}.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
