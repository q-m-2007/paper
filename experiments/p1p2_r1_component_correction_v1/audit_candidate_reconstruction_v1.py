#!/usr/bin/env python3
"""CPU audit: rebuild CCMF masks from P1, K8 and comp_pack."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


DOC = Path("/mnt/data0/qiaomai/Documents")
P2 = DOC / "reports/p2_identity_metric_v1"
RUN = P2 / "k8_always_train529_v1"
OUT = DOC / "reports/p1p2_r1_component_correction_v1"
DATA = DOC / "data/MeViS_v1/train"

CODE = P2 / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from evaluate_patch_gate_jf_v1 import _gt_mask, _unpack  # noqa: E402
from fast_patch_metrics_v1 import score_masks_fast  # noqa: E402


def _pack(bits: np.ndarray) -> np.ndarray:
    return np.packbits(bits.reshape(-1).astype(np.uint8)).reshape(32)


def main() -> None:
    path = P2 / "ccmf_candidate_dataset_v1/train529.npz"
    with np.load(path, allow_pickle=True) as z:
        d = {key: z[key] for key in z.files}
    n = len(d["task"])
    if n != 217036:
        raise RuntimeError(("candidate rows", n, 217036))
    tasks = json.loads(
        (RUN / "tasks/cache249_plus_extra200_plus_v3/tasks.json").read_text()
    )
    meta = json.loads(
        (DATA / "meta_expressions.json").read_text()
    )["videos"]
    mask_dict = json.loads((DATA / "mask_dict.json").read_text())
    masks_dir = (
        RUN / "tasks/cache249_plus_extra200_plus_v3/task_masks"
    )
    rows_by_task = {}
    for row, task in enumerate(d["task"].astype(np.int64).tolist()):
        rows_by_task.setdefault(int(task), []).append(row)

    p1_label_err = 0.0
    cand_j_err = 0.0
    cand_f_err = 0.0
    cand_jf_err = 0.0
    area_err = 0
    rebuild_area_err = 0
    frames_checked = 0
    candidate_rows_checked = 0
    kinds = {}
    for task_idx, task in enumerate(tasks):
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        frames = list(meta[video]["frames"])
        anno_ids = [
            str(v)
            for v in meta[video]["expressions"][exp_id]["anno_id"]
        ]
        with np.load(
            masks_dir / f"{task_idx:04d}.npz",
            allow_pickle=True,
        ) as z:
            p1_masks = _unpack(z["p1_masks"])
            al_masks = _unpack(z["always_masks"])
        rows = np.asarray(rows_by_task[task_idx], dtype=np.int64)
        by_pos = {}
        for row in rows.tolist():
            by_pos.setdefault(int(d["pos"][row]), []).append(row)
        if len(p1_masks) != len(frames):
            raise RuntimeError(("mask frames", task_idx))
        for pos in range(len(frames)):
            frame_rows = np.asarray(
                sorted(by_pos.get(pos, [])), dtype=np.int64
            )
            if len(frame_rows) == 0:
                raise RuntimeError(("missing candidate frame", task_idx, pos))
            p1 = p1_masks[pos]
            al = al_masks[pos]
            union = p1 | al
            inter = p1 & al
            comp = np.unpackbits(
                d["comp_pack"][frame_rows], axis=-1
            )[:, :256].reshape(-1, 16, 16).astype(bool)
            masks = np.zeros(
                (len(frame_rows), 96, 96), dtype=bool
            )
            for local, row in enumerate(frame_rows.tolist()):
                kind = int(d["kind"][row])
                kinds[str(kind)] = kinds.get(str(kind), 0) + 1
                if kind == 0:
                    mask = p1
                elif kind == 1:
                    mask = al
                elif kind == 2:
                    mask = union
                elif kind == 3:
                    mask = inter
                elif kind == 4:
                    c96 = np.repeat(
                        np.repeat(comp[local], 6, axis=0), 6, axis=1
                    )
                    mask = p1 | (al & ~p1 & c96)
                elif kind == 5:
                    c96 = np.repeat(
                        np.repeat(comp[local], 6, axis=0), 6, axis=1
                    )
                    mask = union & ~(p1 & ~al & c96)
                else:
                    raise RuntimeError(("unexpected kind", kind))
                masks[local] = mask
                if int(d["comp_pack"][row].tobytes() == _pack(comp[local]).tobytes()):
                    pass
                else:
                    raise RuntimeError(("comp_pack roundtrip", task_idx, pos, row))
                if int(d["p1_area"][row]) != int(p1.sum()):
                    area_err += 1
                if int(d["always_area"][row]) != int(al.sum()):
                    area_err += 1
                if int(d["cand_area"][row]) != int(mask.sum()):
                    rebuild_area_err += 1
            gt = _gt_mask(mask_dict, anno_ids, pos)
            js, fs, jfs = score_masks_fast(gt, masks)
            p1_idx = frame_rows[0]
            p1_j = float(d["p1_j"][p1_idx])
            p1_f = float(d["p1_f"][p1_idx])
            p1_jf = float(d["p1_jf"][p1_idx])
            cand_j = d["cand_j"][frame_rows].astype(np.float64)
            cand_f = d["cand_f"][frame_rows].astype(np.float64)
            cand_jf = d["cand_jf"][frame_rows].astype(np.float64)
            p1_label_err = max(
                p1_label_err,
                abs(p1_j - float(js[0])),
                abs(p1_f - float(fs[0])),
                abs(p1_jf - float(jfs[0])),
            )
            cand_j_err = max(
                cand_j_err,
                float(np.max(np.abs(cand_j - js.astype(np.float64)))),
            )
            cand_f_err = max(
                cand_f_err,
                float(np.max(np.abs(cand_f - fs.astype(np.float64)))),
            )
            cand_jf_err = max(
                cand_jf_err,
                float(np.max(np.abs(cand_jf - jfs.astype(np.float64)))),
            )
            frames_checked += 1
            candidate_rows_checked += len(frame_rows)
        if (task_idx + 1) % 50 == 0 or task_idx + 1 == len(tasks):
            print(
                json.dumps(
                    {
                        "tasks": task_idx + 1,
                        "frames": frames_checked,
                        "rows": candidate_rows_checked,
                        "max_cand_jf_err": cand_jf_err,
                    }
                ),
                flush=True,
            )
    result = {
        "version": "p1p2_r1_candidate_reconstruction_audit_v1",
        "tasks": len(tasks),
        "frames_checked": frames_checked,
        "candidate_rows_checked": candidate_rows_checked,
        "expected_candidate_rows": 217036,
        "kinds": kinds,
        "p1_label_max_abs_err": p1_label_err,
        "cand_j_max_abs_err": cand_j_err,
        "cand_f_max_abs_err": cand_f_err,
        "cand_jf_max_abs_err": cand_jf_err,
        "p1_always_area_mismatch_count": area_err,
        "rebuilt_candidate_area_mismatch_count": rebuild_area_err,
        "pass": bool(
            frames_checked == 28247
            and candidate_rows_checked == 217036
            and p1_label_err <= 1e-5
            and cand_j_err <= 1e-5
            and cand_f_err <= 1e-5
            and cand_jf_err <= 1e-5
            and area_err == 0
            and rebuild_area_err == 0
        ),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "candidate_reconstruction_audit.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
