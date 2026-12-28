#!/usr/bin/env python3
"""Run original eval_checkpoint.py with the frozen SAMWISE baseline snapshot."""

from __future__ import annotations

import argparse
import importlib.machinery
import importlib.util
import os
import runpy
import sys
from pathlib import Path

import torch


ROOT = Path("/mnt/data0/qiaomai/Documents")
CODE = ROOT / "code/SAMWISE"
SNAPSHOT = CODE / "models/samwise.py.bak_causalprompt_20261207"
os.environ.setdefault("HF_HOME", "/mnt/data0/qiaomai/Documents/cache/hf")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault(
    "GPT2_BPE_DIR", "/mnt/data0/qiaomai/Documents/assets/gpt2_bpe"
)


def main() -> None:
    sys.path.insert(0, str(CODE))
    os.chdir(str(CODE))
    loader = importlib.machinery.SourceFileLoader(
        "models.samwise", str(SNAPSHOT)
    )
    spec = importlib.util.spec_from_loader("models.samwise", loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules["models.samwise"] = module
    loader.exec_module(module)
    with torch.serialization.safe_globals([argparse.Namespace]):
        runpy.run_path(
            str(CODE / "experiments/eval_checkpoint.py"),
            run_name="__main__",
        )


if __name__ == "__main__":
    main()
