"""Reproducibility and run-bookkeeping helpers shared by all trainers."""

from __future__ import annotations

import contextlib
import json
import os
import platform
import random
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch (and make cuDNN deterministic if asked)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_config(path: Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load a YAML config and apply ``key=value`` overrides (dotted keys allowed)."""
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key, value in (overrides or {}).items():
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return cfg


def parse_overrides(items: list[str]) -> dict[str, Any]:
    """Parse CLI ``key=value`` pairs, YAML-typing the values (``epochs=5`` -> int)."""
    out: dict[str, Any] = {}
    for item in items:
        key, _, raw = item.partition("=")
        value = yaml.safe_load(raw)
        if isinstance(value, str):
            # YAML 1.1 reads "1e-3" (no dot) as a string; a learning rate must not silently become text.
            with contextlib.suppress(ValueError):
                value = float(value)
        out[key] = value
    return out


def git_commit() -> str:
    """Return the current git commit hash (``unknown`` outside a repository)."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_metadata(cfg: dict[str, Any]) -> dict[str, Any]:
    """Everything needed to reproduce a run: config, code version, environment."""
    return {
        "config": cfg,
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "cpu_threads": torch.get_num_threads(),
        "cuda": torch.cuda.is_available(),
    }


def write_json(path: Path, data: Any) -> None:
    """Pretty-print JSON to ``path`` (parents created)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def resolve_device(name: str) -> torch.device:
    """``auto`` picks CUDA, then Apple MPS, then CPU."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
