"""Architecture tests: the package layering stays the way the docs describe it.

The layers, lowest first::

    data  ->  eda              (no deep-learning dependency: the EDA Docker image has no torch)
    data  ->  models           (model definitions + the deployed pipeline)
    models -> train            (trainers, datasets, augmentation, synthetic plates)
    everything -> eval         (evaluation may use any layer)

``eval.metrics`` is a leaf: pure Python, importable by the trainers without
pulling in the evaluation runners.
"""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1] / "anpr"

# layer -> layers it must NOT import
FORBIDDEN = {
    "data": {"eda", "models", "train", "eval"},
    "eda": {"models", "train", "eval"},
    "models": {"train", "eval", "eda"},
    "train": {"eda"},
}


def _anpr_imports(path: Path) -> set[str]:
    """Second-level ``anpr.<layer>`` modules imported anywhere in a file (incl. lazy imports)."""
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        names = []
        if isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module]
        elif isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        out |= {n.split(".")[1] for n in names if n.startswith("anpr.") and n.count(".") >= 1}
    return out


@pytest.mark.parametrize("layer", sorted(FORBIDDEN))
def test_layers_do_not_import_upwards(layer: str) -> None:
    bad = {
        str(f.relative_to(PKG)): sorted(_anpr_imports(f) & FORBIDDEN[layer])
        for f in (PKG / layer).rglob("*.py")
        if _anpr_imports(f) & FORBIDDEN[layer]
    }
    assert not bad, f"layering violated: {bad}"


def test_metrics_is_a_leaf_module() -> None:
    assert _anpr_imports(PKG / "eval" / "metrics.py") == set()


def test_data_and_eda_import_without_torch_or_ultralytics() -> None:
    """The EDA container ships without torch: data/ and eda/ must import with it blocked."""
    code = (
        "import sys; sys.modules['torch'] = None; sys.modules['ultralytics'] = None\n"
        "import importlib, pkgutil, anpr.data, anpr.eda\n"
        "for pkg in (anpr.data, anpr.eda):\n"
        "    for m in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + '.'):\n"
        "        importlib.import_module(m.name)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
