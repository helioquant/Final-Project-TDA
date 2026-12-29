"""
Static guard: no undefined names anywhere in the pipeline.

Why this exists: three separate bugs reached a real run because they fail only
when the offending line EXECUTES, never at import time -- so neither the import
checks nor the unit tests saw them:

  * ml/calibration.py used FIGURE_DPI without importing it (an automated edit
    had inserted the import INSIDE the module docstring, where it was prose).
    Week 6 crashed, losing calibration, ablation and CV-robustness outputs.
  * ml/run_benchmarks.py used `pd` without importing pandas, inside a try/except,
    so the logistic-regression baseline was silently skipped.
  * (a signature change left a stale call in ml/run_interpretability.py)

pyflakes finds undefined names statically, in milliseconds, without running
anything -- so this class of failure is caught here instead of an hour into a
real run.
"""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _sources():
    return [str(p) for p in ROOT.rglob("*.py")
            if "__pycache__" not in p.parts and "tests" not in p.parts]


def test_no_undefined_names():
    pytest.importorskip("pyflakes")
    out = subprocess.run([sys.executable, "-m", "pyflakes", *_sources()],
                         capture_output=True, text=True)
    undefined = [l for l in (out.stdout + out.stderr).splitlines()
                 if "undefined name" in l]
    assert not undefined, "undefined names (will crash at runtime):\n" + "\n".join(undefined)


def test_imports_are_not_hidden_in_docstrings():
    """An import statement written inside a docstring is prose, not code."""
    import ast
    offenders = []
    for f in _sources():
        tree = ast.parse(Path(f).read_text(encoding="utf-8"))
        doc = ast.get_docstring(tree) or ""
        for line in doc.splitlines():
            s = line.strip()
            if s.startswith("from config import") or s.startswith("import config"):
                offenders.append(f"{Path(f).name}: {s}")
    assert not offenders, offenders
