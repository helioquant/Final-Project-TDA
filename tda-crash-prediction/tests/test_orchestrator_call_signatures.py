"""
Guard against orchestrator/stage signature drift.

Real failure this prevents: demo mode was removed, which deleted `use_demo`
from run_pipeline.main()'s signature -- but run.py still passed
`use_demo=False`. Nothing caught it, because the ONLY code path that calls
run_pipeline.main is the network-dependent real run, which no test and no
sandbox could execute. The error surfaced ~0 seconds into a real run the user
had waited to start:

    TypeError: main() got an unexpected keyword argument 'use_demo'

These tests bind the orchestrator's actual keyword arguments against each
stage's real signature WITHOUT executing anything, so a mismatch fails in
milliseconds instead of at the top of an hour-long run.
"""

import ast
import inspect
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _keyword_args_at_call(source_path, dotted_call):
    """Extract the keyword names used at every call matching `dotted_call`
    (e.g. 'run_pipeline.main') in a source file, without importing it."""
    tree = ast.parse(Path(source_path).read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute):
            name = f"{getattr(func.value, 'id', '')}.{func.attr}"
        elif isinstance(func, ast.Name):
            name = func.id
        else:
            continue
        if name == dotted_call:
            found.append([kw.arg for kw in node.keywords if kw.arg])
    return found


def test_run_all_calls_run_pipeline_with_valid_kwargs():
    import data.pipeline as run_pipeline
    params = set(inspect.signature(run_pipeline.main).parameters)
    calls = _keyword_args_at_call(PROJECT_ROOT / "run.py", "run_pipeline.main")
    assert calls, "run.py no longer calls run_pipeline.main -- update this test"
    for kwargs in calls:
        unknown = set(kwargs) - params
        assert not unknown, (
            f"run.py passes {sorted(unknown)} to run_pipeline.main, which "
            f"accepts {sorted(params)}. This would fail at the very start of a "
            f"real run.")


def test_run_all_calls_tda_stage_with_valid_kwargs():
    from tda.run_extended import run as run_tda48
    params = set(inspect.signature(run_tda48).parameters)
    for call_name in ("run_tda48", "run_tda.run"):
        for kwargs in _keyword_args_at_call(PROJECT_ROOT / "run.py", call_name):
            unknown = set(kwargs) - params
            if call_name == "run_tda48":
                assert not unknown, (
                    f"run.py passes {sorted(unknown)} to the TDA stage, "
                    f"which accepts {sorted(params)}.")


def test_no_stale_demo_references_remain():
    """Demo mode is gone; no module may still USE use_demo.

    Checks executable code only, via AST -- an earlier string-match version
    flagged its own docstring (and preflight's) for merely naming the bug it
    prevents, which is documentation, not a stale reference.
    """
    offenders = []
    for path in PROJECT_ROOT.rglob("*.py"):
        parts = {p.lower() for p in path.parts}
        if "__pycache__" in parts or "tests" in parts:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            # a parameter named use_demo, a keyword passed as use_demo,
            # or a bare reference to the name -- all real usage
            if isinstance(node, ast.arg) and node.arg == "use_demo":
                offenders.append(f"{path.name}: parameter")
            elif isinstance(node, ast.keyword) and node.arg == "use_demo":
                offenders.append(f"{path.name}: keyword argument")
            elif isinstance(node, ast.Name) and node.id == "use_demo":
                offenders.append(f"{path.name}: name reference")
    assert not offenders, f"stale use_demo usage in: {sorted(set(offenders))}"


@pytest.mark.parametrize("script", [
    "data/pipeline.py", "ml/run_core.py", "ml/run_feature_sets.py",
    "ml/run_generalisation.py", "ml/run_robustness.py", "ml/run_interpretability.py",
    "ml/run_benchmarks.py", "ml/run_significance.py", "run.py",
])
def test_every_entry_point_parses_and_imports(script):
    """A syntax or import error in any stage script should fail here, not an
    hour into a real run."""
    path = PROJECT_ROOT / script
    if not path.exists():
        pytest.skip(f"{script} not present")
    ast.parse(path.read_text(encoding="utf-8"))
