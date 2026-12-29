"""
Preflight: catch environment problems in seconds, not an hour into a run.

Stage 1 alone takes ~25 minutes on a real universe. A missing package, a stale
call signature or an unreachable data source that only surfaces mid-run costs
the whole hour. This checks everything cheap and deterministic FIRST, prints a
single go/no-go verdict, and names the exact fix for anything it finds.

    python preflight.py            # check and report
    python preflight.py --strict   # exit 1 on warnings too

run.py calls this automatically before Stage 1; it can be skipped with
--skip-preflight if you know what you are doing.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import socket
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# (import name, pip name, why it is needed, hard requirement?)
DEPENDENCIES = [
    ("numpy", "numpy", "numerical core", True),
    ("pandas", "pandas", "data frames", True),
    ("scipy", "scipy", "Mann-Whitney, ANOVA, Spearman", True),
    ("sklearn", "scikit-learn", "metrics, PCA, isotonic calibration", True),
    ("matplotlib", "matplotlib", "all figures", True),
    ("xgboost", "xgboost", "gradient-boosted classifiers", True),
    ("shap", "shap", "feature attribution", True),
    ("ripser", "ripser", "persistent homology", True),
    ("persim", "persim", "persistence images", True),
    ("yfinance", "yfinance", "price downloads", True),
    ("pandas_datareader", "pandas-datareader", "FRED macro series", True),
    ("networkx", "networkx", "correlation network figures", True),
    ("tabulate", "tabulate", "markdown report tables", True),
    ("lxml", "lxml", "Wikipedia constituent tables", True),
    ("openpyxl", "openpyxl", "Shiller CAPE .xlsx parsing", False),
    ("xlrd", "xlrd", "Shiller CAPE legacy .xls parsing", False),
    ("umap", "umap-learn", "UMAP embedding (falls back to MDS)", False),
    ("pyarrow", "pyarrow", "parquet output (falls back to CSV)", False),
    ("torch", "torch", "optional LSTM benchmark only", False),
]

STAGE_MODULES = [
    "config", "data.loader", "data.processing", "data.matrices",
    "data.pipeline", "ml.run_core", "tda.run_core", "tda.run_extended",
    "reporting.generate_report", "common.contracts", "common.provenance",
]

HOSTS = [
    ("query1.finance.yahoo.com", 443, "yfinance price downloads", True),
    ("fred.stlouisfed.org", 443, "FRED macro series", True),
    ("en.wikipedia.org", 443, "S&P 500 constituents (point-in-time)", True),
    ("shillerdata.com", 443, "CAPE ratio (optional feature)", False),
]


class Result:
    def __init__(self):
        self.errors, self.warnings, self.ok = [], [], []

    def error(self, msg, fix=""):
        self.errors.append((msg, fix))

    def warn(self, msg, fix=""):
        self.warnings.append((msg, fix))

    def good(self, msg):
        self.ok.append(msg)


def check_python(r):
    if sys.version_info < (3, 9):
        r.error(f"Python {sys.version_info.major}.{sys.version_info.minor} is too old",
                "Use Python 3.9 or newer.")
    else:
        r.good(f"Python {sys.version_info.major}.{sys.version_info.minor}")


def check_dependencies(r):
    missing_hard, missing_soft = [], []
    for mod, pip_name, why, hard in DEPENDENCIES:
        try:
            importlib.import_module(mod)
        except Exception:
            (missing_hard if hard else missing_soft).append((pip_name, why))
    if missing_hard:
        names = " ".join(n for n, _ in missing_hard)
        detail = "; ".join(f"{n} ({w})" for n, w in missing_hard)
        r.error(f"missing required packages: {detail}",
                f"pip install {names}")
    else:
        r.good(f"all {sum(1 for d in DEPENDENCIES if d[3])} required packages present")
    for name, why in missing_soft:
        r.warn(f"optional package '{name}' absent — {why}", f"pip install {name}")


def check_imports(r):
    broken = []
    for mod in STAGE_MODULES:
        try:
            importlib.import_module(mod)
        except Exception as exc:
            broken.append(f"{mod}: {type(exc).__name__}: {exc}")
    if broken:
        for b in broken:
            r.error(f"module failed to import — {b}",
                    "This is a code/config error, not an environment one.")
    else:
        r.good(f"all {len(STAGE_MODULES)} pipeline modules import cleanly")


def check_signatures(r):
    """Bind run.py's call-site kwargs against the real stage signatures.
    A mismatch here is what produced `TypeError: main() got an unexpected
    keyword argument 'use_demo'` at the very start of a real run."""
    import ast
    try:
        import data.pipeline as run_pipeline
        params = set(inspect.signature(run_pipeline.main).parameters)
        tree = ast.parse((PROJECT_ROOT / "run.py").read_text(encoding="utf-8"))
        bad = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "main" and getattr(node.func.value, "id", "") == "run_pipeline":
                    unknown = {kw.arg for kw in node.keywords if kw.arg} - params
                    bad.extend(unknown)
        if bad:
            r.error(f"run.py passes unknown argument(s) {sorted(bad)} to "
                    f"run_pipeline.main (accepts {sorted(params)})",
                    "Remove the stale argument from run.py.")
        else:
            r.good("orchestrator call signatures bind correctly")
    except Exception as exc:
        r.warn(f"could not verify signatures: {type(exc).__name__}: {exc}")


def check_paths(r):
    try:
        import config
        config.make_project_folders()
        probe = Path(config.PROCESSED_DIR) / ".preflight_write_test"
        probe.parent.mkdir(parents=True, exist_ok=True)
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        r.good(f"output directories writable ({config.BASE_DIR})")
    except Exception as exc:
        r.error(f"cannot write to project directories: {type(exc).__name__}: {exc}",
                "Check folder permissions, or move the project out of a "
                "synced/read-only location.")


def check_disk(r, need_gb=2.0):
    try:
        import shutil
        free_gb = shutil.disk_usage(PROJECT_ROOT).free / 1e9
        if free_gb < need_gb:
            r.error(f"only {free_gb:.1f} GB free; a full run needs ~{need_gb:.0f} GB",
                    "Free up disk space before starting.")
        else:
            r.good(f"disk space {free_gb:.1f} GB free")
    except Exception:
        pass


def check_network(r, timeout=6):
    for host, port, why, hard in HOSTS:
        try:
            socket.create_connection((host, port), timeout=timeout).close()
            r.good(f"reachable: {host} ({why})")
        except Exception as exc:
            msg = f"cannot reach {host} — {why} ({type(exc).__name__})"
            if hard:
                r.error(msg, "Check your connection, VPN, proxy or firewall. "
                             "A full run cannot download data without this.")
            else:
                r.warn(msg, "This feature will be skipped; the run continues.")


def run_checks(strict=False):
    r = Result()
    check_python(r)
    check_dependencies(r)
    check_imports(r)
    check_signatures(r)
    check_paths(r)
    check_disk(r)
    check_network(r)

    print("=" * 72)
    print("PREFLIGHT")
    try:
        import config as _cfg
        print(f"Build: {_cfg.BUILD_ID}")
    except Exception:
        print("Build: UNKNOWN (config.BUILD_ID missing -- this is an OLD build)")
    print("=" * 72)
    for msg in r.ok:
        print(f"  OK       {msg}")
    for msg, fix in r.warnings:
        print(f"  WARNING  {msg}")
        if fix:
            print(f"           -> {fix}")
    for msg, fix in r.errors:
        print(f"  ERROR    {msg}")
        if fix:
            print(f"           -> {fix}")
    print("-" * 72)

    if r.errors:
        print(f"VERDICT: NOT READY — {len(r.errors)} blocking issue(s). "
              f"Fix these before starting; a full run takes ~1 hour and would "
              f"fail anyway.")
        return 1
    if r.warnings and strict:
        print(f"VERDICT: NOT READY (--strict) — {len(r.warnings)} warning(s).")
        return 1
    if r.warnings:
        print(f"VERDICT: READY, with {len(r.warnings)} non-blocking warning(s) "
              f"— the affected features will be skipped and reported as absent.")
        return 0
    print("VERDICT: READY — all checks passed.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Preflight checks for the TDA pipeline.")
    ap.add_argument("--strict", action="store_true",
                    help="Treat warnings as blocking.")
    sys.exit(run_checks(strict=ap.parse_args().strict))
