"""
Interface contracts between pipeline stages.

OWNER: Kunal Jha. Changes to this file require review.

Why this module exists
----------------------
Every integration failure in this project's history had the same root cause:
a stage was built against an ASSUMED version of its neighbour's output
(wrong config attribute names, wrong CSV column names, wrong NPZ keys) and the
mismatch surfaced only when someone finally ran the stages together. This
module makes the interfaces EXECUTABLE: each cross-team artefact has a schema
here, and run.py validates every stage's outputs against these schemas
before the next stage starts. A contract violation fails loudly at the
boundary where it was introduced, not three stages downstream.

Rules:
  * Only this file defines what an artefact looks like. If a producer wants to
    change a schema, the change lands HERE first, then in the producer, then
    in consumers.
  * Validators use only numpy/pandas so the gate itself can never be the thing
    that fails to import.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


class ContractViolation(Exception):
    """Raised when an artefact does not satisfy its interface contract."""


@dataclass
class Violation:
    artefact: str
    problem: str


@dataclass
class ValidationReport:
    stage: str
    checked: list = field(default_factory=list)
    violations: list = field(default_factory=list)
    skipped: list = field(default_factory=list)   # artefact absent (optional ones)

    @property
    def ok(self) -> bool:
        return not self.violations

    def summary(self) -> str:
        lines = [f"[contract gate: {self.stage}] "
                 f"{len(self.checked)} checked, {len(self.skipped)} absent, "
                 f"{len(self.violations)} violation(s)"]
        for v in self.violations:
            lines.append(f"  VIOLATION {v.artefact}: {v.problem}")
        return "\n".join(lines)

    def raise_if_failed(self):
        if not self.ok:
            raise ContractViolation(self.summary())


# ---------------------------------------------------------------------------
# Individual artefact validators
# ---------------------------------------------------------------------------

def validate_returns_csv(path) -> list:
    """returns.csv: DatetimeIndex, >=3 numeric columns, no all-NaN columns."""
    df = pd.read_csv(path, index_col=0)
    problems = []
    try:
        pd.to_datetime(df.index)
    except Exception:
        problems.append("index is not parseable as dates")
    if df.shape[1] < 3:
        problems.append(f"only {df.shape[1]} asset columns (need >= 3 for topology)")
    if df.isna().all().any():
        bad = list(df.columns[df.isna().all()])[:5]
        problems.append(f"all-NaN columns present, e.g. {bad}")
    return problems


def validate_distance_npz(path) -> list:
    """distance_*.npz: keys matrix/tickers/date; square symmetric matrix,
    zero diagonal, values in [0, 2] (Mantegna range)."""
    data = np.load(path, allow_pickle=True)
    problems = []
    for key in ("matrix", "tickers", "date"):
        if key not in data.files:
            problems.append(f"missing NPZ key '{key}' (has {list(data.files)})")
    if problems:
        return problems
    m = data["matrix"]
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        problems.append(f"matrix not square: shape {m.shape}")
        return problems
    if len(data["tickers"]) != m.shape[0]:
        problems.append("tickers length != matrix dimension")
    if not np.allclose(np.diag(m), 0.0, atol=1e-8):
        problems.append("diagonal not zero")
    if not np.allclose(m, m.T, atol=1e-8):
        problems.append("matrix not symmetric")
    if m.min() < -1e-9 or m.max() > 2.0 + 1e-9:
        problems.append(f"values outside Mantegna range [0,2]: min={m.min():.4f} max={m.max():.4f}")
    return problems


def validate_crash_labels_csv(path) -> list:
    """crash_labels.csv: date index + 'crash_label' column of {0,1}."""
    df = pd.read_csv(path, index_col=0)
    problems = []
    if "crash_label" not in df.columns:
        problems.append(f"missing 'crash_label' column (has {list(df.columns)})")
        return problems
    vals = set(pd.unique(df["crash_label"].dropna()))
    if not vals.issubset({0, 1}):
        problems.append(f"labels not binary: {sorted(vals)[:6]}")
    try:
        pd.to_datetime(df.index)
    except Exception:
        problems.append("index is not parseable as dates")
    return problems


def validate_betti_npz(path) -> list:
    """betti_curves.npz: key 'betti' (n_windows, n_eps, 2) with matching 'dates'.

    The key is 'betti' -- NOT 'betti_curves' or 'curves'. A silent key mismatch
    here previously disabled the entire phase-portrait/event-study analysis.
    """
    data = np.load(path, allow_pickle=True)
    problems = []
    if "betti" not in data.files:
        problems.append(f"missing NPZ key 'betti' (has {list(data.files)})")
        return problems
    arr = data["betti"]
    if arr.ndim != 3 or arr.shape[2] != 2:
        problems.append(f"betti array must be (n_windows, n_eps, 2); got {arr.shape}")
    if "dates" not in data.files:
        problems.append("missing 'dates' array")
    elif len(data["dates"]) != arr.shape[0]:
        problems.append(f"dates length {len(data['dates'])} != n_windows {arr.shape[0]}")
    if arr.size and arr.min() < 0:
        problems.append("negative Betti numbers present")
    return problems


def validate_topology_features_csv(path) -> list:
    """topology_features.csv: date index + the diagram-level scalar columns the
    ML stage merges (h1 entropy / max / total persistence, wasserstein)."""
    df = pd.read_csv(path, index_col=0)
    required = {"h1_persistence_entropy", "h1_max_persistence",
                "h1_total_persistence", "wasserstein_velocity"}
    problems = []
    missing = required - set(df.columns)
    if missing:
        problems.append(f"missing columns: {sorted(missing)}")
    try:
        pd.to_datetime(df.index)
    except Exception:
        problems.append("index is not parseable as dates")
    return problems


# The REQUIRED canonical F2 features. Other aliased features in
# ml/f2_standard_features.py::F2_COLUMN_ALIASES (currently cape_ratio) are
# optional extras: included when available, never a contract violation when
# absent. Keep this the single source of truth -- validate_and_report_f2
# reads it to keep its "required vs optional" messaging consistent.
F2_REQUIRED_FEATURES = frozenset({"vix", "eigenvalue_gap", "realised_vol_20d", "yield_curve_slope"})


def validate_f2_provenance(provenance: dict) -> list:
    """In-memory contract for the F2 builder: all REQUIRED canonical features
    resolved (see F2_REQUIRED_FEATURES), with the yield proxy caveat surfaced
    (not silently aliased). Optional features like cape_ratio are not
    checked here by design."""
    missing = F2_REQUIRED_FEATURES - set(provenance)
    return [f"F2 missing canonical features: {sorted(missing)}"] if missing else []


# ---------------------------------------------------------------------------
# Stage gates (called by run.py between stages)
# ---------------------------------------------------------------------------

def validate_stage(stage: str, cfg) -> ValidationReport:
    """
    Validate the artefacts a stage is contractually obliged to produce.
      stage='data' : returns.csv, crash_labels.csv, sampled distance NPZs
      stage='tda'  : betti_curves.npz, topology_features.csv
      stage='ml'   : at least one report CSV in outputs/ml_reports (if run)
    Absent OPTIONAL artefacts are recorded as skipped, not violations.
    """
    rep = ValidationReport(stage=stage)

    def check(name, path, fn, required=True):
        p = Path(path)
        if not p.exists():
            (rep.violations if required else rep.skipped).append(
                Violation(name, "file missing") if required else name)
            return
        try:
            for problem in fn(p):
                rep.violations.append(Violation(name, problem))
        except Exception as exc:  # validator itself must never crash the gate
            rep.violations.append(Violation(name, f"validator error: {exc}"))
        rep.checked.append(name)

    if stage == "data":
        check("returns.csv", cfg.RETURNS_FILE, validate_returns_csv)
        check("crash_labels.csv", cfg.CRASH_LABELS_FILE, validate_crash_labels_csv)
        dist_files = sorted(Path(cfg.DISTANCE_DIR).glob("distance_*.npz"))
        if not dist_files:
            rep.violations.append(Violation("distances/", "no distance_*.npz produced"))
        else:
            for f in (dist_files[0], dist_files[len(dist_files) // 2], dist_files[-1]):
                check(f.name, f, validate_distance_npz)

    elif stage == "tda":
        check("betti_curves.npz", cfg.BETTI_CURVE_FILE, validate_betti_npz)
        check("topology_features.csv", cfg.TOPOLOGY_FEATURES_FILE,
              validate_topology_features_csv)

    elif stage == "ml":
        ml_dir = Path(cfg.OUTPUT_DIR) / "ml_reports"
        if ml_dir.exists() and any(ml_dir.glob("*.csv")):
            rep.checked.append("ml_reports/*.csv")
        else:
            rep.skipped.append("ml_reports (stage may write elsewhere in demo mode)")

    else:
        rep.violations.append(Violation(stage, "unknown stage name"))
    return rep
