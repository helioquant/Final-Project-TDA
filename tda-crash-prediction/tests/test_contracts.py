"""
Tests for common/contracts.py (Staff-owned interface contracts).

Each test encodes a REAL historical integration failure from this project, so
the gate demonstrably catches the class of bug it was built for.
"""

import numpy as np
import pandas as pd
import pytest

from common import contracts as C


@pytest.fixture
def tmp(tmp_path):
    return tmp_path


def _write_npz(path, **arrays):
    np.savez(path, **arrays)
    return path


def test_distance_npz_good(tmp):
    m = np.array([[0, 1.0, 1.2], [1.0, 0, 0.9], [1.2, 0.9, 0]])
    p = _write_npz(tmp / "d.npz", matrix=m,
                   tickers=np.array(["A", "B", "C"]), date="2020-01-01")
    assert C.validate_distance_npz(p) == []


def test_distance_npz_catches_asymmetry_and_range(tmp):
    m = np.array([[0, 2.5, 1.0], [1.0, 0, 0.9], [1.0, 0.9, 0]])  # asym + >2
    p = _write_npz(tmp / "d.npz", matrix=m,
                   tickers=np.array(["A", "B", "C"]), date="x")
    problems = C.validate_distance_npz(p)
    assert any("symmetric" in s for s in problems)
    assert any("range" in s for s in problems)


def test_betti_npz_catches_the_historical_wrong_key(tmp):
    """The bug that silently disabled the phase-portrait analysis: array saved
    as 'betti' but loaded as 'betti_curves'. The contract pins the key."""
    arr = np.zeros((4, 8, 2))
    dates = np.array(["2020-01-0%d" % i for i in range(1, 5)])
    ok = _write_npz(tmp / "ok.npz", betti=arr, dates=dates)
    bad = _write_npz(tmp / "bad.npz", betti_curves=arr, dates=dates)
    assert C.validate_betti_npz(ok) == []
    assert any("missing NPZ key 'betti'" in s for s in C.validate_betti_npz(bad))


def test_betti_npz_catches_shape_and_date_mismatch(tmp):
    arr = np.zeros((4, 8, 3))  # last dim must be 2 (H0, H1)
    dates = np.array(["2020-01-01"])  # wrong length
    p = _write_npz(tmp / "b.npz", betti=arr, dates=dates)
    problems = C.validate_betti_npz(p)
    assert any("(n_windows, n_eps, 2)" in s for s in problems)
    assert any("dates length" in s for s in problems)


def test_crash_labels_schema(tmp):
    good = tmp / "cl.csv"
    pd.DataFrame({"crash_label": [0, 1, 0]},
                 index=pd.bdate_range("2020-01-01", periods=3)).to_csv(good)
    assert C.validate_crash_labels_csv(good) == []
    bad = tmp / "cl_bad.csv"
    pd.DataFrame({"label": [0, 1]},
                 index=pd.bdate_range("2020-01-01", periods=2)).to_csv(bad)
    assert any("crash_label" in s for s in C.validate_crash_labels_csv(bad))


def test_topology_features_requires_scalar_columns(tmp):
    good = tmp / "tf.csv"
    pd.DataFrame({
        "h1_persistence_entropy": [0.1], "h1_max_persistence": [0.2],
        "h1_total_persistence": [0.3], "wasserstein_velocity": [0.05],
    }, index=pd.bdate_range("2020-01-01", periods=1)).to_csv(good)
    assert C.validate_topology_features_csv(good) == []
    bad = tmp / "tf_bad.csv"
    pd.DataFrame({"h1_persistence_entropy": [0.1]},
                 index=pd.bdate_range("2020-01-01", periods=1)).to_csv(bad)
    assert any("missing columns" in s for s in C.validate_topology_features_csv(bad))


def test_f2_provenance_catches_the_historical_silent_collapse():
    """The bug where F2 silently shrank from 4 features to 1: the in-memory
    contract requires all four canonical features resolved."""
    full = {"vix": 1, "eigenvalue_gap": 1, "realised_vol_20d": 1,
            "yield_curve_slope": 1}
    assert C.validate_f2_provenance(full) == []
    assert C.validate_f2_provenance({"realised_vol_20d": 1}) != []


def test_validation_report_raises_on_violation():
    rep = C.ValidationReport(stage="x")
    rep.violations.append(C.Violation("a", "b"))
    with pytest.raises(C.ContractViolation):
        rep.raise_if_failed()


def test_sector_topology_paths_agree_between_stage3_and_ml_stage():
    """Regression for a real plumbing break: Stage 3 wrote per-sector
    topology to sectors_tda/<Sector>/ while the ML stage read from
    sectors/<Sector>/ -- so even a real run never connected, and sector
    leadership always fell back to synthetic. Both must resolve to the
    same directory, driven by one config constant."""
    import config
    from ml import ml_config
    assert ml_config.sector_topology_file("Energy").parent.parent == config.SECTORS_TDA_DIR
    assert ml_config.sector_betti_file("Energy").parent.parent == config.SECTORS_TDA_DIR
    assert config.SECTORS_TDA_DIR != config.SECTOR_DIR  # topology != distance matrices


def test_prettify_distinguishes_ok_from_not_applicable():
    """Three different things used to render as a bare 'NaN': a successful
    analysis's empty note (CSV round-trips "" to NaN), a genuinely
    not-applicable value, and an undefined statistic. They must render
    differently so 'nothing to flag' is never mistaken for 'broken'."""
    import pandas as pd
    from reporting.generate_report import _prettify_for_display

    df = pd.DataFrame([
        {"crisis": "2000 dot-com", "alarm_date": None,
         "lead_time_trading_days": float("nan"), "alarm_found": False, "note": ""},
        {"crisis": "2008 GFC", "alarm_date": "2008-06-05",
         "lead_time_trading_days": 62.0, "alarm_found": True, "note": ""},
    ])
    out = _prettify_for_display(df)
    assert (out["note"] == "ok").all()            # empty note -> ok
    assert out.iloc[0]["alarm_date"] == "—"       # no alarm -> not applicable
    assert out.iloc[1]["alarm_date"] == "2008-06-05"


def test_prettify_leaves_booleans_intact_for_highlighting():
    """Booleans carry the authoritative answer and drive row highlighting --
    converting them to strings would make every row truthy."""
    import pandas as pd
    from reporting.generate_report import _prettify_for_display
    df = pd.DataFrame([{"canonical_feature": "cape_ratio", "resolved": False,
                        "source": None, "column_used": None}])
    out = _prettify_for_display(df)
    assert out["resolved"].dtype == bool
    assert out.iloc[0]["resolved"] is np.False_ or out.iloc[0]["resolved"] == False
    assert out.iloc[0]["source"] == "—"
