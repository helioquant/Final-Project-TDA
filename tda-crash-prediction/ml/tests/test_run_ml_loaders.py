"""
Tests for ml/run_core.py's loader functions.

Focused on a real, confirmed bug: eigenvalue_gap and realised_vol_20d could
never resolve into F2 on a real run, because build_f2_features was only ever
called with macro_df (never baseline_df) -- and those two canonical features
only ever appear in baseline_features.csv, which load_macro_or_synthetic's
either/or fallback chain never loads once macro_features.csv exists (which it
does on every real run, since FRED pull succeeds independently of
whether baseline_features.csv is also present).
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import ml.run_core as run_ml
from ml.f2_standard_features import build_f2_features


def test_load_baseline_features_if_present_returns_none_when_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(run_ml.ml_config, "BASELINE_FEATURES_FILE", tmp_path / "nope.csv")
    assert run_ml.load_baseline_features_if_present() is None


def test_load_baseline_features_if_present_loads_real_file(tmp_path, monkeypatch):
    path = tmp_path / "baseline_features.csv"
    dates = pd.bdate_range("2010-01-01", periods=10)
    pd.DataFrame({
        "realised_vol_20d": range(10),
        "largest_eigenvalue_ratio_60d": range(10),
    }, index=dates).to_csv(path)

    monkeypatch.setattr(run_ml.ml_config, "BASELINE_FEATURES_FILE", path)
    df = run_ml.load_baseline_features_if_present()
    assert df is not None
    assert "realised_vol_20d" in df.columns
    assert "largest_eigenvalue_ratio_60d" in df.columns


def test_f2_resolves_only_2_of_4_features_with_macro_df_alone():
    """Reproduces the exact real-world bug (confirmed via f2_shap_importance.csv
    on an actual run: only vix and yield_curve_slope resolved) -- macro_df
    alone genuinely cannot supply eigenvalue_gap or realised_vol_20d, because
    those columns simply do not exist in macro_features.csv; they only exist
    in baseline_features.csv."""
    dates = pd.bdate_range("2010-01-01", periods=20)
    macro_df = pd.DataFrame({"vix": range(20), "T10Y2Y": range(20)}, index=dates)

    f2, _prov = build_f2_features(macro_df=macro_df)
    assert set(f2.columns) == {"vix", "yield_curve_slope"}


def test_f2_resolves_all_4_features_with_macro_and_baseline_together():
    """The actual fix: passing baseline_df alongside macro_df lets
    eigenvalue_gap and realised_vol_20d resolve too."""
    dates = pd.bdate_range("2010-01-01", periods=20)
    macro_df = pd.DataFrame({"vix": range(20), "T10Y2Y": range(20)}, index=dates)
    baseline_df = pd.DataFrame({
        "realised_vol_20d": range(20),
        "largest_eigenvalue_ratio_60d": range(20),
    }, index=dates)

    f2, _prov = build_f2_features(macro_df=macro_df, baseline_df=baseline_df)
    assert set(f2.columns) == {"vix", "eigenvalue_gap", "realised_vol_20d", "yield_curve_slope"}


def test_baseline_df_does_not_override_macro_df_when_both_have_a_feature():
    """macro_df should still take priority when a feature is resolvable from
    EITHER source, since it's listed first in the sources list -- baseline_df
    is a supplement for the two features macro_df categorically cannot
    supply, not a replacement source that could silently swap out real macro
    data for baseline-derived data where both exist."""
    dates = pd.bdate_range("2010-01-01", periods=20)
    macro_df = pd.DataFrame({"vix": [1] * 20}, index=dates)
    baseline_df = pd.DataFrame({"vix": [999] * 20}, index=dates)  # decoy

    f2, prov = build_f2_features(macro_df=macro_df, baseline_df=baseline_df)
    assert prov["vix"][0] == "macro"
    assert (f2["vix"] == 1).all()
