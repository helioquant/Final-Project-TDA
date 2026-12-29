"""
Unit tests for Week 5: cross-asset AUROC stacking and sector leadership pivot.
"""
import numpy as np
import pandas as pd
import pytest

from ml.cross_asset_validation import build_cross_asset_auroc_table, load_asset_class_features
from ml.lead_time_analysis import compute_lead_times
from ml.sector_leadership import (
    SECTOR_LEAD_BIAS_DAYS,
    build_sector_leadership_table,
    compute_sector_lead_times,
    load_sector_f1_features,
    pivot_leadership_heatmap,
)


# ---------------- cross-asset table stacking ----------------

def test_cross_asset_table_stacks_and_tags_asset_class():
    equity = pd.DataFrame({"asset_class": ["equity"], "feature_set": ["F1"], "mean_auroc": [0.9]})
    credit = pd.DataFrame({"asset_class": ["credit"], "feature_set": ["F1"], "mean_auroc": [0.8]})
    intl = pd.DataFrame({"asset_class": ["international"], "feature_set": ["F1"], "mean_auroc": [0.7]})

    stacked = build_cross_asset_auroc_table(equity, credit, intl)

    assert len(stacked) == 3
    assert list(stacked["asset_class"]) == ["equity", "credit", "international"]
    assert list(stacked["mean_auroc"]) == [0.9, 0.8, 0.7]


def test_cross_asset_table_preserves_row_order_within_each_table():
    equity = pd.DataFrame({
        "asset_class": ["equity", "equity"],
        "feature_set": ["F1", "F2"],
        "mean_auroc": [0.9, 0.85],
    })
    stacked = build_cross_asset_auroc_table(equity)
    assert list(stacked["feature_set"]) == ["F1", "F2"]


# ---------------- sector leadership pivot ----------------

def _long_table(rows):
    """rows: list of (sector, crisis, lead_time_trading_days)."""
    return pd.DataFrame(rows, columns=["sector", "crisis", "lead_time_trading_days"])


def test_pivot_orders_sectors_by_descending_mean_lead_time():
    long_table = _long_table([
        ("Financials", "2008 GFC", 25),
        ("Financials", "2020 COVID", 25),
        ("Utilities", "2008 GFC", 2),
        ("Utilities", "2020 COVID", 2),
        ("Materials", "2008 GFC", 10),
        ("Materials", "2020 COVID", 10),
    ])
    pivot = pivot_leadership_heatmap(
        long_table, crash_names=["2008 GFC", "2020 COVID"]
    )
    # Best (most warning) sector first.
    assert list(pivot.index) == ["Financials", "Materials", "Utilities"]


def test_pivot_handles_missing_alarms_as_nan_not_dropped():
    long_table = _long_table([
        ("Financials", "2008 GFC", 25),
        ("Financials", "2020 COVID", None),  # no alarm found for this crisis
        ("Utilities", "2008 GFC", None),
        ("Utilities", "2020 COVID", None),
    ])
    pivot = pivot_leadership_heatmap(
        long_table, crash_names=["2008 GFC", "2020 COVID"]
    )
    # Both sectors must still appear (not silently dropped for missing data).
    assert set(pivot.index) == {"Financials", "Utilities"}
    assert np.isnan(pivot.loc["Financials", "2020 COVID"])
    assert pivot.loc["Financials", "2008 GFC"] == 25


def test_pivot_column_order_matches_requested_crash_names_even_if_unsorted_input():
    long_table = _long_table([
        ("Financials", "2020 COVID", 5),
        ("Financials", "2000 dot-com", 30),
        ("Financials", "2008 GFC", 15),
    ])
    pivot = pivot_leadership_heatmap(
        long_table, crash_names=["2000 dot-com", "2008 GFC", "2020 COVID"]
    )
    assert list(pivot.columns) == ["2000 dot-com", "2008 GFC", "2020 COVID"]
    assert pivot.loc["Financials", "2000 dot-com"] == 30


# ---------------- real-data-takes-precedence-over-synthetic ----------------
# This fallback pattern (real handover file first, synthetic placeholder only
# if it's missing) is the backbone of every week's data loading, but was never
# directly tested anywhere in the project before now.

def test_sector_loader_prefers_real_topology_csv_over_synthetic(monkeypatch, tmp_path):
    real_csv = tmp_path / "sector_topology.csv"
    idx = pd.date_range("2020-01-01", periods=6, freq="D")
    pd.DataFrame({"real_sector_marker": range(6)}, index=idx).to_csv(real_csv)

    import ml.ml_config as ml_config
    monkeypatch.setattr(ml_config, "sector_topology_file", lambda name: real_csv)
    monkeypatch.setattr(ml_config, "sector_betti_file", lambda name: tmp_path / "missing.npz")

    f1, source = load_sector_f1_features("Financials")
    assert source.startswith("real:")
    assert "real_sector_marker" in f1.columns


def test_sector_leadership_bias_dict_covers_every_gics_sector():
    from ml.ml_config import GICS_SECTORS
    assert set(SECTOR_LEAD_BIAS_DAYS.keys()) == set(GICS_SECTORS)


# ---------------- dtype-consistency regression ----------------
# compute_lead_times results get concatenated across many sectors (see
# ml.sector_leadership.build_sector_leadership_table). A per-crisis result
# that happens to be all "no alarm found" has no numeric value to force
# promotion to float64, and used to leave the column as object dtype --
# fine in isolation, but fragile once concatenated with float64 results from
# other sectors (silently degrades the WHOLE stacked column to object,
# making downstream .mean()/.astype(float) calls rely on lucky coercion
# rather than a guaranteed numeric dtype).

def test_compute_lead_times_is_float_dtype_even_when_no_alarms_found():
    empty_ish = pd.Series([0.01, 0.02], index=pd.date_range("2020-01-01", periods=2, freq="D"))
    result = compute_lead_times(
        empty_ish, threshold=0.99,
        reference_crashes=[("Crisis A", "2020-03-01", "2020-04-01")],
    )
    assert result["lead_time_trading_days"].dtype == np.float64
    assert result["max_proba_in_window"].dtype == np.float64


def test_compute_lead_times_dtype_is_consistent_across_calls_before_concat():
    # Call 1: no alarm at all (would be object dtype without the fix).
    low = pd.Series([0.01, 0.02], index=pd.date_range("2020-01-01", periods=2, freq="D"))
    result_no_alarm = compute_lead_times(
        low, threshold=0.99,
        reference_crashes=[("Crisis A", "2020-03-01", "2020-04-01")],
    )
    # Call 2: alarm found (numeric value present).
    high = pd.Series([0.9, 0.9], index=pd.date_range("2020-01-01", periods=2, freq="D"))
    result_alarm = compute_lead_times(
        high, threshold=0.5,
        reference_crashes=[("Crisis A", "2020-03-01", "2020-04-01")],
    )

    assert result_no_alarm["lead_time_trading_days"].dtype == np.float64
    # (The alarm-found call may legitimately stay int64 if every row got a
    # value -- pd.to_numeric only promotes to float when NaN is present.
    # That's fine: int64 + float64 concatenates to float64 below. The bug this
    # test guards against is int64/float64 + OBJECT concatenating to object.)

    stacked = pd.concat([result_no_alarm, result_alarm], ignore_index=True)
    # The whole point of the fix: concatenating an all-NaN result with a
    # numeric result must NOT degrade to object dtype.
    assert stacked["lead_time_trading_days"].dtype == np.float64
    # And .mean() must work directly, without needing a manual coercion step.
    assert not np.isnan(stacked["lead_time_trading_days"].mean())


# ---------------- LOCO-based sector lead times + provenance wiring ----------------

def _make_sector_scenario(seed=5):
    """Synthetic F1 features + crash labels spanning an early crisis (2008)
    that the old cumulative-OOS approach could not reach at all.

    Crash labels are built on the SAME date index the internal synthetic
    sector-F1 generator (load_sector_f1_features) actually produces, rather
    than an independently-chosen date range -- align_features_labels does an
    exact-date intersection, and the synthetic generator's own grid (roughly
    every 5 business days, ~1998-2023) does not necessarily land on the same
    calendar dates as an independently constructed pd.bdate_range.
    """
    from ml.sector_leadership import load_sector_f1_features
    f1_features, _source = load_sector_f1_features("Financials", seed_offset=seed)
    dates = f1_features.index

    rng = np.random.default_rng(seed)
    y = pd.Series(0, index=dates)
    y.loc[(dates >= "2008-09-01") & (dates <= "2009-03-31")] = 1
    y.loc[(dates >= "2020-02-15") & (dates <= "2020-04-15")] = 1
    crash_labels = pd.DataFrame({"crash_label": y})
    return f1_features, crash_labels


def _isolate_from_real_sector_files(monkeypatch, tmp_path):
    """Point the sector-topology lookups at an empty temp dir so these tests
    exercise the SYNTHETIC fallback regardless of whether a real per-sector
    handover happens to exist on disk (it does once the plumbing fix is
    exercised) -- the tests must not depend on leftover files."""
    from ml import ml_config
    monkeypatch.setattr(ml_config, "sector_topology_file",
                        lambda name: tmp_path / name / "topology_features.csv")
    monkeypatch.setattr(ml_config, "sector_betti_file",
                        lambda name: tmp_path / name / "betti_curves.npz")


# ---------------- cross-asset provenance wiring ----------------

def _make_asset_class_scenario(seed=7):
    dates = pd.bdate_range("2010-01-01", periods=200)
    rng = np.random.default_rng(seed)
    y = pd.Series((rng.random(200) < 0.15).astype(int), index=dates)
    f1 = pd.DataFrame({"h1_eps_000": rng.normal(0, 1, 200)}, index=dates)
    f2 = pd.DataFrame({"vix": rng.normal(20, 5, 200)}, index=dates)
    crash_labels = pd.DataFrame({"crash_label": y})
    return f1, f2, crash_labels


def test_evaluate_asset_class_without_provenance_has_no_data_source_column():
    """Backward compatibility: provenance is optional, and omitting it must
    not add a data_source column at all (not an empty/NaN one)."""
    from ml.cross_asset_validation import evaluate_asset_class
    f1, f2, crash_labels = _make_asset_class_scenario()
    table = evaluate_asset_class("equity", f1, f2, crash_labels)
    assert "data_source" not in table.columns


def test_evaluate_asset_class_with_provenance_labels_every_row():
    """The actual fix: when provenance is given, every row (F1, F2, F3) gets
    a data_source string, and F3's combines both F1's and F2's sources since
    it depends on both."""
    from ml.cross_asset_validation import evaluate_asset_class
    f1, f2, crash_labels = _make_asset_class_scenario()
    provenance = {
        "f1": "fully synthetic credit returns + Betti curve",
        "f2": "synthetic credit macro proxy",
    }
    table = evaluate_asset_class("credit", f1, f2, crash_labels, provenance=provenance)

    assert "data_source" in table.columns
    assert table["data_source"].notna().all()

    f1_row = table[table["feature_set"] == "F1"].iloc[0]
    assert f1_row["data_source"] == provenance["f1"]
    f2_row = table[table["feature_set"] == "F2"].iloc[0]
    assert f2_row["data_source"] == provenance["f2"]
    f3_row = table[table["feature_set"] == "F3"].iloc[0]
    assert provenance["f1"] in f3_row["data_source"]
    assert provenance["f2"] in f3_row["data_source"]


# ---------------- RQ5 ANOVA F-test across sectors ----------------

def test_anova_detects_clear_sector_separation():
    long_table = pd.DataFrame({
        "sector": ["A", "A", "A", "B", "B", "B", "C", "C", "C"],
        "lead_time_trading_days": [5, 6, 4, 50, 52, 48, 25, 27, 24],
    })
    from ml.sector_leadership import anova_lead_time_across_sectors
    result = anova_lead_time_across_sectors(long_table)
    assert result["significant_05"] is True
    assert result["p_value"] < 0.05
    assert result["n_sectors_included"] == 3


def test_anova_handles_fewer_than_2_sectors_with_data():
    from ml.sector_leadership import anova_lead_time_across_sectors
    long_table = pd.DataFrame({
        "sector": ["A", "B", "C"],
        "lead_time_trading_days": [5.0, np.nan, np.nan],
    })
    result = anova_lead_time_across_sectors(long_table)
    assert np.isnan(result["f_statistic"])
    assert np.isnan(result["p_value"])
    assert result["significant_05"] is None
    assert set(result["sectors_excluded"]) == {"B", "C"}


def test_anova_ignores_nan_lead_times_within_a_group():
    """A sector with some alarm_found=False (NaN lead time) rows mixed with
    real ones should only use the real observations, not error or bias."""
    from ml.sector_leadership import anova_lead_time_across_sectors
    long_table = pd.DataFrame({
        "sector": ["A", "A", "A", "B", "B", "B"],
        "lead_time_trading_days": [10.0, np.nan, 12.0, 40.0, 42.0, np.nan],
    })
    result = anova_lead_time_across_sectors(long_table)
    assert result["group_sizes"]["A"] == 2
    assert result["group_sizes"]["B"] == 2
    assert not np.isnan(result["f_statistic"])


def test_anova_note_flags_low_power_caveat():
    from ml.sector_leadership import anova_lead_time_across_sectors
    long_table = pd.DataFrame({
        "sector": ["A", "B"], "lead_time_trading_days": [5.0, 10.0],
    })
    result = anova_lead_time_across_sectors(long_table)
    assert "low power" in result["note"].lower() or "CAUTION" in result["note"]


# ---------------- cross-asset DeLong significance ----------------

def test_evaluate_asset_class_significance_returns_both_comparisons():
    from ml.cross_asset_validation import evaluate_asset_class_significance
    f1, f2, crash_labels = _make_asset_class_scenario()
    result = evaluate_asset_class_significance("equity", f1, f2, crash_labels)
    assert set(result["comparison"]) == {"F3 vs F2", "F1 vs F2"}
    assert (result["asset_class"] == "equity").all()


def test_evaluate_asset_class_significance_includes_data_source_when_given():
    from ml.cross_asset_validation import evaluate_asset_class_significance
    f1, f2, crash_labels = _make_asset_class_scenario()
    provenance = {"f1": "fully synthetic credit returns", "f2": "synthetic credit proxy"}
    result = evaluate_asset_class_significance(
        "credit", f1, f2, crash_labels, provenance=provenance)
    assert "data_source" in result.columns
    assert result["data_source"].notna().all()
    # The synthetic label must be visible in every row's data_source, so a
    # reader can never see a significant p-value without the caveat.
    assert result["data_source"].str.contains("synthetic").all()


def test_evaluate_asset_class_significance_matches_delong_directly():
    """Cross-check against calling delong_roc_test directly on the same
    stitched OOS probabilities, to confirm no transcription error crept in
    when wiring this into the asset-class wrapper."""
    from common.stats_tests import delong_roc_test
    from ml.cross_asset_validation import evaluate_asset_class_significance
    from ml.f3_combined_features import build_f1_f2_f3
    from ml.lead_time_analysis import out_of_sample_probabilities

    f1, f2, crash_labels = _make_asset_class_scenario(seed=3)
    result = evaluate_asset_class_significance("equity", f1, f2, crash_labels)

    aligned, y = build_f1_f2_f3(f1, f2, crash_labels)
    p_f3 = out_of_sample_probabilities(aligned["F3"], y)
    p_f2 = out_of_sample_probabilities(aligned["F2"], y)
    common = p_f3.index.intersection(p_f2.index)
    y_common = y.reindex(common)
    direct = delong_roc_test(y_common.values, p_f3.reindex(common).values,
                             p_f2.reindex(common).values)

    row = result[result["comparison"] == "F3 vs F2"].iloc[0]
    assert row["p_value"] == pytest.approx(direct["p_value"])
    assert row["auc_diff"] == pytest.approx(direct["auc_diff"])


def test_real_sector_topology_is_detected_when_present(monkeypatch, tmp_path):
    """Companion to the synthetic test, and the regression for the path
    mismatch: when a per-sector topology handover EXISTS at the path Stage 3
    writes to, load_sector_f1_features must find it and report 'real', not
    silently fall back to synthetic (which is what happened when the ML stage
    looked in sectors/ while Stage 3 wrote to sectors_tda/)."""
    from ml import ml_config
    from ml.sector_leadership import load_sector_f1_features
    sector_dir = tmp_path / "Energy"
    sector_dir.mkdir()
    dates = pd.bdate_range("2010-01-01", periods=40, freq="5B")
    np.savez(sector_dir / "betti_curves.npz",
             betti=np.random.default_rng(0).random((40, 10, 2)),
             dates=np.array([str(d.date()) for d in dates]))
    pd.DataFrame({"h1_persistence_entropy": np.random.default_rng(1).random(40),
                  "h1_max_persistence": np.random.default_rng(2).random(40),
                  "h1_total_persistence": np.random.default_rng(3).random(40),
                  "wasserstein_velocity": np.random.default_rng(4).random(40)},
                 index=dates).to_csv(sector_dir / "topology_features.csv")
    monkeypatch.setattr(ml_config, "sector_topology_file",
                        lambda name: tmp_path / name / "topology_features.csv")
    monkeypatch.setattr(ml_config, "sector_betti_file",
                        lambda name: tmp_path / name / "betti_curves.npz")
    _f1, source = load_sector_f1_features("Energy")
    assert source.startswith("real:")


# ---------------- real-data-only guarantee ----------------

def test_cross_asset_raises_when_no_real_topology(tmp_path):
    """The project no longer substitutes synthetic data for missing real
    inputs. An asset class with no topology handover must RAISE, not quietly
    return simulated features -- that silent substitution is what produced the
    false RQ4 result ('F3 beats F2 on credit') that read as a finding for
    weeks."""
    from ml.cross_asset_validation import (
        MissingAssetClassData, load_asset_class_features,
    )
    with pytest.raises(MissingAssetClassData):
        load_asset_class_features(
            "credit",
            topology_csv_path=tmp_path / "nope.csv",
            betti_npz_path=tmp_path / "nope.npz",
        )


def test_sector_raises_when_no_real_topology(tmp_path, monkeypatch):
    """Same guarantee for sectors: the arbitrary synthetic lead-bias
    placeholder (which the '5 of 11 sectors fired' result was reading back
    out) is gone; a sector with no real topology raises."""
    from ml import ml_config
    from ml.sector_leadership import MissingSectorData, load_sector_f1_features
    monkeypatch.setattr(ml_config, "sector_topology_file",
                        lambda name: tmp_path / name / "topology_features.csv")
    monkeypatch.setattr(ml_config, "sector_betti_file",
                        lambda name: tmp_path / name / "betti_curves.npz")
    with pytest.raises(MissingSectorData):
        load_sector_f1_features("Energy")


def test_sector_table_skips_missing_sectors_instead_of_simulating(tmp_path, monkeypatch):
    """build_sector_leadership_table must SKIP sectors with no real data and
    return an empty table, never fabricate rows."""
    from ml import ml_config
    from ml.sector_leadership import build_sector_leadership_table
    monkeypatch.setattr(ml_config, "sector_topology_file",
                        lambda name: tmp_path / name / "topology_features.csv")
    monkeypatch.setattr(ml_config, "sector_betti_file",
                        lambda name: tmp_path / name / "betti_curves.npz")
    labels = pd.DataFrame({"crash_label": pd.Series(
        0, index=pd.bdate_range("2010-01-01", periods=50))})
    table, provenance = build_sector_leadership_table(labels, sectors=["Energy", "Utilities"])
    assert table.empty
    assert provenance == {}
    assert "data_source" in table.columns


def test_run_ml_loaders_raise_on_missing_real_data(tmp_path, monkeypatch):
    """run_ml's loaders must fail loudly rather than generate synthetic
    returns / macro / Betti curves."""
    import ml.run_core as run_ml
    from ml.run_core import MissingRealData
    monkeypatch.setattr(run_ml.ml_config, "RETURNS_FILE", tmp_path / "nope.csv")
    with pytest.raises(MissingRealData):
        run_ml.load_returns_or_synthetic()
    monkeypatch.setattr(run_ml.ml_config, "MACRO_FEATURES_FILE", tmp_path / "no_macro.csv")
    monkeypatch.setattr(run_ml.ml_config, "BASELINE_FEATURES_FILE", tmp_path / "no_base.csv")
    with pytest.raises(MissingRealData):
        run_ml.load_macro_or_synthetic()
    monkeypatch.setattr(run_ml.ml_config, "BETTI_CURVE_FILE", tmp_path / "no_betti.npz")
    monkeypatch.setattr(run_ml.ml_config, "TOPOLOGY_FEATURES_FILE", tmp_path / "no_topo.csv")
    with pytest.raises(MissingRealData):
        run_ml.load_betti_or_synthetic()


def test_no_synthetic_generator_remains_importable():
    """ml/synthetic_data.py is deleted; nothing may import it."""
    import importlib
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("ml.synthetic_data")
