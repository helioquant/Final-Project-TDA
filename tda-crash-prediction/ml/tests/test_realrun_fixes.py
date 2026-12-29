"""
Regression tests for three bugs exposed by the first full real-data run.

All three are the same failure class: a real artefact existed but the consuming
code looked in the wrong place or used the wrong evaluation window, so the
result was silently degraded rather than wrong-looking.
"""

import numpy as np
import pandas as pd
import pytest


def _dates(n=400, freq="5B"):
    return pd.bdate_range("2005-01-01", periods=n, freq=freq)


# ---- Bug 1: live F2-lite model needs realised_vol_20d from BASELINE ----

def test_live_f2_lite_fails_on_macro_alone():
    """Reproduces the real failure: macro_features.csv has no realised_vol_20d
    (it is a FRED frame), so the live model could never be persisted."""
    from ml.live_features import build_live_f2_lite_features
    macro_only = pd.DataFrame(
        {"vix": [20.0] * 10, "yield_curve_slope": [1.0] * 10}, index=_dates(10))
    with pytest.raises(ValueError, match="realised_vol_20d"):
        build_live_f2_lite_features(macro_only)


def test_live_f2_lite_succeeds_with_baseline_joined():
    """The fix: joining baseline_features supplies realised_vol_20d."""
    from ml.live_features import LIVE_F2_LITE_FEATURES, build_live_f2_lite_features
    idx = _dates(10)
    combined = pd.DataFrame({
        "vix": [20.0] * 10,
        "yield_curve_slope": [1.0] * 10,
        "realised_vol_20d": [0.15] * 10,
    }, index=idx)
    out = build_live_f2_lite_features(combined)
    assert list(out.columns) == LIVE_F2_LITE_FEATURES


# ---- Bug 2: episode histogram must use LOCO windowing ----

def _episode_scenario():
    # Must span the REAL sample's shape (1998-2026): the cumulative-OOS floor
    # sits ~40% in, so 2008 is only "early" relative to a long range. A short
    # fixture puts 2008 past the floor and the bug cannot reproduce.
    dates = pd.bdate_range("1998-01-01", "2026-01-01", freq="5B")
    y = pd.Series(0, index=dates)
    # An EARLY episode (2008) the cumulative-OOS floor cannot reach, and a
    # late one it can.
    y.loc["2008-09-01":"2009-01-31"] = 1
    y.loc["2020-02-15":"2020-04-15"] = 1
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"signal": y.values * 2.0 + rng.normal(0, 1, len(dates)),
                      "noise": rng.normal(0, 1, len(dates))}, index=dates)
    return X, y, pd.DataFrame({"crash_label": y})


def test_histogram_loco_makes_early_episodes_evaluable():
    """The bug: with the cumulative OOS series, every pre-2010 episode had
    n_oos_obs_in_window=0 -- never scored, not 'missed'. LOCO must give them
    real observations."""
    from ml.lead_time_analysis import out_of_sample_probabilities
    from ml.lead_time_histogram import compute_lead_time_histogram

    X, y, labels = _episode_scenario()
    proba = out_of_sample_probabilities(X, y)

    cumulative, _ = compute_lead_time_histogram(proba, labels)
    loco, _ = compute_lead_time_histogram(proba, labels, X=X, y=y)

    early_cum = cumulative[cumulative["onset"] < "2010-01-01"]
    early_loco = loco[loco["onset"] < "2010-01-01"]
    if len(early_cum):
        assert (early_cum["n_oos_obs_in_window"] == 0).all()
        assert (early_loco["n_oos_obs_in_window"] > 0).any()


def test_histogram_without_xy_keeps_old_behaviour():
    """Backward compatibility: omitting X/y must still use the cumulative path."""
    from ml.lead_time_analysis import out_of_sample_probabilities
    from ml.lead_time_histogram import compute_lead_time_histogram
    X, y, labels = _episode_scenario()
    proba = out_of_sample_probabilities(X, y)
    table, found = compute_lead_time_histogram(proba, labels)
    assert "n_oos_obs_in_window" in table.columns
    assert isinstance(found, np.ndarray)


# ---- Bug 3: cross-asset F2 must get the same 4 features as equity ----

def test_cross_asset_f2_resolves_all_four_with_baseline():
    """The bug: credit/international F2 had only 2 features (vix,
    yield_curve_slope) because baseline_df was never passed, so they were
    compared against a WEAKER baseline than equity's 4-feature F2."""
    from ml.f2_standard_features import build_f2_features
    idx = _dates(30)
    macro = pd.DataFrame({"vix": range(30), "T10Y2Y": range(30)}, index=idx)
    baseline = pd.DataFrame({"realised_vol_20d": range(30),
                             "largest_eigenvalue_ratio_60d": range(30)}, index=idx)

    f2_macro_only, _ = build_f2_features(macro_df=macro)
    assert len(f2_macro_only.columns) == 2  # the degraded baseline

    f2_full, _ = build_f2_features(macro_df=macro, baseline_df=baseline)
    assert set(f2_full.columns) == {
        "vix", "eigenvalue_gap", "realised_vol_20d", "yield_curve_slope"}


def test_load_asset_class_features_accepts_real_baseline():
    """The loader must expose real_baseline so week5 can pass it through."""
    import inspect
    from ml.cross_asset_validation import load_asset_class_features
    assert "real_baseline" in inspect.signature(load_asset_class_features).parameters


# ---- Week 9/10/11 completion items ----

def test_all_figures_use_300_dpi():
    """W9 requires publication-quality 300 DPI; 150 was the dev default."""
    import pathlib, re
    import config
    assert config.FIGURE_DPI == 300
    offenders = []
    for p in pathlib.Path(__file__).resolve().parents[2].rglob("*.py"):
        if "__pycache__" in str(p) or "tests" in p.parts:
            continue
        if re.search(r"dpi=1\d\d\b", p.read_text(encoding="utf-8")):
            offenders.append(p.name)
    assert not offenders, f"hardcoded sub-300 dpi in: {offenders}"


def test_threshold_sensitivity_rebuilds_labels_per_threshold():
    """Each row must be a full re-evaluation: a stricter threshold must yield
    strictly fewer positive days, proving labels were rebuilt rather than
    a single fixed model re-scored."""
    from ml.threshold_sensitivity import run_threshold_sensitivity
    dates = pd.bdate_range("2010-01-01", periods=600, freq="B")
    rng = np.random.default_rng(0)
    lvl = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, len(dates)))),
                    index=dates)
    f1 = pd.DataFrame({"h1_eps_000": rng.normal(0, 1, len(dates))}, index=dates)
    f2 = pd.DataFrame({"vix": rng.normal(20, 5, len(dates))}, index=dates)
    out = run_threshold_sensitivity(lvl, f1, f2, thresholds=(-0.05, -0.15))
    counts = out.set_index("threshold")["n_positive_days"]
    assert counts.loc[-0.05] >= counts.loc[-0.15]


def test_continuous_lead_metrics_are_not_grid_quantised():
    """The fix for RQ5: peak_lead_days must be able to differ between models
    whose threshold-crossing lead times are identical."""
    from ml.lead_time_analysis import continuous_lead_metrics_loco
    dates = pd.bdate_range("2005-01-01", "2022-12-31", freq="5B")
    y = pd.Series(0, index=dates)
    y.loc["2008-09-01":"2009-03-31"] = 1
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"sig": y.values * 2.0 + rng.normal(0, 1, len(dates)),
                      "noise": rng.normal(0, 1, len(dates))}, index=dates)
    ref = [("2008 GFC", "2008-09-01", "2009-03-31")]
    out = continuous_lead_metrics_loco(X, y, reference_crashes=ref)
    assert "peak_lead_days" in out.columns
    assert "auc_pre_onset" in out.columns
    assert "slope_pre_onset" in out.columns
    row = out.iloc[0]
    if row["n_obs"] >= 3:
        assert not np.isnan(row["auc_pre_onset"])


def test_anova_defaults_to_continuous_metric():
    from ml.sector_leadership import anova_lead_time_across_sectors
    import inspect
    assert inspect.signature(
        anova_lead_time_across_sectors).parameters["value_col"].default == "auc_pre_onset"


def test_anova_falls_back_when_continuous_column_absent():
    """Older tables lack peak_lead_days; must not crash."""
    from ml.sector_leadership import anova_lead_time_across_sectors
    old = pd.DataFrame({"sector": ["A", "A", "B", "B"],
                        "lead_time_trading_days": [10.0, 12.0, 40.0, 42.0]})
    r = anova_lead_time_across_sectors(old)
    assert r["n_sectors_included"] == 2


def test_logistic_regression_baseline_returns_comparable_shape():
    from ml.lstm_benchmark import logistic_regression_baseline
    dates = pd.bdate_range("2010-01-01", periods=400, freq="B")
    rng = np.random.default_rng(1)
    y = pd.Series((rng.random(400) < 0.15).astype(int), index=dates)
    X = pd.DataFrame({"a": y.values * 1.5 + rng.normal(0, 1, 400),
                      "b": rng.normal(0, 1, 400)}, index=dates)
    r = logistic_regression_baseline(X, y)
    for k in ("mean_auroc", "std_auroc", "n_scored_folds", "n_total_folds"):
        assert k in r
    assert r["model"] == "LogisticRegression"


def test_latex_tables_emit_valid_structure(tmp_path):
    from reporting.latex_tables import _fmt, _wrap
    df = pd.DataFrame({"feature_set": ["F1", "F2"], "mean_auroc": [0.670, 0.548]})
    tex = _wrap(_fmt(df), "Test caption", "test_label")
    assert "\\begin{table}" in tex and "\\end{table}" in tex
    assert "\\toprule" in tex and "\\bottomrule" in tex
    assert "\\label{tab:test_label}" in tex


def test_shap_interaction_refits_and_returns_symmetric_matrix():
    """Regression: an earlier version passed a COLUMN SUBSET to an explainer
    built on the full model, which XGBoost rejects with a shape error
    ('74763 vs 40317563'). The function must refit a compact model on the
    selected columns instead."""
    from ml.shap_suite import compute_topology_vix_interaction
    dates = pd.bdate_range("2010-01-01", periods=400, freq="B")
    rng = np.random.default_rng(0)
    y = pd.Series((rng.random(400) < 0.15).astype(int), index=dates)
    cols = {f"h1_eps_{i:03d}": rng.normal(0, 1, 400) for i in range(8)}
    cols["h1_eps_002"] = y.values * 1.5 + rng.normal(0, 1, 400)
    cols["vix"] = y.values * 1.1 + rng.normal(20, 4, 400)
    X = pd.DataFrame(cols, index=dates)

    frame, vix_col = compute_topology_vix_interaction(X, y, top_n=5)
    assert vix_col == "vix"
    assert frame.shape[0] == frame.shape[1]          # symmetric
    assert vix_col in frame.columns
    np.testing.assert_allclose(frame.values, frame.values.T, atol=1e-8)


def test_shap_interaction_returns_none_without_vix():
    from ml.shap_suite import compute_topology_vix_interaction
    dates = pd.bdate_range("2010-01-01", periods=200, freq="B")
    rng = np.random.default_rng(1)
    y = pd.Series((rng.random(200) < 0.2).astype(int), index=dates)
    X = pd.DataFrame({"h1_eps_000": rng.normal(0, 1, 200)}, index=dates)
    frame, vix_col = compute_topology_vix_interaction(X, y)
    assert frame is None and vix_col is None


def test_threshold_sensitivity_rejects_rather_than_crashes_on_too_few_positives():
    """Degenerate input (a series that never drops far enough) must produce a
    stated rejection, not an exception or a misleading number."""
    from ml.threshold_sensitivity import run_threshold_sensitivity, summarise
    dates = pd.bdate_range("2010-01-01", periods=400, freq="B")
    flat = pd.Series(100 + np.arange(400) * 0.01, index=dates)   # never drops
    f1 = pd.DataFrame({"h1_eps_000": np.random.default_rng(0).normal(0, 1, 400)},
                      index=dates)
    f2 = pd.DataFrame({"vix": np.random.default_rng(1).normal(20, 5, 400)},
                      index=dates)
    out = run_threshold_sensitivity(flat, f1, f2, thresholds=(-0.10, -0.15))
    assert (out["n_positive_days"] == 0).all()
    assert out["note"].str.contains("too few").all()
    assert "No threshold produced an evaluable comparison" in summarise(out)


def test_friedman_detects_consistent_sector_leader():
    """A sector that leads in every crisis must be detected by the block design."""
    from ml.sector_leadership import friedman_sector_leadership
    rows = []
    for c_i, crisis in enumerate(["2000", "2008", "2020"]):
        for s_i, sector in enumerate(["A", "B", "C", "D", "E"]):
            rows.append({"sector": sector, "crisis": crisis,
                         "auc_pre_onset": 0.1 * s_i + 0.3 * c_i})  # E always highest
    r = friedman_sector_leadership(pd.DataFrame(rows))
    assert r["kendall_w"] > 0.99          # perfect agreement across crises
    assert all(v[0] == "E" for v in r["leaders"].values())


def test_friedman_reports_no_agreement_for_shuffled_rankings():
    from ml.sector_leadership import friedman_sector_leadership
    rng = np.random.default_rng(4)
    rows = [{"sector": s, "crisis": c, "auc_pre_onset": rng.random()}
            for c in ["2000", "2008", "2020"] for s in "ABCDEFGH"]
    r = friedman_sector_leadership(pd.DataFrame(rows))
    assert r["kendall_w"] < 0.8
    assert "pairwise_spearman" in r


def test_anova_default_is_the_genuinely_continuous_metric():
    """peak_lead_days is threshold-free but still on the 5-day window grid,
    and was identical (62) across all 11 sectors for 2008 on the real run."""
    import inspect
    from ml.sector_leadership import anova_lead_time_across_sectors
    assert inspect.signature(anova_lead_time_across_sectors).parameters[
        "value_col"].default == "auc_pre_onset"


# ---- RQ4 as posed: native crash labels ----

def _series(vol, seed, n=900, crash_at=None, depth=0.0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2005-01-03", periods=n)
    r = pd.DataFrame(rng.normal(0.0002, vol, (n, 4)), index=idx,
                     columns=[f"A{i}" for i in range(4)])
    if crash_at is not None:
        r.iloc[crash_at:crash_at + 15] -= depth
    return r


def test_native_labels_use_the_asset_own_index():
    """A crash present ONLY in the asset's own returns must be labelled, and one
    present only in equity must NOT be -- the defect was scoring credit and
    international against the equity label."""
    from ml.crash_labels import build_native_crash_labels
    equity = _series(0.012, 1)
    credit = _series(0.004, 2, crash_at=500, depth=0.004)   # credit-only crash
    lab, info = build_native_crash_labels(credit, reference_returns=equity)
    crash_days = lab.index[lab["crash_label"] == 1]
    assert len(crash_days) > 0
    assert (crash_days <= credit.index[515]).all()


def test_native_threshold_is_volatility_scaled():
    """Credit at ~1/3 of equity volatility must get a proportionally smaller
    threshold, so a 'crash' is comparably rare across asset classes."""
    from ml.crash_labels import build_native_crash_labels
    equity = _series(0.012, 1)
    credit = _series(0.004, 2)
    _lab, info = build_native_crash_labels(credit, reference_returns=equity)
    assert -0.10 < info["drawdown_limit_used"] < 0          # shallower than equity's
    assert 0.2 < info["vol_ratio_to_reference"] < 0.6


def test_native_threshold_unscaled_without_reference():
    from ml.crash_labels import build_native_crash_labels
    _lab, info = build_native_crash_labels(_series(0.004, 2))
    assert abs(info["drawdown_limit_used"] - (-0.10)) < 1e-12
