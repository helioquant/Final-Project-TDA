"""
Tests for tda.significance_and_evolution.h2_void_analysis's window-sampling
logic.

Real bug this protects against: the previous version sorted crash-adjacent
windows first and took the top max_windows, which (a) never included a
calm-period comparison group at all (confirmed on a real run: 100% of the 20
sampled windows had near_crash=True) and (b) exhausted the whole budget on
whichever single crisis happened to fall earliest chronologically (confirmed:
the real sample covered only 2001-01-04 to 2001-08-02, even though later
crises existed in the data).
"""

import numpy as np
import pandas as pd

from tda.significance_and_evolution import h2_void_analysis


def _random_distance_matrix(n=8, seed=0):
    """A small, valid (symmetric, zero-diagonal, [0,2]-bounded) distance
    matrix, cheap enough for H2 to compute quickly in a test."""
    rng = np.random.default_rng(seed)
    A = rng.uniform(0, 1.4, (n, n))
    D = (A + A.T) / 2
    np.fill_diagonal(D, 0)
    return D


def _make_multi_crisis_scenario(n_windows=120, seed=1):
    """Three well-separated crisis clusters plus a large calm region, spread
    across a long date range -- exactly the shape that exposed the original
    bug (multiple distinct crises, most of the timeline calm)."""
    dates = pd.bdate_range("2000-01-01", periods=n_windows, freq="5B")
    labels = pd.Series(0, index=pd.bdate_range(dates[0], dates[-1]))
    # Three separated crisis periods, each with real crash-labelled days.
    for start_idx in (10, 50, 95):
        crisis_dates = dates[start_idx:start_idx + 3]
        for d in crisis_dates:
            labels.loc[d:d + pd.Timedelta(days=5)] = 1
    crash_labels = pd.DataFrame({"crash_label": labels})

    by_date = [(d, _random_distance_matrix(seed=i)) for i, d in enumerate(dates)]
    return by_date, crash_labels


def test_sample_includes_both_crash_and_calm_windows():
    by_date, crash_labels = _make_multi_crisis_scenario()
    results_df, _timing, comparison = h2_void_analysis(
        by_date, crash_labels, max_windows=20, thresh=0.8)

    assert comparison["n_crash_windows"] > 0
    assert comparison["n_calm_windows"] > 0
    assert results_df["near_crash"].nunique() == 2


def test_crash_sample_spans_multiple_distinct_episodes():
    """The core fix: crash-adjacent windows in the sample must come from
    MORE than one crisis cluster, not just whichever appears first
    chronologically."""
    by_date, crash_labels = _make_multi_crisis_scenario()
    results_df, _timing, _comparison = h2_void_analysis(
        by_date, crash_labels, max_windows=30, thresh=0.8)

    crash_dates = results_df.loc[results_df["near_crash"], "date"]
    assert len(crash_dates) > 0
    # The three synthetic crises are centred around dates[10], dates[50],
    # dates[95] -- roughly day 50, 250, 475 into the range. If the sample
    # only covered the first crisis, every crash date would cluster near the
    # start; confirm it spans a wide range instead.
    span_days = (crash_dates.max() - crash_dates.min()).days
    assert span_days > 200, (
        f"crash-adjacent sample only spans {span_days} days -- looks like "
        f"it's still stuck on a single early crisis")


def test_comparison_returns_mann_whitney_with_enough_windows():
    by_date, crash_labels = _make_multi_crisis_scenario()
    _results_df, _timing, comparison = h2_void_analysis(
        by_date, crash_labels, max_windows=30, thresh=0.8)

    if comparison["n_crash_windows"] >= 3 and comparison["n_calm_windows"] >= 3:
        assert comparison["significant_05"] is not None
        assert not np.isnan(comparison["p_value"])
        assert comparison["note"] == ""


def test_comparison_is_undefined_with_no_crash_labels_at_all():
    """No crashes anywhere -> every window is calm -> the comparison cannot
    be computed, and this must be stated via 'note', not silently produce a
    p-value from a degenerate/empty crash group."""
    dates = pd.bdate_range("2010-01-01", periods=40, freq="5B")
    crash_labels = pd.DataFrame({
        "crash_label": pd.Series(0, index=pd.bdate_range(dates[0], dates[-1]))
    })
    by_date = [(d, _random_distance_matrix(seed=i)) for i, d in enumerate(dates)]

    results_df, _timing, comparison = h2_void_analysis(
        by_date, crash_labels, max_windows=20, thresh=0.8)

    assert comparison["n_crash_windows"] == 0
    assert comparison["significant_05"] is None
    assert comparison["note"] != ""
    assert (~results_df["near_crash"]).all()


def test_results_df_has_near_crash_column_for_reconstructing_the_comparison():
    by_date, crash_labels = _make_multi_crisis_scenario()
    results_df, _timing, _comparison = h2_void_analysis(
        by_date, crash_labels, max_windows=20, thresh=0.8)
    assert "near_crash" in results_df.columns
    assert results_df["near_crash"].dtype == bool
