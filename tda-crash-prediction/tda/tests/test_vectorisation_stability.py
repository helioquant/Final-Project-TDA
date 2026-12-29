"""
Tests for the vectorisation-ablation stability check (tda/vectorisation_and_figures.py).

Two real-data runs of this ablation produced DIFFERENT top-ranked methods
(persistence_images once, betti_curves another time) with heavily overlapping
error bars -- these tests confirm the new stability check correctly tells the
two situations apart: a genuine, large signal gap between methods should be
flagged as statistically distinguishable, and a noise-level gap should not.
"""

import numpy as np
import pandas as pd
import pytest

from tda.vectorisation_and_figures import vectorisation_ablation


def _make_inputs(n_windows=300, n_epsilon=20, n_pi=16, seed=0,
                 scalars_signal_strength=0.0):
    """
    Build (betti_array, pi_array, topology_features, dates, labels).

    scalars_signal_strength controls how strongly the 'scalars' vectorisation
    (built from topology_features) predicts the label:
      0.0  -> pure noise, same as every other method (tests the null case)
      high -> near-perfect predictor, so 'scalars' should clearly outrank the
              others (tests the real-signal-gap case)
    Betti curves and persistence images are ALWAYS pure noise here, so any
    significant top-2 gap in the signal case is unambiguously driven by the
    engineered scalars column, not incidental noise correlation.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-01", periods=n_windows, freq="5B")
    y = rng.integers(0, 2, n_windows)
    # Make sure both classes are reasonably represented.
    if y.sum() < 20:
        y[:20] = 1

    betti_array = rng.normal(0, 1, (n_windows, n_epsilon, 2))
    pi_array = rng.normal(0, 1, (n_windows, n_pi))

    noise = rng.normal(0, 1, n_windows)
    scalar_signal = scalars_signal_strength * y + (1 - scalars_signal_strength) * noise
    topology_features = pd.DataFrame({
        "h1_persistence_entropy": scalar_signal,
        "h1_max_persistence": rng.normal(0, 1, n_windows),
        "h1_total_persistence": rng.normal(0, 1, n_windows),
        "wasserstein_velocity": rng.normal(0, 1, n_windows),
    }, index=dates)

    labels = pd.Series(y, index=dates, name="crash_label")
    return betti_array, pi_array, topology_features, dates, labels


def test_table_has_ci_columns_and_they_are_well_formed():
    betti, pi, tf, dates, labels = _make_inputs(scalars_signal_strength=0.9, seed=1)
    table, _pairwise = vectorisation_ablation(betti, pi, tf, dates, labels)

    for col in ("oos_auroc", "ci_low", "ci_high"):
        assert col in table.columns

    scored = table.dropna(subset=["oos_auroc"])
    assert len(scored) > 0
    # A confidence interval must actually bracket its own point estimate.
    for _, row in scored.iterrows():
        assert row["ci_low"] <= row["oos_auroc"] <= row["ci_high"]


def test_large_real_signal_gap_is_flagged_significant():
    """When one method has a genuine, strong, engineered signal advantage
    over the others, the pairwise stability check should say so."""
    betti, pi, tf, dates, labels = _make_inputs(scalars_signal_strength=0.95, seed=2)
    table, pairwise = vectorisation_ablation(betti, pi, tf, dates, labels)

    # 'scalars' should be the clear top method given the engineered signal.
    top_method = table.iloc[0]["method"]
    assert top_method == "scalars"

    assert pairwise["ok"], pairwise.get("reason")
    assert pairwise["auc_diff"] > 0.1  # a real, large gap, not noise-level
    assert pairwise["significant_05"] is True


def test_noise_level_gap_is_not_flagged_significant():
    """When every method is equally uninformative, the top-2 gap is noise
    and must NOT be reported as a distinguishable ranking."""
    betti, pi, tf, dates, labels = _make_inputs(scalars_signal_strength=0.0, seed=3)
    table, pairwise = vectorisation_ablation(betti, pi, tf, dates, labels)

    assert pairwise["ok"], pairwise.get("reason")
    # With no real signal anywhere, the top-2 methods should not be
    # statistically distinguishable from one another.
    assert pairwise["significant_05"] is False


def test_pairwise_reports_which_methods_were_compared():
    betti, pi, tf, dates, labels = _make_inputs(scalars_signal_strength=0.9, seed=4)
    _table, pairwise = vectorisation_ablation(betti, pi, tf, dates, labels)
    assert pairwise["ok"]
    assert pairwise["method_a"] != pairwise["method_b"]
    assert pairwise["n_common"] > 10
