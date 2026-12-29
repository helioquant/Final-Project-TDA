"""
Tests for ml/f3_pca.py -- PCA-reduced F3 with per-fold PCA fitting.

The most important test here is the no-leakage check: PCA must be refit on
each fold's TRAINING data only. If it were fit once on the whole date range,
the component axes would incorporate future test-fold structure -- exactly
the leakage the purge gap / expanding-window design exists to prevent.
"""

import numpy as np
import pandas as pd
import pytest

from ml.f3_combined_features import build_f1_f2_f3
from ml.f3_pca import compare_f3_architectures, cross_validated_auroc_pca_f3


def _make_scenario(n_f1=40, seed=0):
    dates = pd.bdate_range("2005-01-01", "2022-12-31", freq="5B")
    rng = np.random.default_rng(seed)
    y = pd.Series(0, index=dates)
    for s, e in [("2008-09-01", "2009-03-31"), ("2020-02-15", "2020-04-15")]:
        y.loc[s:e] = 1
    f1 = pd.DataFrame(rng.normal(0, 1, (len(dates), n_f1)), index=dates,
                      columns=[f"h1_eps_{i:03d}" for i in range(n_f1)])
    f1["h1_eps_005"] += y.values * 1.5
    f2 = pd.DataFrame({
        "vix": y.values * 1.0 + rng.normal(0, 1, len(dates)),
        "realised_vol_20d": rng.normal(0, 1, len(dates)),
    }, index=dates)
    labels = pd.DataFrame({"crash_label": y})
    aligned, y_al = build_f1_f2_f3(f1, f2, labels)
    return aligned, y_al


def test_result_has_same_keys_as_standard_cv_plus_pca_extras():
    aligned, y = _make_scenario()
    r = cross_validated_auroc_pca_f3(aligned["F1"], aligned["F2"], y, n_components=10)
    for key in ("fold_auroc", "mean_auroc", "std_auroc", "mean_pr_auc",
                "fold_detail", "n_scored_folds", "n_total_folds", "single_class_folds"):
        assert key in r
    assert r["n_components_requested"] == 10
    assert len(r["n_components_used"]) == r["n_total_folds"]
    assert len(r["explained_variance_ratio"]) == r["n_total_folds"]


def test_pca_is_fit_per_fold_not_globally():
    """Direct no-leakage check: the explained-variance ratio must DIFFER across
    folds, because each fold fits PCA on a different training subset. If PCA
    had been fit once on the full date range (leaking future structure into
    the component axes), every fold would report the identical value."""
    aligned, y = _make_scenario()
    r = cross_validated_auroc_pca_f3(aligned["F1"], aligned["F2"], y, n_components=10)
    evr = r["explained_variance_ratio"]
    assert len(set(round(v, 6) for v in evr)) > 1, (
        f"explained variance identical across all folds ({evr}) -- PCA looks "
        f"like it was fit globally, not per fold")


def test_n_components_is_clamped_to_available_features():
    """Requesting more components than F1 has columns must not error --
    it should clamp to the number of features actually available."""
    aligned, y = _make_scenario(n_f1=8)
    r = cross_validated_auroc_pca_f3(aligned["F1"], aligned["F2"], y, n_components=50)
    assert all(n <= 8 for n in r["n_components_used"])


def test_explained_variance_is_a_valid_fraction():
    aligned, y = _make_scenario()
    r = cross_validated_auroc_pca_f3(aligned["F1"], aligned["F2"], y, n_components=10)
    for v in r["explained_variance_ratio"]:
        assert 0.0 <= v <= 1.0 + 1e-9


def test_more_components_retain_more_variance():
    """A basic sanity check on the PCA plumbing: keeping more components
    must explain at least as much variance as keeping fewer."""
    aligned, y = _make_scenario()
    r5 = cross_validated_auroc_pca_f3(aligned["F1"], aligned["F2"], y, n_components=5)
    r20 = cross_validated_auroc_pca_f3(aligned["F1"], aligned["F2"], y, n_components=20)
    for v5, v20 in zip(r5["explained_variance_ratio"], r20["explained_variance_ratio"]):
        assert v20 >= v5 - 1e-9


def test_compare_f3_architectures_includes_reference_rows_and_pca_rows():
    aligned, y = _make_scenario()
    table = compare_f3_architectures(aligned, y, n_components_grid=(5, 10))
    archs = table["architecture"].tolist()
    assert any(a.startswith("F1_only") for a in archs)
    assert any(a.startswith("F2_only") for a in archs)
    assert any(a.startswith("F3_raw_concat") for a in archs)
    assert any("pca5" in a for a in archs)
    assert any("pca10" in a for a in archs)


def test_compare_f3_architectures_skips_pca_sizes_that_would_not_reduce():
    """A PCA size >= the number of F1 columns performs no reduction, so it's
    a redundant row and should be skipped rather than reported as if it
    were a distinct architecture."""
    aligned, y = _make_scenario(n_f1=8)
    table = compare_f3_architectures(aligned, y, n_components_grid=(5, 8, 50))
    archs = table["architecture"].tolist()
    assert any("pca5" in a for a in archs)
    assert not any("pca8" in a for a in archs)
    assert not any("pca50" in a for a in archs)


def test_compare_f3_architectures_is_sorted_by_auroc_descending():
    aligned, y = _make_scenario()
    table = compare_f3_architectures(aligned, y, n_components_grid=(5, 10))
    aurocs = table["mean_auroc"].dropna().tolist()
    assert aurocs == sorted(aurocs, reverse=True)
