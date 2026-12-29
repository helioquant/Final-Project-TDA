"""
Unit tests for Week 7: international generalisation (transfer) and SHAP suite.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.international_generalisation import (
    evaluate_transfer,
    run_international_generalisation,
    train_source_model,
)
from ml.shap_suite import nearest_date_before, save_crisis_waterfalls


# ---------------- international generalisation ----------------

def _make_separable_f1(n=300, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-01", periods=n, freq="D")
    y = pd.Series((rng.random(n) < 0.15).astype(int), index=idx)
    # Feature that's cleanly separable by the label, so a fitted model should
    # score meaningfully above chance -- lets us test the transfer plumbing
    # without depending on it learning a good rule from noise.
    X = pd.DataFrame({
        "h1_eps_000": y.values + rng.normal(0, 0.1, n),
        "h1_eps_001": rng.normal(0, 1, n),
    }, index=idx)
    return X, y


def test_train_source_model_returns_fitted_model_and_cv():
    X, y = _make_separable_f1()
    model, cv = train_source_model(X, y)
    assert model is not None
    assert cv["n_total_folds"] > 0
    # Fitted model must actually be usable for prediction.
    proba = model.predict_proba(X.values)[:, 1]
    assert len(proba) == len(X)


def test_evaluate_transfer_raises_on_column_mismatch():
    X, y = _make_separable_f1()
    model, _ = train_source_model(X, y)

    target = X.rename(columns={"h1_eps_001": "h1_eps_002"})  # different schema
    with pytest.raises(ValueError, match="schema"):
        evaluate_transfer(model, list(X.columns), target, y, "credit")


def test_evaluate_transfer_matching_schema_scores_above_chance():
    X, y = _make_separable_f1(seed=1)
    model, _ = train_source_model(X, y)

    # A second, independently generated but SAME-schema dataset with the same
    # separable structure -- transfer should do meaningfully better than
    # random (0.5 AUROC) on this, since the signal is literally the same
    # feature construction.
    X_target, y_target = _make_separable_f1(seed=2)
    result = evaluate_transfer(model, list(X.columns), X_target, y_target, "test_asset")

    assert result["asset_class"] == "test_asset"
    assert result["n_rows"] == len(y_target)
    assert result["transfer_auroc"] > 0.6


def test_evaluate_transfer_single_class_target_returns_nan_not_crash():
    X, y = _make_separable_f1()
    model, _ = train_source_model(X, y)

    all_negative_target = pd.Series(np.zeros(50, dtype=int),
                                    index=pd.date_range("2010-01-01", periods=50))
    X_target = pd.DataFrame({
        "h1_eps_000": np.zeros(50), "h1_eps_001": np.zeros(50),
    }, index=all_negative_target.index)

    result = evaluate_transfer(model, list(X.columns), X_target, all_negative_target, "degenerate")
    assert np.isnan(result["transfer_auroc"])
    assert np.isnan(result["transfer_pr_auc"])


def test_run_international_generalisation_includes_source_and_every_target():
    X_equity, y_equity = _make_separable_f1(seed=3)
    X_credit, y_credit_labels = _make_separable_f1(seed=4)
    X_intl, y_intl_labels = _make_separable_f1(seed=5)

    # run_international_generalisation aligns each target internally against
    # a SHARED crash_labels series (see ml.data_access.align_features_labels),
    # so build one shared label series and matching feature frames.
    crash_labels = y_equity.to_frame("crash_label")

    table, source_cv = run_international_generalisation(
        X_equity, y_equity,
        target_datasets={
            "credit": (X_credit.set_axis(y_equity.index[:len(X_credit)]), crash_labels.iloc[:len(X_credit)]),
        },
    )
    assert "credit" in table["asset_class"].values
    assert any("source" in a for a in table["asset_class"].values)


# ---------------- SHAP suite helpers ----------------

def test_nearest_date_before_picks_latest_qualifying_date():
    idx = pd.DatetimeIndex(["2020-01-01", "2020-01-10", "2020-01-20", "2020-02-01"])
    result = nearest_date_before(idx, "2020-01-25")
    assert result == pd.Timestamp("2020-01-20")


def test_nearest_date_before_returns_none_when_nothing_precedes_target():
    idx = pd.DatetimeIndex(["2020-06-01", "2020-07-01"])
    result = nearest_date_before(idx, "2020-01-01")
    assert result is None


def test_nearest_date_before_respects_lookback_guard():
    idx = pd.DatetimeIndex(["2018-01-01"])  # more than 2 years before target
    result = nearest_date_before(idx, "2020-01-01", max_lookback_days=30)
    assert result is None


def test_save_crisis_waterfalls_reports_none_not_crash_when_unexplainable(tmp_path):
    # No out-of-sample data at all -> every crisis should come back with
    # explained_date=None and path=None, not raise.
    empty_shap = pd.DataFrame(columns=["h1_eps_000"])
    empty_base = pd.Series(dtype=float)
    empty_X = pd.DataFrame(columns=["h1_eps_000"])

    result = save_crisis_waterfalls(
        empty_shap, empty_base, empty_X, tmp_path,
        reference_crashes=[("Test crisis", "2020-03-01", "2020-04-01")],
    )
    assert result.iloc[0]["explained_date"] is None
    assert result.iloc[0]["path"] is None


def _make_explainable_shap_inputs(n=40, seed=0):
    idx = pd.bdate_range("2020-01-01", periods=n)
    rng = np.random.default_rng(seed)
    shap_df = pd.DataFrame(rng.normal(0, 1, (n, 2)),
                           index=idx, columns=["h1_eps_000", "h1_eps_001"])
    base_values = pd.Series(0.1, index=idx)
    X = pd.DataFrame(rng.normal(0, 1, (n, 2)),
                     index=idx, columns=["h1_eps_000", "h1_eps_001"])
    return shap_df, base_values, X


def test_waterfall_path_is_relative_to_project_root_not_absolute(tmp_path, monkeypatch):
    """
    Regression test for a real bug: save_crisis_waterfalls used to store
    str(path) directly, which on a real run produced a machine-specific
    absolute path (observed in practice as a literal
    "C:\\Users\\ADMIN\\Downloads\\...\\shap_waterfall_2020_COVID.png" baked
    into shap_waterfall_index.csv -- meaningless on any other machine). The
    path stored now must be relative to config.BASE_DIR, and joining it back
    with BASE_DIR must point at a file that actually exists.
    """
    import config as project_config
    shap_df, base_values, X = _make_explainable_shap_inputs()

    # output_dir must be under BASE_DIR for the relative-path branch to
    # apply; use a subdirectory of the real FIGURE_DIR so this exercises the
    # actual code path a real run takes, and clean up afterward.
    out_dir = project_config.FIGURE_DIR / "test_shap_waterfall_tmp"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        result = save_crisis_waterfalls(
            shap_df, base_values, X, out_dir,
            reference_crashes=[("Test crisis", "2020-02-01", "2020-03-01")],
        )
        stored_path = result.iloc[0]["path"]
        assert stored_path is not None
        # The core assertion: NOT an absolute path.
        assert not Path(stored_path).is_absolute(), (
            f"path should be relative to BASE_DIR, got absolute: {stored_path}")
        # And it must round-trip to a real file.
        full_path = project_config.BASE_DIR / stored_path
        assert full_path.exists(), f"resolved path does not exist: {full_path}"
    finally:
        import shutil
        shutil.rmtree(out_dir, ignore_errors=True)


def test_waterfall_path_falls_back_gracefully_outside_base_dir(tmp_path):
    """When output_dir is NOT under config.BASE_DIR (e.g. a pytest tmp_path,
    or any location outside the project root), the relative-path computation
    cannot apply -- confirm this degrades to a usable absolute path instead
    of raising."""
    shap_df, base_values, X = _make_explainable_shap_inputs()
    result = save_crisis_waterfalls(
        shap_df, base_values, X, tmp_path,
        reference_crashes=[("Test crisis", "2020-02-01", "2020-03-01")],
    )
    stored_path = result.iloc[0]["path"]
    assert stored_path is not None
    assert Path(stored_path).exists()
