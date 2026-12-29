"""
ML & Validation orchestrator — Weeks 1-3.

Run this from the project root:   python -m ml.run_core

Executes deliverables in order and writes outputs into
outputs/ml_reports and outputs/figures:

  Week 1  - expanding-window CV skeleton (ml/cross_validation.py)
  Week 2  - crash labels (index/SPY based) + reference-crash verification
          - F2 standard feature set
          - 5-fold expanding-window CV XGBoost baseline AUROC per fold
  Week 3  - class-balance + scale_pos_weight note
          - time-series-safe random search on F2
          - SHAP TreeExplainer + F2 beeswarm PNG
          - F1 (topology-only) feature matrix from Betti curves
          - F1 vs F2 AUROC comparison table

Data sourcing
-------------
For every real artefact (returns, macro features, crash labels, Betti curves)
the runner uses the real file if it exists, and otherwise falls back to the
synthetic generator so the whole sequence runs end-to-end today. Each
fallback is printed clearly.
"""

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml import ml_config
from ml.cross_validation import ExpandingWindowSplit, describe_splits
from ml.crash_labels import (
    build_crash_labels_from_index,
    build_crash_labels_from_returns,
    class_balance,
    verify_reference_crashes,
)
from ml.data_access import align_features_labels, align_multiple, load_returns
from ml.f1_topology_features import build_f1_from_betti_array, load_f1_features
from ml.f2_standard_features import (
    build_f2_features, summarise_f2, validate_and_report_f2,
)
from ml.models import (
    compare_feature_sets,
    cross_validated_auroc,
    time_series_random_search,
)
from ml.shap_analysis import compute_shap_values, mean_abs_importance, save_beeswarm


def banner(text):
    print("\n" + "=" * 64)
    print(text)
    print("=" * 64)


class MissingRealData(FileNotFoundError):
    """Raised when a required real-data artefact is absent.

    This project no longer silently substitutes synthetic data for missing
    real inputs. Every synthetic fallback that used to sit in these loaders
    was a way for a "real run" to quietly become a partly-synthetic one --
    which is exactly how RQ4's credit/international result was reported as a
    finding for weeks before the provenance column exposed it. Failing loudly
    here means a missing upstream artefact stops the run at the point of
    failure instead of propagating into a plausible-looking number.
    """


def load_returns_or_synthetic():
    """Load real returns. Name kept for callers; no synthetic path remains."""
    if not Path(ml_config.RETURNS_FILE).exists():
        raise MissingRealData(
            f"returns file not found: {ml_config.RETURNS_FILE}\n"
            f"Run the data pipeline first:  python -m data.pipeline "
            f"(or python run.py, which chains every stage)."
        )
    print(f"[real] returns: {ml_config.RETURNS_FILE}")
    return load_returns(ml_config.RETURNS_FILE), False


def load_macro_or_synthetic(returns=None):
    """Load real macro features (FRED), else the baseline-features file.
    Raises MissingRealData if neither exists -- no synthetic substitution."""
    if Path(ml_config.MACRO_FEATURES_FILE).exists():
        print(f"[real] macro features: {ml_config.MACRO_FEATURES_FILE}")
        df = pd.read_csv(ml_config.MACRO_FEATURES_FILE, index_col=0)
        df.index = pd.to_datetime(df.index)
        return df, False
    if Path(ml_config.BASELINE_FEATURES_FILE).exists():
        print(f"[real] baseline features (fallback for F2): {ml_config.BASELINE_FEATURES_FILE}")
        df = pd.read_csv(ml_config.BASELINE_FEATURES_FILE, index_col=0)
        df.index = pd.to_datetime(df.index)
        return df, False
    raise MissingRealData(
        f"no macro or baseline features found "
        f"({ml_config.MACRO_FEATURES_FILE} / {ml_config.BASELINE_FEATURES_FILE}).\n"
        f"Run the data pipeline first:  python -m data.pipeline"
    )


def load_baseline_features_if_present():
    """
    Load baseline_features.csv if it exists, else None.

    Why this is separate from load_macro_or_synthetic: that function is an
    EITHER/OR fallback chain (macro_features.csv, else baseline_features.csv,
    else synthetic) -- correct for its OTHER caller (ml/run_benchmarks.py's
    lightweight "F2-lite" live-dashboard model, which deliberately wants only
    ONE simple source). But when building the REAL F2 feature set below, that
    either/or logic is a bug: on a real run macro_features.csv exists (real
    VIX/T10Y2Y/credit from FRED), so load_macro_or_synthetic takes that branch
    and never even looks at baseline_features.csv -- which is the ONLY source
    for eigenvalue_gap (largest_eigenvalue_ratio_60d) and realised_vol_20d.
    Confirmed by tracing: those two features can never resolve while
    macro_features.csv exists, regardless of whether baseline_features.csv is
    also present, because it's simply never loaded. This loader is called
    IN ADDITION to load_macro_or_synthetic below, not instead of it, so
    build_f2_features can check both sources the way it was designed to.
    """
    if Path(ml_config.BASELINE_FEATURES_FILE).exists():
        print(f"[real] baseline features (for eigenvalue_gap / realised_vol_20d): "
             f"{ml_config.BASELINE_FEATURES_FILE}")
        df = pd.read_csv(ml_config.BASELINE_FEATURES_FILE, index_col=0)
        df.index = pd.to_datetime(df.index)
        return df
    return None


def load_betti_or_synthetic(returns=None):
    """Load real F1 topology features. Raises MissingRealData if the TDA
    handover is absent -- no synthetic Betti curves are generated."""
    try:
        f1, source = load_f1_features(
            topology_csv_path=ml_config.TOPOLOGY_FEATURES_FILE,
            betti_npz_path=ml_config.BETTI_CURVE_FILE,
        )
    except FileNotFoundError as exc:
        raise MissingRealData(
            f"no TDA handover found ({ml_config.BETTI_CURVE_FILE} / "
            f"{ml_config.TOPOLOGY_FEATURES_FILE}): {exc}\n"
            f"Run the TDA stage first:  python -m tda.run_core"
        ) from exc
    print(f"[real] F1 topology features: {source}")
    return f1


def main():
    ml_config.ensure_output_dirs()
    synthetic_used = False

    # ---------------- Week 1: CV skeleton ----------------
    banner("WEEK 1  Expanding-window CV skeleton")
    splitter = ExpandingWindowSplit(
        n_splits=ml_config.N_CV_FOLDS,
        initial_train_fraction=ml_config.INITIAL_TRAIN_FRACTION,
        purge_gap=ml_config.PURGE_GAP,
    )
    print(f"  {ml_config.N_CV_FOLDS} folds, "
          f"initial_train_fraction={ml_config.INITIAL_TRAIN_FRACTION}, "
          f"purge_gap={ml_config.PURGE_GAP}")

    returns, ret_synth = load_returns_or_synthetic()
    synthetic_used = synthetic_used or ret_synth
    print(f"  Returns: {returns.shape[0]} rows x {returns.shape[1]} assets")

    fold_summary = describe_splits(splitter, len(returns))
    for f in fold_summary:
        print(f"    fold {f['fold']}: train={f['train_size']} test={f['test_size']}")

    # ---------------- Week 2: crash labels ----------------
    banner("WEEK 2  Crash labels + reference-crash verification")
    # Crash labels from the REAL market index (the plan's actual definition:
    # S&P 500 forward drawdown). The equal-weighted portfolio proxy below is
    # only a documented fallback -- it is a different series (equal weighting
    # overweights small caps, shifting drawdown depth and timing), so which
    # one was used is recorded in the label provenance printed here.
    if Path(ml_config.MARKET_INDEX_FILE).exists():
        index_df = pd.read_csv(ml_config.MARKET_INDEX_FILE, index_col=0)
        index_df.index = pd.to_datetime(index_df.index)
        index_level = index_df.iloc[:, 0].dropna()
        crash_labels = build_crash_labels_from_index(index_level)
        label_source = f"REAL market index ({ml_config.MARKET_INDEX_FILE.name})"
    else:
        crash_labels = build_crash_labels_from_returns(returns)
        label_source = ("PROXY: equal-weighted portfolio of the universe "
                        "(no market_index.csv -- run the data pipeline to fetch it)")
    print(f"  Crash-label source: {label_source}")
    verification = verify_reference_crashes(crash_labels)
    print(verification.to_string(index=False))
    if not verification["fired"].all():
        print("  WARNING: not every reference crisis fired a positive label.")
    verification.to_csv(ml_config.ML_REPORT_DIR / "reference_crash_verification.csv", index=False)

    # ---------------- Week 2: F2 baseline ----------------
    banner("WEEK 2  F2 standard feature set + XGBoost baseline")
    macro_df, macro_synth = load_macro_or_synthetic(returns)
    synthetic_used = synthetic_used or macro_synth
    f2_features, provenance = build_f2_features(
        macro_df=macro_df, baseline_df=load_baseline_features_if_present())
    print(summarise_f2(f2_features, provenance))
    validate_and_report_f2(f2_features, provenance, save_path=ml_config.F2_PROVENANCE_FILE)

    X2, y = align_features_labels(f2_features, crash_labels)
    print(f"  Aligned F2 rows: {len(X2)}")

    f2_cv = cross_validated_auroc(X2, y)
    f2_table = pd.DataFrame(f2_cv["fold_detail"])
    print(f2_table.to_string(index=False))
    print(f"  F2 mean AUROC = {f2_cv['mean_auroc']:.3f} +/- {f2_cv['std_auroc']:.3f}"
          if not pd.isna(f2_cv["mean_auroc"]) else "  F2 mean AUROC = NaN (all folds single-class)")
    if f2_cv["single_class_folds"] > 0:
        print(f"  NOTE: {f2_cv['single_class_folds']} / {f2_cv['n_total_folds']} folds were single-class.")
        print("  Crashes are rare and time-clustered, so some expanding folds are")
        print("  single-class. With real data, consider fewer folds, a larger initial")
        print("  train fraction, or reporting PR-AUC alongside AUROC (Week 5 task).")
    f2_table.to_csv(ml_config.F2_BASELINE_AUROC_FILE, index=False)

    # ---------------- Week 3: class balance ----------------
    banner("WEEK 3  Class balance + scale_pos_weight")
    balance = class_balance(crash_labels)
    print(balance)
    pd.DataFrame([balance]).to_csv(ml_config.CLASS_BALANCE_FILE, index=False)

    # ---------------- Week 3: random search ----------------
    banner("WEEK 3  Time-series-safe random search on F2")
    search = time_series_random_search(X2, y, n_iter=ml_config.N_SEARCH_ITERATIONS)
    print(f"  Best F2 mean AUROC = {search['best_mean_auroc']:.3f} "
          f"+/- {search['best_std_auroc']:.3f}")
    tuned = {k: v for k, v in search["best_params"].items()
             if k in ml_config.XGB_SEARCH_SPACE}
    print(f"  Best params (searched): {tuned}")
    search["results_table"].to_csv(ml_config.TUNING_RESULT_FILE, index=False)

    # ---------------- Week 3: SHAP on F2 ----------------
    banner("WEEK 3  SHAP TreeExplainer + F2 beeswarm")
    f2_full = cross_validated_auroc(X2, y, return_models=True)
    last_model = f2_full["models"][-1]
    shap_values, _ = compute_shap_values(last_model, X2)
    importance = mean_abs_importance(shap_values, list(X2.columns))
    print(importance.to_string(index=False))
    importance.to_csv(ml_config.ML_REPORT_DIR / "f2_shap_importance.csv", index=False)
    save_beeswarm(shap_values, X2, ml_config.SHAP_BEESWARM_FILE,
                  title="SHAP beeswarm - F2 standard model")
    print(f"  Beeswarm saved: {ml_config.SHAP_BEESWARM_FILE}")

    # ---------------- Week 3: F1 + comparison ----------------
    banner("WEEK 3  F1 topology features + F1 vs F2 comparison")
    f1_features = load_betti_or_synthetic(returns)
    print(f"  F1 matrix: {f1_features.shape[0]} rows x {f1_features.shape[1]} features")

    aligned, y_common = align_multiple({"F1": f1_features, "F2": f2_features}, crash_labels)
    print(f"  Common rows for fair F1/F2 comparison: {len(y_common)}")
    comparison = compare_feature_sets(aligned, y_common)
    print(comparison.to_string(index=False))
    comparison.to_csv(ml_config.F1_VS_F2_TABLE_FILE, index=False)

    banner("DONE (Weeks 1-3)")
    if synthetic_used:
        print("NOTE: synthetic stand-in data was used for one or more inputs.")
        print("Drop the real artefacts into data/processed/ and rerun; the same")
        print("code will consume them with no changes.")
    print(f"Reports: {ml_config.ML_REPORT_DIR}")
    print(f"Figures: {ml_config.ML_FIGURE_DIR}")

    return {
        "returns": returns,
        "crash_labels": crash_labels,
        "f1_features": f1_features,
        "f2_features": f2_features,
        "aligned": aligned,
        "y_common": y_common,
        "synthetic_used": synthetic_used,
    }


if __name__ == "__main__":
    main()
