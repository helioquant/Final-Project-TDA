"""
ML & Validation orchestrator — Week 4.

Run this AFTER ml/run_core.py (Weeks 1-3). It reuses that run's returns, F1/F2
features, and crash labels rather than recomputing them, so Weeks 1-3 and
Week 4 always agree on the same data.

  python ml/run_feature_sets.py

Deliverables (per the 11-week plan):
  - F3 combined model: F1 (topology) + F2 (standard), added to the F1-vs-F2
    comparison to make it F1 vs F2 vs F3.
  - SHAP heatmap: out-of-sample SHAP values for the F3 model, top features
    over time, so we can see WHEN each feature drives the crash probability up
    rather than just its average importance.
  - Lead-time analysis: for each reference crisis, the first out-of-sample
    alarm (F3 model, threshold 0.5) and how many trading days before onset
    that gave the team.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml import ml_config
from ml.f3_combined_features import build_f1_f2_f3
from ml.f3_pca import compare_f3_architectures
from ml.lead_time_analysis import compute_lead_times_loco
from ml.models import compare_feature_sets
from ml.shap_analysis import compute_shap_values_oos, save_shap_heatmap
from ml.run_core import load_macro_or_synthetic, main as run_weeks_1_to_3


def banner(text):
    print("\n" + "=" * 64)
    print(text)
    print("=" * 64)


def main():
    ml_config.ensure_output_dirs()

    banner("Reusing Weeks 1-3 (returns, crash labels, F1, F2)")
    state = run_weeks_1_to_3()
    crash_labels = state["crash_labels"]
    f1_features = state["f1_features"]
    f2_features = state["f2_features"]

    # ---------------- Week 4: F3 combined model ----------------
    banner("WEEK 4  F3 = F1 + F2 combined model")
    aligned, y = build_f1_f2_f3(f1_features, f2_features, crash_labels)
    print(f"  Common rows: {len(y)}")
    print(f"  F1: {aligned['F1'].shape[1]} features, "
          f"F2: {aligned['F2'].shape[1]} features, "
          f"F3: {aligned['F3'].shape[1]} features")

    comparison = compare_feature_sets(aligned, y)
    print(comparison.to_string(index=False))
    comparison.to_csv(ml_config.F1_VS_F2_VS_F3_TABLE_FILE, index=False)
    print(f"  Saved: {ml_config.F1_VS_F2_VS_F3_TABLE_FILE}")

    f3_row = comparison[comparison["feature_set"] == "F3"].iloc[0]
    f2_row = comparison[comparison["feature_set"] == "F2"].iloc[0]
    if pd_isna(f3_row["mean_auroc"]) or pd_isna(f2_row["mean_auroc"]):
        print("  NOTE: F3 vs F2 AUROC comparison inconclusive (NaN present); "
              "see the single-class-fold warning above.")
    else:
        delta = f3_row["mean_auroc"] - f2_row["mean_auroc"]
        print(f"  F3 - F2 mean AUROC = {delta:+.3f} "
              f"({'F3 ahead' if delta > 0 else 'F2 ahead or tied'})")

    # ---------------- Week 4: F3 architecture comparison ----------------
    # The confirmed ablation result is that raw F1+F2 concatenation
    # UNDERPERFORMS F1 alone. The original plan specified PCA-reducing the
    # topology block before combining; the build skipped it. This answers,
    # empirically and on identical fold boundaries, whether that reduction
    # closes the gap -- PCA is fit PER FOLD on training data only (see
    # ml/f3_pca.py) so this does not itself introduce leakage.
    banner("WEEK 4  F3 architecture: raw concatenation vs PCA-reduced topology")
    architecture_table = compare_f3_architectures(
        aligned, y, n_components_grid=ml_config.F3_PCA_COMPONENTS_GRID)
    print(architecture_table.to_string(index=False))
    architecture_table.to_csv(ml_config.F3_ARCHITECTURE_TABLE_FILE, index=False)
    print(f"  Saved: {ml_config.F3_ARCHITECTURE_TABLE_FILE}")
    best = architecture_table.dropna(subset=["mean_auroc"])
    if not best.empty:
        top = best.iloc[0]
        print(f"  Best architecture on these folds: {top['architecture']} "
              f"(mean AUROC {top['mean_auroc']:.3f}, {int(top['n_scored_folds'])} scored folds)")
        f1_only = architecture_table[architecture_table["architecture"].str.startswith("F1_only")]
        if not f1_only.empty and top["architecture"].startswith("F1_only"):
            print("  NOTE: F1 alone still wins -- dimensionality reduction did not "
                 "close the gap, which points at the F1/F2 COMBINATION mechanism "
                 "(e.g. stacking separate models) rather than dimensionality per se.")

    # ---------------- Week 4: SHAP heatmap on F3 ----------------
    banner("WEEK 4  Out-of-sample SHAP heatmap (F3)")
    X3 = aligned["F3"]
    shap_df = compute_shap_values_oos(X3, y)
    if shap_df.empty:
        print("  No out-of-sample rows produced (every fold degenerate) -- "
              "skipping heatmap. Check fold sizes / purge gap for this dataset.")
    else:
        print(f"  Out-of-sample SHAP matrix: {shap_df.shape[0]} rows x {shap_df.shape[1]} features")
        importance = shap_df.abs().mean(axis=0).sort_values(ascending=False)
        importance_df = importance.reset_index()
        importance_df.columns = ["feature", "mean_abs_shap_oos"]
        importance_df.to_csv(ml_config.F3_SHAP_IMPORTANCE_FILE, index=False)
        print(importance_df.head(10).to_string(index=False))

        save_shap_heatmap(
            shap_df, ml_config.SHAP_HEATMAP_F3_FILE, top_n=15,
            title="F3 out-of-sample SHAP heatmap (top 15 features)",
        )
        print(f"  Heatmap saved: {ml_config.SHAP_HEATMAP_F3_FILE}")

    # ---------------- Week 4: lead-time analysis ----------------
    banner("WEEK 4  Lead-time analysis (F3, threshold="
           f"{ml_config.LEAD_TIME_THRESHOLD})")
    # Uses LOCO (leave-one-crisis-out) per-crisis windowing rather than one
    # cumulative expanding-window OOS series. The cumulative series' scoring
    # only starts once ~40% of the date range has elapsed (see
    # ml_config.INITIAL_TRAIN_FRACTION) -- on the project's real date range
    # that lands around 2010-03, so 2000 dot-com and 2008 GFC (both ending
    # well before that) previously got n_oos_obs_in_window=0: zero
    # predictions to evaluate, not "no alarm found". See
    # ml.lead_time_analysis.compute_lead_times_loco for the full rationale.
    lead_times = compute_lead_times_loco(
        X3, y,
        threshold=ml_config.LEAD_TIME_THRESHOLD,
        lookback_days=ml_config.LEAD_TIME_LOOKBACK_DAYS,
    )
    if lead_times.empty:
        print("  No reference crises to evaluate -- skipping lead-time analysis.")
    else:
        print(lead_times.to_string(index=False))
        lead_times.to_csv(ml_config.LEAD_TIME_TABLE_FILE, index=False)
        print(f"  Saved: {ml_config.LEAD_TIME_TABLE_FILE}")
        n_found = int(lead_times["alarm_found"].sum())
        n_evaluable = int((lead_times["n_oos_obs_in_window"] > 0).sum())
        print(f"  Alarm found before onset for {n_found} / {len(lead_times)} reference crises "
             f"({n_evaluable} / {len(lead_times)} were evaluable at all).")

        # ---- Topology vs standard-indicator lead-time DIFFERENTIALS ----
        # The plan's actual lead-time claim is relative ("topology leads VIX
        # by N days"), not absolute. The VIX/CAPE lead-time functions existed
        # and were tested but were never invoked by any run script, so this
        # differential had never been computed on any run. VIX is the plan's
        # named benchmark; CAPE is named in RQ1 alongside it.
        from ml.vix_lead_time_baseline import (
            indicator_lead_times, topology_vs_indicator_lead_time,
        )
        macro_df, _macro_synth = load_macro_or_synthetic(state["returns"])
        differentials = lead_times[["crisis", "onset"]].copy()
        for ind_name, aliases in (("vix", ("vix", "VIX", "vix_close", "VIXCLS")),
                                  ("cape", ("cape_ratio", "CAPE", "cape", "shiller_pe"))):
            col = next((c for c in aliases if c in macro_df.columns), None)
            if col is None:
                print(f"  {ind_name.upper()} lead-time differential skipped: no "
                     f"{ind_name} column in macro features.")
                continue
            ind_lead = indicator_lead_times(macro_df[col], ind_name,
                                            lookback_days=ml_config.LEAD_TIME_LOOKBACK_DAYS)
            merged = topology_vs_indicator_lead_time(lead_times, ind_lead, ind_name)
            differentials = differentials.merge(
                merged[["crisis", f"{ind_name}_lead_time_trading_days",
                        f"topology_minus_{ind_name}_days"]], on="crisis", how="left")
            print(f"  {ind_name.upper()}: "
                 + ", ".join(f"{r['crisis']}: topology-minus-{ind_name} = "
                             f"{r[f'topology_minus_{ind_name}_days']}"
                             for _, r in merged.iterrows()))
        differentials = differentials.merge(
            lead_times[["crisis", "lead_time_trading_days"]].rename(
                columns={"lead_time_trading_days": "topology_lead_time_trading_days"}),
            on="crisis", how="left")
        differentials.to_csv(ml_config.LEAD_TIME_DIFFERENTIAL_FILE, index=False)
        print(f"  Saved: {ml_config.LEAD_TIME_DIFFERENTIAL_FILE}")

    banner("DONE (Week 4)")
    print(f"Reports: {ml_config.ML_REPORT_DIR}")
    print(f"Figures: {ml_config.ML_FIGURE_DIR}")


def pd_isna(x):
    import pandas as pd
    return pd.isna(x)


if __name__ == "__main__":
    main()
