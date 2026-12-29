"""
ML & Validation orchestrator — Week 7.

Run AFTER ml/run_core.py. Reuses Weeks 1-3 state and rebuilds F3 like Week 4/6.

  python ml/run_interpretability.py

Deliverables:
  - Full SHAP suite: dependence plots (top features) + per-crisis waterfall
    plots, on top of Week 4's beeswarm/heatmap.
  - International generalisation: transfer an equity-trained F1 (topology)
    model directly to credit and international data, no retraining.
  - Streamlit v1: this script also exports the out-of-sample F3 probability
    series the dashboard (dashboard.py) reads on load.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml import ml_config
from ml.cross_asset_validation import load_asset_class_features
from ml.data_access import align_features_labels
from ml.f3_combined_features import build_f1_f2_f3
from ml.international_generalisation import run_international_generalisation
from ml.lead_time_analysis import out_of_sample_probabilities
from ml.shap_analysis import compute_shap_values_loco, compute_shap_values_oos
from ml.shap_suite import save_crisis_waterfalls, save_dependence_plots
from ml.run_core import main as run_weeks_1_to_3


def banner(text):
    print("\n" + "=" * 64)
    print(text)
    print("=" * 64)


def main():
    ml_config.ensure_output_dirs()

    banner("Reusing Weeks 1-3 (returns, crash labels, equity F1/F2) + building F3")
    state = run_weeks_1_to_3()
    crash_labels = state["crash_labels"]
    equity_f1 = state["f1_features"]
    equity_f2 = state["f2_features"]
    aligned, y = build_f1_f2_f3(equity_f1, equity_f2, crash_labels)
    X3 = aligned["F3"]
    print(f"  F3: {X3.shape[0]} rows x {X3.shape[1]} features")

    # ---------------- Week 7: full SHAP suite ----------------
    banner("WEEK 7  Full SHAP suite (dependence plots + crisis waterfalls)")
    shap_df, base_values = compute_shap_values_oos(X3, y, return_base_values=True)
    if shap_df.empty:
        print("  No out-of-sample rows -- skipping SHAP suite.")
    else:
        dep_paths = save_dependence_plots(
            shap_df, X3, ml_config.SHAP_DEPENDENCE_DIR, top_n=ml_config.SHAP_DEPENDENCE_TOP_N,
        )
        print(f"  Dependence plots ({len(dep_paths)}): {ml_config.SHAP_DEPENDENCE_DIR}")

        # Crisis waterfalls use LOCO (per-crisis held-out) SHAP values, NOT the
        # cumulative-CV values above: the cumulative series has no explainable
        # dates before its ~40% OOS floor, so 2000 and 2008 previously came
        # back with path=None (only 2020 was ever drawn). Dependence plots keep
        # the cumulative values, which give the broad coverage they want.
        shap_loco, base_loco = compute_shap_values_loco(X3, y)
        waterfall_index = save_crisis_waterfalls(
            shap_loco, base_loco, X3, ml_config.SHAP_WATERFALL_DIR,
        )
        print(waterfall_index.to_string(index=False))
        waterfall_index.to_csv(ml_config.SHAP_WATERFALL_INDEX_FILE, index=False)
        n_explained = int(waterfall_index["path"].notna().sum())
        print(f"  Waterfall plots: {n_explained} / {len(waterfall_index)} crises explained "
              f"(any remaining gap means the data genuinely does not cover that "
              f"crisis's pre-onset window)")

    # ---------------- Week 7: international generalisation ----------------
    banner("WEEK 7  International generalisation (equity -> credit/international transfer)")
    # Real macro + baseline are required: the loaders no longer substitute
    # synthetic data (a missing universe raises MissingAssetClassData, which is
    # caught below so the rest of Week 7 still runs).
    from pathlib import Path as _Path
    import pandas as _pd
    from ml.crash_labels import build_native_crash_labels
    from ml.cross_asset_validation import MissingAssetClassData
    from ml.run_core import load_baseline_features_if_present, load_macro_or_synthetic
    real_macro, _ = load_macro_or_synthetic(state["returns"])
    real_baseline = load_baseline_features_if_present()

    targets, target_notes = {}, []
    for asset, topo_f, betti_f, ret_f in (
        ("credit", ml_config.CREDIT_TOPOLOGY_FEATURES_FILE,
         ml_config.CREDIT_BETTI_CURVE_FILE, ml_config.CREDIT_RETURNS_FILE),
        ("international", ml_config.INTERNATIONAL_TOPOLOGY_FEATURES_FILE,
         ml_config.INTERNATIONAL_BETTI_CURVE_FILE, ml_config.INTERNATIONAL_RETURNS_FILE),
    ):
        try:
            a_f1, _, a_prov = load_asset_class_features(
                asset, topology_csv_path=topo_f, betti_npz_path=betti_f,
                real_macro=real_macro, real_baseline=real_baseline)
        except MissingAssetClassData as exc:
            print(f"  SKIPPED {asset}: {exc}")
            continue
        print(f"  [{asset}] F1 source: {a_prov['f1']}")
        # RQ4 as posed: score the equity-trained model against the TARGET
        # market's own crash label. Fall back to the equity label only if the
        # native label cannot be built, and say which was used.
        label_used, labels_for = "equity label", crash_labels
        if _Path(ret_f).exists():
            a_ret = _pd.read_csv(ret_f, index_col=0)
            a_ret.index = _pd.to_datetime(a_ret.index)
            native, info = build_native_crash_labels(
                a_ret, reference_returns=state["returns"])
            if info["n_positive_days"] >= 20:
                label_used = f"native label ({info['drawdown_limit_used']:.2%})"
                labels_for = native
        targets[f"{asset} [{label_used}]"] = (a_f1, labels_for)
        target_notes.append(f"{asset}: {label_used}")
    print(f"  Transfer targets: {', '.join(target_notes) or 'none'}")

    # Use ALL available equity F1 rows (not just F3's common index) to train
    # the source model -- transfer only needs F1, no reason to throw away
    # equity rows that happened to lack a macro (F2) value that day.
    X1_equity, y1_equity = align_features_labels(equity_f1, crash_labels)

    try:
        transfer_table, source_cv = run_international_generalisation(
            X1_equity, y1_equity,
            target_datasets=targets,
        )
        print(transfer_table.to_string(index=False))
        transfer_table.to_csv(ml_config.INTERNATIONAL_GENERALISATION_TABLE_FILE, index=False)
        print(f"  Saved: {ml_config.INTERNATIONAL_GENERALISATION_TABLE_FILE}")
        print("  NOTE: credit/international F1 are synthetic placeholders (see Week 5 notes) --")
        print("  transfer numbers demonstrate the PIPELINE is correct, not a real finding.")
    except ValueError as exc:
        print(f"  Transfer skipped: {exc}")

    # ---------------- Week 7: export OOS probabilities for dashboard ----------------
    banner("WEEK 7  Exporting out-of-sample F3 probabilities for the dashboard")
    proba = out_of_sample_probabilities(X3, y)
    if proba.empty:
        print("  No out-of-sample probabilities produced.")
    else:
        proba.to_frame("oos_crash_probability").to_csv(ml_config.OOS_PROBA_FILE)
        print(f"  Saved: {ml_config.OOS_PROBA_FILE} ({len(proba)} rows)")

    banner("DONE (Week 7)")
    print(f"Reports: {ml_config.ML_REPORT_DIR}")
    print(f"Figures: {ml_config.ML_FIGURE_DIR}")


if __name__ == "__main__":
    main()
