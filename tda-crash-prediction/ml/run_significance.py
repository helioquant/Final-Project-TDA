"""
Statistical significance orchestrator— Week 9, Priority Zero.

Run this AFTER ml/run_core.py (Weeks 1-3). Rebuilds F1/F2/F3 exactly like
ml/run_feature_sets.py, then answers the two questions the project's headline claims
actually rest on:

  1. Is F3 (topology + standard) significantly better than F2 (standard
     alone)? -> DeLong test on stitched out-of-sample probabilities.
  2. Does the model generalise to a crisis it never trained on? -> leave-
     one-crisis-out (the honest metric given ~92% window overlap and only a
     handful of independent crisis episodes; see ml/leave_one_crisis_out.py).

BEFORE this script existed, delong_roc_test() and leave_one_crisis_out() were
only ever exercised inside demo_end_to_end.py (synthetic data) and the test
suite — never on a real pipeline run. run.py's real-data path built F1/F2/F3
via ml/run_core.py but never computed significance, so a real run produced TDA-side
results only, with no answer to "is this significant?" anywhere on disk. This
closes that gap.

  python ml/run_significance.py

Outputs (outputs/ml_reports/):
  f2_oos_probabilities.csv       stitched OOS P(crash) for F2
  f3_oos_probabilities.csv       stitched OOS P(crash) for F3 (also used by
                                  the Week 7 dashboard/lead-time work)
  delong_significance.csv        F3-vs-F2 and F1-vs-F2 DeLong tests
  leave_one_crisis_out_f3.csv    per-crisis held-out AUROC, F3
  leave_one_crisis_out_f2.csv    per-crisis held-out AUROC, F2 (baseline)
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.stats_tests import delong_roc_test
from ml import ml_config
from ml.f3_combined_features import build_f1_f2_f3
from ml.lead_time_analysis import out_of_sample_probabilities
from ml.leave_one_crisis_out import leave_one_crisis_out
from ml.ml_config import REFERENCE_CRASHES
from ml.run_core import main as run_weeks_1_to_3

import pandas as pd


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

    aligned, y = build_f1_f2_f3(f1_features, f2_features, crash_labels)
    print(f"  Common rows: {len(y)}, positives: {int(y.sum())}")

    # ---------------- DeLong: is F3 significantly better than F2? ----------
    banner("WEEK 9  DeLong test: F3 vs F2, F1 vs F2 (stitched OOS probabilities)")
    results = {}
    for name in ("F1", "F2", "F3"):
        results[name] = out_of_sample_probabilities(aligned[name], y)

    delong_rows = []
    for a, b in (("F3", "F2"), ("F1", "F2")):
        common = results[a].index.intersection(results[b].index)
        y_common = y.reindex(common)
        if y_common.nunique() < 2 or len(common) < 10:
            delong_rows.append({
                "comparison": f"{a} vs {b}", "n_common": int(len(common)),
                "auc_a": None, "auc_b": None, "auc_diff": None,
                "p_value": None, "significant_05": None,
                "note": "insufficient common OOS samples or single-class",
            })
            continue
        dl = delong_roc_test(y_common.values,
                             results[a].reindex(common).values,
                             results[b].reindex(common).values)
        delong_rows.append({
            "comparison": f"{a} vs {b}", "n_common": int(len(common)),
            "auc_a": dl["auc_a"], "auc_b": dl["auc_b"],
            "auc_diff": dl["auc_diff"], "p_value": dl["p_value"],
            "significant_05": dl["significant_05"], "note": "",
        })
        print(f"  {a} vs {b}: AUC {dl['auc_a']:.3f} vs {dl['auc_b']:.3f}  "
              f"diff {dl['auc_diff']:+.3f}  p={dl['p_value']:.4f}  "
              f"significant={dl['significant_05']}")

    delong_table = pd.DataFrame(delong_rows)
    delong_table.to_csv(ml_config.DELONG_RESULTS_FILE, index=False)
    results["F2"].to_frame("oos_crash_probability").to_csv(ml_config.F2_OOS_PROBA_FILE)
    results["F3"].to_frame("oos_crash_probability").to_csv(ml_config.OOS_PROBA_FILE)
    print(f"  Saved: {ml_config.DELONG_RESULTS_FILE}")

    # ---------------- Leave-one-crisis-out: does it generalise? ------------
    banner("WEEK 9  Leave-one-crisis-out (the headline evaluation)")
    loco_f3 = leave_one_crisis_out(aligned["F3"], y, reference_crashes=REFERENCE_CRASHES)
    loco_f2 = leave_one_crisis_out(aligned["F2"], y, reference_crashes=REFERENCE_CRASHES)
    loco_f3.to_csv(ml_config.LOCO_F3_FILE, index=False)
    loco_f2.to_csv(ml_config.LOCO_F2_FILE, index=False)
    print("  F3:")
    print(loco_f3[["crisis", "n_test", "n_test_positive", "auroc"]].to_string(index=False))
    print(f"  F3 mean held-out-crisis AUROC = {loco_f3.attrs.get('mean_auroc')}")
    print("  F2 (baseline):")
    print(loco_f2[["crisis", "n_test", "n_test_positive", "auroc"]].to_string(index=False))
    print(f"  F2 mean held-out-crisis AUROC = {loco_f2.attrs.get('mean_auroc')}")
    print(f"  Saved: {ml_config.LOCO_F3_FILE}")
    print(f"  Saved: {ml_config.LOCO_F2_FILE}")

    # ---- Crash-label threshold sensitivity ----
    banner("WEEK 9  Crash-label threshold sensitivity")
    try:
        from pathlib import Path as _P
        from ml.threshold_sensitivity import run_threshold_sensitivity, summarise
        if _P(ml_config.MARKET_INDEX_FILE).exists():
            idx = pd.read_csv(ml_config.MARKET_INDEX_FILE, index_col=0)
            idx.index = pd.to_datetime(idx.index)
            ts = run_threshold_sensitivity(idx.iloc[:, 0].dropna(),
                                           f1_features, f2_features)
            print(ts.to_string(index=False))
            ts.to_csv(ml_config.THRESHOLD_SENSITIVITY_FILE, index=False)
            print(f"  Saved: {ml_config.THRESHOLD_SENSITIVITY_FILE}")
            print(summarise(ts))
        else:
            print("  Skipped: market_index.csv absent (run the data pipeline).")
    except Exception as exc:
        print(f"  Threshold sensitivity skipped: {type(exc).__name__}: {exc}")

    # ---- SHAP topology x VIX interaction ----
    banner("WEEK 9  SHAP topology x VIX interaction")
    try:
        from ml.shap_suite import compute_topology_vix_interaction
        frame, vix_col = compute_topology_vix_interaction(aligned["F3"], y)
        if frame is None:
            print("  Skipped: no VIX column in F3.")
        else:
            frame.to_csv(ml_config.ML_REPORT_DIR / "shap_topology_vix_interaction.csv")
            off = frame[vix_col].drop(index=vix_col, errors="ignore")
            if len(off):
                print(f"  Strongest VIX interaction: {off.idxmax()} "
                      f"(mean |interaction| {off.max():.4f})")
        print(f"  Saved: shap_topology_vix_interaction.csv")
    except Exception as exc:
        print(f"  SHAP interaction skipped: {type(exc).__name__}: {exc}")

    banner("WEEK 9 COMPLETE")
    return {"delong": delong_table, "loco_f3": loco_f3, "loco_f2": loco_f2}


if __name__ == "__main__":
    main()
