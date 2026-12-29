"""
Crash-label threshold sensitivity (recommended by the crash-definition review).

The crash label uses a forward 20-trading-day drawdown worse than -10%. Both
the threshold and the horizon are modelling choices, not facts about markets:
the literature's threshold/drawdown family (Pagan & Sossounov 2003; Lunde &
Timmermann 2004) offers no canonical value. Reporting a single headline result
at one cut-off leaves an obvious line of attack.

This matters more here than it usually would. The project's headline
significance result moved from p = 0.42 to p = 0.017 purely because the market
index used to compute that drawdown changed from an equal-weighted portfolio
proxy to the real cap-weighted index. A conclusion that sensitive to how the
label is constructed must be shown to survive reasonable variation in the
threshold itself, or the sensitivity must be reported.

For each threshold the analysis rebuilds labels, realigns features, and re-runs
the full F1/F2/F3 comparison plus the paired DeLong test, so every row is a
complete re-evaluation rather than a re-scoring of one fixed model.

    python -m ml.threshold_sensitivity
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml import ml_config

DEFAULT_THRESHOLDS = (-0.08, -0.10, -0.12, -0.15)
DEFAULT_HORIZONS = (20,)


def run_threshold_sensitivity(index_level, f1_features, f2_features,
                              thresholds=DEFAULT_THRESHOLDS,
                              horizons=DEFAULT_HORIZONS):
    """
    Rebuild crash labels at each (threshold, horizon) and re-run the full
    feature-set comparison.

    Parameters
    ----------
    index_level : pd.Series
        Market index level (real index, not a portfolio proxy).
    f1_features, f2_features : pd.DataFrame
        Topological and standard feature matrices, date-indexed.

    Returns
    -------
    pd.DataFrame, one row per (threshold, horizon), with the positive-class
    count, per-feature-set AUROC, and the F1-vs-F2 and F3-vs-F2 DeLong
    p-values. Comparable across rows because the feature matrices are held
    fixed and only the label changes.
    """
    from common.stats_tests import delong_roc_test
    from ml.crash_labels import build_crash_labels_from_index
    from ml.f3_combined_features import build_f1_f2_f3
    from ml.lead_time_analysis import out_of_sample_probabilities
    from ml.models import compare_feature_sets

    rows = []
    for horizon in horizons:
        for threshold in thresholds:
            labels = build_crash_labels_from_index(
                index_level, lookahead=horizon, drawdown_limit=threshold)
            n_pos = int(labels["crash_label"].sum())

            row = {"threshold": threshold, "horizon_days": horizon,
                   "n_positive_days": n_pos,
                   "positive_rate": round(n_pos / max(len(labels), 1), 4)}

            if n_pos < 20:
                row["note"] = (f"only {n_pos} positive days -- too few to "
                               f"evaluate; threshold rejected")
                rows.append(row)
                continue

            try:
                aligned, y = build_f1_f2_f3(f1_features, f2_features, labels)
            except Exception as exc:
                row["note"] = f"alignment failed: {type(exc).__name__}"
                rows.append(row)
                continue

            row["n_aligned"] = int(len(y))
            row["n_positive_aligned"] = int(y.sum())
            if y.nunique() < 2:
                row["note"] = "single-class after alignment"
                rows.append(row)
                continue

            table = compare_feature_sets(aligned, y)
            for _, r in table.iterrows():
                row[f"{r['feature_set']}_auroc"] = round(float(r["mean_auroc"]), 4)

            # Paired significance at this threshold.
            oos = {k: out_of_sample_probabilities(aligned[k], y)
                   for k in ("F1", "F2", "F3")}
            for a, b in (("F1", "F2"), ("F3", "F2")):
                common = oos[a].index.intersection(oos[b].index)
                y_c = y.reindex(common)
                if y_c.nunique() < 2 or len(common) < 10:
                    row[f"p_{a}_vs_{b}"] = np.nan
                    continue
                dl = delong_roc_test(y_c.values, oos[a].reindex(common).values,
                                     oos[b].reindex(common).values)
                row[f"p_{a}_vs_{b}"] = round(dl["p_value"], 4)
                row[f"diff_{a}_vs_{b}"] = round(dl["auc_diff"], 4)
            row["note"] = ""
            rows.append(row)

    result = pd.DataFrame(rows)
    return result


def summarise(result, headline_threshold=-0.10):
    """Plain-language verdict on whether the headline conclusion survives."""
    lines = ["Crash-label threshold sensitivity:"]
    scored = result[result.get("p_F1_vs_F2").notna()] if "p_F1_vs_F2" in result else result.iloc[0:0]
    if scored.empty:
        lines.append("  No threshold produced an evaluable comparison.")
        return "\n".join(lines)

    sig = scored[scored["p_F1_vs_F2"] < 0.05]
    lines.append(f"  Thresholds evaluated: {len(scored)}")
    lines.append(f"  F1 vs F2 significant at p<0.05: {len(sig)}/{len(scored)} "
                 f"({', '.join(f'{t:.0%}' for t in sig['threshold'])})"
                 if len(sig) else
                 f"  F1 vs F2 significant at p<0.05: 0/{len(scored)}")

    base = scored[scored["threshold"] == headline_threshold]
    if not base.empty and len(sig):
        if len(sig) == len(scored):
            lines.append("  VERDICT: the F1-vs-F2 conclusion holds at every "
                         "threshold tested -- the -10% cut-off is not driving it.")
        else:
            lines.append("  VERDICT: the conclusion is THRESHOLD-DEPENDENT. Report "
                         "the sensitivity alongside the headline result; do not "
                         "quote the -10% figure alone.")
    else:
        lines.append("  VERDICT: no significant result at any threshold.")
    lines.append("  CAUTION: thresholds share the same underlying price series, "
                 "so these rows are not independent tests.")
    return "\n".join(lines)


def main():
    from pathlib import Path
    from ml.f1_topology_features import load_f1_features
    from ml.f2_standard_features import build_f2_features
    import ml.run_core as run_ml
    ml_config.ensure_output_dirs()
    if not Path(ml_config.MARKET_INDEX_FILE).exists():
        raise SystemExit(
            f"market index not found: {ml_config.MARKET_INDEX_FILE}\n"
            f"Run the data pipeline first (python -m data.pipeline). The label "
            f"must be built from the real index, not a portfolio proxy.")

    idx = pd.read_csv(ml_config.MARKET_INDEX_FILE, index_col=0)
    idx.index = pd.to_datetime(idx.index)
    index_level = idx.iloc[:, 0].dropna()

    f1, _src = load_f1_features(
        topology_csv_path=ml_config.TOPOLOGY_FEATURES_FILE,
        betti_npz_path=ml_config.BETTI_CURVE_FILE)
    macro, _ = run_ml.load_macro_or_synthetic()
    f2, _prov = build_f2_features(
        macro_df=macro, baseline_df=run_ml.load_baseline_features_if_present())

    result = run_threshold_sensitivity(index_level, f1, f2)
    print(result.to_string(index=False))
    result.to_csv(ml_config.THRESHOLD_SENSITIVITY_FILE, index=False)
    print(f"\nSaved: {ml_config.THRESHOLD_SENSITIVITY_FILE}")
    print()
    print(summarise(result))


if __name__ == "__main__":
    main()
