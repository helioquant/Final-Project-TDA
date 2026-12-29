"""
Cross-asset generalisation— Week 5, RQ4.

Question: does the topology signal generalise beyond the equity universe? This
module builds the SAME F1 (topology-only) / F2 (standard) / F3 (combined)
feature-set comparison used in Weeks 2-4, but for credit and international
instruments, and reports one master AUROC table across all three asset
classes so they can be compared directly.

Crash labels are the SAME index-based labels used throughout the project (a
"crash" is a global market event, not asset-class-specific) — the question
this module answers is whether each asset class's OWN correlation-network
topology can predict that same global event, not whether each asset class has
its own separate crash definition.

Data sourcing, per asset class, in priority order:
  1. Real topology handover from Kunal (topology_features.csv / betti_curves.npz
     under data/processed/credit/ or data/processed/international/).
  2. Real returns for that asset class if present, with topology falling back
     to a synthetic Betti curve built from those real returns.
  3. Fully synthetic returns + topology (asset class not yet wired in at all).

Every fallback is reported in the returned provenance dict so this cannot be
mistaken for a real cross-asset result.
"""

from pathlib import Path

import pandas as pd

from ml.f1_topology_features import build_f1_from_betti_array, load_f1_features
from ml.f3_combined_features import build_f1_f2_f3
from ml.models import compare_feature_sets


class MissingAssetClassData(FileNotFoundError):
    """Raised when an asset class has no real data. Cross-asset results are
    real-or-absent; there is no synthetic substitution."""


def load_asset_class_features(
    asset_name,
    topology_csv_path,
    betti_npz_path,
    real_returns=None,
    real_macro=None,
    real_baseline=None,
    synthetic_seed=23,
    synthetic_betti_seed=29,
    synthetic_macro_seed=31,
):
    """
    Load (or synthesise) the F1 and F2 feature sets for one non-equity asset
    class, following the same real-first / synthetic-fallback pattern as the
    equity Week 1-3 pipeline.

    Returns
    -------
    (f1_features, f2_features, provenance) where provenance is a dict
    describing which source was used for each piece (for honest reporting).
    """
    provenance = {}

    # ---- F1: topology ----
    try:
        f1_features, source = load_f1_features(
            topology_csv_path=topology_csv_path, betti_npz_path=betti_npz_path,
        )
        provenance["f1"] = f"real: {source}"
    except FileNotFoundError as exc:
        # The synthetic fallbacks that used to live here produced the false
        # RQ4 finding ("F3 beats F2 on credit, 0.676 vs 0.523") that survived
        # weeks of review until the provenance column exposed it as synthetic
        # noise. An asset class with no real topology is now SKIPPED, never
        # simulated: a missing result is honest, a fabricated one is not.
        raise MissingAssetClassData(
            f"[{asset_name}] no real topology handover "
            f"({betti_npz_path} / {topology_csv_path}). Build it first: "
            f"run_pipeline.main(run_credit=True, run_international=True), "
            f"then python -m tda.run_extended (which writes topology for "
            f"both cross-asset universes)."
        ) from exc

    # ---- F2: standard indicators ----
    # Real-first: the FRED macro frame (VIX, T10Y2Y, IG/HY credit spreads, and
    # CAPE when available) is a legitimate standard-indicator set for credit
    # and international too -- VIX and credit spreads are, if anything, MORE
    # directly relevant to credit than to equities. Pass it as real_macro to
    # get a genuine F2; previously F2 here was unconditionally synthetic, so
    # every RQ4 comparison pitted (synthetic or real) topology against a
    # synthetic noise proxy, which is not a test of RQ4 at all.
    # Only pair a real F2 with a REAL F1. If F1 fell back to synthetic (its
    # own hardcoded 1998-2023 date grid), a real macro frame on the equity
    # grid has zero overlapping dates with it -- alignment yields 0 rows and
    # the CV raises -- and mixing a real signal with synthetic noise is not a
    # meaningful comparison anyway. Synthetic F1 => synthetic F2 from the same
    # generator lineage, so their grids match; real F1 => real F2.
    f1_is_real = provenance.get("f1", "").startswith("real")
    if f1_is_real and real_macro is not None and not real_macro.empty:
        from ml.f2_standard_features import build_f2_features
        # Pass baseline_df too, exactly like the equity path. Without it the
        # cross-asset F2 resolved only 2 of 4 features (vix,
        # yield_curve_slope) because eigenvalue_gap and realised_vol_20d live
        # in baseline_features.csv -- so credit/international were being
        # compared against a WEAKER baseline than equity's, making the
        # cross-asset comparison not like-for-like.
        f2_features, f2_prov = build_f2_features(macro_df=real_macro,
                                                 baseline_df=real_baseline)
        provenance["f2"] = (f"real: FRED macro frame shared with equity "
                            f"({', '.join(sorted(f2_prov))})")
    else:
        raise MissingAssetClassData(
            f"[{asset_name}] no real macro frame for F2. Pass real_macro=<FRED "
            f"macro DataFrame> to load_asset_class_features (ml/run_generalisation.py "
            f"supplies this from load_macro_or_synthetic)."
        )

    return f1_features, f2_features, provenance


def evaluate_asset_class(asset_name, f1_features, f2_features, crash_labels,
                         provenance=None):
    """
    Run the F1 vs F2 vs F3 comparison for one asset class against the shared
    (equity-derived) crash labels, and tag every row with the asset class.

    provenance : dict with 'f1'/'f2' source-description strings, as returned
    by load_asset_class_features. If given, every row in the returned table
    carries a 'data_source' column built from it. This is the fix for a real
    gap: provenance was previously computed by load_asset_class_features and
    printed to console (and, for credit/international, ml/run_generalisation.py
    explicitly prints "treat these two rows as a pipeline smoke test, not a
    result") -- but that dict was never threaded into cross_asset_auroc.csv
    itself, so a reader looking only at the CSV had no way to tell the
    credit/international rows apart from a genuine real-data result.

    Returns pd.DataFrame with an extra 'asset_class' column (and
    'data_source' if provenance was given).
    """
    aligned, y = build_f1_f2_f3(f1_features, f2_features, crash_labels)
    print(f"  [{asset_name}] common rows: {len(y)}  "
          f"(F1={aligned['F1'].shape[1]}f, F2={aligned['F2'].shape[1]}f, "
          f"F3={aligned['F3'].shape[1]}f)")
    table = compare_feature_sets(aligned, y)
    table.insert(0, "asset_class", asset_name)
    if provenance is not None:
        # F3 combines F1+F2, so if EITHER is synthetic, F3's row is too --
        # a single combined string per feature_set row is more honest than
        # one column that can't represent "F3 depends on both f1 and f2".
        source_by_set = {
            "F1": provenance.get("f1", "unknown"),
            "F2": provenance.get("f2", "unknown"),
            "F3": f"F1: {provenance.get('f1', 'unknown')} | F2: {provenance.get('f2', 'unknown')}",
        }
        table["data_source"] = table["feature_set"].map(source_by_set)
    return table


def evaluate_asset_class_significance(asset_name, f1_features, f2_features,
                                      crash_labels, provenance=None):
    """
    DeLong significance test (F3 vs F2, F1 vs F2) for one asset class.

    Was missing entirely: cross_asset_auroc.csv reports raw AUROC deltas
    (e.g. credit F3=0.676 vs F2=0.523, a +0.153 gap) with no significance
    test attached -- unlike the equity comparison, which already has one via
    ml/run_significance.py. Given the equity DeLong test found a SIMILAR-LOOKING
    gap (F1 vs F2, +0.027) was NOT significant (p=0.67), a raw AUROC delta
    alone is not evidence; this closes that gap for credit/international too,
    reusing the same delong_roc_test() already validated for equity.

    Returns a one-row-per-comparison DataFrame with columns: asset_class,
    comparison, n_common, auc_a, auc_b, auc_diff, p_value, significant_05,
    data_source (if provenance given), note.
    """
    from common.stats_tests import delong_roc_test
    from ml.lead_time_analysis import out_of_sample_probabilities

    aligned, y = build_f1_f2_f3(f1_features, f2_features, crash_labels)
    oos = {}
    for name in ("F1", "F2", "F3"):
        oos[name] = out_of_sample_probabilities(aligned[name], y)

    source_by_set = {}
    if provenance is not None:
        source_by_set = {
            "F1": provenance.get("f1", "unknown"), "F2": provenance.get("f2", "unknown"),
            "F3": f"F1: {provenance.get('f1', 'unknown')} | F2: {provenance.get('f2', 'unknown')}",
        }

    rows = []
    for a, b in (("F3", "F2"), ("F1", "F2")):
        common = oos[a].index.intersection(oos[b].index)
        y_common = y.reindex(common)
        row = {"asset_class": asset_name, "comparison": f"{a} vs {b}",
              "n_common": int(len(common))}
        if provenance is not None:
            row["data_source"] = (f"{source_by_set.get(a, '?')} vs "
                                  f"{source_by_set.get(b, '?')}")
        if y_common.nunique() < 2 or len(common) < 10:
            row.update({"auc_a": None, "auc_b": None, "auc_diff": None,
                       "p_value": None, "significant_05": None,
                       "note": "insufficient common OOS samples or single-class"})
        else:
            dl = delong_roc_test(y_common.values, oos[a].reindex(common).values,
                                 oos[b].reindex(common).values)
            row.update({"auc_a": dl["auc_a"], "auc_b": dl["auc_b"],
                       "auc_diff": dl["auc_diff"], "p_value": dl["p_value"],
                       "significant_05": dl["significant_05"], "note": ""})
        rows.append(row)
    return pd.DataFrame(rows)


def build_cross_asset_auroc_table(*asset_tables):
    """Stack per-asset-class comparison tables into one master table."""
    return pd.concat(asset_tables, ignore_index=True)
