"""
ML & Validation orchestrator— Week 5.

Run AFTER ml/run_core.py / ml/run_feature_sets.py. Reuses Weeks 1-3 state (returns, crash
labels, equity F1/F2) rather than recomputing it.

  python ml/run_generalisation.py

Deliverables:
  - Cross-asset AUROC: F1/F2/F3 comparison repeated for credit and
    international instruments (real handover if present, synthetic
    placeholder otherwise), stacked with the equity result into one table.
  - Sector leadership heatmap: per-GICS-sector lead time before each
    reference crash, from that sector's own topology-only model.
"""

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml import ml_config
from ml.cross_asset_validation import (
    MissingAssetClassData,
    build_cross_asset_auroc_table,
    evaluate_asset_class,
    evaluate_asset_class_significance,
    load_asset_class_features,
)
from ml.sector_leadership import (
    anova_lead_time_across_sectors,
    friedman_sector_leadership,
    build_sector_leadership_table,
    pivot_leadership_heatmap,
    save_sector_leadership_heatmap,
)
from ml.run_core import (
    load_baseline_features_if_present,
    load_macro_or_synthetic,
    main as run_weeks_1_to_3,
)


def banner(text):
    print("\n" + "=" * 64)
    print(text)
    print("=" * 64)


def main():
    ml_config.ensure_output_dirs()

    banner("Reusing Weeks 1-3 (returns, crash labels, equity F1/F2)")
    state = run_weeks_1_to_3()
    crash_labels = state["crash_labels"]
    equity_f1 = state["f1_features"]
    equity_f2 = state["f2_features"]

    # ---------------- Week 5: cross-asset AUROC ----------------
    banner("WEEK 5  Cross-asset AUROC (equity vs credit vs international)")

    equity_table = evaluate_asset_class(
        "equity", equity_f1, equity_f2, crash_labels,
        provenance={"f1": "real: equity F1 (topology, Weeks 1-3 handover)",
                   "f2": "real: equity F2 (standard indicators)"},
    )

    # The FRED macro frame (VIX / T10Y2Y / credit spreads / CAPE) is the
    # shared real F2 across asset classes. Cross-asset universes with no real
    # topology are SKIPPED (MissingAssetClassData), never simulated -- the
    # synthetic stand-ins that used to fill in here produced a false RQ4
    # result that read as a genuine finding for weeks.
    real_macro, _macro_synth = load_macro_or_synthetic(state["returns"])
    real_baseline = load_baseline_features_if_present()
    asset_tables = [equity_table]
    asset_sources = {}
    for asset, topo_file, betti_file in (
        ("credit", ml_config.CREDIT_TOPOLOGY_FEATURES_FILE, ml_config.CREDIT_BETTI_CURVE_FILE),
        ("international", ml_config.INTERNATIONAL_TOPOLOGY_FEATURES_FILE,
         ml_config.INTERNATIONAL_BETTI_CURVE_FILE),
    ):
        try:
            a_f1, a_f2, a_prov = load_asset_class_features(
                asset, topology_csv_path=topo_file, betti_npz_path=betti_file,
                real_macro=real_macro, real_baseline=real_baseline,
            )
        except MissingAssetClassData as exc:
            print(f"  SKIPPED {asset}: {exc}")
            continue
        print(f"  [{asset}] F1 source: {a_prov['f1']}")
        print(f"  [{asset}] F2 source: {a_prov['f2']}")
        asset_tables.append(
            evaluate_asset_class(asset, a_f1, a_f2, crash_labels, provenance=a_prov))
        asset_sources[asset] = (a_f1, a_f2, a_prov)

    cross_asset_table = build_cross_asset_auroc_table(*asset_tables)
    print(cross_asset_table.to_string(index=False))
    cross_asset_table.to_csv(ml_config.CROSS_ASSET_AUROC_TABLE_FILE, index=False)
    print(f"  Saved: {ml_config.CROSS_ASSET_AUROC_TABLE_FILE}")
    print(f"  Asset classes with real data: "
          f"{', '.join(['equity'] + sorted(asset_sources))}")

    # ---------------- Week 5: cross-asset DeLong significance ----------------
    # Was missing entirely -- a raw AUROC delta (e.g. credit F3 vs F2) is not
    # evidence on its own; the equity comparison already has this test via
    # ml/run_significance.py, this closes the same gap for credit/international.
    banner("WEEK 5  Cross-asset DeLong significance (F3 vs F2, F1 vs F2)")
    equity_prov = {"f1": "real: equity F1 (topology, Weeks 1-3 handover)",
                  "f2": "real: equity F2 (standard indicators)"}
    delong_tables = [
        evaluate_asset_class_significance("equity", equity_f1, equity_f2,
                                          crash_labels, provenance=equity_prov),
    ]
    # Only asset classes that actually loaded real data above (see
    # asset_sources) get a significance test -- skipped universes contribute
    # no row rather than a synthetic one.
    for asset, (a_f1, a_f2, a_prov) in asset_sources.items():
        delong_tables.append(
            evaluate_asset_class_significance(asset, a_f1, a_f2, crash_labels,
                                              provenance=a_prov))
    cross_asset_delong = pd.concat(delong_tables, ignore_index=True)
    print(cross_asset_delong.to_string(index=False))
    cross_asset_delong.to_csv(ml_config.CROSS_ASSET_DELONG_FILE, index=False)
    print(f"  Saved: {ml_config.CROSS_ASSET_DELONG_FILE}")
    print("  topology -- treat these two rows as a pipeline smoke test, not a result.")

    # ---------------- Week 5: sector leadership heatmap ----------------
    # ---------------- Week 5: RQ4 AS POSED -- native crash labels ----------------
    # The tables above score every asset class against the US EQUITY crash
    # label, which tests whether non-equity topology predicts EQUITY crashes.
    # RQ4 asks whether topology predicts dislocation in credit and international
    # markets themselves, which needs each market's OWN crash label. Both
    # versions are kept: the difference between them is itself informative.
    banner("WEEK 5  RQ4 as posed: each asset class vs its OWN crash label")
    from ml.crash_labels import build_native_crash_labels
    native_tables, native_delong = [], []
    ref_returns = state["returns"]
    for asset, ret_file in (("credit", ml_config.CREDIT_RETURNS_FILE),
                            ("international", ml_config.INTERNATIONAL_RETURNS_FILE)):
        if asset not in asset_sources:
            print(f"  {asset}: skipped (no real topology loaded above)")
            continue
        if not Path(ret_file).exists():
            print(f"  {asset}: skipped -- {ret_file.name} absent "
                  f"(re-run the data pipeline with run_{asset}=True)")
            continue
        a_ret = pd.read_csv(ret_file, index_col=0)
        a_ret.index = pd.to_datetime(a_ret.index)
        native, info = build_native_crash_labels(a_ret, reference_returns=ref_returns)
        print(f"  {asset}: native threshold {info['drawdown_limit_used']:.2%} "
              f"(vol ratio {info['vol_ratio_to_reference']:.2f} vs equity), "
              f"{info['n_positive_days']} crash days")
        if info["n_positive_days"] < 20:
            print(f"  {asset}: too few native crash days to evaluate -- reported, not scored")
            continue
        a_f1, a_f2, a_prov = asset_sources[asset]
        try:
            t = evaluate_asset_class(asset, a_f1, a_f2, native, provenance=a_prov)
            t.insert(1, "label", f"native ({info['drawdown_limit_used']:.2%})")
            native_tables.append(t)
            d = evaluate_asset_class_significance(asset, a_f1, a_f2, native,
                                                  provenance=a_prov)
            d.insert(1, "label", f"native ({info['drawdown_limit_used']:.2%})")
            native_delong.append(d)
        except Exception as exc:
            print(f"  {asset}: native evaluation failed: {type(exc).__name__}: {exc}")
    if native_tables:
        nt = pd.concat(native_tables, ignore_index=True)
        nd = pd.concat(native_delong, ignore_index=True)
        print(nt[["asset_class", "label", "feature_set", "mean_auroc"]].to_string(index=False))
        print(nd[["asset_class", "comparison", "auc_diff", "p_value",
                  "significant_05"]].to_string(index=False))
        nt.to_csv(ml_config.CROSS_ASSET_NATIVE_AUROC_FILE, index=False)
        nd.to_csv(ml_config.CROSS_ASSET_NATIVE_DELONG_FILE, index=False)
        print(f"  Saved: {ml_config.CROSS_ASSET_NATIVE_AUROC_FILE}")
        print(f"  Saved: {ml_config.CROSS_ASSET_NATIVE_DELONG_FILE}")

    banner("WEEK 5  Sector leadership heatmap")
    print("  NOTE: per-sector topology handover from Kunal not yet present for")
    print("  any sector -- all 11 sectors below use the SYNTHETIC placeholder")
    print("  described in ml/sector_leadership.py. Lead times are illustrative")
    print("  of the pipeline only, not an empirical finding.")

    long_table, provenance = build_sector_leadership_table(crash_labels)
    long_table.to_csv(ml_config.SECTOR_LEADERSHIP_TABLE_FILE, index=False)
    print(f"  Saved: {ml_config.SECTOR_LEADERSHIP_TABLE_FILE}")

    anova_result = anova_lead_time_across_sectors(long_table)
    print(f"  RQ5 ANOVA (do sectors' lead times differ?): "
         f"F={anova_result['f_statistic']}, p={anova_result['p_value']}, "
         f"significant_05={anova_result['significant_05']}")
    print(f"  {anova_result['note']}")
    anova_row = {k: v for k, v in anova_result.items()
                if k not in ("group_sizes", "sectors_excluded")}
    anova_row["group_sizes"] = str(anova_result["group_sizes"])
    anova_row["sectors_excluded"] = ", ".join(anova_result["sectors_excluded"])
    pd.DataFrame([anova_row]).to_csv(ml_config.SECTOR_LEADERSHIP_ANOVA_FILE, index=False)
    print(f"  Saved: {ml_config.SECTOR_LEADERSHIP_ANOVA_FILE}")

    # RQ5 block design (crisis as block) -- the appropriate test; see
    # friedman_sector_leadership for why the pooled ANOVA above is not.
    fr = friedman_sector_leadership(long_table)
    print(f"  RQ5 Friedman (crisis as block, {fr['value_col']}): "
          f"chi2={fr['friedman_chi2']}, p={fr['friedman_p']}")
    print(f"  Kendall W (agreement of sector rankings across crises): "
          f"{fr['kendall_w']}, p={fr['kendall_p']}")
    for c, top in fr.get("leaders", {}).items():
        print(f"    {c}: leaders {', '.join(top)}")
    fr_row = {k: v for k, v in fr.items() if k not in ("leaders", "pairwise_spearman")}
    fr_row["leaders"] = str(fr.get("leaders"))
    fr_row["pairwise_spearman"] = str(fr.get("pairwise_spearman"))
    pd.DataFrame([fr_row]).to_csv(
        ml_config.ML_REPORT_DIR / "sector_leadership_friedman.csv", index=False)

    pivot = pivot_leadership_heatmap(long_table)
    print(pivot.to_string())

    save_sector_leadership_heatmap(
        pivot, ml_config.SECTOR_LEADERSHIP_HEATMAP_FILE,
        title="Sector Leadership Heatmap [SYNTHETIC PLACEHOLDER -- see notes]",
    )
    print(f"  Heatmap saved: {ml_config.SECTOR_LEADERSHIP_HEATMAP_FILE}")

    banner("DONE (Week 5)")
    print(f"Reports: {ml_config.ML_REPORT_DIR}")
    print(f"Figures: {ml_config.ML_FIGURE_DIR}")


if __name__ == "__main__":
    main()
