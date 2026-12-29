"""
LaTeX table export (Week 9 deliverable).

The plan specifies five paper tables in LaTeX format: Table 1 (data sources),
Table 2 (summary statistics), Table 3 (AUROC results), Table 4 (sector
leadership), Table 5 (cross-asset AUROC). Results previously existed only as
CSV and rendered HTML, so paper tables had to be transcribed by hand -- a step
that invites transcription error in exactly the numbers an examiner will check.

This reads the frozen run's CSVs and emits booktabs-style .tex files into
outputs/latex/, one per table plus a combined all_tables.tex for \\input.

    python -m reporting.latex_tables
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import config

LATEX_DIR = Path(config.OUTPUT_DIR) / "latex"


def _fmt(df, float_fmt="%.3f"):
    return df.to_latex(index=False, escape=True, float_format=float_fmt,
                       na_rep="--", bold_rows=False)


def _wrap(body, caption, label, note=None):
    note_line = (f"\n\\begin{{tablenotes}}\\small\\item {note}\\end{{tablenotes}}"
                 if note else "")
    return (f"\\begin{{table}}[htbp]\n\\centering\n"
            f"\\caption{{{caption}}}\n\\label{{tab:{label}}}\n"
            f"{body}{note_line}\n\\end{{table}}\n")


def _read(rel):
    p = Path(config.OUTPUT_DIR) / rel
    return pd.read_csv(p) if p.exists() else None


def build_all(output_dir=LATEX_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written, skipped = [], []

    def emit(name, df, caption, label, note=None, cols=None, float_fmt="%.3f"):
        if df is None or df.empty:
            skipped.append(name)
            return
        if cols:
            df = df[[c for c in cols if c in df.columns]]
        tex = _wrap(_fmt(df, float_fmt), caption, label, note)
        (output_dir / f"{name}.tex").write_text(tex, encoding="utf-8")
        written.append(name)

    # --- Table 1: data sources / run provenance ---
    from common.provenance import read_provenance
    prov = read_provenance(config.PROVENANCE_FILE)
    if prov is not None:
        t1 = pd.DataFrame([
            ("Universe", "S\\&P 500, point-in-time membership"),
            ("Assets (post-filter)", str(prov.n_assets)),
            ("Sample period", f"{prov.date_start} to {prov.date_end}"),
            ("Rolling windows", str(prov.n_windows)),
            ("Tickers resolved",
             f"{prov.resolved_tickers}/{prov.requested_tickers}"
             if prov.resolved_tickers else "--"),
            ("Point-in-time correction",
             "active" if prov.point_in_time else "inactive"),
            ("Crash labels", prov.crash_label_source or "--"),
            ("Macro series", "FRED: VIX, T10Y2Y, IG/HY credit spreads"),
        ], columns=["Item", "Value"])
        emit("table1_data_sources", t1,
             "Data sources and run provenance.", "data_sources",
             note="All results derive from a single frozen execution; no figure "
                  "is drawn from any other run.")
    else:
        skipped.append("table1_data_sources")

    # --- Table 2: F2 feature provenance (what went into the baseline) ---
    emit("table2_feature_provenance", _read("ml_reports/f2_feature_provenance.csv"),
         "Standard-indicator (F2) feature provenance.", "feature_provenance",
         note="A feature reported as unresolved is absent from the baseline; "
              "this table exists so that a degraded baseline cannot pass unnoticed.",
         cols=["canonical_feature", "resolved", "source", "column_used"])

    # --- Table 3: primary AUROC results + significance ---
    emit("table3_auroc", _read("ml_reports/f1_vs_f2_vs_f3_auroc.csv"),
         "Feature-set comparison under expanding-window cross-validation.", "auroc",
         cols=["feature_set", "n_features", "mean_auroc", "std_auroc",
               "n_scored_folds"])
    emit("table3b_delong", _read("ml_reports/delong_significance.csv"),
         "Paired DeLong tests on stitched out-of-sample probabilities.", "delong",
         note="A raw AUROC difference is not evidence; the paired test accounts "
              "for the covariance induced by shared samples.",
         cols=["comparison", "n_common", "auc_a", "auc_b", "auc_diff",
               "p_value", "significant_05"], float_fmt="%.4f")
    emit("table3c_loco", _read("ml_reports/leave_one_crisis_out_f3.csv"),
         "Leave-one-crisis-out evaluation (F3).", "loco",
         note="Each crisis is held out entirely, with an embargo, and tested on "
              "its own span. This is the headline evaluation.",
         cols=["crisis", "n_train", "n_test", "n_test_positive", "auroc", "pr_auc"])

    # --- Table 4: sector leadership ---
    emit("table4_sector", _read("ml_reports/sector_leadership_lead_times.csv"),
         "Sector-level lead times by crisis.", "sector",
         note="Lead times are quantised to the five-trading-day window grid; "
              "see the limitations discussion.",
         cols=["sector", "crisis", "lead_time_trading_days",
               "max_proba_in_window", "alarm_found"])

    # --- Table 5: cross-asset ---
    emit("table5_cross_asset", _read("ml_reports/cross_asset_auroc.csv"),
         "Cross-asset generalisation (RQ4).", "cross_asset",
         cols=["asset_class", "feature_set", "n_features", "mean_auroc",
               "std_auroc"])
    emit("table5b_cross_asset_delong", _read("ml_reports/cross_asset_delong_significance.csv"),
         "Cross-asset DeLong significance tests.", "cross_asset_delong",
         cols=["asset_class", "comparison", "auc_diff", "p_value",
               "significant_05"], float_fmt="%.4f")

    # --- Supplementary: RQ2 and ablations ---
    fs = _read("tda_reports/filtration_sensitivity.csv")
    if fs is not None and not fs.empty:
        top = fs.nlargest(10, "auroc")[["epsilon", "implied_rho", "auroc"]]
        emit("table6_rq2_filtration", top,
             "Filtration sensitivity: ten most predictive scales (RQ2).",
             "rq2", note="Implied correlation obtained by inverting the Mantegna "
                         "transform, $\\rho = 1 - \\epsilon^2/2$.", float_fmt="%.4f")
    emit("table7_vectorisation", _read("tda_reports/vectorisation_ablation.csv"),
         "Vectorisation ablation.", "vectorisation",
         cols=["method", "n_features", "mean_auroc", "oos_auroc",
               "ci_low", "ci_high"])
    emit("table8_feature_ablation", _read("ml_reports/f3_ablation_auroc.csv"),
         "Feature-group ablation.", "ablation",
         cols=["configuration", "n_features", "mean_auroc", "delta_vs_full"])

    if written:
        combined = "\n".join(
            f"\\input{{latex/{n}.tex}}" for n in written)
        (output_dir / "all_tables.tex").write_text(
            "% Generated by reporting/latex_tables.py -- do not edit by hand.\n"
            "% Requires: \\usepackage{booktabs}, \\usepackage{threeparttable}\n"
            + combined + "\n", encoding="utf-8")

    print(f"LaTeX tables written to {output_dir}")
    for n in written:
        print(f"  {n}.tex")
    if skipped:
        print(f"  skipped (source CSV absent): {', '.join(skipped)}")
    return written, skipped


if __name__ == "__main__":
    build_all()
