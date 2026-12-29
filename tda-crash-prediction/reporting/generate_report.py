"""
Final report generation (Stage 5 of the pipeline).

OWNER: Kunal Jha -- reporting is a cross-cutting concern that
reads every team's outputs, so it lives outside any one workstream.

Produces, from whatever exists under outputs/:

  outputs/FINAL_REPORT.html   Self-contained (figures base64-embedded) report:
                              every result table rendered, every figure inline,
                              with per-section interpretation notes. Open in
                              any browser; nothing else to install.
  outputs/FINAL_REPORT.md     The same content as portable markdown
                              (figures referenced by relative path).
  outputs/figures/summary_dashboard.png
                              One-page visual: headline metrics + key curves,
                              for slides and quick supervisor review.

Design choice: the generator is defensive by construction -- it reports on
whatever artefacts EXIST and lists what is absent, rather than crashing when a
stage was skipped. A report that says "sector TDA: not run" is more useful
than no report.
"""

from __future__ import annotations

import base64
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from common.provenance import read_provenance, render_banner_html, render_banner_md

# ML results-- these answer RQ1 (does topology predict crashes?) and
# RQ3 (does it beat standard indicators?). Added after a review found the
# report was TDA-only: F1/F2/F3, DeLong, and leave-one-crisis-out existed on
# disk (or, on some real runs, didn't exist AT ALL because run.py never
# invoked the scripts that produce them -- see ml/run_significance.py) but were never
# surfaced here, so the two questions the project is actually about had no
# visible answer anywhere in the rendered report.
ML_SECTIONS = [
    ("F2 feature provenance — what actually went into the baseline",
     "ml_reports/f2_feature_provenance.csv",
     "Which of F2's 4 canonical features (vix, eigenvalue_gap, "
     "realised_vol_20d, yield_curve_slope) actually resolved, and from where. "
     "READ THIS BEFORE the comparison below: a degraded F2 (fewer than 4 "
     "resolved) is a WEAKER baseline, which makes F1 and F3 look better by "
     "comparison than they should. resolved=False rows need investigating "
     "upstream (macro_features.csv / market_indicators.csv) before trusting "
     "any F1-vs-F2-vs-F3 result below."),
    ("F1 vs F2 vs F3 — AUROC comparison",
     "ml_reports/f1_vs_f2_vs_f3_auroc.csv",
     "Cross-validated AUROC for topology-only (F1), standard-indicators-only "
     "(F2), and combined (F3) feature sets. F3 > F2 is the headline claim; "
     "see the DeLong test below for whether that gap is statistically "
     "significant rather than noise."),
    ("DeLong significance — F3 vs F2, F1 vs F2",
     "ml_reports/delong_significance.csv",
     "Paired DeLong test on stitched out-of-sample probabilities from the "
     "SAME samples, so the comparison is honest (not two separately-tuned "
     "AUROCs eyeballed against each other). significant_05=True with "
     "auc_diff>0 for F3 vs F2 is the statistical basis for 'topology adds "
     "value beyond standard indicators'."),
    ("Leave-one-crisis-out — F3 (headline evaluation)",
     "ml_reports/leave_one_crisis_out_f3.csv",
     "Train on all crises but one (with an embargo), test on the held-out "
     "crisis. This is the evaluation to TRUST: with ~92% overlap between "
     "adjacent rolling windows and only a handful of independent crisis "
     "episodes, standard k-fold CV silently averages over as few as 2 "
     "scored folds. Held-out-CRISIS generalisation is the honest number."),
    ("Leave-one-crisis-out — F2 (baseline for comparison)",
     "ml_reports/leave_one_crisis_out_f2.csv",
     "Same held-out-crisis evaluation using only standard indicators, so the "
     "F3 table above can be read as an improvement (or not) over this "
     "baseline on a like-for-like held-out-crisis basis."),
    ("F3 architecture — raw concatenation vs PCA-reduced topology",
     "ml_reports/f3_architecture_comparison.csv",
     "Empirical test of whether PCA-reducing the topology block (the original "
     "plan's approach, previously skipped) fixes the confirmed finding that raw "
     "F1+F2 concatenation underperforms F1 alone. PCA is fit PER FOLD on "
     "training data only (no leakage). If F1_only still ranks first, "
     "dimensionality reduction did not help — pointing at the F1/F2 "
     "COMBINATION mechanism rather than dimensionality per se."),
    ("Lead-time analysis — named crises (LOCO windowing)",
     "ml_reports/lead_time_analysis.csv",
     "Per-crisis alarm lead time using leave-one-crisis-out windowing. "
     "n_oos_obs_in_window=0 now means the data genuinely does not cover that "
     "crisis, NOT that the model was never asked to score it — the previous "
     "cumulative expanding-window approach structurally could not evaluate any "
     "crisis ending before ~40% of the date range had elapsed."),
    ("Sector leadership — per-sector lead times (LOCO windowing)",
     "ml_reports/sector_leadership_lead_times.csv",
     "One row per (sector, crisis). READ data_source FIRST: until real "
     "per-sector topology is handed over, every sector uses a SYNTHETIC "
     "placeholder with an arbitrary lead bias — these numbers validate the "
     "pipeline, they are not an empirical sector-leadership finding."),
    ("Sector leadership — RQ5 ANOVA F-test",
     "ml_reports/sector_leadership_anova.csv",
     "Do sectors' lead times differ significantly? At most one observation "
     "per crisis per sector, so power is very low — a degenerate F=inf with "
     "p=0 typically means a sector group had a single observation (zero "
     "within-group variance), not a genuine result. Treat as suggestive only."),
    ("Cross-asset — AUROC by asset class",
     "ml_reports/cross_asset_auroc.csv",
     "READ data_source FIRST: credit and international currently run on fully "
     "synthetic returns and topology (no real handover yet), so those rows are "
     "a pipeline smoke test, not evidence for RQ4."),
    ("Cross-asset — DeLong significance",
     "ml_reports/cross_asset_delong_significance.csv",
     "Paired DeLong test per asset class. Was missing entirely; a raw AUROC "
     "gap is not evidence on its own. data_source sits beside each p-value so "
     "a 'significant' result on synthetic data cannot be mistaken for real."),
    ("Threshold sweep — the operating-point curve, not just the 0.5 default",
     "ml_reports/threshold_sweep.csv",
     "Precision/recall/F1 across decision thresholds. Report THIS in the paper "
     "rather than the default-0.5 confusion matrix alone: at 0.5 the model "
     "catches almost nothing (precision ~4%, recall ~4% on the first real run), "
     "which badly understates what it does at a sane operating point (best F1 "
     "sits around threshold 0.10-0.15). Still a genuine limitation either way."),
    ("Calibration — isotonic-corrected (same-data caveat)",
     "ml_reports/f3_calibration_bins_isotonic.csv",
     "Calibration curve AFTER isotonic correction. Fit and evaluated on the "
     "same out-of-sample series (too few positives to hold out a separate "
     "calibration split), so the improvement is optimistic: it shows the "
     "miscalibration is a fixable monotonic shape, not an independently "
     "validated calibration guarantee. Compare against f3_calibration_bins.csv."),
]

REPORT_SECTIONS = [
    # (title, csv relative to outputs/, interpretation note)
    ("RQ2 — Filtration sensitivity",
     "tda_reports/filtration_sensitivity.csv",
     "Model-free AUROC of the single-scale loop count β₁(ε) against the crash "
     "label, per filtration scale. The peak identifies the most predictive "
     "correlation threshold (implied_rho column maps ε back to ρ)."),
    ("RQ2 cross-check — SHAP attribution by ε",
     "tda_reports/shap_by_epsilon.csv",
     "Learned XGBoost attribution per ε. Concordance with the model-free curve "
     "above is evidence the scale finding is not a modelling artefact."),
    ("Week 7 — Mann–Whitney significance of Betti spikes",
     "tda_reports/mann_whitney_betti.csv",
     "Non-parametric test that β₁ mass differs in pre-crash vs calm windows. "
     "Direction matters: 'pre-crash < calm' supports the loop-suppression "
     "(uniform-surge) mechanism rather than the naive loop-spike story."),
    ("Week 7 — Topological distance to crisis",
     "tda_reports/crisis_proximity.csv",
     "Median Wasserstein distance from each window's H1 diagram to the crash-"
     "window diagram set (LOW = crash-like topology). Novel proximity metric; "
     "note the median-distance-to-set substitution for the Fréchet median."),
    ("Week 8 — Gidea & Katz (2018) replication",
     "tda_reports/gidea_katz_replication.csv",
     "AUROC of the prior-art single scalar (L2 norm of the H1 Betti curve). "
     "The full pipeline must beat this to claim an improvement over prior work."),
    ("Week 8 — Crash-specific diagram evolution",
     "tda_reports/crash_diagram_evolution.csv",
     "H1 diagram summaries at T-30/-20/-10/T trading days before each "
     "reference crisis. Empty rows mean the sample does not cover that crisis."),
    ("Week 8 — Persistence entropy vs VIX",
     "tda_reports/entropy_vix_correlation.csv",
     "Correlation between H1 persistence entropy and VIX. A NEGATIVE sign is "
     "consistent with loop suppression under uniform correlation surges."),
    ("Week 6 — Vectorisation ablation",
     "tda_reports/vectorisation_ablation.csv",
     "Each topological representation (curves / images / scalars / Wasserstein) "
     "scored independently under the project's expanding-window CV. oos_auroc / "
     "ci_low / ci_high are a bootstrap confidence interval on stitched "
     "out-of-sample predictions — check these before treating the top row as "
     "'the best vectorisation': see the stability check below."),
    ("Week 6 — Vectorisation ranking stability check",
     "tda_reports/vectorisation_ablation_stability.csv",
     "DeLong test between the top-2 ranked methods above, on their common "
     "out-of-sample dates. Two separate real runs of this ablation have "
     "produced DIFFERENT top methods (persistence_images once, betti_curves "
     "another time) with heavily overlapping error bars — significant_05=False "
     "means the ranking is not distinguishable from noise, and no single "
     "method should be reported as 'the winner' from this run alone."),
    ("Week 6 — H2 (voids) feasibility",
     "tda_reports/h2_void_analysis.csv",
     "β₂ on a BALANCED sample of near-crash and calm windows (spread across "
     "distinct crisis episodes, not just the earliest), with per-window "
     "timing — answers whether full-history H2 is computationally affordable "
     "at the current universe size. The near_crash column lets the comparison "
     "below be reconstructed directly."),
    ("Week 6 — H2 calm-vs-crash comparison",
     "tda_reports/h2_calm_vs_crash_comparison.csv",
     "Mann–Whitney test of H2 total persistence, near-crash vs calm windows. "
     "Previously impossible: the sample was 100% near-crash and covered only "
     "a single early crisis, so there was no comparison group at all."),
    ("Week 5 — Wasserstein-velocity early warning (no ML)",
     "tda_reports/wasserstein_early_warning.csv",
     "Precision/recall of the parameter-free 2σ alert rule. Zero precision on "
     "a given run is a legitimate negative result, reported as such."),
    ("Week 3 — UMAP embedding coordinates",
     "tda_reports/umap_embedding.csv",
     "2D embedding of each window's distance-matrix geometry (size-invariant "
     "histogram features). See the embedded figure for the crash separation."),
]

FIGURES = [
    ("Summary dashboard", "summary_dashboard.png"),
    ("Filtration evolution — networks at increasing ε, calm vs crash", "filtration_evolution.png"),
    ("Asset point configurations (MDS on Mantegna distances)", "mds_point_clouds.png"),
    ("Correlation structure, calm vs crash (hierarchically ordered)", "correlation_heatmaps_calm_vs_crash.png"),
    ("Pairwise-distance geometry shift in crashes", "distance_distribution_shift.png"),
    ("Theorem check — ring carries the loop, uniform carries none (GF(2) engine)", "theory_verification.png"),
    ("Event study — price / VIX / Wasserstein / β-ratio per crisis", "event_study.png"),
    ("RQ2 filtration sensitivity", "filtration_sensitivity_rq2.png"),
    ("SHAP attribution by ε (RQ2 cross-check)", "shap_by_epsilon_overlay.png"),
    ("Persistence diagrams: calm vs crash", "persistence_diagrams_calm_vs_crash.png"),
    ("Topological distance to crisis", "crisis_proximity.png"),
    ("Persistence entropy vs VIX", "entropy_vs_vix.png"),
    ("UMAP of distance-matrix geometry", "umap_distance_embedding.png"),
    ("Wasserstein velocity + 2σ band", "wasserstein_velocity.png"),
    ("H1 Betti curves, calm vs stressed", "betti_curves_h1_example_epochs.png"),
]


def _prettify_for_display(df: pd.DataFrame) -> pd.DataFrame:
    """Make absent values readable in the rendered report.

    Three different things all surface as a bare 'NaN' in a rendered CSV, and
    conflating them is confusing:

      1. note="" written by a SUCCESSFUL analysis. pandas round-trips an empty
         string through CSV as NaN, so "nothing to flag" looked identical to
         "something is broken". Rendered here as "ok".
      2. A value that is genuinely NOT APPLICABLE -- alarm_date when no alarm
         fired, source/column_used for a feature that did not resolve.
         Rendered as an em dash.
      3. A numeric NaN from an undefined statistic (e.g. p_value when a group
         was single-class). Also an em dash; the row's own note/flag column
         says why.

    Boolean columns are left untouched: they carry the authoritative answer
    (alarm_found, resolved, significant_05) and must stay real booleans for
    the row-highlighting logic downstream.
    """
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == bool:
            continue
        if col == "note":
            out[col] = out[col].fillna("").replace("", "ok")
        else:
            out[col] = out[col].astype(object).where(out[col].notna(), "—")
    return out


def _df_to_markdown_safe(df: pd.DataFrame, max_rows=25) -> str:
    """
    Convert a DataFrame to a markdown table, degrading gracefully if the
    optional 'tabulate' dependency (required by pandas.to_markdown) is
    missing, instead of leaking a raw ImportError into the report.

    Previously this conversion shared a try/except with the CSV-read step
    (see the ML/TDA section loops below), so a missing 'tabulate' install
    produced a report row that said "Unreadable: Missing optional dependency
    'tabulate'..." -- indistinguishable from an actual corrupt/unreadable
    CSV. tabulate is now a hard requirement (see requirements.txt), but this
    fallback keeps the report usable even in a partially-provisioned
    environment, and gives an ACCURATE message when it fires.
    """
    shown = _prettify_for_display(df.head(max_rows))
    try:
        return shown.to_markdown(index=False) + "\n"
    except ImportError:
        # Manual pipe-table fallback: no external dependency required.
        cols = [str(c) for c in shown.columns]
        lines = ["| " + " | ".join(cols) + " |",
                 "|" + "|".join(["---"] * len(cols)) + "|"]
        for _, row in shown.iterrows():
            lines.append("| " + " | ".join(str(v) for v in row.values) + " |")
        lines.append("\n_(rendered without the 'tabulate' package -- "
                     "`pip install tabulate` for nicer formatting)_")
        return "\n".join(lines) + "\n"


# Tables that are a long sweep over a parameter, where head(25) shows only the
# degenerate start of the sweep. Map file name -> column to rank by. The
# report shows the TOP rows by that column (the informative slice) instead of
# the first 25 by parameter value, which for RQ2 were all in the low-epsilon
# region where AUROC is undefined -- making a working result look broken.
INFORMATIVE_SLICE = {
    "filtration_sensitivity.csv": "auroc",
    "shap_by_epsilon.csv": "mean_abs_shap",
}


def _informative_slice(df: pd.DataFrame, rel: str, max_rows=25):
    """Return (df_slice, note) -- the top-N rows by the sweep metric for known
    parameter-sweep tables, else the plain head. The note tells the reader
    which slice they are looking at."""
    fname = rel.split("/")[-1]
    col = INFORMATIVE_SLICE.get(fname)
    if col and col in df.columns and df[col].notna().any():
        top = df.dropna(subset=[col]).sort_values(col, ascending=False).head(max_rows)
        note = (f"Showing the top {len(top)} of {len(df)} rows ranked by <b>{col}</b> "
                f"(the informative slice of this sweep). See the corresponding "
                f"figure for the full curve.")
        return top, note
    return df.head(max_rows), None


def _df_to_html(df: pd.DataFrame, max_rows=25, highlight_false_col=None) -> str:
    raw = df.head(max_rows)          # keep raw values for the highlight mask
    shown = _prettify_for_display(raw)
    note = (f"<p class='note'>Showing first {max_rows} of {len(df)} rows.</p>"
            if len(df) > max_rows else "")
    html = shown.to_html(index=False, float_format=lambda x: f"{x:.4f}",
                         border=0, classes="tbl")
    if highlight_false_col and highlight_false_col in shown.columns:
        # Mark each data row with a 'missing' class if that row's value in
        # highlight_false_col is False, so e.g. an F2 feature that failed to
        # resolve is visually impossible to miss, not just a value in a cell
        # someone has to read carefully to notice.
        rows_html = html.split("<tr>")
        out = [rows_html[0]]
        for i, chunk in enumerate(rows_html[1:]):
            is_data_row = i < len(raw) and not raw.iloc[i][highlight_false_col]
            prefix = "<tr class='missing'>" if is_data_row else "<tr>"
            out.append(prefix + chunk)
        html = "".join(out)
    return html + note


def _img_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def build_summary_dashboard(output_dir: Path) -> Path | None:
    """One-page visual: headline metrics as big numbers + two key curves."""
    tda_dir = output_dir / "tda_reports"
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    metrics = {}

    def grab(csv, fn, label):
        p = tda_dir / csv
        if p.exists():
            try:
                metrics[label] = fn(pd.read_csv(p))
            except Exception:
                pass

    grab("filtration_sensitivity.csv",
         lambda d: f"ε={d.loc[d['auroc'].idxmax(),'epsilon']:.2f}\nAUROC {d['auroc'].max():.2f}",
         "RQ2 peak scale")
    grab("gidea_katz_replication.csv",
         lambda d: f"{d['gk_auroc'].iloc[0]:.2f}", "Gidea–Katz AUROC")
    grab("mann_whitney_betti.csv",
         lambda d: f"p = {d['p_value'].iloc[0]:.1e}", "Mann–Whitney")
    grab("entropy_vix_correlation.csv",
         lambda d: f"ρ = {d['pearson'].iloc[0]:.2f}", "Entropy–VIX corr")
    grab("h2_void_analysis.csv",
         lambda d: f"{d['seconds'].mean()*1000:.0f} ms/window", "H2 cost")

    fig = plt.figure(figsize=(13, 7.5))
    fig.suptitle("TDA Market Crash Prediction — Results Dashboard", fontsize=15,
                 fontweight="bold", y=0.98)

    # Top row: headline metric cards
    n = max(len(metrics), 1)
    for i, (label, value) in enumerate(metrics.items()):
        ax = fig.add_axes([0.03 + i * (0.94 / n), 0.72, 0.94 / n - 0.02, 0.18])
        ax.axis("off")
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes,
                                   facecolor="#eef2f7", edgecolor="#2c5f8a", lw=1.2))
        ax.text(0.5, 0.66, str(value), ha="center", va="center",
                fontsize=13, fontweight="bold", color="#1a2744",
                transform=ax.transAxes)
        ax.text(0.5, 0.18, label, ha="center", va="center", fontsize=9,
                color="#555555", transform=ax.transAxes)

    # Bottom: two key curves if their CSVs exist
    ax1 = fig.add_axes([0.06, 0.08, 0.41, 0.54])
    p = tda_dir / "filtration_sensitivity.csv"
    if p.exists():
        d = pd.read_csv(p)
        ax1.plot(d["epsilon"], d["auroc"], color="#2c5f8a", lw=1.5)
        ax1.axhline(0.5, color="gray", ls="--", lw=0.8)
        ax1.set_title("RQ2: AUROC of β₁(ε) by filtration scale", fontsize=10)
        ax1.set_xlabel("ε"); ax1.set_ylabel("AUROC")
    else:
        ax1.axis("off"); ax1.text(0.5, 0.5, "filtration_sensitivity.csv absent",
                                  ha="center", transform=ax1.transAxes)

    ax2 = fig.add_axes([0.56, 0.08, 0.41, 0.54])
    p = tda_dir / "crisis_proximity.csv"
    if p.exists():
        d = pd.read_csv(p, index_col=0, parse_dates=True)
        ax2.plot(d.index, d.iloc[:, 0], color="#d62728", lw=0.9)
        ax2.set_title("Topological distance to crisis (low = crash-like)", fontsize=10)
        ax2.set_ylabel("median W₂ to crash set")
    else:
        ax2.axis("off"); ax2.text(0.5, 0.5, "crisis_proximity.csv absent",
                                  ha="center", transform=ax2.transAxes)

    out = fig_dir / "summary_dashboard.png"
    fig.savefig(out, dpi=config.FIGURE_DPI)
    plt.close(fig)
    return out


def generate_all_reports(output_dir=None) -> dict:
    """Build the dashboard figure, then the HTML + MD reports. Returns paths."""
    output_dir = Path(output_dir or config.OUTPUT_DIR)
    fig_dir = output_dir / "figures"
    dash = build_summary_dashboard(output_dir)

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    prov = read_provenance(config.PROVENANCE_FILE)
    html = [f"""<!doctype html><html><head><meta charset='utf-8'>
<title>TDA Crash Prediction — Final Report</title><style>
body{{font-family:Helvetica,Arial,sans-serif;max-width:1000px;margin:2em auto;color:#1a2744}}
h1{{border-bottom:3px solid #2c5f8a}} h2{{color:#2c5f8a;margin-top:1.6em}}
.tbl{{border-collapse:collapse;font-size:12px}} .tbl th{{background:#1a2744;color:#fff;padding:5px 9px}}
.tbl td{{padding:4px 9px;border-bottom:1px solid #ddd;text-align:right}}
.tbl td:first-child{{text-align:left}} .note{{color:#777;font-size:11px}}
.interp{{background:#eef2f7;border-left:4px solid #2c5f8a;padding:8px 12px;font-size:13px}}
img{{max-width:100%;border:1px solid #ccc;margin:6px 0}}
.absent{{color:#b3261e;font-size:13px}}
.tbl tr.missing{{background:#fdecea}} .tbl tr.missing td{{color:#b3261e;font-weight:bold}}
.provenance{{padding:8px 12px;border-radius:4px;font-size:13px;margin:10px 0}}
.provenance.real{{background:#e8f5e9;border-left:4px solid #1e7d3c}}
.provenance.demo{{background:#fff3e0;border-left:4px solid #e08a00}}
.provenance.unknown{{background:#fdecea;border-left:4px solid #b3261e}}
</style></head><body>
<h1>TDA Market Crash Prediction — Final Report</h1>
<p class='note'>Generated {stamp}.</p>
{render_banner_html(prov)}
<p class='note'><b>Reading absent values:</b> <code>ok</code> in a
<i>note</i> column means the analysis completed with nothing to flag.
An em dash (&mdash;) means the value is not applicable &mdash; e.g. no alarm
fired, so there is no alarm date; or a feature did not resolve, so it has no
source. Boolean columns (<code>alarm_found</code>, <code>resolved</code>,
<code>significant_05</code>) carry the authoritative answer; a dash beside
<code>False</code> is a consistent, expected pair, not a rendering error.</p>"""]
    md = [f"# TDA Market Crash Prediction — Final Report\n\n_Generated {stamp}._\n",
         render_banner_md(prov)]

    html.append("<h2>ML results — does topology predict crashes?</h2>")
    md.append("## ML results — does topology predict crashes?\n")
    for title, rel, interp in ML_SECTIONS:
        p = output_dir / rel
        html.append(f"<h3>{title}</h3><div class='interp'>{interp}</div>")
        md.append(f"### {title}\n\n> {interp}\n")
        if p.exists():
            try:
                df = pd.read_csv(p)
                highlight = "resolved" if rel.endswith("f2_feature_provenance.csv") else None
                html.append(_df_to_html(df, highlight_false_col=highlight))
                md.append(_df_to_markdown_safe(df))
            except Exception as exc:
                html.append(f"<p class='absent'>Unreadable: {exc}</p>")
                md.append(f"_Unreadable: {exc}_\n")
        else:
            html.append("<p class='absent'>Not produced in this run "
                        "(run ml/run_feature_sets.py and ml/run_significance.py after "
                        "ml/run_core.py, or use run.py which chains them).</p>")
            md.append("_Not produced in this run._\n")

    html.append("<h2>TDA results — the structural / mechanism story</h2>")
    md.append("## TDA results — the structural / mechanism story\n")
    for title, rel, interp in REPORT_SECTIONS:
        p = output_dir / rel
        html.append(f"<h3>{title}</h3><div class='interp'>{interp}</div>")
        md.append(f"### {title}\n\n> {interp}\n")
        if p.exists():
            try:
                df = pd.read_csv(p)
                df_shown, slice_note = _informative_slice(df, rel)
                if slice_note:
                    # Sweep table: show the ranked slice, with its own note.
                    html.append(f"<p class='note'>{slice_note}</p>")
                    md.append(f"_{slice_note.replace('<b>', '').replace('</b>', '')}_\n")
                    html.append(_df_to_html(df_shown, max_rows=len(df_shown)))
                    md.append(_df_to_markdown_safe(df_shown, max_rows=len(df_shown)))
                else:
                    # Ordinary table: unchanged behaviour (head + "first N of M").
                    html.append(_df_to_html(df))
                    md.append(_df_to_markdown_safe(df))
            except Exception as exc:
                html.append(f"<p class='absent'>Unreadable: {exc}</p>")
                md.append(f"_Unreadable: {exc}_\n")
        else:
            html.append("<p class='absent'>Not produced in this run.</p>")
            md.append("_Not produced in this run._\n")

    html.append("<h2>Figures</h2>")
    md.append("## Figures\n")
    # Stale-artifact guard. A figure whose file is OLDER than this run's
    # provenance timestamp was not produced by this run -- it is a leftover
    # from an earlier one (e.g. a demo). Embedding it silently is how a real
    # 444-asset report came to contain a 30-node demo figure. Flag it.
    from datetime import datetime as _dt
    run_started = None
    if prov is not None and prov.generated_at:
        try:
            run_started = _dt.fromisoformat(prov.generated_at).timestamp()
        except ValueError:
            run_started = None

    for title, fname in FIGURES:
        p = fig_dir / fname
        html.append(f"<h3>{title}</h3>")
        md.append(f"### {title}\n")
        if p.exists():
            stale = run_started is not None and p.stat().st_mtime < run_started - 60
            if stale:
                age = _dt.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
                warn = (f"STALE FIGURE: this file was written {age}, BEFORE this run "
                        f"started ({prov.generated_at}). It is a leftover from an "
                        f"earlier run and does NOT reflect this run's data.")
                html.append(f"<p class='absent'><b>{warn}</b></p>")
                md.append(f"**{warn}**\n")
            html.append(f"<img src='data:image/png;base64,{_img_b64(p)}'/>")
            md.append(f"![{title}](figures/{fname})\n")
        else:
            html.append("<p class='absent'>Figure not produced in this run.</p>")
            md.append("_Figure not produced in this run._\n")

    html.append("</body></html>")

    html_path = output_dir / "FINAL_REPORT.html"
    md_path = output_dir / "FINAL_REPORT.md"
    html_path.write_text("\n".join(html), encoding="utf-8")
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(f"  Report:    {html_path}")
    print(f"  Report:    {md_path}")
    print(f"  Dashboard: {dash}")
    return {"html": html_path, "md": md_path, "dashboard": dash}


if __name__ == "__main__":
    generate_all_reports()
