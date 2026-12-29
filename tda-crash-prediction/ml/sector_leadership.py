"""
Sector leadership analysis — Week 5, RQ5.

Question: which GICS sector's own correlation-network topology shows stress
EARLIEST before a crash? For each of the 11 GICS sectors, this module:
  1. Loads (or synthesises) that sector's topology-only (F1) feature matrix.
  2. Trains the same expanding-window-CV XGBoost model used everywhere else in
     the project on that sector's F1 features alone, against the shared
     (global, index-based) crash labels.
  3. Runs the Week 4 out-of-sample lead-time logic per sector.
  4. Assembles a sectors x crash-events matrix of lead time in trading days,
     which is exactly the "sector leadership heatmap" the plan asks for.

Data sourcing: real per-sector topology handover from Kunal
(data/processed/sectors/<Sector>/topology_features.csv or betti_curves.npz) is
used when present. Until that handover exists, this uses a synthetic Betti
curve generator with a DETERMINISTIC, EXPLICITLY ARBITRARY per-sector lead
bias (SECTOR_LEAD_BIAS_DAYS below) so the heatmap has something to show and the
pipeline can be exercised end-to-end. These numbers carry NO empirical meaning
and must not be quoted in the paper — they exist purely so the leadership
heatmap code, the alignment logic, and the plotting are proven correct before
Kunal's real per-sector topology is dropped in, at which point it is consumed
automatically (see load_asset_class_features in cross_asset_validation.py for
the same real-first / synthetic-fallback pattern used here).
"""

from config import FIGURE_DPI
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from ml import ml_config
from ml.data_access import align_features_labels
from ml.f1_topology_features import build_f1_from_betti_array, load_f1_features
from ml.lead_time_analysis import (
    compute_lead_times_loco,
    continuous_lead_metrics_loco,
)
from ml.ml_config import GICS_SECTORS, REFERENCE_CRASHES

# ARBITRARY, SYNTHETIC-ONLY placeholder lead biases (trading days each sector's
# synthetic topology signal is shifted earlier than the crisis onset). Replace
# entirely once real per-sector topology is handed over -- see module docstring.
SECTOR_LEAD_BIAS_DAYS = {
    "Financials":              25,
    "Real_Estate":             20,
    "Information_Technology":  15,
    "Consumer_Discretionary":  10,
    "Industrials":              8,
    "Materials":                5,
    "Energy":                   5,
    "Communication_Services":   3,
    "Health_Care":              0,
    "Consumer_Staples":         0,
    "Utilities":                0,
}


class MissingSectorData(FileNotFoundError):
    """Raised when a sector has no real topology handover. Sector results are
    real-or-absent; the arbitrary synthetic lead-bias placeholder is gone."""


def load_sector_f1_features(sector_name, seed_offset=0):
    """
    Load real per-sector F1 topology features if Kunal's handover exists,
    otherwise synthesise them with this sector's placeholder lead bias.

    Returns (f1_features, provenance_str).
    """
    topo_csv = ml_config.sector_topology_file(sector_name)
    betti_npz = ml_config.sector_betti_file(sector_name)
    try:
        f1_features, source = load_f1_features(
            topology_csv_path=topo_csv, betti_npz_path=betti_npz,
        )
        return f1_features, f"real: {source}"
    except FileNotFoundError as exc:
        # The synthetic placeholder that used to live here injected an
        # ARBITRARY per-sector lead bias (SECTOR_LEAD_BIAS_DAYS) and then
        # reported the resulting lead times as if they were findings -- the
        # "5 of 11 sectors fired with 12-62 day leads" result was that bias
        # read back out. A sector with no real topology is now skipped.
        raise MissingSectorData(
            f"[{sector_name}] no real per-sector topology "
            f"({betti_npz}). Build it first: run_pipeline.main(run_sector=True), "
            f"then python -m tda.run_extended (writes per-sector topology "
            f"to config.SECTORS_TDA_DIR)."
        ) from exc


def compute_sector_lead_times(sector_name, f1_features, crash_labels,
                              threshold=ml_config.CROSS_ASSET_LEAD_TIME_THRESHOLD,
                              lookback_days=ml_config.SECTOR_LEAD_TIME_LOOKBACK_DAYS):
    """
    Train on this sector's F1 features alone and compute out-of-sample
    lead times against each reference crash. Returns a DataFrame (one row per
    crisis, tagged with sector) exactly like
    ml.lead_time_analysis.compute_lead_times_loco but with a 'sector' column
    prepended.

    Uses the LOCO (leave-one-crisis-out) per-crisis windowing rather than one
    cumulative expanding-window OOS series -- the cumulative approach's
    scoring only starts once ~40% of the date range has elapsed, so 2000 and
    2008 previously got n_oos_obs_in_window=0 for every sector (zero
    predictions to evaluate, not "no alarm found"). See
    ml.lead_time_analysis.compute_lead_times_loco for the full rationale.
    """
    X, y = align_features_labels(f1_features, crash_labels)
    result = compute_lead_times_loco(X, y, threshold=threshold,
                                     lookback_days=lookback_days)
    # Attach the CONTINUOUS metrics alongside the threshold-crossing lead time.
    # The latter is quantised to the five-day window grid and was identical
    # (62.0 days) across all eleven sectors for 2008, which made the RQ5 ANOVA
    # a test on a constant. peak_lead_days / auc_pre_onset / slope_pre_onset
    # are threshold-free and preserve inter-sector differences.
    try:
        cont = continuous_lead_metrics_loco(X, y, lookback_days=lookback_days)
        result = result.merge(
            cont[["crisis", "peak_lead_days", "auc_pre_onset",
                  "slope_pre_onset"]], on="crisis", how="left")
    except Exception as exc:
        print(f"  [{sector_name}] continuous metrics unavailable: {exc}")
    result.insert(0, "sector", sector_name)
    return result


def anova_lead_time_across_sectors(long_table, value_col="auc_pre_onset"):
    """
    One-way ANOVA (F-test): do sectors' lead times differ significantly?

    This is the RQ5 statistical test the plan calls for ("compare sector
    leadership across financial-crisis vs. pandemic vs. rate-shock: p<0.05
    needed") -- it existed nowhere in the codebase before. build_sector_
    leadership_table gives one row per (sector, crisis); this groups by
    sector and treats each crisis's lead time as one observation in that
    sector's group, so the test is whether sectors differ systematically
    once pooled across the crises they each have an alarm for.

    IMPORTANT statistical caveat, stated here because it matters more than
    the p-value itself: with only REFERENCE_CRASHES (3 crises) and typically
    fewer than that once no-alarm rows (NaN lead time) are dropped, each
    sector group has AT MOST 3 observations, often 0-2. A one-way ANOVA with
    this few samples per group has very low statistical power -- a
    non-significant result here is barely informative (it may simply reflect
    too little data, not genuine sector-uniformity), and a significant result
    with n<=3 per group should be treated as suggestive, not confirmatory,
    until real per-sector topology (see ml/sector_leadership.py's SYNTHETIC
    placeholder note) replaces the current placeholder data entirely.

    Returns
    -------
    dict with f_statistic, p_value, n_sectors_included (sectors with >=1
    non-NaN observation), sectors_excluded (zero-observation sectors),
    group_sizes (dict sector -> n observations used), significant_05.
    NaN f_statistic/p_value if fewer than 2 sectors have any data, or if
    every included sector has fewer than 2 total observations combined
    (scipy.stats.f_oneway needs at least 2 groups with data).
    """
    from scipy import stats

    # Default to auc_pre_onset, the mean pre-onset probability, which is
    # genuinely continuous. NOTE: peak_lead_days is NOT a continuous metric,
    # despite being threshold-free: the peak still falls on a window date, so it
    # sits on the same five-day grid. On the real run all eleven sectors peaked
    # at the SAME 2008 window (peak_lead_days = 62 everywhere), repeating exactly
    # the quantisation it was introduced to remove. Fall back only if the
    # continuous column is absent.
    if value_col not in long_table.columns:
        value_col = "lead_time_trading_days"

    groups = {}
    for sector, sub in long_table.groupby("sector"):
        vals = pd.to_numeric(sub[value_col], errors="coerce").dropna().values
        if len(vals) > 0:
            groups[sector] = vals

    all_sectors = list(long_table["sector"].unique())
    excluded = [s for s in all_sectors if s not in groups]

    if len(groups) < 2:
        return {
            "f_statistic": np.nan, "p_value": np.nan, "significant_05": None,
            "n_sectors_included": len(groups), "sectors_excluded": excluded,
            "group_sizes": {k: len(v) for k, v in groups.items()},
            "note": "fewer than 2 sectors have any non-NaN observation -- "
                   "F-test undefined",
        }

    f_stat, p_val = stats.f_oneway(*groups.values())
    return {
        "f_statistic": float(f_stat), "p_value": float(p_val),
        "significant_05": bool(p_val < 0.05),
        "n_sectors_included": len(groups), "sectors_excluded": excluded,
        "group_sizes": {k: len(v) for k, v in groups.items()},
        "note": "CAUTION: at most len(REFERENCE_CRASHES) observations per "
               "sector -- low power, treat as suggestive only",
    }


def build_sector_leadership_table(crash_labels, sectors=GICS_SECTORS):
    """
    Run compute_sector_lead_times for every GICS sector and stack the results.

    Returns (long_table, provenance) where long_table has one row per
    (sector, crisis) -- WITH a 'data_source' column carrying each sector's
    provenance string ("real: ..." or the SYNTHETIC placeholder note) baked
    directly into every row -- and provenance maps sector -> data source
    string (kept for callers that want the summary without re-deriving it
    from the table).

    The 'data_source' column exists because the provenance string used to be
    returned ALONGSIDE the table but never merged into it before saving --
    ml/run_generalisation.py computed `long_table, provenance = ...` and then only
    ever wrote long_table to CSV, so sector_leadership_lead_times.csv had no
    way to tell a reader these numbers are synthetic placeholders until now.
    """
    rows = []
    provenance = {}
    skipped = []
    for i, sector in enumerate(sectors):
        try:
            f1_features, source = load_sector_f1_features(sector, seed_offset=i)
        except MissingSectorData as exc:
            # Skip, don't simulate. A sector absent from the table is an
            # honest "no real data"; a synthetic row would be a fabricated
            # finding (see MissingSectorData).
            print(f"  SKIPPED {sector}: {exc}")
            skipped.append(sector)
            continue
        provenance[sector] = source
        sector_result = compute_sector_lead_times(sector, f1_features, crash_labels)
        sector_result.insert(1, "data_source", source)
        rows.append(sector_result)
        found = int(sector_result["alarm_found"].sum())
        print(f"  [{sector}] {source} -- alarms found: {found}/{len(sector_result)}")

    if not rows:
        print(f"  No sector had real topology ({len(skipped)} skipped) -- "
              f"returning an empty table rather than synthetic rows.")
        return pd.DataFrame(columns=[
            "sector", "data_source", "crisis", "onset", "alarm_date",
            "lead_time_trading_days", "threshold", "max_proba_in_window",
            "alarm_found", "n_oos_obs_in_window",
        ]), provenance
    long_table = pd.concat(rows, ignore_index=True)
    return long_table, provenance


def pivot_leadership_heatmap(long_table, crash_names=None):
    """
    Pivot the long (sector, crisis) table into a sectors x crash-events matrix
    of lead_time_trading_days (NaN where no alarm was found), sorted so the
    earliest-leading sector (smallest mean lead time is BEST -- most warning)
    appears first.
    """
    if crash_names is None:
        crash_names = [c[0] for c in REFERENCE_CRASHES]

    pivot = long_table.pivot(index="sector", columns="crisis", values="lead_time_trading_days")
    pivot = pivot.reindex(columns=crash_names)
    # Larger lead time = more warning = "leads" more. Sort descending by mean
    # available lead time so the top row is the earliest / most useful sector.
    order = pivot.mean(axis=1, skipna=True).sort_values(ascending=False).index
    return pivot.loc[order]


def save_sector_leadership_heatmap(pivot, output_path, title=None):
    """Render the sectors x crash-events lead-time matrix as a heatmap PNG."""
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * pivot.shape[1] + 3), max(4, 0.4 * pivot.shape[0])))

    values = pivot.values.astype(float)
    masked = np.ma.masked_invalid(values)
    cmap = plt.cm.viridis.copy()
    cmap.set_bad(color="#dddddd")

    im = ax.imshow(masked, aspect="auto", cmap=cmap)
    ax.set_xticks(range(pivot.shape[1]))
    ax.set_xticklabels(pivot.columns, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(pivot.shape[0]))
    ax.set_yticklabels(pivot.index, fontsize=9)

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = values[i, j]
            label = f"{v:.0f}" if not np.isnan(v) else "-"
            ax.text(j, i, label, ha="center", va="center", fontsize=8,
                    color="white" if not np.isnan(v) else "#666666")

    plt.colorbar(im, ax=ax, label="Lead time (trading days before onset)")
    ax.set_title(title or "Sector Leadership Heatmap (lead time before crash onset)")
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def friedman_sector_leadership(long_table, value_col="auc_pre_onset"):
    """
    The appropriate RQ5 test: a block design with crisis as the block.

    A pooled one-way ANOVA treats every (sector, crisis) value as exchangeable,
    so between-crisis differences in overall signal level -- which are large --
    inflate the within-sector variance and swamp any sector effect. The
    Friedman test ranks sectors WITHIN each crisis and asks whether some sectors
    rank consistently higher across crises. Kendall's W measures how far the
    crises agree on that ranking (0 = no agreement, 1 = identical rankings),
    which directly answers RQ5's second half: does leadership CHANGE across
    crisis types?

    Returns a dict with the Friedman statistic and p-value, Kendall's W and its
    p-value, the leading sectors per crisis, and pairwise Spearman correlations
    of the sector rankings between crises. With 11 sectors and 3 crises the
    test has limited power; a non-significant Friedman result is weakly
    informative, but near-zero pairwise rank correlations are informative in
    their own right.
    """
    from scipy import stats

    piv = long_table.pivot_table(index="sector", columns="crisis",
                                 values=value_col, aggfunc="mean").dropna()
    out = {"value_col": value_col, "n_sectors": int(piv.shape[0]),
           "n_crises": int(piv.shape[1])}
    if piv.shape[0] < 3 or piv.shape[1] < 2:
        out.update({"friedman_chi2": np.nan, "friedman_p": np.nan,
                    "kendall_w": np.nan, "kendall_p": np.nan,
                    "note": "fewer than 3 sectors or 2 crises with complete data"})
        return out

    chi2, p = stats.friedmanchisquare(*[piv.loc[s].values for s in piv.index]) \
        if piv.shape[1] >= 3 else (np.nan, np.nan)
    ranks = piv.rank(axis=0)
    m, n = ranks.shape[1], ranks.shape[0]
    S = ((ranks.sum(axis=1) - ranks.sum(axis=1).mean()) ** 2).sum()
    W = 12 * S / (m ** 2 * (n ** 3 - n))
    pW = 1 - stats.chi2.cdf(m * (n - 1) * W, n - 1)

    leaders = {c: list(piv[c].sort_values(ascending=False).index[:3])
               for c in piv.columns}
    pairwise = {}
    cols = list(piv.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r, pr = stats.spearmanr(piv[cols[i]], piv[cols[j]])
            pairwise[f"{cols[i]} vs {cols[j]}"] = (float(r), float(pr))

    out.update({"friedman_chi2": float(chi2), "friedman_p": float(p),
                "kendall_w": float(W), "kendall_p": float(pW),
                "leaders": leaders, "pairwise_spearman": pairwise,
                "note": "CAUTION: 3 crises -- low power; rank correlations "
                        "near zero indicate crisis-specific leadership"})
    return out
