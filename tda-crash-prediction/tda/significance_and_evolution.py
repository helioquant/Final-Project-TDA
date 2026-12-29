"""
TDA significance, H2, crash-evolution and Gidea-Katz replication (Kunal Jha)
-- Weeks 6-8.

Contents
--------
Week 6:
  - h2_void_analysis: compute H2 (2-cycles / voids) on a sample of windows
    around crash dates and test whether beta_2 also spikes. H2 is far more
    expensive than H0/H1, so this runs on a small crash-centred sample, not
    the full history -- and it TIMES itself so the feasibility question ("can
    we afford H2 at 461 stocks?") is answered with a number, not a guess.

Week 7:
  - mann_whitney_betti_test: non-parametric test that beta_1 in pre-crash
    windows is stochastically larger (or smaller) than in calm windows. This
    is the significance backing for "topology changes before crashes".

Week 8:
  - crash_diagram_evolution: for each reference crash, extract the persistence
    diagram at T-30, T-20, T-10, T (trading days) and summarise how it moves --
    the raw material for the paper's crash-evolution figure.
  - gidea_katz_l2_replication: reproduce Gidea & Katz (2018)'s single scalar
    (L2 norm of the H1 Betti curve) and score ITS crash AUROC, so the paper can
    show the full pipeline improves on the prior-art scalar.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from tda.betti_curves import betti_curve, betti_curve_l2_norm
from tda.persistence import compute_persistence
from tda.tda_config import EPSILON_GRID


# ---------------------------------------------------------------------------
# Week 7 -- Mann-Whitney significance of Betti spikes
# ---------------------------------------------------------------------------

def mann_whitney_betti_test(betti_array, dates, crash_labels, dim=1,
                            epsilon_grid=EPSILON_GRID, pre_crash_days=20):
    """
    Mann-Whitney U test: is the summed beta_dim curve larger in the
    (t-pre_crash_days .. t) run-up to crashes than in all other windows?

    Uses the L2 norm of each window's beta_dim curve as the per-window scalar
    (the same summary Gidea & Katz used), then splits windows into "pre-crash"
    vs "other" and runs a one-sided Mann-Whitney U test.

    Returns dict: u_statistic, p_value, n_pre_crash, n_other, median_pre,
    median_other, direction.
    """
    dates = pd.to_datetime([str(d) for d in dates])
    if isinstance(crash_labels, pd.DataFrame):
        labels = crash_labels["crash_label"]
    else:
        labels = pd.Series(crash_labels)
    labels.index = pd.to_datetime(labels.index)

    # Per-window scalar = L2 norm of that window's Betti curve for `dim`.
    scalars = np.array([betti_curve_l2_norm(betti_array[i, :, dim])
                        for i in range(betti_array.shape[0])])

    # A window is "pre-crash" if any crash day falls within the next
    # pre_crash_days after it.
    crash_dates = labels.index[labels.astype(int) == 1]
    pre_crash_mask = np.zeros(len(dates), dtype=bool)
    for i, d in enumerate(dates):
        horizon_end = d + pd.tseries.offsets.BDay(pre_crash_days)
        if ((crash_dates >= d) & (crash_dates <= horizon_end)).any():
            pre_crash_mask[i] = True

    pre = scalars[pre_crash_mask]
    other = scalars[~pre_crash_mask]
    if len(pre) < 3 or len(other) < 3:
        return {"u_statistic": np.nan, "p_value": np.nan,
                "n_pre_crash": int(len(pre)), "n_other": int(len(other)),
                "median_pre": np.nan, "median_other": np.nan, "direction": "n/a"}

    # Two-sided first to learn direction, then report it.
    u, p = mannwhitneyu(pre, other, alternative="two-sided")
    direction = "pre-crash > calm" if np.median(pre) > np.median(other) else "pre-crash < calm"
    return {
        "u_statistic": float(u), "p_value": float(p),
        "n_pre_crash": int(len(pre)), "n_other": int(len(other)),
        "median_pre": float(np.median(pre)), "median_other": float(np.median(other)),
        "direction": direction,
    }


# ---------------------------------------------------------------------------
# Week 6 -- H2 (voids) feasibility + spike test
# ---------------------------------------------------------------------------

def h2_void_analysis(distance_matrices_by_date, crash_labels,
                     thresh=None, max_windows=40, crash_fraction=0.5):
    """
    Compute H2 (voids) on a BALANCED sample of crash-adjacent and calm
    windows, and time it.

    Fixes a real bug: the previous version sorted crash-adjacent windows
    first and simply took the top max_windows, which (a) meant a genuine
    calm-period comparison group never made it into the sample at all
    (confirmed on a real run: 100% near_crash=True across all 20 sampled
    windows) and (b) since crash-adjacent windows cluster in multi-month
    blocks around each crisis and the sort is stable (so windows keep their
    original chronological order within each group), the budget was
    exhausted on whichever crisis happened to fall earliest in the input
    order -- confirmed: the sample covered only 2001-01-04 to 2001-08-02,
    the 2000 dot-com aftermath, even when later crises (2008, 2020) existed
    in the data. This version (1) allocates a genuine calm-period group so a
    real near-crash-vs-calm comparison is possible, and (2) spreads the
    crash-adjacent budget across DISTINCT crisis episodes (reusing the same
    episode-detection logic as ml.lead_time_histogram) instead of taking
    windows in raw chronological order.

    Parameters
    ----------
    distance_matrices_by_date : list of (date, distance_matrix) tuples.
    crash_labels : label frame/series to identify crash-adjacent windows.
    thresh : filtration cap for H2 (defaults to a truncated 1.1 for speed; H2
             on a full sqrt(2) filtration over hundreds of points is very
             expensive -- truncation is both a speed and a relevance choice,
             since RQ2 shows the signal lives well below sqrt(2)).
    max_windows : cap on how many windows to process (H2 is expensive).
    crash_fraction : target share of the sample from crash-adjacent windows
             (default 0.5 -- an even split, so the comparison isn't
             dominated by either group).

    Returns
    -------
    (results_df, timing_dict, comparison_dict). results_df has per-window
    beta_2 summary (with a 'near_crash' column so the comparison is directly
    reconstructable); timing_dict reports mean/max seconds per window;
    comparison_dict has a Mann-Whitney U test (reusing the same test as the
    H1 significance check) of h2_total_persistence, near-crash vs calm, plus
    each group's median -- np.nan / a 'note' if either group ended up empty.
    """
    from ml.lead_time_histogram import detect_crash_episodes
    from scipy.stats import mannwhitneyu

    if thresh is None:
        thresh = 1.1

    if isinstance(crash_labels, pd.DataFrame):
        labels = crash_labels["crash_label"]
    else:
        labels = pd.Series(crash_labels)
    labels.index = pd.to_datetime(labels.index)
    crash_dates = labels.index[labels.astype(int) == 1]

    all_windows = [(pd.Timestamp(date), mat) for date, mat in distance_matrices_by_date]
    near_crash_flags = []
    for date, _mat in all_windows:
        near = ((crash_dates >= date - pd.tseries.offsets.BDay(30)) &
               (crash_dates <= date + pd.tseries.offsets.BDay(30))).any() if len(crash_dates) else False
        near_crash_flags.append(bool(near))

    crash_windows = [w for w, f in zip(all_windows, near_crash_flags) if f]
    calm_windows = [w for w, f in zip(all_windows, near_crash_flags) if not f]

    n_crash_target = int(round(max_windows * crash_fraction))
    n_calm_target = max_windows - n_crash_target

    # Spread the crash-adjacent budget across DISTINCT crisis episodes rather
    # than taking windows in raw chronological order (which previously
    # exhausted the whole budget on a single early crisis).
    crash_sample = []
    if crash_windows and len(labels[labels == 1]):
        episodes = detect_crash_episodes(pd.DataFrame({"crash_label": labels}),
                                         max_gap_days=10)
        if episodes:
            per_episode_budget = max(1, n_crash_target // len(episodes))
            used_dates = set()
            for _name, ep_start, ep_end in episodes:
                ep_start, ep_end = pd.Timestamp(ep_start), pd.Timestamp(ep_end)
                window_start = ep_start - pd.tseries.offsets.BDay(30)
                window_end = ep_end + pd.tseries.offsets.BDay(30)
                ep_matches = [w for w in crash_windows
                             if window_start <= w[0] <= window_end and w[0] not in used_dates]
                # Even coverage of this episode's own span, not just its start.
                if len(ep_matches) > per_episode_budget:
                    idx = np.linspace(0, len(ep_matches) - 1, per_episode_budget).astype(int)
                    ep_matches = [ep_matches[i] for i in idx]
                crash_sample.extend(ep_matches)
                used_dates.update(w[0] for w in ep_matches)
            # Top up to the target if episodes under-filled it (e.g. very
            # short episodes), from whatever crash-adjacent windows remain.
            if len(crash_sample) < n_crash_target:
                remaining = [w for w in crash_windows if w[0] not in used_dates]
                crash_sample.extend(remaining[:n_crash_target - len(crash_sample)])
        else:
            crash_sample = crash_windows[:n_crash_target]
    crash_sample = crash_sample[:n_crash_target]

    # Even coverage of the calm period across the whole date range, not just
    # its start.
    calm_sample = []
    if calm_windows:
        if len(calm_windows) > n_calm_target:
            idx = np.linspace(0, len(calm_windows) - 1, n_calm_target).astype(int)
            calm_sample = [calm_windows[i] for i in idx]
        else:
            calm_sample = calm_windows

    sample = [(True, d, m) for d, m in crash_sample] + [(False, d, m) for d, m in calm_sample]
    sample.sort(key=lambda x: x[1])  # chronological, for a readable table

    rows, timings = [], []
    for near_crash, date, mat in sample:
        t0 = time.time()
        res = compute_persistence(mat, maxdim=2, thresh=thresh)
        elapsed = time.time() - t0
        timings.append(elapsed)
        h2 = res["dgms"][2] if len(res["dgms"]) > 2 else np.empty((0, 2))
        rows.append({
            "date": pd.Timestamp(date),
            "near_crash": bool(near_crash),
            "n_assets": mat.shape[0],
            "h2_n_features": int(h2.shape[0]),
            "h2_max_persistence": float((h2[:, 1] - h2[:, 0]).max()) if h2.size else 0.0,
            "h2_total_persistence": float((h2[:, 1] - h2[:, 0]).sum()) if h2.size else 0.0,
            "seconds": elapsed,
        })

    results_df = pd.DataFrame(rows)

    comparison = {"n_crash_windows": int((results_df["near_crash"]).sum()) if len(results_df) else 0,
                 "n_calm_windows": int((~results_df["near_crash"]).sum()) if len(results_df) else 0}
    if comparison["n_crash_windows"] >= 3 and comparison["n_calm_windows"] >= 3:
        crash_vals = results_df.loc[results_df["near_crash"], "h2_total_persistence"]
        calm_vals = results_df.loc[~results_df["near_crash"], "h2_total_persistence"]
        u_stat, p_val = mannwhitneyu(crash_vals, calm_vals, alternative="two-sided")
        comparison.update({
            "median_near_crash": float(crash_vals.median()),
            "median_calm": float(calm_vals.median()),
            "u_statistic": float(u_stat), "p_value": float(p_val),
            "significant_05": bool(p_val < 0.05),
            "note": "",
        })
    else:
        comparison.update({
            "median_near_crash": np.nan, "median_calm": np.nan,
            "u_statistic": np.nan, "p_value": np.nan, "significant_05": None,
            "note": "fewer than 3 windows in one or both groups -- "
                   "comparison undefined (increase max_windows or check "
                   "whether crash_labels/distance_matrices_by_date actually "
                   "span a calm period)",
        })

    timing = {
        "n_windows": len(timings),
        "mean_seconds": float(np.mean(timings)) if timings else np.nan,
        "max_seconds": float(np.max(timings)) if timings else np.nan,
        "thresh": thresh,
    }
    return results_df, timing, comparison


# ---------------------------------------------------------------------------
# Week 8 -- crash-specific diagram evolution
# ---------------------------------------------------------------------------

def crash_diagram_evolution(distance_matrices_by_date, reference_crashes,
                            offsets_days=(30, 20, 10, 0)):
    """
    For each reference crash, extract H1 diagram summaries at T-offset days.

    reference_crashes : list of (name, start, end); onset = start.
    Returns a DataFrame with one row per (crash, offset) and columns
    describing the H1 diagram at that lead time (n features, max/total
    persistence). Shows the diagram "filling up" as a crash approaches.
    """
    by_date = [(pd.Timestamp(d), m) for d, m in distance_matrices_by_date]
    by_date.sort(key=lambda x: x[0])
    all_dates = np.array([d for d, _ in by_date])

    rows = []
    for name, start, _end in reference_crashes:
        onset = pd.Timestamp(start)
        for off in offsets_days:
            target = onset - pd.tseries.offsets.BDay(off)
            # nearest available window on/before target
            eligible = [i for i, d in enumerate(all_dates) if d <= target]
            if not eligible:
                rows.append({"crisis": name, "offset_days": off, "window_date": None,
                             "h1_n_features": np.nan, "h1_max_persistence": np.nan,
                             "h1_total_persistence": np.nan})
                continue
            idx = eligible[-1]
            date, mat = by_date[idx]
            res = compute_persistence(mat, maxdim=1)
            h1 = res["dgms"][1]
            life = (h1[:, 1] - h1[:, 0]) if h1.size else np.array([])
            rows.append({
                "crisis": name, "offset_days": off,
                "window_date": date.date().isoformat(),
                "h1_n_features": int(h1.shape[0]),
                "h1_max_persistence": float(life.max()) if life.size else 0.0,
                "h1_total_persistence": float(life.sum()) if life.size else 0.0,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Week 8 -- Gidea & Katz (2018) L2-norm replication
# ---------------------------------------------------------------------------

def gidea_katz_l2_replication(betti_array, dates, crash_labels,
                              dim=1, epsilon_grid=EPSILON_GRID):
    """
    Reproduce the Gidea & Katz (2018) crash indicator: the L2 norm of the H1
    Betti curve, as a single scalar per window. Score its crash AUROC so the
    paper can show the full pipeline (curves + images + Wasserstein + XGBoost)
    improves on this prior-art scalar.

    Returns dict: gk_auroc, n_windows, n_crash, plus the per-window scalar
    Series (gk_scalar) for downstream plotting / DeLong comparison against the
    full model.
    """
    from sklearn.metrics import roc_auc_score

    dates = pd.to_datetime([str(d) for d in dates])
    if isinstance(crash_labels, pd.DataFrame):
        labels = crash_labels["crash_label"]
    else:
        labels = pd.Series(crash_labels)
    labels.index = pd.to_datetime(labels.index)

    gk = np.array([betti_curve_l2_norm(betti_array[i, :, dim])
                   for i in range(betti_array.shape[0])])
    gk_series = pd.Series(gk, index=dates, name="gidea_katz_l2")

    aligned = labels.reindex(dates, method="nearest", tolerance=pd.Timedelta("5D"))
    valid = ~aligned.isna()
    y = aligned[valid].astype(int).values
    x = gk[valid.values]

    if len(np.unique(y)) < 2:
        auroc = np.nan
    else:
        raw = roc_auc_score(y, x)
        auroc = max(raw, 1 - raw)

    return {
        "gk_auroc": auroc,
        "n_windows": int(valid.sum()),
        "n_crash": int(y.sum()) if len(y) else 0,
        "gk_scalar": gk_series,
    }
