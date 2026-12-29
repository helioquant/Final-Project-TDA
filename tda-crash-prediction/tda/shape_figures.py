"""
Shape-configuration figures (Kunal Jha) — the visuals that show the
market's actual GEOMETRY, not just summary statistics of it.

A TDA report must let the reader SEE the shapes the persistence machinery
quantifies. Four figures, each contrasting a calm window with a crash window:

  1. filtration_evolution.png
     The iconic TDA figure: the same asset set drawn as a network at four
     increasing filtration scales ε (edge drawn iff Mantegna distance < ε).
     Calm markets connect gradually with sector cliques and transient loops;
     crash markets snap into a single dense cluster almost at once — the
     visual counterpart of the loop-suppression finding.

  2. mds_point_clouds.png
     Assets embedded in 2D by metric MDS on the Mantegna distances — the
     literal point configuration the Vietoris–Rips complex is built on.
     Crash = the cloud collapses toward a point (all distances shrink).

  3. correlation_heatmaps_calm_vs_crash.png
     The underlying correlation structure (hierarchically ordered): blocky
     sector structure in calm vs a uniform high-correlation slab in crash.

  4. distance_distribution_shift.png
     Distribution of pairwise distances, calm vs crash, with the √2 (ρ=0)
     reference — the whole geometry sliding left is the crash signature.

All figures need only numpy / pandas / matplotlib / networkx / sklearn (no
ripser), so shape visualisation stays runnable even where the persistence
stack is unavailable.

Run:  python -m tda.shape_figures
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

import config

EPSILONS = (0.70, 0.95, 1.15, 1.35)


# ------------------------------------------------------------------ helpers

def _load_window(npz_path):
    d = np.load(npz_path, allow_pickle=True)
    return d["matrix"], [str(t) for t in d["tickers"]], str(d["date"])


def _mean_rho(matrix):
    """Mean pairwise correlation implied by a Mantegna distance matrix."""
    iu = np.triu_indices(matrix.shape[0], k=1)
    return float((1.0 - matrix[iu] ** 2 / 2.0).mean())


def pick_calm_and_crash_windows(crash_neighbourhood_bdays=30, calm_min_gap_bdays=60):
    """Choose one calm and one crash window from metadata + crash labels.

    Why not simply "the first crash-labelled window": the crash label is a
    FORWARD-LOOKING 20-day drawdown flag, so it fires ~20 trading days BEFORE
    the price fall -- which is also before the correlation surge that makes a
    window "crash-like" topologically. Confirmed on the demo data: the first
    labelled window (2008-08-08) had mean rho=0.196, identical to a calm
    window (0.201), while the actual surge (rho 0.76-0.95) began 2008-09-05
    with crash_label=0. Selecting by label position therefore produced two
    visually identical panels and defeated the figure's whole purpose.

    Instead, selection is by EXTREMAL mean correlation, restricted so the
    labels still define what counts as "near a crash":
      crash = the window with the HIGHEST mean rho among windows within
              +/- crash_neighbourhood_bdays of any crash-labelled day (this
              neighbourhood is wide enough to include the surge that follows
              the forward label);
      calm  = the window with the LOWEST mean rho among windows at least
              calm_min_gap_bdays away from every crash-labelled day.
    This mirrors tda/figures.py's Betti-curve epoch figure, which selects by
    extremal correlation and correctly separates regimes.
    """
    labels = pd.read_csv(config.CRASH_LABELS_FILE, index_col=0)
    labels.index = pd.to_datetime(labels.index)
    crash_days = labels.index[labels["crash_label"].astype(int) == 1]

    files = sorted(Path(config.DISTANCE_DIR).glob("distance_*.npz"))
    dates = pd.to_datetime([f.stem.split("_")[-1] for f in files])
    rhos = np.array([_mean_rho(np.load(f, allow_pickle=True)["matrix"]) for f in files])

    if len(crash_days) == 0:
        # No crash labels at all: fall back to pure extremal correlation.
        return files[int(np.argmin(rhos))], files[int(np.argmax(rhos))]

    near = np.array([
        ((crash_days >= d - pd.tseries.offsets.BDay(crash_neighbourhood_bdays)) &
         (crash_days <= d + pd.tseries.offsets.BDay(crash_neighbourhood_bdays))).any()
        for d in dates
    ])
    # A window is eligible as "calm" only if it is BOTH far from any crash
    # LABEL and outside every REFERENCE CRASH SPAN.
    #
    # The label test alone is not enough. Crash labels flag days whose forward
    # 20-day drawdown is worse than -10%; the 2000-2002 dot-com decline was
    # slow and grinding, so long stretches inside it never crossed that
    # threshold and stayed unlabelled. Combined with genuinely low correlation
    # in autumn 2000, that let 2000-09-24 -- a date squarely inside the
    # dot-com bear market -- be selected and drawn as the "CALM" row. Labelling
    # a mid-bear-market window "calm" in a paper figure is indefensible
    # regardless of its correlation, so reference-crash spans are excluded
    # outright.
    from ml.ml_config import REFERENCE_CRASHES
    crash_spans = [(pd.Timestamp(s) - pd.tseries.offsets.BDay(calm_min_gap_bdays),
                    pd.Timestamp(e) + pd.tseries.offsets.BDay(calm_min_gap_bdays))
                   for _n, s, e in REFERENCE_CRASHES]

    far = np.array([
        (not ((crash_days >= d - pd.tseries.offsets.BDay(calm_min_gap_bdays)) &
              (crash_days <= d + pd.tseries.offsets.BDay(calm_min_gap_bdays))).any())
        and not any(lo <= d <= hi for lo, hi in crash_spans)
        for d in dates
    ])

    crash_pool = np.where(near)[0] if near.any() else np.arange(len(files))
    calm_pool = np.where(far)[0] if far.any() else np.where(~near)[0]
    if len(calm_pool) == 0:
        calm_pool = np.arange(len(files))

    crash_i = int(crash_pool[np.argmax(rhos[crash_pool])])
    calm_i = int(calm_pool[np.argmin(rhos[calm_pool])])
    if crash_i == calm_i and len(files) > 1:
        # Degenerate overlap (tiny datasets): take the next-best calm window.
        order = calm_pool[np.argsort(rhos[calm_pool])]
        calm_i = int(next(i for i in order if i != crash_i))
    return files[calm_i], files[crash_i]


def _mds_coords(dist, seed=42):
    from sklearn.manifold import MDS
    return MDS(n_components=2, dissimilarity="precomputed",
               random_state=seed, normalized_stress="auto").fit_transform(dist)


# ------------------------------------------------------------------ figures

def plot_filtration_evolution(calm, crash, out=None, epsilons=EPSILONS):
    """2×len(epsilons) grid: networks at increasing ε for calm (top) vs crash
    (bottom). Node layout fixed per row via MDS on that window's distances, so
    only EDGES change across a row — the filtration is the thing moving."""
    (m_calm, _, d_calm), (m_crash, _, d_crash) = calm, crash
    fig, axes = plt.subplots(2, len(epsilons), figsize=(4 * len(epsilons), 8))
    for row, (m, dstr, tag) in enumerate([(m_calm, d_calm, "CALM"),
                                          (m_crash, d_crash, "CRASH")]):
        pos_arr = _mds_coords(m)
        pos = {i: pos_arr[i] for i in range(len(pos_arr))}
        for col, eps in enumerate(epsilons):
            ax = axes[row][col]
            G = nx.Graph()
            G.add_nodes_from(range(m.shape[0]))
            iu, ju = np.triu_indices(m.shape[0], k=1)
            for i, j in zip(iu, ju):
                if m[i, j] < eps:
                    G.add_edge(int(i), int(j))
            nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.25, width=0.7,
                                   edge_color="#2c5f8a")
            nx.draw_networkx_nodes(G, pos, ax=ax, node_size=28,
                                   node_color="#d62728" if row else "#1f77b4")
            # Panel title carries ONLY what varies across the row (ε and the
            # resulting edge count). The window date is a ROW property -- it is
            # identical in all four panels by construction, because a
            # filtration holds the point cloud fixed and sweeps ε. Repeating
            # the date in every title made the figure read as if the same
            # window had been plotted four times by mistake.
            ax.set_title(f"ε = {eps:.2f}   |E| = {G.number_of_edges()}", fontsize=10)
            ax.axis("off")
            if col == 0:
                ax.text(-0.06, 0.5,
                        f"{tag}\n{dstr}\nmean ρ = {_mean_rho(m):.2f}",
                        transform=ax.transAxes, rotation=90,
                        va="center", ha="center", fontsize=9, fontweight="bold",
                        color="#d62728" if row else "#1f77b4")
    fig.suptitle("Vietoris–Rips filtration: ONE window per row, swept across ε "
                 "(implied ρ = 1 − ε²/2)\n"
                 "Each row is a single date at four scales — the point cloud is "
                 "fixed, only the ε threshold moves", fontsize=11)
    fig.tight_layout()
    out = out or (config.FIGURE_DIR / "filtration_evolution.png")
    fig.savefig(out, dpi=config.FIGURE_DPI); plt.close(fig)
    return out


def plot_mds_point_clouds(calm, crash, out=None):
    (m_calm, _, d_calm), (m_crash, _, d_crash) = calm, crash
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    for ax, m, dstr, c, tag in [(axes[0], m_calm, d_calm, "#1f77b4", "Calm"),
                                (axes[1], m_crash, d_crash, "#d62728", "Crash")]:
        xy = _mds_coords(m)
        ax.scatter(xy[:, 0], xy[:, 1], s=42, c=c, alpha=0.85,
                   edgecolors="k", linewidths=0.4)
        rms = float(np.sqrt((xy ** 2).sum(axis=1).mean()))
        ax.set_title(f"{tag} window {dstr}\nRMS radius = {rms:.2f}", fontsize=10)
        ax.set_aspect("equal")
    fig.suptitle("Asset point configurations (metric MDS on Mantegna distances) — "
                 "the crash cloud collapses inward", fontsize=12)
    fig.tight_layout()
    out = out or (config.FIGURE_DIR / "mds_point_clouds.png")
    fig.savefig(out, dpi=config.FIGURE_DPI); plt.close(fig)
    return out


def plot_correlation_heatmaps(calm, crash, out=None):
    from scipy.cluster.hierarchy import leaves_list, linkage
    (m_calm, _, d_calm), (m_crash, _, d_crash) = calm, crash
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    im = None
    for ax, m, dstr, tag in [(axes[0], m_calm, d_calm, "Calm"),
                             (axes[1], m_crash, d_crash, "Crash")]:
        corr = 1.0 - (m ** 2) / 2.0                      # invert Mantegna
        order = leaves_list(linkage(m[np.triu_indices_from(m, k=1)],
                                    method="average"))
        im = ax.imshow(corr[np.ix_(order, order)], vmin=-0.2, vmax=1.0,
                       cmap="RdBu_r")
        ax.set_title(f"{tag} {dstr}  (mean ρ = {corr[np.triu_indices_from(corr,1)].mean():.2f})",
                     fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes, shrink=0.85, label="pairwise correlation ρ")
    fig.suptitle("Correlation structure, hierarchically ordered — sector blocks "
                 "vs uniform crash slab", fontsize=12)
    out = out or (config.FIGURE_DIR / "correlation_heatmaps_calm_vs_crash.png")
    fig.savefig(out, dpi=config.FIGURE_DPI); plt.close(fig)
    return out


def plot_distance_distributions(calm, crash, out=None):
    (m_calm, _, d_calm), (m_crash, _, d_crash) = calm, crash
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for m, dstr, c, tag in [(m_calm, d_calm, "#1f77b4", "Calm"),
                            (m_crash, d_crash, "#d62728", "Crash")]:
        vals = m[np.triu_indices_from(m, k=1)]
        ax.hist(vals, bins=40, range=(0, 2), density=True, alpha=0.55,
                color=c, label=f"{tag} {dstr} (median {np.median(vals):.2f})")
    ax.axvline(np.sqrt(2), color="gray", ls=":", lw=1, label="ε = √2  (ρ = 0)")
    ax.set_xlabel("Mantegna distance D = √(2(1−ρ))")
    ax.set_ylabel("density")
    ax.set_title("Pairwise-distance geometry shifts left in a crash")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = out or (config.FIGURE_DIR / "distance_distribution_shift.png")
    fig.savefig(out, dpi=config.FIGURE_DPI); plt.close(fig)
    return out


def generate_all_shape_figures():
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    f_calm, f_crash = pick_calm_and_crash_windows()
    calm, crash = _load_window(f_calm), _load_window(f_crash)
    outs = [plot_filtration_evolution(calm, crash),
            plot_mds_point_clouds(calm, crash),
            plot_correlation_heatmaps(calm, crash),
            plot_distance_distributions(calm, crash)]
    for o in outs:
        print(f"  -> {o}")
    return outs


if __name__ == "__main__":
    generate_all_shape_figures()
