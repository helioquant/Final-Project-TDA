"""
Persistence-image hyperparameter sensitivity (Week 6 deliverable).

The plan specifies: "test sigma = 0.1, 0.2, 0.3 and grid sizes 10x10, 20x20.
Select best by downstream AUROC. Document sensitivity."

This matters for how RQ3's negative result may be stated. Persistence images
ranked third of four vectorisations, but that was measured at ONE
parameterisation (sigma and grid fixed at their defaults). Adams et al. (2017)
report that persistence-image performance is relatively insensitive to these
choices; if that holds here the negative result generalises, and if it does not
the RQ3 conclusion must be qualified. Either way the claim currently rests on
an untested assumption.

    python -m tda.persistence_image_tuning
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config


def tune_persistence_images(diagrams_by_date, crash_labels,
                            sigmas=(0.1, 0.2, 0.3),
                            grid_sizes=(10, 20),
                            dim=1):
    """
    Score persistence images across sigma and grid size on the crash label.

    Returns a DataFrame: sigma, grid_size, n_features, mean_auroc, std_auroc,
    n_scored_folds -- sorted by mean AUROC descending. The spread across rows
    IS the sensitivity result; a narrow spread means the RQ3 finding is robust
    to parameterisation.
    """
    from persim import PersistenceImager

    from ml.data_access import align_features_labels
    from ml.models import cross_validated_auroc

    dates = pd.to_datetime([str(d) for d, _ in diagrams_by_date])
    labels = (crash_labels[["crash_label"]] if isinstance(crash_labels, pd.DataFrame)
              else pd.DataFrame({"crash_label": crash_labels}))
    labels.index = pd.to_datetime(labels.index)

    rows = []
    for sigma in sigmas:
        for grid in grid_sizes:
            try:
                pixel = float(np.sqrt(2)) / grid
                imgr = PersistenceImager(pixel_size=pixel, kernel_params={"sigma": sigma})
                dgms = [d[dim] for _, d in diagrams_by_date]
                imgr.fit(dgms, skew=True)
                vecs = np.array([imgr.transform(d, skew=True).flatten() for d in dgms])
                X = pd.DataFrame(vecs, index=dates,
                                 columns=[f"pi_{i}" for i in range(vecs.shape[1])])
                Xa, y = align_features_labels(X, labels)
                if y.nunique() < 2:
                    raise ValueError("single-class after alignment")
                cv = cross_validated_auroc(Xa, y)
                rows.append({"sigma": sigma, "grid_size": f"{grid}x{grid}",
                             "n_features": int(Xa.shape[1]),
                             "mean_auroc": cv["mean_auroc"],
                             "std_auroc": cv["std_auroc"],
                             "n_scored_folds": cv["n_scored_folds"], "note": ""})
            except Exception as exc:
                rows.append({"sigma": sigma, "grid_size": f"{grid}x{grid}",
                             "n_features": np.nan, "mean_auroc": np.nan,
                             "std_auroc": np.nan, "n_scored_folds": 0,
                             "note": f"{type(exc).__name__}: {exc}"})

    table = pd.DataFrame(rows)
    if table["mean_auroc"].notna().any():
        table = table.sort_values("mean_auroc", ascending=False, na_position="last")
    return table.reset_index(drop=True)


def summarise(table):
    scored = table.dropna(subset=["mean_auroc"])
    if scored.empty:
        return "Persistence-image tuning: no configuration scored."
    spread = scored["mean_auroc"].max() - scored["mean_auroc"].min()
    best = scored.iloc[0]
    lines = [
        f"Persistence-image sensitivity: {len(scored)} configurations scored.",
        f"  Best: sigma={best['sigma']}, grid={best['grid_size']}, "
        f"AUROC={best['mean_auroc']:.3f}",
        f"  Spread across configurations: {spread:.3f}",
    ]
    lines.append(
        "  VERDICT: performance is INSENSITIVE to these hyperparameters -- the "
        "RQ3 result does not depend on the parameterisation chosen."
        if spread < 0.05 else
        "  VERDICT: performance is SENSITIVE to these hyperparameters -- the RQ3 "
        "result must be qualified by the parameterisation used.")
    return "\n".join(lines)


def main():
    import pickle
    from pathlib import Path

    if not Path(config.PERSISTENCE_DIAGRAM_FILE).exists():
        raise SystemExit(f"diagrams not found: {config.PERSISTENCE_DIAGRAM_FILE}\n"
                         f"Run the TDA stage first (python -m tda.run_core).")
    with open(config.PERSISTENCE_DIAGRAM_FILE, "rb") as fh:
        diagrams = pickle.load(fh)
    labels = pd.read_csv(config.CRASH_LABELS_FILE, index_col=0)
    labels.index = pd.to_datetime(labels.index)

    table = tune_persistence_images(diagrams, labels)
    print(table.to_string(index=False))
    out = Path(config.OUTPUT_DIR) / "tda_reports" / "persistence_image_tuning.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"\nSaved: {out}")
    print()
    print(summarise(table))


if __name__ == "__main__":
    main()
