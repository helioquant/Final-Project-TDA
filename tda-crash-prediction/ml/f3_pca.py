"""
PCA-reduced F3 -- the original plan's approach, and a direct
empirical test of the concatenation-overfitting finding.

Why this exists
---------------
The confirmed ablation result (f3_ablation_auroc.csv on a real run) is that
the naive 212-feature F3 (210 F1 topology columns + 2-4 F2 standard
indicators, raw concatenation) UNDERPERFORMS F1 alone (0.581 vs 0.632), and
that dropping a single F2 feature (yield_curve_slope) improves it to 0.646.
The original plan specified PCA-reducing the topology block before combining
("reduce 400->50 before concatenating into F3") and the build skipped that
step. This module implements it so the question "does dimensionality
reduction fix the concatenation problem?" gets an empirical answer instead of
an assumption -- consistent with how everything else in this project is
decided (compare, don't presume).

Crucially, PCA is fit PER FOLD on the TRAINING portion of F1 only, then used
to transform both that fold's train and test rows. A naive alternative --
PCA-transforming the whole date range once up front, then running the
standard CV on the result -- would leak future information: the principal
component AXES themselves would be computed from correlation structure that
includes every test fold, including ones "in the future" relative to early
training blocks. That is exactly the class of leakage the purge gap and
expanding-window design exist to prevent, so it is not introduced here.

This is deliberately a SEPARATE evaluator (reusing ExpandingWindowSplit,
check_no_leakage, and _fit_one from the standard path) rather than a change
to ml.models.cross_validated_auroc, which is depended on by leave-one-crisis-
out, DeLong, ablation, cross-asset, and sector-leadership code -- touching it
to add an optional per-fold preprocessing hook would put all of those at risk
for a change only this analysis needs. The result dict has the SAME keys as
cross_validated_auroc so the two slot into one comparison table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score

from ml.cross_validation import ExpandingWindowSplit, check_no_leakage
from ml.ml_config import (
    INITIAL_TRAIN_FRACTION, N_CV_FOLDS, PURGE_GAP, XGB_BASE_PARAMS,
)
from ml.models import _fit_one


def cross_validated_auroc_pca_f3(f1_features, f2_features, y, n_components=50,
                                 params=None, splitter=None, random_state=0):
    """
    Expanding-window CV AUROC for a PCA-reduced F3, with PCA fit per fold.

    Parameters
    ----------
    f1_features, f2_features : pd.DataFrame, date-indexed, already aligned to
        each other and to y (e.g. the aligned["F1"] / aligned["F2"] frames
        from build_f1_f2_f3).
    y : pd.Series of 0/1 labels on the same index.
    n_components : PCA components to keep from the F1 block. Clamped per
        fold to min(n_components, n_train_rows - 1, n_f1_features) so it can
        never exceed what PCA can actually fit on that fold's training data.
    params, splitter : same semantics as ml.models.cross_validated_auroc;
        defaults to the project-standard 5-fold split with purge gap, so
        fold boundaries are IDENTICAL to the raw-concat F3 evaluation and the
        two are directly comparable fold by fold.

    Returns
    -------
    dict with the same keys as cross_validated_auroc (fold_auroc, mean_auroc,
    std_auroc, mean_pr_auc, std_pr_auc, fold_detail, n_scored_folds,
    n_total_folds, single_class_folds) plus:
        n_components_requested, n_components_used (list, per fold -- may be
        below the request on small folds), explained_variance_ratio (list,
        per fold -- how much of F1's variance the kept components retain).
    """
    if params is None:
        params = XGB_BASE_PARAMS
    if splitter is None:
        splitter = ExpandingWindowSplit(
            n_splits=N_CV_FOLDS,
            initial_train_fraction=INITIAL_TRAIN_FRACTION,
            purge_gap=PURGE_GAP,
        )

    f1_values = f1_features.values
    f2_values = f2_features.values
    y_values = np.asarray(y).astype(int)

    fold_auroc, fold_detail = [], []
    n_used_per_fold, evr_per_fold = [], []

    for fold, (train_idx, test_idx) in enumerate(splitter.split(len(y_values))):
        check_no_leakage(train_idx, test_idx)

        f1_train, f1_test = f1_values[train_idx], f1_values[test_idx]
        f2_train, f2_test = f2_values[train_idx], f2_values[test_idx]
        y_train, y_test = y_values[train_idx], y_values[test_idx]

        # Fit PCA on this fold's TRAINING F1 only -- never on test rows.
        n_use = int(min(n_components, max(1, len(train_idx) - 1), f1_train.shape[1]))
        pca = PCA(n_components=n_use, random_state=random_state)
        f1_train_pca = pca.fit_transform(f1_train)
        f1_test_pca = pca.transform(f1_test)
        n_used_per_fold.append(n_use)
        evr_per_fold.append(float(pca.explained_variance_ratio_.sum()))

        X_train = np.hstack([f1_train_pca, f2_train])
        X_test = np.hstack([f1_test_pca, f2_test])

        _model, proba = _fit_one(X_train, y_train, X_test, params)

        if len(np.unique(y_test)) < 2:
            auroc, pr_auc = np.nan, np.nan
        else:
            auroc = roc_auc_score(y_test, proba)
            pr_auc = average_precision_score(y_test, proba)

        fold_auroc.append(auroc)
        fold_detail.append({
            "fold": fold,
            "train_size": int(len(train_idx)),
            "test_size": int(len(test_idx)),
            "test_positives": int(y_test.sum()),
            "auroc": auroc,
            "pr_auc": pr_auc,
            "n_components_used": n_use,
            "explained_variance_ratio": evr_per_fold[-1],
        })

    valid = [a for a in fold_auroc if not np.isnan(a)]
    valid_pr = [d["pr_auc"] for d in fold_detail if not np.isnan(d["pr_auc"])]
    n_scored, n_total = len(valid), len(fold_auroc)
    return {
        "fold_auroc": fold_auroc,
        "mean_auroc": float(np.mean(valid)) if valid else np.nan,
        "std_auroc": float(np.std(valid)) if valid else np.nan,
        "mean_pr_auc": float(np.mean(valid_pr)) if valid_pr else np.nan,
        "std_pr_auc": float(np.std(valid_pr)) if valid_pr else np.nan,
        "fold_detail": fold_detail,
        "n_scored_folds": n_scored,
        "n_total_folds": n_total,
        "single_class_folds": n_total - n_scored,
        "n_components_requested": int(n_components),
        "n_components_used": n_used_per_fold,
        "explained_variance_ratio": evr_per_fold,
    }


def compare_f3_architectures(aligned, y, n_components_grid=(10, 25, 50),
                             params=None, splitter=None):
    """
    Compare raw-concatenation F3 against PCA-reduced F3 at several sizes,
    plus F1 alone and F2 alone as the reference points, all on IDENTICAL
    fold boundaries.

    The point: the raw concatenation was confirmed to underperform F1 alone.
    This table answers, empirically, whether PCA-reduction closes that gap --
    and if F1-only STILL wins, that's a real finding too (it would point at
    the combination mechanism rather than dimensionality per se).

    Parameters
    ----------
    aligned : dict with "F1", "F2", "F3" DataFrames (from build_f1_f2_f3).
    y : aligned labels.

    Returns
    -------
    pd.DataFrame sorted by mean_auroc descending: architecture, n_features,
    mean_auroc, std_auroc, mean_pr_auc, n_scored_folds, mean_explained_variance
    (NaN for non-PCA rows).
    """
    from ml.models import cross_validated_auroc

    rows = []

    n_f1 = aligned["F1"].shape[1]
    n_f2 = aligned["F2"].shape[1]
    for name, key in (("F1_only (topology, raw)", "F1"),
                      ("F2_only (standard, raw)", "F2"),
                      (f"F3_raw_concat ({n_f1}+{n_f2}, no reduction)", "F3")):
        cv = cross_validated_auroc(aligned[key], y, params=params, splitter=splitter)
        rows.append({
            "architecture": name, "n_features": int(aligned[key].shape[1]),
            "mean_auroc": cv["mean_auroc"], "std_auroc": cv["std_auroc"],
            "mean_pr_auc": cv["mean_pr_auc"], "n_scored_folds": cv["n_scored_folds"],
            "mean_explained_variance": np.nan,
        })

    for k in n_components_grid:
        if k >= n_f1:
            continue  # no reduction would happen; skip a redundant row
        cv = cross_validated_auroc_pca_f3(aligned["F1"], aligned["F2"], y,
                                          n_components=k, params=params, splitter=splitter)
        rows.append({
            "architecture": f"F3_pca{k} (PCA-{k} topology + F2, per-fold fit)",
            "n_features": int(k + aligned["F2"].shape[1]),
            "mean_auroc": cv["mean_auroc"], "std_auroc": cv["std_auroc"],
            "mean_pr_auc": cv["mean_pr_auc"], "n_scored_folds": cv["n_scored_folds"],
            "mean_explained_variance": float(np.mean(cv["explained_variance_ratio"]))
                                      if cv["explained_variance_ratio"] else np.nan,
        })

    table = pd.DataFrame(rows)
    return table.sort_values("mean_auroc", ascending=False, na_position="last").reset_index(drop=True)
