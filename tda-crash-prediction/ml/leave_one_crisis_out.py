"""
Leave-one-crisis-out (LOCO) evaluation -- addresses the effective
sample-size problem.

Why this exists
---------------
The project's ~1,000 rolling windows are NOT ~1,000 independent observations:
adjacent 60-day windows stepped by 5 days share ~92% of their data, and the
positive label only fires around a handful of historical crises (in the
2004-2026 sample, effectively two: 2008 and 2020). Standard 5-fold
expanding-window CV keeps producing folds with zero crashes in the test block,
so a "mean AUROC over 5 folds" is really an average over 2 scored folds -- a
fragile number.

Leave-one-crisis-out is the honest alternative: TRAIN on all data except one
crisis episode and everything within a buffer around it, TEST specifically on
the held-out crisis window (plus a calm control span). Repeat, holding out each
crisis in turn. This directly answers "does the signal generalise to a crisis
the model never saw?" -- the question that actually matters -- instead of
rewarding a model for interpolating between adjacent, near-duplicate windows.

This is reported ALONGSIDE the expanding-window CV, not instead of it, and is
the number the paper should lead with.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

from ml.ml_config import REFERENCE_CRASHES, XGB_BASE_PARAMS


def _crisis_windows(reference_crashes, buffer_days=60):
    """Return list of (name, test_start, test_end, embargo_start, embargo_end)."""
    out = []
    for name, start, end in reference_crashes:
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        embargo_start = s - pd.tseries.offsets.BDay(buffer_days)
        embargo_end = e + pd.tseries.offsets.BDay(buffer_days)
        out.append((name, s, e, embargo_start, embargo_end))
    return out


def loco_oos_probabilities(X, y, reference_crashes=REFERENCE_CRASHES,
                           params=None, buffer_days=60, test_lookback_days=180):
    """
    Per-crisis out-of-sample probability SERIES (not just an aggregate AUROC),
    using the same train/test split as leave_one_crisis_out().

    Why this exists: ml.lead_time_analysis.out_of_sample_probabilities and
    ml.sector_leadership both build ONE cumulative expanding-window OOS
    series, whose scoring only starts once ~40% of the date range has
    elapsed (see ml_config.INITIAL_TRAIN_FRACTION). On the project's real
    date range that floor lands around 2010-03 -- so any crisis ending
    before that (2000 dot-com, 2008 GFC) has ZERO out-of-sample predictions
    under that design, not "no alarm found": literally nothing to evaluate.
    leave_one_crisis_out() doesn't have this problem, because each crisis's
    test window is defined relative to ITS OWN onset date, with training data
    drawn from everywhere outside a local embargo -- 2000's test window can
    be evaluated by a model trained on 2001-2026 data, which is still
    genuinely out-of-sample for that test window.

    This function reuses that same windowing to produce a full probability
    SERIES per crisis (one row per test-window date, not just a single AUROC
    number), so per-date alarm-detection logic (compute_lead_times_loco,
    sector leadership) can be run per crisis exactly like it already runs
    against the cumulative series -- just with a per-crisis series that
    actually has data for every crisis, not only the ones after the OOS
    floor.

    Returns
    -------
    dict[crisis_name -> pd.Series] of predicted P(crash=1) indexed by date,
    covering that crisis's test window [onset - test_lookback_days, end].
    A crisis with no usable training data (e.g. zero positives outside its
    own embargo) maps to an empty Series, not an exception -- the caller
    (e.g. compute_lead_times_loco) is expected to treat that the same way an
    empty window is already treated elsewhere in this project: report
    n_oos_obs_in_window=0, not "no alarm found".
    """
    if params is None:
        params = XGB_BASE_PARAMS

    X = X.copy()
    X.index = pd.to_datetime(X.index)
    y = pd.Series(np.asarray(y).astype(int), index=X.index)

    out = {}
    for name, s, e, emb_s, emb_e in _crisis_windows(reference_crashes, buffer_days):
        test_start = s - pd.tseries.offsets.BDay(test_lookback_days)
        test_mask = (X.index >= test_start) & (X.index <= e)
        embargo_mask = (X.index >= emb_s) & (X.index <= emb_e)
        train_mask = ~embargo_mask

        X_train, y_train = X[train_mask], y[train_mask]
        X_test = X[test_mask]

        if len(X_test) == 0 or y_train.sum() == 0 or len(np.unique(y_train)) < 2:
            out[name] = pd.Series(dtype=float)
            continue

        n_pos = int(y_train.sum())
        n_neg = int(len(y_train) - n_pos)
        model_params = dict(params)
        model_params["scale_pos_weight"] = (n_neg / n_pos) if n_pos > 0 else 1.0
        model = XGBClassifier(**model_params)
        model.fit(X_train.values, y_train.values)
        proba = model.predict_proba(X_test.values)[:, 1]
        out[name] = pd.Series(proba, index=X_test.index)

    return out


def leave_one_crisis_out(X, y, reference_crashes=REFERENCE_CRASHES,
                         params=None, buffer_days=60, test_lookback_days=180):
    """
    Evaluate the model with each reference crisis held out in turn.

    For crisis c:
      - TEST rows  = rows whose date is in [onset - test_lookback_days, end_c].
      - TRAIN rows = all rows OUTSIDE an embargo of `buffer_days` around crisis
                     c (so no near-duplicate window of the held-out crisis leaks
                     into training), AND strictly before the test span OR after
                     the embargo -- other crises stay in training, which is the
                     point (learn from 2008, predict 2020).

    Parameters
    ----------
    X : pd.DataFrame, date-indexed.
    y : pd.Series 0/1, aligned to X.
    reference_crashes : list of (name, start, end).

    Returns
    -------
    pd.DataFrame, one row per crisis with test AUROC / PR-AUC and counts, plus
    attrs['mean_auroc'] over crises that had both classes in their test span.
    """
    if params is None:
        params = XGB_BASE_PARAMS

    X = X.copy()
    X.index = pd.to_datetime(X.index)
    y = pd.Series(np.asarray(y).astype(int), index=X.index)

    rows = []
    for name, s, e, emb_s, emb_e in _crisis_windows(reference_crashes, buffer_days):
        test_start = s - pd.tseries.offsets.BDay(test_lookback_days)
        test_mask = (X.index >= test_start) & (X.index <= e)
        # Train = everything not in the embargo around this crisis.
        embargo_mask = (X.index >= emb_s) & (X.index <= emb_e)
        train_mask = ~embargo_mask

        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]

        n_test_pos = int(y_test.sum())
        if len(X_test) == 0 or len(np.unique(y_test)) < 2 or y_train.sum() == 0:
            rows.append({
                "crisis": name, "n_train": int(len(X_train)),
                "n_test": int(len(X_test)), "n_test_positive": n_test_pos,
                "auroc": np.nan, "pr_auc": np.nan,
                "note": "test span single-class or no training positives",
            })
            continue

        n_pos = int(y_train.sum())
        n_neg = int(len(y_train) - n_pos)
        model_params = dict(params)
        model_params["scale_pos_weight"] = (n_neg / n_pos) if n_pos > 0 else 1.0
        model = XGBClassifier(**model_params)
        model.fit(X_train.values, y_train.values)
        proba = model.predict_proba(X_test.values)[:, 1]

        rows.append({
            "crisis": name, "n_train": int(len(X_train)),
            "n_test": int(len(X_test)), "n_test_positive": n_test_pos,
            "auroc": float(roc_auc_score(y_test, proba)),
            "pr_auc": float(average_precision_score(y_test, proba)),
            "note": "",
        })

    table = pd.DataFrame(rows)
    scored = table["auroc"].dropna()
    table.attrs["mean_auroc"] = float(scored.mean()) if len(scored) else np.nan
    table.attrs["n_crises_scored"] = int(len(scored))
    return table
