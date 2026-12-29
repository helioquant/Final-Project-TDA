"""
Regression test: the "CALM" window must not come from inside a reference
crash span.

Real bug: on the first full real run the figure labelled 2000-09-24 as CALM --
a date squarely inside the dot-com reference window (2000-03-01 to
2002-10-09). The calm pool only excluded windows near crash LABELS (forward
20-day drawdown < -10%), and the 2000-2002 decline was slow enough that long
stretches inside it never crossed that threshold, so they stayed unlabelled
and eligible. Correlation in autumn 2000 was genuinely low, so such a window
won the "lowest mean rho" contest.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import config
from ml.ml_config import REFERENCE_CRASHES
from tda.shape_figures import _load_window, _mean_rho, pick_calm_and_crash_windows


def _build_windows(tmp_path, monkeypatch, trap_rho=0.05):
    """Grid spanning the real sample, with a LOW-correlation stretch planted
    inside the dot-com window (the trap) and a high-correlation COVID stretch.
    Only COVID is labelled, mirroring the slow dot-com decline."""
    dist_dir = tmp_path / "distances"
    dist_dir.mkdir(parents=True, exist_ok=True)
    labels_file = tmp_path / "crash_labels.csv"
    monkeypatch.setattr(config, "DISTANCE_DIR", dist_dir)
    monkeypatch.setattr(config, "CRASH_LABELS_FILE", labels_file)

    rng = np.random.default_rng(0)
    dates = pd.bdate_range("1998-01-27", "2026-09-10", freq="5B")
    n = 12
    for i, d in enumerate(dates):
        if pd.Timestamp("2020-02-15") <= d <= pd.Timestamp("2020-04-15"):
            r = 0.95
        elif pd.Timestamp("2000-08-01") <= d <= pd.Timestamp("2000-11-01"):
            r = trap_rho                      # inside dot-com, but calm-looking
        else:
            r = 0.25 + rng.normal(0, 0.03)
        C = np.full((n, n), np.clip(r, -0.9, 0.99))
        np.fill_diagonal(C, 1.0)
        D = np.sqrt(np.clip(2 * (1 - C), 0, None))
        np.fill_diagonal(D, 0)
        np.savez(dist_dir / f"distance_{i:04d}_{d.date()}.npz",
                 matrix=D, tickers=np.array([f"T{j}" for j in range(n)]),
                 date=str(d.date()))

    daily = pd.bdate_range("1998-01-27", "2026-09-10")
    lab = pd.Series(0, index=daily)
    lab.loc["2020-02-15":"2020-04-15"] = 1
    pd.DataFrame({"crash_label": lab}).to_csv(labels_file)
    return dates


def test_calm_window_is_not_inside_a_reference_crash(tmp_path, monkeypatch):
    _build_windows(tmp_path, monkeypatch)
    calm_file, _crash_file = pick_calm_and_crash_windows()
    _m, _t, calm_date = _load_window(calm_file)
    calm_date = pd.Timestamp(calm_date)

    offenders = [name for name, start, end in REFERENCE_CRASHES
                 if pd.Timestamp(start) <= calm_date <= pd.Timestamp(end)]
    assert not offenders, (
        f"calm window {calm_date.date()} falls inside reference crash "
        f"{offenders} -- a mid-bear-market window must never be drawn as CALM")


def test_crash_window_is_the_high_correlation_regime(tmp_path, monkeypatch):
    _build_windows(tmp_path, monkeypatch)
    _calm_file, crash_file = pick_calm_and_crash_windows()
    m, _t, _d = _load_window(crash_file)
    assert _mean_rho(m) > 0.8


def test_calm_really_is_lower_correlation_than_crash(tmp_path, monkeypatch):
    _build_windows(tmp_path, monkeypatch)
    calm_file, crash_file = pick_calm_and_crash_windows()
    m_calm, _, _ = _load_window(calm_file)
    m_crash, _, _ = _load_window(crash_file)
    assert _mean_rho(m_calm) < _mean_rho(m_crash) - 0.3
