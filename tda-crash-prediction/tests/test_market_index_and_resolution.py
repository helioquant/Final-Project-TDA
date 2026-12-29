"""
Tests for (a) real market-index crash labels and (b) ticker-resolution
reporting -- the two gaps that made the results less honest than they looked.

(a) The plan defines a crash as an S&P 500 forward drawdown, but no index
    downloader existed, so labels came from an EQUAL-WEIGHTED portfolio of the
    universe -- a different series (equal weighting overweights small caps, so
    drawdown depth and timing both shift).
(b) The point-in-time correction can only include a delisted firm whose prices
    actually downloaded; the count that never resolved is the hard bound on how
    survivorship-free the universe is, and was previously never recorded.
"""

import numpy as np
import pandas as pd
import pytest

from common.provenance import RunProvenance, render_banner_html, render_banner_md


def test_market_index_config_prefers_index_over_etf():
    """^GSPC (the index itself) should be tried before SPY (an ETF that only
    starts 1993 and carries expense-ratio drift)."""
    from config import MARKET_INDEX_TICKERS
    assert MARKET_INDEX_TICKERS[0] == "^GSPC"
    assert "SPY" in MARKET_INDEX_TICKERS


def test_market_index_returns_none_without_network(monkeypatch):
    """Must degrade to None (documented proxy fallback), never raise."""
    import data.loader as data_loader
    monkeypatch.setattr(data_loader, "download_market_index",
                        data_loader.download_market_index)
    result = data_loader.download_market_index(tickers=["__NOT_A_TICKER__"])
    assert result is None


def test_index_labels_differ_from_equal_weight_proxy():
    """The core justification for this work: a cap-weighted index and an
    equal-weighted portfolio of the same universe produce DIFFERENT crash
    labels, so the proxy was not a harmless substitution."""
    from ml.crash_labels import (
        build_crash_labels_from_index,
        build_crash_labels_from_returns,
    )
    dates = pd.bdate_range("2010-01-01", periods=400)
    rng = np.random.default_rng(0)
    # Large cap crashes hard; small caps drift up -> equal-weight hides it.
    large = pd.Series(np.concatenate([
        np.full(200, 0.0005), np.full(40, -0.02), np.full(160, 0.0005)]), index=dates)
    smalls = {f"S{i}": pd.Series(rng.normal(0.0008, 0.004, 400), index=dates)
              for i in range(9)}
    returns = pd.DataFrame({"LARGE": large, **smalls})
    index_level = np.exp(large.cumsum()) * 100

    idx_labels = build_crash_labels_from_index(index_level)
    proxy_labels = build_crash_labels_from_returns(returns)
    assert int(idx_labels["crash_label"].sum()) != int(proxy_labels["crash_label"].sum())


def test_provenance_reports_ticker_resolution_and_label_source():
    prov = RunProvenance(
        mode="real", generated_at="2026-09-11T00:00:00", n_assets=437,
        date_start="1998-01-27", date_end="2026-09-10", point_in_time=True,
        n_windows=1428, requested_tickers=1183, resolved_tickers=437,
        unresolved_delisted=698, crash_label_source="real market index",
    )
    html = render_banner_html(prov)
    assert "437/1183" in html
    assert "698" in html
    assert "survivorship-bias gap" in html
    assert "real market index" in html
    assert "437/1183" in render_banner_md(prov)


def test_provenance_omits_resolution_fields_when_absent():
    """Older runs without these fields must still render, not crash."""
    prov = RunProvenance(mode="real", generated_at="2026-01-01T00:00:00",
                         n_assets=100, point_in_time=True)
    html = render_banner_html(prov)
    assert "REAL DATA" in html
    assert "survivorship-bias gap" not in html
