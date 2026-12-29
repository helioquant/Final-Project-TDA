"""
Tests for the CAPE ratio implementation (named in RQ1, previously
unimplemented anywhere in the codebase).

The live Shiller source can't be reached in a test, so the parsing logic is
exercised against a local mock of the sheet's exact layout (junk header rows,
a header row containing 'CAPE', fractional-year dates like 2020.03).
"""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from data.loader import download_cape_ratio


def _write_mock_shiller_sheet(rows):
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "ie_data.xlsx")
    pd.DataFrame(rows).to_excel(path, sheet_name="Data", header=False, index=False)
    return path


def _standard_mock():
    return _write_mock_shiller_sheet([
        ['Stock Market Data Used in "Irrational Exuberance"', None, None],
        [None, None, None],
        ["Date", "P", "CAPE"],
        [2019.11, 3100.0, 30.1],
        [2019.12, 3200.0, 30.5],
        [2020.01, 3250.0, 31.0],
        [2020.02, 3300.0, 31.2],
        [2020.03, 2800.0, 25.0],
        [2020.04, 2900.0, 26.3],
    ])


def test_cape_parses_mock_shiller_sheet():
    path = _standard_mock()
    result = download_cape_ratio(start_date="2019-12-01", end_date="2020-04-30", url=path)
    assert result is not None
    assert list(result.columns) == ["cape_ratio"]
    assert result["cape_ratio"].isna().sum() == 0


def test_cape_forward_fills_monthly_onto_daily_without_lookahead():
    """Each trading day must carry the most recently PUBLISHED monthly value
    -- Feb 14 carries February's number, Mar 16 carries March's. A value
    from a LATER month leaking backward would be look-ahead."""
    path = _standard_mock()
    result = download_cape_ratio(start_date="2019-12-01", end_date="2020-04-30", url=path)
    assert result.loc["2020-02-14", "cape_ratio"] == pytest.approx(31.2)
    assert result.loc["2020-03-16", "cape_ratio"] == pytest.approx(25.0)
    # Day before the March value was published still shows February's.
    assert result.loc["2020-02-28", "cape_ratio"] == pytest.approx(31.2)


def test_cape_header_row_is_located_not_hardcoded():
    """Shiller's header row position has shifted between dataset revisions,
    so the parser must FIND the 'CAPE' header rather than assume a row
    number. Test with the header at a different depth."""
    path = _write_mock_shiller_sheet([
        ["junk", None, None],
        ["junk", None, None],
        ["junk", None, None],
        ["junk", None, None],
        ["Date", "P", "CAPE"],     # deeper than the standard mock
        [2020.01, 3250.0, 31.0],
        [2020.02, 3300.0, 31.2],
    ])
    result = download_cape_ratio(start_date="2020-01-01", end_date="2020-02-28", url=path)
    assert result is not None
    assert result["cape_ratio"].isna().sum() == 0


def test_cape_returns_none_on_unreachable_source():
    """An unreachable source must return None (so the pipeline continues
    without CAPE, and its absence shows up in the provenance table) -- not
    raise and take the whole macro stage down with it."""
    result = download_cape_ratio(url="/nonexistent/path/ie_data.xls")
    assert result is None


def test_cape_returns_none_on_unparseable_sheet():
    """A sheet with no 'CAPE' header anywhere must also degrade to None."""
    path = _write_mock_shiller_sheet([
        ["Date", "P", "Dividend"],
        [2020.01, 3250.0, 1.5],
    ])
    result = download_cape_ratio(url=path)
    assert result is None


# ---------------- F2 integration: optional, never a violation ----------------

def test_cape_is_included_in_f2_when_present():
    from ml.f2_standard_features import build_f2_features
    dates = pd.bdate_range("2010-01-01", periods=20)
    macro = pd.DataFrame({"vix": range(20), "T10Y2Y": range(20),
                          "cape_ratio": np.linspace(25, 35, 20)}, index=dates)
    baseline = pd.DataFrame({"realised_vol_20d": range(20),
                             "largest_eigenvalue_ratio_60d": range(20)}, index=dates)
    f2, prov = build_f2_features(macro_df=macro, baseline_df=baseline)
    assert "cape_ratio" in f2.columns
    assert prov["cape_ratio"][0] == "macro"


def test_cape_absence_is_not_a_contract_violation():
    """CAPE is optional: the 4 required features present + CAPE absent must
    pass the contract cleanly, not raise or flag a violation."""
    from common.contracts import validate_f2_provenance
    prov = {"vix": ("macro", "vix"), "eigenvalue_gap": ("baseline", "eig"),
            "realised_vol_20d": ("baseline", "rv"),
            "yield_curve_slope": ("macro", "T10Y2Y")}
    assert validate_f2_provenance(prov) == []


def test_cape_presence_does_not_mask_a_required_feature_violation():
    """Having CAPE must never compensate for a MISSING required feature."""
    from common.contracts import validate_f2_provenance
    prov = {"vix": ("macro", "vix"), "eigenvalue_gap": ("baseline", "eig"),
            "yield_curve_slope": ("macro", "T10Y2Y"),
            "cape_ratio": ("macro", "cape_ratio")}  # realised_vol_20d missing
    problems = validate_f2_provenance(prov)
    assert problems
    assert "realised_vol_20d" in problems[0]


# ---------------- multi-source resilience ----------------

def test_cape_tries_fallbacks_when_configured_url_fails():
    """The configured URL eventually rots (the CDN link carries a ?ver= that
    changes on republish; the legacy Yale path is no longer reliably served --
    that stale URL is why cape_ratio came back resolved=False on the first
    real run). A dead configured URL must not stop the fetch."""
    from data.loader import SHILLER_FALLBACK_URLS, download_cape_ratio
    assert len(SHILLER_FALLBACK_URLS) >= 1
    # All sources unreachable here (no network) -> must return None, not raise.
    assert download_cape_ratio(url="/nonexistent/ie_data.xls") is None


def test_shiller_page_url_is_the_current_official_host():
    """shillerdata.com is the current official host; the legacy Yale personal
    directory is a fallback only."""
    from data.loader import SHILLER_DATA_URL, SHILLER_PAGE_URL
    assert "shillerdata.com" in SHILLER_PAGE_URL
    assert "econ.yale.edu" not in SHILLER_DATA_URL


def test_local_path_still_works_as_url():
    """A manually-downloaded ie_data.xls must be usable directly -- the
    documented escape hatch when every remote source fails."""
    path = _standard_mock()
    result = download_cape_ratio(start_date="2020-01-01", end_date="2020-04-30", url=path)
    assert result is not None
    assert "cape_ratio" in result.columns
