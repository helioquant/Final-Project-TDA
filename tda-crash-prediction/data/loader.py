import numpy as np
import pandas as pd

from config import (
    END_DATE, FRED_SERIES, SP500_CHANGES_FILE, SP500_TICKERS_FILE, START_DATE,
)


def download_sp500_constituents(cache=True):
    """Fetch S&P 500 members and historical changes from Wikipedia, cached to CSV."""
    if cache and SP500_TICKERS_FILE.exists() and SP500_CHANGES_FILE.exists():
        current = pd.read_csv(SP500_TICKERS_FILE)
        changes = pd.read_csv(SP500_CHANGES_FILE)
        changes["date"] = pd.to_datetime(changes["date"])
        return current, changes

    import requests
    from io import StringIO

    resp = requests.get(
        "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        headers={"User-Agent": "Mozilla/5.0 (research project, academic use)"},
        timeout=30,
    )
    resp.raise_for_status()
    tables = pd.read_html(StringIO(resp.text), header=0)

    raw = tables[0]
    current = raw[["Symbol", "Security", "GICS Sector", "GICS Sub-Industry"]].copy()
    current.columns = ["ticker", "name", "gics_sector", "gics_sub_industry"]
    current["ticker"] = current["ticker"].str.replace(".", "-", regex=False).str.strip()

    raw_ch = tables[1].copy()
    raw_ch.columns = [c[1] if isinstance(c, tuple) else c for c in raw_ch.columns]
    raw_ch.columns = [str(c).strip() for c in raw_ch.columns]

    records = []
    for _, row in raw_ch.iterrows():
        try:
            date = pd.to_datetime(str(row.iloc[0]).strip())
        except Exception:
            continue
        for col_idx, action in [(1, "added"), (3, "removed")]:
            if col_idx < len(row):
                raw_ticker = str(row.iloc[col_idx]).strip().replace(".", "-")
                if raw_ticker and raw_ticker.lower() not in ("nan", "", "none"):
                    records.append({"date": date, "action": action, "ticker": raw_ticker})

    changes = (
        pd.DataFrame(records)
        if records
        else pd.DataFrame(columns=["date", "action", "ticker"])
    )

    if cache:
        SP500_TICKERS_FILE.parent.mkdir(parents=True, exist_ok=True)
        current.to_csv(SP500_TICKERS_FILE, index=False)
        changes.to_csv(SP500_CHANGES_FILE, index=False)

    return current, changes


def get_sp500_at_date(target_date, current_members, changes):
    """Reconstruct point-in-time S&P 500 membership by reversing post-date changes."""
    target_date = pd.Timestamp(target_date)
    members = set(current_members["ticker"].tolist())

    if changes is not None and not changes.empty:
        ch = changes.copy()
        ch["date"] = pd.to_datetime(ch["date"])
        future = ch[ch["date"] > target_date]
        for _, row in future.iterrows():
            t = str(row["ticker"]).strip()
            if row["action"] == "added":
                members.discard(t)
            elif row["action"] == "removed":
                members.add(t)

    return sorted(members)


def build_full_ticker_universe(current_members, membership_changes):
    """Union of current constituents AND every ticker ever added or removed.

    For a genuinely survivorship-bias-free download we must fetch prices for
    firms that were deleted from the index during the sample (Lehman, Bear
    Stearns, Wachovia, ...), not just today's members. Those tickers appear in
    the 'removed' rows of the changes table. This returns the full historical
    union so download_sp500_prices pulls all of them; the point-in-time
    membership logic in matrix_builder then decides which are active per window.
    """
    tickers = set()
    if isinstance(current_members, pd.DataFrame):
        tickers.update(current_members["ticker"].astype(str).tolist())
    elif current_members is not None:
        tickers.update(list(current_members))

    if membership_changes is not None and not membership_changes.empty:
        tickers.update(membership_changes["ticker"].astype(str).tolist())

    # Drop obvious non-tickers
    tickers = {t.strip() for t in tickers if t and t.strip().lower() not in ("nan", "none", "")}
    return sorted(tickers)


def download_sp500_prices(
    start_date=START_DATE,
    end_date=END_DATE,
    current_members=None,
    membership_changes=None,
    batch_size=100,
):
    """Download daily adjusted close prices via yfinance, batched to avoid rate limits.

    If membership_changes is provided, the download universe is the full
    historical union (current members + every ticker ever added/removed), so
    delisted firms are included -- a prerequisite for the survivorship-bias
    correction in matrix_builder.build_ewma_rolling_matrices. Some delisted
    tickers will no longer resolve on Yahoo Finance; those simply come back
    empty and are dropped, which is logged rather than silently ignored.
    """
    import yfinance as yf

    if membership_changes is not None:
        tickers = build_full_ticker_universe(current_members, membership_changes)
    elif current_members is None:
        current_df, _ = download_sp500_constituents()
        tickers = current_df["ticker"].tolist()
    elif isinstance(current_members, pd.DataFrame):
        tickers = current_members["ticker"].tolist()
    else:
        tickers = list(current_members)

    all_frames = []
    n_batches = (len(tickers) - 1) // batch_size + 1

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i: i + batch_size]
        print(f"  Batch {i // batch_size + 1}/{n_batches} ({len(batch)} tickers)...")
        try:
            raw = yf.download(
                tickers=batch,
                start=start_date,
                end=end_date,
                auto_adjust=True,
                progress=False,
                group_by="column",
                threads=True,
            )
            if raw.empty:
                continue
            closes = (
                raw["Close"].copy()
                if isinstance(raw.columns, pd.MultiIndex)
                else raw[["Close"]].rename(columns={"Close": batch[0]})
            )
            all_frames.append(closes)
        except Exception as exc:
            print(f"  Batch failed: {exc} — skipping.")

    if not all_frames:
        raise ValueError("No price data was downloaded.")

    prices = pd.concat(all_frames, axis=1)
    prices = prices.loc[:, ~prices.columns.duplicated()]
    prices = prices.dropna(axis=1, how="all").sort_index()

    # Record which requested tickers never resolved. This count is the HARD
    # BOUND on how survivorship-free the universe actually is: the point-in-time
    # correction can only include a delisted firm if its prices downloaded, and
    # Yahoo's coverage of long-dead tickers is incomplete. Reporting it (rather
    # than silently shrinking the universe) is what lets the Data section state
    # the limitation honestly instead of implying full historical coverage.
    resolved = set(prices.columns)
    unresolved = sorted(set(tickers) - resolved)
    current_set = set()
    if isinstance(current_members, pd.DataFrame):
        current_set = set(current_members["ticker"].astype(str))
    elif current_members is not None:
        current_set = set(current_members)
    # A delisted name is one that was requested via the changes table but is
    # not in today's index -- exactly the firms survivorship bias would drop.
    unresolved_delisted = [t for t in unresolved if t not in current_set]

    prices.attrs["requested_tickers"] = len(tickers)
    prices.attrs["resolved_tickers"] = len(resolved)
    prices.attrs["unresolved_tickers"] = unresolved
    prices.attrs["unresolved_delisted_tickers"] = unresolved_delisted

    print(f"  Ticker resolution: {len(resolved)}/{len(tickers)} resolved; "
          f"{len(unresolved)} unresolved ({len(unresolved_delisted)} of them "
          f"delisted/historical -- these are the survivorship-bias gap).")
    return prices


def download_fred_macro(start_date=START_DATE, end_date=END_DATE):
    """Download macro series from FRED. Raises RuntimeError if unreachable."""
    try:
        import pandas_datareader.data as web
    except ImportError:
        raise RuntimeError("pandas_datareader is not installed. Run: pip install pandas-datareader")

    end = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
    df = web.DataReader(list(FRED_SERIES.keys()), "fred", start_date, end)
    df.columns = list(FRED_SERIES.values())
    df = df.dropna(how="all").sort_index()
    print(f"  [FRED] {df.shape[1]} series, {len(df)} rows.")
    return df


# Shiller CAPE source. shillerdata.com is the CURRENT official host: Shiller is
# Professor Emeritus and the legacy personal Yale directory
# (econ.yale.edu/~shiller/data/ie_data.xls) is no longer reliably served -- that
# stale URL is why cape_ratio came back resolved=False on the first real run.
# The live file sits behind a GoDaddy CDN blob URL whose ?ver= query string
# changes whenever Shiller republishes, so we (a) try the known blob URL, (b)
# fall back to SCRAPING the current link off shillerdata.com, and (c) finally
# try the legacy Yale paths. Any local .xls/.xlsx path also works via the
# `url` argument, which is how a manually-downloaded copy is wired in.
SHILLER_PAGE_URL = "https://shillerdata.com/"
SHILLER_DATA_URL = (
    "https://img1.wsimg.com/blobby/go/e5e77e0b-59d1-44d9-ab25-4763ac982e53/"
    "downloads/70fec4f5-727f-4e53-b5f1-179af109c5fa/ie_data.xls"
)
SHILLER_FALLBACK_URLS = (
    "http://www.econ.yale.edu/~shiller/data/ie_data.xls",
    "http://irrationalexuberance.com/shiller_downloads/ie_data.xls",
)


def _discover_shiller_url(page_url=SHILLER_PAGE_URL, timeout=30):
    """Scrape the current ie_data.xls download link off shillerdata.com.

    The CDN link carries a ?ver=<timestamp> that changes on every republish,
    so a hardcoded URL eventually 404s. Scraping the page keeps this working
    across updates. Returns a URL string, or None if the page is unreachable
    or its markup changed.
    """
    try:
        import re as _re
        import urllib.request
        req = urllib.request.Request(page_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        # Prefer a link whose path ends in ie_data.xls (ignoring any query string).
        matches = _re.findall(r'href="([^"]*ie_data\.xls[^"]*)"', html, flags=_re.I)
        return matches[0] if matches else None
    except Exception as exc:
        print(f"  [CAPE] could not scrape {page_url} ({type(exc).__name__}: {exc}).")
        return None


# ---------------------------------------------------------------------------
# Price-provider seam
# ---------------------------------------------------------------------------
# download_etf_prices is the single place a second market-data provider would
# slot in. yfinance is the right default for THIS project: the sample starts
# 1998 and needs ~1,200 tickers including long-delisted names, and free-tier
# alternatives (Finnhub, Alpha Vantage, Tiingo) generally cap free daily
# history at ~1 year and have thin delisted coverage -- which would silently
# degrade the point-in-time correction, the exact failure class this codebase
# now guards against. Where an alternative IS better is live/intraday quotes
# for the Streamlit dashboard. To add one, implement a function with the same
# signature and return contract as download_etf_prices (wide DataFrame of
# dates x tickers, or None on failure -- never raise) and dispatch on a
# PRICE_PROVIDER config value; nothing downstream needs to change.
PRICE_PROVIDER = "yfinance"


def download_market_index(tickers=None, start_date=START_DATE, end_date=END_DATE):
    """
    Download the market index level used for crash labels (^GSPC, else SPY).

    The plan specifies S&P 500 drawdown as the crash definition, but the
    pipeline had no index downloader at all, so ml/crash_labels.py fell back
    to build_crash_labels_from_returns -- an EQUAL-WEIGHTED portfolio of the
    universe. That is not the same series: equal weighting overweights small
    caps, so both drawdown depth and timing differ from the cap-weighted
    index. Every crash label in the results to date is therefore a proxy.

    Tries each ticker in order and returns the first that resolves, as a
    Series named 'market_index' on a DatetimeIndex. Returns None on failure
    (never raises) so the pipeline can continue with the documented proxy.
    """
    from config import MARKET_INDEX_TICKERS
    tickers = tickers or MARKET_INDEX_TICKERS
    try:
        import yfinance as yf
    except ImportError:
        print("  [index] yfinance not installed; skipping market index.")
        return None
    end = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
    for ticker in tickers:
        try:
            raw = yf.download(ticker, start=start_date, end=end,
                              auto_adjust=True, progress=False)
        except Exception as exc:
            print(f"  [index] {ticker} failed ({type(exc).__name__}: {exc}).")
            continue
        if raw is None or len(raw) == 0:
            print(f"  [index] {ticker} returned no rows.")
            continue
        close = raw["Close"]
        if hasattr(close, "columns"):
            close = close.iloc[:, 0]
        close = close.dropna()
        close.name = "market_index"
        close.index = pd.to_datetime(close.index)
        print(f"  [index] {ticker}: {len(close)} rows "
              f"({close.index.min().date()} to {close.index.max().date()}).")
        return close
    print("  [index] no market index ticker resolved; crash labels will fall "
          "back to the equal-weighted portfolio proxy (documented limitation).")
    return None


def download_etf_prices(tickers, start_date=START_DATE, end_date=END_DATE, label="ETF"):
    """
    Download adjusted close prices for a small ETF universe via yfinance.

    Shared by the credit (LQD/HYG/...) and international (FEZ/EWJ/...) paths
    for RQ4, both of which previously had NO real downloader (a dead stub for
    international, nothing at all for credit) and therefore ran RQ4 entirely
    on synthetic stand-ins. Returns a wide DataFrame (dates x tickers), or
    None on any failure -- never raises -- so a network problem on one
    optional asset class cannot take down the main equity pipeline; the
    absence is then visible via data_source provenance downstream.
    """
    try:
        import yfinance as yf
    except ImportError:
        print(f"  [{label}] yfinance not installed; skipping.")
        return None
    end = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
    try:
        raw = yf.download(tickers, start=start_date, end=end,
                          auto_adjust=True, progress=False, threads=True)
    except Exception as exc:
        print(f"  [{label}] download failed ({type(exc).__name__}: {exc}); skipping.")
        return None
    if raw is None or len(raw) == 0:
        print(f"  [{label}] download returned no rows; skipping.")
        return None
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0] if len(tickers) == 1 else "Close")
    prices = prices.dropna(how="all")
    got = [t for t in tickers if t in prices.columns and prices[t].notna().sum() > 0]
    missing = [t for t in tickers if t not in got]
    if missing:
        print(f"  [{label}] not resolved (likely pre-inception or delisted): {missing}")
    if len(got) < 2:
        print(f"  [{label}] fewer than 2 tickers resolved; skipping.")
        return None
    print(f"  [{label}] {len(got)} tickers, {len(prices)} rows.")
    return prices[got]


def download_cape_ratio(start_date=START_DATE, end_date=END_DATE, url=SHILLER_DATA_URL):
    """
    Download Robert Shiller's cyclically-adjusted P/E (CAPE) ratio.

    CAPE is named explicitly in RQ1 as a standard-indicator baseline, but was
    not implemented anywhere in the codebase (confirmed: zero matches for
    CAPE/shiller across every module). It is NOT available on FRED, so it
    needs its own fetcher: the canonical, freely-available source is Shiller's
    own Yale dataset, a monthly Excel file with a CAPE column.

    Monthly -> daily alignment: CAPE is a slow-moving valuation ratio updated
    monthly, so it is forward-filled onto a daily business-day index -- each
    trading day carries the most recent published monthly value. This is the
    standard treatment and is not look-ahead (the value on a given day was
    already published by then).

    Returns
    -------
    pd.DataFrame with a single 'cape_ratio' column on a daily DatetimeIndex,
    or None if the source is unreachable / unparseable. Returning None rather
    than raising lets the pipeline continue without CAPE; its absence is then
    transparently visible in the F2 provenance table (cape_ratio:
    resolved=False) instead of silently vanishing.
    """
    # Try each candidate source in turn. A single hardcoded URL is fragile:
    # the CDN link's ?ver= changes on republish and the legacy Yale path is
    # no longer reliably served, which is exactly how this silently returned
    # None (cape_ratio: resolved=False) on the first real run.
    candidates = []
    if url is not None:
        candidates.append(("configured", url))
    discovered = _discover_shiller_url()
    if discovered and discovered not in [u for _, u in candidates]:
        candidates.append(("discovered from shillerdata.com", discovered))
    candidates += [("fallback", u) for u in SHILLER_FALLBACK_URLS]

    raw = None
    for label, candidate in candidates:
        for engine in (None, "xlrd", "openpyxl"):
            try:
                kwargs = {"sheet_name": "Data", "header": None}
                if engine:
                    kwargs["engine"] = engine
                raw = pd.read_excel(candidate, **kwargs)
                print(f"  [CAPE] loaded from {label}: {str(candidate)[:80]}")
                break
            except Exception:
                continue
        if raw is not None:
            break
    if raw is None:
        print("  [CAPE] Shiller data unavailable from every candidate source "
             "(configured URL, shillerdata.com discovery, legacy fallbacks); "
             "continuing without cape_ratio. To wire it in manually, download "
             "ie_data.xls from https://shillerdata.com/ and pass its local "
             "path as download_cape_ratio(url='/path/to/ie_data.xls').")
        return None

    try:
        # Shiller's sheet has several header rows; locate the header row by
        # finding the one containing 'CAPE' (position has shifted between
        # dataset revisions, so don't hardcode a row number).
        header_row = None
        for i in range(min(15, len(raw))):
            row_vals = [str(v).strip().upper() for v in raw.iloc[i].values]
            if any(v == "CAPE" for v in row_vals):
                header_row = i
                break
        if header_row is None:
            raise ValueError("no 'CAPE' header found in the first 15 rows")

        header = [str(v).strip() for v in raw.iloc[header_row].values]
        data = raw.iloc[header_row + 1:].copy()
        data.columns = header
        date_col = header[0]  # first column is the fractional-year date (e.g. 2020.03)
        cape_col = next(c for c in header if c.strip().upper() == "CAPE")

        data = data[[date_col, cape_col]].dropna()
        data[date_col] = pd.to_numeric(data[date_col], errors="coerce")
        data[cape_col] = pd.to_numeric(data[cape_col], errors="coerce")
        data = data.dropna()

        # Fractional year YYYY.MM -> a real month-start Timestamp.
        years = data[date_col].astype(int)
        months = ((data[date_col] - years) * 100).round().astype(int).clip(1, 12)
        dates = pd.to_datetime({"year": years, "month": months, "day": 1})
        monthly = pd.Series(data[cape_col].values, index=dates, name="cape_ratio").sort_index()
        monthly = monthly[~monthly.index.duplicated(keep="last")]

        end = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        daily_index = pd.bdate_range(start_date, end)
        daily = monthly.reindex(monthly.index.union(daily_index)).ffill().reindex(daily_index)
        result = daily.to_frame()
        print(f"  [CAPE] {len(monthly)} monthly values -> {len(result)} daily rows (forward-filled).")
        return result
    except Exception as exc:
        print(f"  [CAPE] could not parse Shiller data ({type(exc).__name__}: {exc}); "
             f"continuing without cape_ratio.")
        return None
