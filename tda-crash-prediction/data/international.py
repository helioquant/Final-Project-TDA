"""
Week 5 — International equity EWMA matrices (RQ4 cross-asset generalisation).

Previously a dead stub (early return, "removed -- user decision, no ETFs"),
which meant RQ4's international leg ran entirely on synthetic stand-ins and
the written proposal scope did not match what shipped. Now downloads the
international ETF universe (config.INTERNATIONAL_ETFS) via the shared
data_loader.download_etf_prices, or accepts a prices DataFrame directly, and
builds EWMA / Mantegna distance matrices in exactly the same format as the
primary S&P 500 path so Stage 3 can run persistent homology on them unchanged.
Download failure degrades to an empty result (never raises) -- the absence is
then visible via data_source provenance in cross_asset_auroc.csv.
"""
import pandas as pd

from config import (
    END_DATE, EWMA_INIT_DAYS, EWMA_LAMBDA,
    INTERNATIONAL_DIR, START_DATE, STEP_SIZE,
)
from data.processing import calculate_log_returns, clean_price_data
from data.matrices import build_ewma_rolling_matrices


def build_international_ewma_matrices(
    start_date=START_DATE,
    end_date=END_DATE,
    international_dir=INTERNATIONAL_DIR,
    lam=EWMA_LAMBDA,
    init_days=EWMA_INIT_DAYS,
    step_size=STEP_SIZE,
    prices=None,
):
    """
    Download international ETF prices and produce EWMA distance matrices.

    ETFs used as proxies:
        FEZ  EuroStoxx 50       VGK  Europe Broad
        EWG  Germany            EWQ  France
        EWU  UK                 EWJ  Japan
        EWH  Hong Kong          FXI  China
        EWZ  Brazil             EWC  Canada
        EWA  Australia

    Returns (metadata_df, returns_df). Saves matrices under international_dir.
    """
    if prices is None:
        from config import INTERNATIONAL_ETFS
        from data.loader import download_etf_prices
        prices = download_etf_prices(INTERNATIONAL_ETFS, start_date, end_date,
                                     label="international")
    if prices is None or prices.empty or prices.shape[1] < 3:
        print("  International: no usable price data -- skipping "
              "(RQ4 international leg will fall back to synthetic, and say so).")
        return pd.DataFrame(), pd.DataFrame()

    cleaned = clean_price_data(prices)
    returns = calculate_log_returns(cleaned)

    international_dir.mkdir(parents=True, exist_ok=True)
    returns.to_csv(international_dir / "international_returns.csv")

    corr_dir = international_dir / "correlations"
    dist_dir = international_dir / "distances"
    corr_dir.mkdir(parents=True, exist_ok=True)
    dist_dir.mkdir(parents=True, exist_ok=True)

    try:
        meta, embedding = build_ewma_rolling_matrices(
            returns, corr_dir, dist_dir,
            lam=lam, init_days=init_days, step_size=step_size,
        )
        meta.to_csv(international_dir / "international_metadata.csv", index=False)
        embedding.to_csv(international_dir / "international_embedding.csv", index=False)
        print(f"  International: {len(meta)} windows saved.")
        return meta, returns
    except Exception as exc:
        print(f"  International matrix build failed: {exc}")
        return pd.DataFrame(), returns
