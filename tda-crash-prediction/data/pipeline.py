"""
Data pipeline orchestrator — Stage 1.

Usage:
  python -m data.pipeline                        # full S&P 500 download
  python -m data.pipeline --sector               # also build per-sector matrices
  python -m data.pipeline --robustness           # also build robustness variants
  python -m data.pipeline --topology             # also run topology analysis
"""
import argparse
import numpy as np
import pandas as pd

from config import (
    CORRELATION_DIR, CRASH_EVENTS, CRASH_LABELS_FILE, DISTANCE_DIR,
    EWMA_INIT_DAYS, EWMA_LAMBDA, LOGS_DIR, MACRO_FEATURES_FILE,
    MARKET_INDEX_FILE, PROCESSED_DIR, PROVENANCE_FILE, REPORTS_DIR, ROLLING_WINDOW, STEP_SIZE,
    TDA_DIR, make_project_folders,
)
from data.loader import (
    download_cape_ratio, download_fred_macro, download_market_index,
    download_sp500_constituents, download_sp500_prices,
)
from data.processing import (
    build_baseline_features, calculate_log_returns, clean_price_data,
    create_missing_data_report, create_simple_crash_labels, save_table,
)
from data.matrices import build_ewma_rolling_matrices
from reporting.report_builder import write_data_quality_report, write_development_notes


def main(
    full_sp500=False,
    run_sector=False,
    run_robustness=False,
    run_topology=False,
    run_credit=False,
    run_international=False,
):
    make_project_folders()
    print("=" * 60)
    print("TDA Market Crash Prediction — Stage 1 Data Pipeline")
    print("=" * 60)

    current_df = None
    changes_df = None

    # Stage 1: price data
    print("Stage 1: Downloading full S&P 500 universe (survivorship-bias-free)...")
    if True:
        # Degradation chain, so a transient network failure or a Wikipedia
        # page-structure change does not hard-crash Stage 1 with a raw
        # traceback (which it previously did): live fetch -> cached file from
        # an earlier successful run -> static FALLBACK_UNIVERSE with
        # point-in-time explicitly OFF.
        from config import FALLBACK_UNIVERSE, SP500_CHANGES_FILE, SP500_TICKERS_FILE
        try:
            current_df, changes_df = download_sp500_constituents(cache=True)
        except Exception as exc:
            print(f"  WARNING: constituents fetch failed ({type(exc).__name__}: {exc}).")
            if SP500_TICKERS_FILE.exists():
                print(f"  Falling back to cached constituents: {SP500_TICKERS_FILE}")
                current_df = pd.read_csv(SP500_TICKERS_FILE)
                changes_df = (pd.read_csv(SP500_CHANGES_FILE)
                             if SP500_CHANGES_FILE.exists() else None)
            else:
                print(f"  No cached constituents either. Falling back to the static "
                     f"{len(FALLBACK_UNIVERSE)}-ETF universe. POINT-IN-TIME IS OFF for "
                     f"this run -- results are survivorship-biased; do not freeze them "
                     f"as paper numbers.")
                current_df = pd.DataFrame({"ticker": FALLBACK_UNIVERSE})
                changes_df = None
        print(f"  S&P 500 current members: {len(current_df)}, "
              f"historical changes: {0 if changes_df is None else len(changes_df)}")

        # Market index for crash labels (the plan's actual crash definition).
        market_index = download_market_index()
        if market_index is not None:
            market_index.to_frame().to_csv(MARKET_INDEX_FILE)
            print(f"  Market index -> {MARKET_INDEX_FILE}")
        # Pass the changes table so delisted firms (Lehman, Bear Stearns, ...)
        # are downloaded too, not just today's survivors.
        prices = download_sp500_prices(current_members=current_df,
                                       membership_changes=changes_df)

    save_table(prices, PROCESSED_DIR / "prices")
    print(f"  Prices shape: {prices.shape}")

    # Stage 2: cleaning and returns
    print("Stage 2: Cleaning prices and computing log returns...")
    missing_report = create_missing_data_report(prices)
    save_table(missing_report, PROCESSED_DIR / "missing_data_report")

    cleaned_prices = clean_price_data(prices)
    save_table(cleaned_prices, PROCESSED_DIR / "cleaned_prices")

    returns = calculate_log_returns(cleaned_prices)
    save_table(returns, PROCESSED_DIR / "returns")
    print(f"  Assets: {cleaned_prices.shape[1]},  Trading days: {returns.shape[0]}")

    # Stage 3: EWMA correlation and distance matrices
    print(f"Stage 3: Building EWMA matrices (lam={EWMA_LAMBDA}, "
          f"init={EWMA_INIT_DAYS}d, step={STEP_SIZE}d)...")
    metadata_df, embedding_df = build_ewma_rolling_matrices(
        returns=returns,
        correlation_dir=CORRELATION_DIR,
        distance_dir=DISTANCE_DIR,
        lam=EWMA_LAMBDA,
        init_days=EWMA_INIT_DAYS,
        step_size=STEP_SIZE,
        current_members=current_df,
        membership_changes=changes_df,
    )
    metadata_df.to_csv(PROCESSED_DIR / "window_metadata.csv", index=False)
    embedding_df.to_csv(PROCESSED_DIR / "distance_embedding.csv", index=False)
    print(f"  {len(metadata_df)} windows saved -> {CORRELATION_DIR}")

    from common.provenance import write_provenance
    write_provenance(
        PROVENANCE_FILE,
        mode="real",
        n_assets=returns.shape[1],
        date_start=str(returns.index.min().date()),
        date_end=str(returns.index.max().date()),
        # Must match matrix_builder's own condition (use_pit requires BOTH the
        # members table AND the changes table). The static fallback universe
        # has members but no changes -> PIT genuinely OFF, and provenance must
        # say so rather than claim a survivorship correction that didn't run.
        point_in_time=(current_df is not None and changes_df is not None),
        n_windows=len(metadata_df),
        # Ticker-resolution counts are attached by download_sp500_prices; they
        # bound how survivorship-free the universe really is and belong in the
        # paper's Data section, so they travel with the run's provenance.
        requested_tickers=prices.attrs.get("requested_tickers"),
        resolved_tickers=prices.attrs.get("resolved_tickers"),
        unresolved_delisted=(len(prices.attrs.get("unresolved_delisted_tickers", []))
                             if "unresolved_delisted_tickers" in prices.attrs else None),
        crash_label_source=("real market index" if MARKET_INDEX_FILE.exists()
                            else "PROXY: equal-weighted portfolio"),
        build_id=getattr(__import__("config"), "BUILD_ID", None),
        notes="",
    )
    # Full unresolved list, for the Data section / supplementary material.
    if prices.attrs.get("unresolved_tickers"):
        pd.DataFrame({
            "ticker": prices.attrs["unresolved_tickers"],
            "delisted_or_historical": [
                t in set(prices.attrs.get("unresolved_delisted_tickers", []))
                for t in prices.attrs["unresolved_tickers"]],
        }).to_csv(REPORTS_DIR / "unresolved_tickers.csv", index=False)
        print(f"  Unresolved-ticker list -> {REPORTS_DIR / 'unresolved_tickers.csv'}")

    # Stage 4: baseline features and crash labels
    print("Stage 4: Building baseline features and crash labels...")
    baseline_features = build_baseline_features(returns, rolling_window=ROLLING_WINDOW)
    save_table(baseline_features, PROCESSED_DIR / "baseline_features")

    crash_labels = create_simple_crash_labels(returns)
    crash_labels.to_csv(CRASH_LABELS_FILE)
    n_crash = int((crash_labels["crash_label"] == 1).sum())
    print(f"  Crash windows: {n_crash} / {len(crash_labels)} ({n_crash/len(crash_labels)*100:.1f}%)")

    # Stage 5: FRED macro indicators (+ Shiller CAPE, a separate source)
    if True:
        print("Stage 5: Downloading FRED macro indicators...")
        try:
            macro = download_fred_macro()
            # CAPE is named in RQ1 but is not on FRED -- fetched separately from
            # Shiller's Yale dataset. download_cape_ratio returns None (not an
            # exception) if that source is unavailable, so a CAPE outage never
            # takes the FRED series down with it; the absence is then visible in
            # the F2 provenance table rather than silently lost.
            cape = download_cape_ratio()
            if cape is not None:
                macro = macro.join(cape, how="outer").sort_index()
            macro.to_csv(MACRO_FEATURES_FILE)
            print(f"  {macro.shape[1]} series, {len(macro)} rows -> {MACRO_FEATURES_FILE}")
        except Exception as exc:
            print(f"  FRED download failed: {exc}")

    # Stage 6: per-sector EWMA matrices
    if run_sector:
        print("Stage 6: Building per-GICS-sector EWMA matrices...")
        from data.sectors import build_sector_ewma_matrices
        if current_df is not None:
            try:
                build_sector_ewma_matrices(returns, current_df)
            except Exception as exc:
                print(f"  Sector matrices failed: {exc}")
        else:
            print("  Sector matrices require full S&P 500 mode.")

    # Stage 7: robustness variants (alt-lambda and Spearman)
    if run_robustness:
        print("Stage 7: Building robustness variants (lambda=0.97 + Spearman)...")
        from data.robustness import build_alt_lambda_matrices, build_spearman_matrices
        try:
            build_alt_lambda_matrices(returns)
            build_spearman_matrices(returns)
        except Exception as exc:
            print(f"  Robustness variants failed: {exc}")

    # Stage 7b/7c: cross-asset universes for RQ4. Both previously ran on
    # synthetic stand-ins (no credit downloader existed; international was a
    # dead stub). Real runs enable these from run.py; failures degrade to
    # "not built" and surface as synthetic data_source downstream, never crash.
    if run_credit:
        print("Stage 7b: Building credit (LQD/HYG/...) EWMA matrices...")
        from config import CREDIT_ETFS
        from data.loader import download_etf_prices
        from data.sectors import build_credit_ewma_matrices
        try:
            credit_prices = download_etf_prices(CREDIT_ETFS, label="credit")
            if credit_prices is not None:
                build_credit_ewma_matrices(credit_prices)
                # Save credit returns so RQ4 can build a credit-NATIVE crash
                # label (international already saves its returns).
                from config import CREDIT_DIR
                CREDIT_DIR.mkdir(parents=True, exist_ok=True)
                np.log(credit_prices / credit_prices.shift(1)).dropna(how="all").to_csv(
                    CREDIT_DIR / "credit_returns.csv")
        except Exception as exc:
            print(f"  Credit matrices failed: {exc}")

    if run_international:
        print("Stage 7c: Building international (FEZ/EWJ/...) EWMA matrices...")
        from data.international import build_international_ewma_matrices
        try:
            build_international_ewma_matrices()
        except Exception as exc:
            print(f"  International matrices failed: {exc}")

    # Stage 8: topology analysis and visualisations
    if run_topology:
        print("Stage 8: Topology analysis and visualisations...")
        from tda.analyser import (
            compute_beta_ratio, compute_summary_statistics,
            generate_results_skeleton, load_crash_labels, load_topology_features,
        )
        from data.visualise import (
            plot_beta_ratio, plot_eigenvalue_spectrum,
            plot_feature_heatmap, plot_feature_pairplots,
            plot_phase_portrait, plot_sector_heatmaps,
        )

        try:
            plot_feature_pairplots(baseline_features)
            plot_feature_heatmap(baseline_features)
            plot_eigenvalue_spectrum(returns)
        except Exception as exc:
            print(f"  Visualisations failed: {exc}")

        try:
            topology_df, betti_array, betti_dates = load_topology_features()
            if betti_array is not None:
                beta_df = compute_beta_ratio(betti_array, betti_dates)
                beta_df.to_csv(PROCESSED_DIR / "beta_ratio.csv")
                cl = load_crash_labels()
                plot_phase_portrait(beta_df, crash_labels=cl)
                plot_beta_ratio(beta_df, crash_labels=cl)
                stats = compute_summary_statistics(topology_df, cl)
                if not stats.empty:
                    stats.to_csv(REPORTS_DIR / "topology_summary_statistics.csv", index=False)

                # NOTE: the event-study figure (price/VIX/Wasserstein/beta-ratio)
                # used to be generated here, but Stage 1 (this script) runs
                # BEFORE the TDA stage produces betti_curves.npz in the
                # orchestrated run.py flow, so it could never actually fire
                # there. It now lives in tda/run_extended.py, which runs
                # after both returns.csv and betti_curves.npz exist. If you are
                # running data/pipeline.py --topology standalone against data
                # from an EARLIER completed run (so betti_curves.npz already
                # exists), tda/run_extended.py is still the place to
                # regenerate it -- run that script, not this flag, for the
                # event-study figure specifically.

                # Sector heatmaps at T-90, T-30, T for each crash event
                if current_df is not None and run_sector:
                    from data.sectors import build_sector_map
                    sector_map = build_sector_map(returns, current_df)
                    for event_name, (start_str, _) in CRASH_EVENTS.items():
                        plot_sector_heatmaps(returns, sector_map,
                                             crash_date=start_str,
                                             event_name=event_name)
            else:
                print("  TDA outputs not yet available — run tda/run_core.py first.")
        except Exception as exc:
            print(f"  Topology analysis failed: {exc}")

        generate_results_skeleton()

    # Stage 9: quality reports
    print("Stage 9: Writing quality report...")
    write_data_quality_report(
        path=REPORTS_DIR / "data_quality_report.md",
        prices=prices,
        cleaned_prices=cleaned_prices,
        returns=returns,
        metadata_df=metadata_df,
        missing_report=missing_report,
        baseline_features=baseline_features,
        crash_labels=crash_labels,
    )
    write_development_notes(LOGS_DIR / "development_notes.md")

    print("=" * 60)
    print("Pipeline complete.")
    print(f"  Assets:        {cleaned_prices.shape[1]}")
    print(f"  Trading days:  {returns.shape[0]}")
    print(f"  EWMA windows:  {len(metadata_df)}")
    print(f"  Crash windows: {n_crash}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="TDA Market Crash Prediction — data pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--full-sp500", action="store_true", help="Download full S&P 500 via yfinance.")
    parser.add_argument("--sector",     action="store_true", help="Build per-GICS-sector EWMA matrices.")
    parser.add_argument("--robustness", action="store_true", help="Build alt-lambda and Spearman variants.")
    parser.add_argument("--topology",   action="store_true", help="Run topology analysis and visualisations.")
    args = parser.parse_args()

    main(
        full_sp500=args.full_sp500,
        run_sector=args.sector,
        run_robustness=args.robustness,
        run_topology=args.topology,
    )
