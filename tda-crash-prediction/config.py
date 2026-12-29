from pathlib import Path

# Project directories
BASE_DIR        = Path(__file__).resolve().parent
DATA_DIR        = BASE_DIR / "data"
RAW_DIR         = DATA_DIR / "raw"
PROCESSED_DIR   = DATA_DIR / "processed"
CORRELATION_DIR = PROCESSED_DIR / "correlations"
DISTANCE_DIR    = PROCESSED_DIR / "distances"
TDA_DIR         = PROCESSED_DIR / "tda"
REPORTS_DIR     = BASE_DIR / "reports"
LOGS_DIR        = BASE_DIR / "logs"
OUTPUT_DIR      = BASE_DIR / "outputs"
PROVENANCE_FILE = OUTPUT_DIR / "run_provenance.json"

# Publication figure resolution. The 11-week plan (Week 9) requires 300 DPI
# for all paper figures; 150 was the development default.
FIGURE_DPI = 300

# Build identifier. Printed at the start of every run and recorded in the run
# provenance, so it is always possible to tell WHICH version of the code
# produced a given set of outputs. Repeated downloads on Windows create folders
# like "TDA_Crash_Project_Final (6)", and running an older folder silently
# produces older outputs -- this makes that mistake visible immediately.
BUILD_ID = "2026-09-23 layout data/ tda/ ml/ (behaviour identical to 2026-09-17)"
BUILD_FEATURES = (
    "native crash labels for RQ4 (cross_asset_*_native_labels.csv)",
    "Friedman/Kendall block test for RQ5 (sector_leadership_friedman.csv)",
    "RQ5 ANOVA on auc_pre_onset (expected F approx 0.85 on the reference run)",
    "logistic-regression baseline (logistic_regression_baseline.csv)",
    "persistence-image sigma/grid tuning (persistence_image_tuning.csv)",
)
FIGURE_DIR      = OUTPUT_DIR / "figures"
SECTOR_DIR        = PROCESSED_DIR / "sectors"
CREDIT_DIR        = PROCESSED_DIR / "credit"
INTERNATIONAL_DIR = PROCESSED_DIR / "international"
# Where Stage 3 (tda/run_extended.py -> multi_universe.run_all_sectors)
# writes the per-sector TOPOLOGY outputs. Distinct from SECTOR_DIR, which
# holds the per-sector DISTANCE MATRICES from sector_builder. The ML stage
# must read topology from here -- it previously looked in SECTOR_DIR and so
# never found the real handover, silently falling back to synthetic.
SECTORS_TDA_DIR = PROCESSED_DIR / "sectors_tda"
ROBUSTNESS_DIR    = PROCESSED_DIR / "robustness"

# Shared file paths — imported by ml/ and tda/ to stay consistent
PROCESSED_DATA_DIR     = PROCESSED_DIR
RETURNS_FILE           = PROCESSED_DIR / "returns.csv"
METADATA_FILE          = PROCESSED_DIR / "window_metadata.csv"
CRASH_LABELS_FILE      = PROCESSED_DIR / "crash_labels.csv"
BASELINE_FEATURES_FILE = PROCESSED_DIR / "baseline_features.csv"
MACRO_FEATURES_FILE    = PROCESSED_DIR / "macro_features.csv"
MARKET_INDICATORS_FILE = PROCESSED_DIR / "market_indicators.csv"

# Market index used for CRASH LABELS. The plan specifies the S&P 500 index
# itself; ^GSPC is the index (no expense-ratio/dividend drift), with SPY as a
# fallback since it only starts 1993 but is more reliably served. Until this
# was wired in, labels came from an EQUAL-WEIGHTED portfolio of the universe
# -- a materially different series from a cap-weighted index (equal weighting
# overweights small caps, so drawdown timing and depth both differ), which
# meant every "S&P 500 crash label" in the results was really a proxy label.
MARKET_INDEX_TICKERS = ["^GSPC", "SPY"]
MARKET_INDEX_FILE = PROCESSED_DIR / "market_index.csv"

SP500_TICKERS_FILE = DATA_DIR / "sp500_tickers.csv"
SP500_CHANGES_FILE = DATA_DIR / "sp500_changes.csv"

# Static fallback universe, used ONLY if the point-in-time S&P 500 constituents
# fetch (Wikipedia) fails AND no cached constituents file exists from an earlier
# successful run. The 11 SPDR GICS sector ETFs are a stable, long-lived proxy for
# broad-market correlation structure. Runs on this fallback are explicitly
# survivorship-biased (no historical membership) and are logged as
# point-in-time: OFF -- they should never be frozen as paper numbers.
FALLBACK_UNIVERSE = ["XLK", "XLF", "XLV", "XLY", "XLP", "XLE",
                     "XLI", "XLB", "XLU", "XLRE", "XLC"]

# Cross-asset universes for RQ4. Both were previously unimplemented (a dead
# stub for international; no credit downloader at all), so RQ4 ran entirely on
# synthetic stand-ins. Real downloads are opt-in via run_credit /
# run_international in run_pipeline.main (run.py's real path enables both).
# Inception dates matter for fold coverage: LQD 2002-07, HYG 2007-04, JNK
# 2007-11 -- early folds may be single-class for credit; report, don't hide.
CREDIT_ETFS = ["LQD", "HYG", "JNK", "AGG", "TLT", "BKLN", "EMB"]
INTERNATIONAL_ETFS = ["FEZ", "VGK", "EWG", "EWQ", "EWU", "EWJ",
                      "EWH", "FXI", "EWZ", "EWC", "EWA"]

# TDA output files produced by tda/run_core.py
BETTI_CURVE_FILE          = TDA_DIR / "betti_curves.npz"
PERSISTENCE_IMAGE_FILE    = TDA_DIR / "persistence_images.npz"
PERSISTENCE_DIAGRAM_FILE  = TDA_DIR / "persistence_diagrams.pkl"
TOPOLOGY_FEATURES_FILE    = TDA_DIR / "topology_features.csv"
WASSERSTEIN_VELOCITY_FILE = TDA_DIR / "wasserstein_velocity.csv"

# Date range for price downloads
START_DATE = "1998-01-24"  # pushed back from 2004-01-01 so the 2000 dot-com crash
                           # is fully inside the sample with pre-crisis history
                           # (LOCO needs a 180-BDay test window before onset)
END_DATE   = None  # defaults to today at runtime

# EWMA parameters — RiskMetrics standard (lambda=0.94 gives ~17-day effective memory)
EWMA_LAMBDA     = 0.94
EWMA_LAMBDA_ALT = 0.97  # alternative decay for robustness checks
EWMA_INIT_DAYS  = 60    # warm-up observations before first saved window
STEP_SIZE       = 5     # trading days between consecutive saved windows
ROLLING_WINDOW  = EWMA_INIT_DAYS

# FRED macro series: identifier -> column name used in output CSV
FRED_SERIES = {
    "VIXCLS":       "vix",
    "T10Y2Y":       "yield_curve_slope",
    "BAMLC0A0CMEY": "ig_credit_spread",
    "BAMLH0A0HYM2": "hy_credit_spread",
}

# Missing data thresholds
MAX_MISSING_RATIO     = 0.50  # drop ticker globally if >50% of all rows are missing
MAX_FORWARD_FILL_DAYS = 5     # maximum consecutive days to forward-fill
MIN_VALID_FRACTION    = 0.80  # minimum fraction of valid returns required per rolling window

# Crash label parameters
CRASH_LOOKAHEAD_DAYS = 20
CRASH_DRAWDOWN_LIMIT = -0.10

# Reference crash periods used for event studies and label verification
CRASH_EVENTS = {
    "2000 Dot-com": ("2000-03-01", "2002-10-09"),  # extended to the Oct-2002 bottom
    "2008 GFC":     ("2007-10-01", "2009-03-31"),
    "2020 COVID":   ("2020-02-01", "2020-04-30"),
}


def make_project_folders():
    """Create the full directory tree needed by the pipeline."""
    folders = [
        DATA_DIR, RAW_DIR, PROCESSED_DIR, CORRELATION_DIR, DISTANCE_DIR,
        TDA_DIR, REPORTS_DIR, LOGS_DIR, OUTPUT_DIR, FIGURE_DIR,
        SECTOR_DIR, CREDIT_DIR, INTERNATIONAL_DIR, ROBUSTNESS_DIR,
    ]
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
