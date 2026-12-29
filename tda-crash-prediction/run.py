"""
Run the full pipeline end to end:
  Stage 1  Data        -> returns, EWMA/Mantegna matrices, labels, macro
  Stage 2  TDA Weeks 1-3   -> Betti curves, persistence images, Wasserstein velocity
  Stage 3  TDA Weeks 4-8   -> filtration sensitivity, significance, H2, Gidea-Katz, sectors
  Stage 4  ML          -> F1/F2/F3, DeLong, leave-one-crisis-out, SHAP, lead time

Usage:
    python run.py --demo        # signal-bearing synthetic data, no network
    python run.py               # real data: yfinance + FRED (needs network)

Each stage still runs standalone (data/pipeline.py, tda/run_core.py,
tda/run_extended.py, run_ml*.py). This chains them with one timing summary
so the cross-team interface contract is validated on every run, not just read.
"""

import argparse
import time
from pathlib import Path

import config


# The ML stages, in execution order. Each reuses the core stage's state
# internally, so they are safe to chain, and each failure is isolated.
ML_STAGES = (
    "ml.run_feature_sets",      # F1/F2/F3, architecture, SHAP, lead time
    "ml.run_generalisation",    # cross-asset (RQ4) and sector leadership (RQ5)
    "ml.run_robustness",        # ablation, calibration, CV robustness
    "ml.run_interpretability",  # SHAP suite, cross-asset transfer
    "ml.run_benchmarks",        # operating points, episodes, LSTM, logistic
    "ml.run_significance",      # DeLong, leave-one-crisis-out, threshold sensitivity
)


def main():
    parser = argparse.ArgumentParser(description="Run the full TDA crash-prediction pipeline.")
    parser.add_argument("--limit-windows", type=int, default=None,
                        help="Cap TDA windows (quick smoke test on a large real universe).")
    parser.add_argument("--skip-preflight", action="store_true",
                        help="Skip the pre-run environment check (not recommended).")
    parser.add_argument("--start-at", type=int, default=1, choices=[1, 2, 3, 4, 5],
                        help="Resume from a stage (1=data, 2=tda1-3, 3=tda4-8, "
                             "4=ml, 5=report). Earlier stages' outputs are reused, "
                             "so a late failure need not cost the whole run.")
    args = parser.parse_args()

    print("=" * 70)
    print(f"BUILD: {config.BUILD_ID}")
    for feat in config.BUILD_FEATURES:
        print(f"  - {feat}")
    print("=" * 70)

    # Preflight FIRST: a missing package or unreachable host costs seconds to
    # detect here and an hour to discover mid-run.
    if not args.skip_preflight:
        from preflight import run_checks
        if run_checks() != 0:
            print("\nAborting before Stage 1. Re-run with --skip-preflight to "
                  "override (not recommended).")
            return 1

    config.make_project_folders()
    t0 = time.time()

    import runpy

    import data.pipeline as run_pipeline
    from common.contracts import validate_stage
    from tda import run_core as run_tda
    from tda.run_extended import run as run_tda48

    def gate(stage):
        """Contract gate: fail loudly AT the boundary a violation was
        introduced, instead of three stages downstream (see common/contracts)."""
        rep = validate_stage(stage, config)
        print(rep.summary())
        rep.raise_if_failed()

    if args.start_at > 1:
        print(f"(skipping Stage 1 -- resuming at stage {args.start_at}; "
              f"reusing existing data/processed outputs)")
    else:
        print("=" * 70); print("STAGE 1/4 -- Data pipeline"); print("=" * 70)
    # run_sector / run_robustness default to False inside run_pipeline.main.
    # Before this was set explicitly, a "real" run never built the per-sector
    # or robustness (lambda-alt / Spearman) distance matrices at all -- so
    # the later ML stages, which consume them, silently fell back to synthetic
    # placeholders even on real data.
        run_pipeline.main(run_sector=True, run_robustness=True,
                          run_credit=True, run_international=True)
    gate("data")
    t1 = time.time()

    if args.start_at > 2:
        print("(skipping Stage 2 -- reusing existing TDA Weeks 1-3 outputs)")
    else:
        print("\n" + "=" * 70); print("STAGE 2/4 -- TDA Weeks 1-3"); print("=" * 70)
        run_tda.run(limit=args.limit_windows)
    gate("tda")
    t2 = time.time()

    if args.start_at > 3:
        print("(skipping Stage 3 -- reusing existing TDA Weeks 4-8 outputs)")
    else:
        print("\n" + "=" * 70); print("STAGE 3/4 -- TDA Weeks 4-8"); print("=" * 70)
        run_tda48()
    t3 = time.time()

    if args.start_at > 4:
        print("(skipping Stage 4 -- reusing existing ML outputs)")
    else:
        print("\n" + "=" * 70); print("STAGE 4/4 -- ML pipeline"); print("=" * 70)
        runpy.run_module("ml.run_core", run_name="__main__")
        gate("ml")

    # Weeks 4-9 previously only ever ran in the synthetic demo path (see
    # demo_end_to_end.py) -- a real run built F1/F2/F3 via ml/run_core.py but never
    # computed F3, DeLong significance, leave-one-crisis-out, ablation,
    # calibration, cross-asset/sector, or lead time. Each script reuses
    # Weeks 1-3 state internally, so they're safe to chain; each is wrapped so
    # a missing optional dependency (e.g. network data for cross-asset) can't
    # take down the stages after it.
        failed_weeks = []
        for wk in ML_STAGES:
            print(f"\n  -- {wk} --")
            try:
                runpy.run_module(wk, run_name="__main__")
            except Exception as exc:
                # One weekly script must never cost the rest of the run: each
                # reuses Weeks 1-3 state independently, so a failure is
                # isolated. Failures are collected and reported at the end
                # rather than scrolling past in a long log.
                print(f"  ({wk} FAILED, continuing: {type(exc).__name__}: {exc})")
                failed_weeks.append(wk)
        if failed_weeks:
            print(f"\n  NOTE: {len(failed_weeks)} weekly script(s) failed: "
                  f"{', '.join(failed_weeks)}")
    t4 = time.time()

    print("\n" + "=" * 70); print("STAGE 5 -- Final report & dashboard"); print("=" * 70)
    from reporting.generate_report import generate_all_reports
    generate_all_reports()
    t5 = time.time()

    print("\n" + "=" * 70); print("ALL STAGES COMPLETE"); print("=" * 70)
    print(f"  Stage 1 (data):        {t1 - t0:.1f}s")
    print(f"  Stage 2 (tda 1-3):     {t2 - t1:.1f}s")
    print(f"  Stage 3 (tda 4-8):     {t3 - t2:.1f}s")
    print(f"  Stage 4 (ml):          {t4 - t3:.1f}s")
    print(f"  Stage 5 (report):      {t5 - t4:.1f}s")
    print(f"  Total:                 {t5 - t0:.1f}s")


if __name__ == "__main__":
    main()
