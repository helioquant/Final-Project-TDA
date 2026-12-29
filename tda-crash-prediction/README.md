# Topological Data Analysis for Market Crash Prediction

Does the **shape** of the stock market's correlation network warn of crashes that
its **strength** cannot?

This project builds a complete, tested pipeline that turns twenty-eight years of
S&P 500 prices into correlation networks, measures their shape with persistent
homology, and asks — with statistics designed for a sample of only three
independent crises — whether that shape predicts crashes better than standard
indicators such as VIX.

> **Headline result.** The topological signal is concentrated at one correlation
> level, **ρ ≈ 0.58**, identical across three independent runs, and loops in the
> network *disappear* before crashes — a pattern explained by a theorem on
> ultrametric markets. Predictively, topology beats standard indicators at the
> pre-specified −10% crash threshold (p = 0.007), but the gain is fragile, does not
> transfer to unseen crises or other markets, and arrives later than VIX.

---

## Quick start

```bash
pip install -r requirements.txt
python preflight.py      # ~10 s check of packages, network, disk and wiring
python run.py            # full pipeline, about an hour on a laptop
```

Open **`outputs/FINAL_REPORT.html`** when the run finishes. It is self-contained:
every figure is embedded and every table is annotated.

If a run stops partway, resume from any stage — earlier outputs are reused:

```bash
python run.py --start-at 4      # 1 data · 2 topology · 3 extended topology · 4 ML · 5 report
```

---

## How it works

```
 prices ─► correlation ─► distance ─► persistent ─► features ─► classifiers ─► tests
          (EWMA, λ=0.94)  (Mantegna)   homology      (Betti,     (XGBoost,     (DeLong,
                                       (Vietoris–    images,      SHAP)         leave-one-
                                        Rips)        scalars)                   crisis-out)
```

| Stage | Folder | What it does |
|---|---|---|
| 1 · Data | `data/` | Downloads S&P 500 prices with point-in-time index membership, builds 1,429 rolling EWMA correlation matrices, converts them to Mantegna distances, and constructs crash labels from the real market index. Also builds the sector, credit and international universes. |
| 2 · Topology | `tda/run_core.py` | Computes Vietoris–Rips persistent homology for every window and vectorises the diagrams. |
| 3 · Extended topology | `tda/run_extended.py` | Filtration-scale sensitivity (RQ2), loop-suppression tests, crisis evolution, H₂, persistence-image tuning, sector and cross-asset topology. |
| 4 · Machine learning | `ml/` | Compares topology, standard indicators and both combined; significance tests, leave-one-crisis-out validation, SHAP, benchmarks and robustness checks. |
| 5 · Report | `reporting/` | Builds the HTML report and LaTeX tables. |

Every stage boundary is guarded by an executable contract, every result carries
its data provenance, and missing inputs stop the run instead of being simulated.

---

## Project layout

```
run.py                  single entry point for the whole pipeline
preflight.py            fast environment and wiring check
config.py               paths, parameters and the build identifier
dashboard.py            interactive Streamlit view

data/                   stage 1 — acquisition, cleaning, correlation networks
  pipeline.py             stage orchestration
  loader.py               prices, index membership, FRED, CAPE, ETFs
  matrices.py             EWMA correlation and Mantegna distance
  sectors.py              per-sector universes
  international.py        international equity universe
  robustness.py           alternative decay and Spearman variants
  raw/ processed/         stored data (created on first run)

tda/                    stages 2–3 — persistent homology and its analysis
  run_core.py             persistence for the primary universe
  run_extended.py         sensitivity, significance, crisis and sector analyses
  persistence.py          ripser wrapper
  flag_homology.py        independent F₂ homology engine used for verification
  theory_verification.py  numerical checks of the ultrametricity theorem

ml/                     stage 4 — models, validation and statistics
  run_core.py             baseline, F1 vs F2
  run_feature_sets.py     combined model, architecture, SHAP, lead time
  run_generalisation.py   cross-asset (RQ4) and sector leadership (RQ5)
  run_robustness.py       ablation, calibration, CV robustness
  run_interpretability.py SHAP suite and cross-asset transfer
  run_benchmarks.py       operating points, episodes, LSTM, logistic regression
  run_significance.py     DeLong, leave-one-crisis-out, threshold sensitivity

common/                 contracts, provenance, statistical tests
reporting/              HTML report and LaTeX tables
tests/                  project-level tests (plus tda/tests, ml/tests)
docs/                   theory, architecture, migration notes, history
```

Any stage can also be run on its own, for example:

```bash
python -m tda.run_extended
python -m ml.run_significance
```

---

## Where the answers are

All results are written to `outputs/`.

| Question | Key files |
|---|---|
| RQ1 · Earlier than VIX? | `ml_reports/lead_time_topology_vs_indicators.csv`, `tda_reports/mann_whitney_betti.csv` |
| RQ2 · Which scale? | `tda_reports/filtration_sensitivity.csv`, `tda_reports/shap_by_epsilon.csv` |
| RQ3 · Better than the baseline? | `ml_reports/delong_significance.csv`, `ml_reports/crash_label_threshold_sensitivity.csv`, `ml_reports/leave_one_crisis_out_f3.csv` |
| RQ4 · Other markets? | `ml_reports/cross_asset_auroc_native_labels.csv`, `ml_reports/cross_asset_delong_native_labels.csv` |
| RQ5 · Leading sector? | `ml_reports/sector_leadership_friedman.csv`, `ml_reports/sector_leadership_lead_times.csv` |

The report opens with a provenance banner recording the universe, date range,
point-in-time status, crash-label source and build that produced it.

---

## Testing

```bash
pytest
```

275 tests cover every stage: unit tests against known answers, regression tests
that reproduce each defect found during development, contract tests for stage
interfaces, and a static check that catches undefined names before a long run.

---

## Reproducibility

- **Build identifier** — printed at the start of every run and stored in the
  provenance, so every output can be traced to the code that produced it.
- **Determinism** — seeds are fixed and dependency versions pinned. Two
  things legitimately vary between runs: wall-clock timings, and SHAP figures,
  whose plotting library draws points in random order. All numerical results
  are identical.
- **Resumable** — any stage re-runs from its predecessor's saved outputs.

The reorganisation into `data/`, `tda/` and `ml/` changed no function or result;
see [`docs/MIGRATION.md`](docs/MIGRATION.md) for the verification and the map from
old to new file names.

---

## Data and ethics

All data is public: equity, ETF and index prices via yfinance; VIX and Treasury
spreads via FRED; the CAPE ratio from Robert Shiller's dataset. No personal data is
used. Point-in-time membership reduces, but does not fully remove, survivorship
bias, because not every firm that has left the index can be downloaded.

---

**Author:** Kunal Jha · MSc Financial Technology, Middlesex University

