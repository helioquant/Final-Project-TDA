"""
Tests for ml/lead_time_histogram.py, focused on the shared-alarm
deduplication fix (_deduplicate_shared_alarms).

Real bug this protects against: two auto-detected episodes close enough
together in time can have overlapping 120-trading-day lookback windows whose
ONLY qualifying alarm is the same historical date. Observed in a real run:
episode_20 (onset 2022-04-13) and episode_21 (onset 2022-05-26) both reported
alarm_date=2022-01-06 with an identical max_proba_in_window -- one alarm
counted as two independent detections, which biases both the alarm hit-rate
and the lead-time distribution built from this table.
"""

import numpy as np
import pandas as pd

from ml.lead_time_histogram import compute_lead_time_histogram, detect_crash_episodes


def _make_shared_alarm_scenario():
    """One alarm day, two episode onsets close enough together that both
    120-trading-day lookback windows only contain that one alarm."""
    dates = pd.bdate_range("2021-11-01", "2022-06-30")
    proba = pd.Series(0.05, index=dates)
    proba.loc["2022-01-06"] = 0.93

    labels = pd.Series(0, index=dates)
    labels.loc["2022-04-13":"2022-04-15"] = 1
    labels.loc["2022-05-26":"2022-05-28"] = 1
    crash_labels = pd.DataFrame({"crash_label": labels})
    return proba, crash_labels


def test_shared_alarm_is_attributed_to_only_one_episode():
    proba, crash_labels = _make_shared_alarm_scenario()
    table, found = compute_lead_time_histogram(
        proba, crash_labels, threshold=0.5, lookback_days=120)

    assert len(table) == 2
    # Exactly one alarm counted, not two -- this is the core fix.
    assert int(table["alarm_found"].sum()) == 1
    assert len(found) == 1


def test_shared_alarm_kept_for_the_nearer_onset():
    proba, crash_labels = _make_shared_alarm_scenario()
    table, _found = compute_lead_time_histogram(
        proba, crash_labels, threshold=0.5, lookback_days=120)

    # The alarm (2022-01-06) is closer to the first episode's onset
    # (2022-04-13, 69 trading days) than the second (2022-05-26, ~100+
    # trading days) -- the nearer one should keep the attribution.
    kept = table[table["alarm_found"]]
    assert len(kept) == 1
    assert kept.iloc[0]["crisis"].startswith("episode_1")
    assert kept.iloc[0]["alarm_date"] == "2022-01-06"

    dropped = table[~table["alarm_found"]]
    assert len(dropped) == 1
    assert dropped.iloc[0]["crisis"].startswith("episode_2")
    assert pd.isna(dropped.iloc[0]["alarm_date"])
    assert pd.isna(dropped.iloc[0]["lead_time_trading_days"])


def test_dedup_leaves_an_audit_trail_on_both_rows():
    """The exclusion must be visible, not silent -- both the kept and the
    dropped row should explain what happened via the 'note' column."""
    proba, crash_labels = _make_shared_alarm_scenario()
    table, _found = compute_lead_time_histogram(
        proba, crash_labels, threshold=0.5, lookback_days=120)

    assert (table["note"] != "").all()
    kept_note = table.loc[table["alarm_found"], "note"].iloc[0]
    dropped_note = table.loc[~table["alarm_found"], "note"].iloc[0]
    assert "also matched by" in kept_note
    assert "duplicate alarm" in dropped_note


def test_independent_alarms_are_not_deduplicated():
    """Two episodes with genuinely DIFFERENT alarm dates must both be kept --
    the dedup should only fire on an actual collision, never on unrelated
    independent detections."""
    dates = pd.bdate_range("2019-01-01", "2020-12-31")
    proba = pd.Series(0.05, index=dates)
    proba.loc["2019-06-03"] = 0.9   # alarm for episode A
    proba.loc["2020-01-15"] = 0.9   # different alarm for episode B

    labels = pd.Series(0, index=dates)
    labels.loc["2019-09-10":"2019-09-12"] = 1
    labels.loc["2020-04-20":"2020-04-22"] = 1
    crash_labels = pd.DataFrame({"crash_label": labels})

    table, found = compute_lead_time_histogram(
        proba, crash_labels, threshold=0.5, lookback_days=120)

    assert int(table["alarm_found"].sum()) == 2
    assert len(found) == 2
    assert set(table["alarm_date"].dropna()) == {"2019-06-03", "2020-01-15"}


def test_no_episodes_returns_empty_table_with_note_column():
    crash_labels = pd.DataFrame({
        "crash_label": pd.Series(0, index=pd.bdate_range("2020-01-01", periods=50))
    })
    proba = pd.Series(0.1, index=pd.bdate_range("2020-01-01", periods=50))
    table, found = compute_lead_time_histogram(proba, crash_labels)
    assert table.empty
    assert "note" in table.columns
    assert len(found) == 0


def test_detect_crash_episodes_merges_close_runs():
    dates = pd.bdate_range("2020-01-01", periods=40)
    labels = pd.Series(0, index=dates)
    labels.iloc[5:8] = 1
    labels.iloc[10:13] = 1  # within max_gap_days -> should merge with the above
    labels.iloc[30:33] = 1  # far away -> separate episode
    crash_labels = pd.DataFrame({"crash_label": labels})

    episodes = detect_crash_episodes(crash_labels, max_gap_days=10)
    assert len(episodes) == 2
