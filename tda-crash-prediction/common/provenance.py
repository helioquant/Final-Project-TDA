"""
Run provenance (Kunal Jha).

Why this exists
----------------
A reviewer opened a report from this project and had to infer, from n_assets
DRIFTING 407->411 across an H2 table, that the run was real data rather than
the synthetic demo -- the report itself never said so. That's a reporting
defect: provenance should be a FACT the pipeline records at the moment it
knows it, not something inferred forensically after the fact.

Each stage that knows a provenance fact writes it here immediately (data
pipeline: mode, universe size, date range, point-in-time status; ML stage:
nothing extra needed, it reads the same facts). The report generator then
renders these facts VERBATIM in a banner -- no guessing, no data forensics.

If this file is missing (e.g. someone ran an individual stage script by hand
without going through data/pipeline.py/demo_end_to_end.py), the report says so
explicitly rather than silently omitting the banner or, worse, guessing.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional


@dataclass
class RunProvenance:
    mode: str                      # "real" or "demo"
    generated_at: str              # ISO timestamp, set automatically
    n_assets: Optional[int] = None
    date_start: Optional[str] = None
    date_end: Optional[str] = None
    point_in_time: Optional[bool] = None    # survivorship correction active?
    n_windows: Optional[int] = None
    # Ticker-resolution counts. unresolved_delisted is the HARD BOUND on how
    # survivorship-free the universe is: the point-in-time correction can only
    # include a delisted firm whose prices actually downloaded.
    requested_tickers: Optional[int] = None
    resolved_tickers: Optional[int] = None
    unresolved_delisted: Optional[int] = None
    crash_label_source: Optional[str] = None
    build_id: Optional[str] = None
    notes: str = ""


def write_provenance(path, mode, n_assets=None, date_start=None, date_end=None,
                     point_in_time=None, n_windows=None, notes="",
                     requested_tickers=None, resolved_tickers=None,
                     unresolved_delisted=None, crash_label_source=None,
                     build_id=None):
    """Write (or overwrite) the provenance file. Call this as soon as the
    calling stage knows these facts -- do not wait until the end of the run,
    so a partial/crashed run still leaves an honest record."""
    prov = RunProvenance(
        mode=mode, generated_at=datetime.now().isoformat(timespec="seconds"),
        n_assets=n_assets, date_start=date_start, date_end=date_end,
        point_in_time=point_in_time, n_windows=n_windows, notes=notes,
        requested_tickers=requested_tickers, resolved_tickers=resolved_tickers,
        unresolved_delisted=unresolved_delisted,
        crash_label_source=crash_label_source,
        build_id=build_id,
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(asdict(prov), indent=2), encoding="utf-8")
    return prov


def read_provenance(path) -> Optional[RunProvenance]:
    p = Path(path)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return RunProvenance(**data)
    except Exception:
        return None


def render_banner_html(prov: Optional[RunProvenance]) -> str:
    if prov is None:
        return ("<p class='provenance unknown'><b>Run provenance: UNKNOWN.</b> "
                "No provenance file was written for this run (a stage script "
                "may have been run standalone, bypassing data/pipeline.py / "
                "demo_end_to_end.py). Treat every number below as unverified "
                "until you confirm real-vs-demo and universe size yourself.</p>")

    mode_label = "SYNTHETIC DEMO" if prov.mode == "demo" else "REAL DATA"
    pit = ("ON (survivorship-corrected)" if prov.point_in_time
          else "OFF (survivorship bias present)" if prov.point_in_time is False
          else "n/a")
    parts = [f"<b>Run provenance:</b> {mode_label}"]
    if prov.n_assets:
        parts.append(f"{prov.n_assets} assets")
    if prov.date_start and prov.date_end:
        parts.append(f"{prov.date_start} to {prov.date_end}")
    if prov.n_windows:
        parts.append(f"{prov.n_windows} windows")
    if prov.mode == "real":
        parts.append(f"point-in-time: {pit}")
        if prov.resolved_tickers and prov.requested_tickers:
            parts.append(f"tickers resolved: {prov.resolved_tickers}/"
                         f"{prov.requested_tickers}")
        if prov.unresolved_delisted is not None:
            parts.append(f"unresolved delisted: {prov.unresolved_delisted} "
                         f"(survivorship-bias gap)")
    if prov.crash_label_source:
        parts.append(f"crash labels: {prov.crash_label_source}")
    if prov.build_id:
        parts.append(f"build: {prov.build_id}")
    parts.append(f"generated {prov.generated_at}")
    css_class = "provenance demo" if prov.mode == "demo" else "provenance real"
    note = (f" — {prov.notes}" if prov.notes else "")
    return f"<p class='{css_class}'>" + " · ".join(parts) + note + "</p>"


def render_banner_md(prov: Optional[RunProvenance]) -> str:
    if prov is None:
        return ("**Run provenance: UNKNOWN** — no provenance file was written; "
                "confirm real-vs-demo and universe size yourself before citing "
                "any number below.\n")
    mode_label = "SYNTHETIC DEMO" if prov.mode == "demo" else "REAL DATA"
    bits = [f"**Run provenance: {mode_label}**"]
    if prov.n_assets:
        bits.append(f"{prov.n_assets} assets")
    if prov.date_start and prov.date_end:
        bits.append(f"{prov.date_start} to {prov.date_end}")
    if prov.n_windows:
        bits.append(f"{prov.n_windows} windows")
    if prov.mode == "real":
        pit = ("ON" if prov.point_in_time else "OFF" if prov.point_in_time is False else "n/a")
        bits.append(f"point-in-time: {pit}")
        if prov.resolved_tickers and prov.requested_tickers:
            bits.append(f"tickers resolved: {prov.resolved_tickers}/{prov.requested_tickers}")
        if prov.unresolved_delisted is not None:
            bits.append(f"unresolved delisted: {prov.unresolved_delisted} "
                        f"(survivorship-bias gap)")
    if prov.crash_label_source:
        bits.append(f"crash labels: {prov.crash_label_source}")
    bits.append(f"generated {prov.generated_at}")
    return " · ".join(bits) + (f" — {prov.notes}" if prov.notes else "") + "\n"
