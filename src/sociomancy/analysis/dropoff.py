"""Attention decay ("drop-off") metrics for a time series around an event.

Works on any date + value table: Google Trends interest, daily upload counts,
page views. Everything is relative to the series' own peak, so two launches
from different eras (or with different 0-100 normalisations) can be compared
on shape alone.

Example::

    from sociomancy.analysis.dropoff import align_to_event, decay_metrics

    df = align_to_event(trends, "date", "2026-11-19")           # adds days_from_event
    stats = decay_metrics(trends, "date", "interest", "2026-11-19")
    stats["days_to_50pct"]   # first day the smoothed series stays under half of peak
"""

from __future__ import annotations

from datetime import date
from typing import Any, Sequence

import pandas as pd


def _to_ts(value: Any) -> pd.Timestamp:
    return pd.Timestamp(value).normalize()


def align_to_event(
    df: pd.DataFrame,
    date_col: str,
    event_date: str | date,
    *,
    unit: str = "D",
    out_col: str | None = None,
) -> pd.DataFrame:
    """Add an integer offset column: days (unit="D") or weeks (unit="W") from the event."""
    work = df.copy()
    event = _to_ts(event_date)
    delta = pd.to_datetime(work[date_col]).dt.normalize() - event
    days = delta.dt.days
    if unit.upper().startswith("W"):
        col = out_col or "weeks_from_event"
        work[col] = (days // 7).astype(int)
    else:
        col = out_col or "days_from_event"
        work[col] = days.astype(int)
    return work


def pct_of_peak(series: pd.Series) -> pd.Series:
    peak = series.max()
    if not peak or pd.isna(peak):
        return series * 0
    return (series / peak * 100).round(1)


def _first_sustained_below(
    offsets: pd.Series, values: pd.Series, level: float, start_offset: int, sustain: int
) -> tuple[int | None, bool]:
    """First offset >= start where values stay < level for `sustain` points.

    Returns (offset, provisional). provisional=True when the series ends before
    `sustain` points have been seen below the level (it has dipped, but there is
    not enough data yet to call it sustained).
    """
    after = [(o, v) for o, v in zip(offsets, values) if o >= start_offset and pd.notna(v)]
    for i, (off, val) in enumerate(after):
        if val >= level:
            continue
        window = after[i : i + sustain]
        if all(v < level for _, v in window):
            return int(off), len(window) < sustain
    return None, False


def decay_metrics(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    event_date: str | date,
    *,
    smooth: int = 3,
    thresholds: Sequence[float] = (0.5, 0.25),
    horizons: Sequence[int] = (7, 14, 21, 30, 60, 90),
    sustain: int = 7,
    peak_search_from: int = -7,
    baseline_days: tuple[int, int] = (-60, -31),
) -> dict[str, Any]:
    """Summarise how fast interest fell after an event.

    - ``peak_*``: the highest raw point at or after ``peak_search_from`` days.
    - ``days_to_{N}pct``: days from the *event* until the ``smooth``-point centred
      rolling mean first stays below N% of its own peak for ``sustain`` points.
      ``None`` means it has not happened inside the data yet.
    - ``retention_d{H}``: smoothed value H days after the event as % of smoothed peak.
    - ``baseline_pct``: median of the ``baseline_days`` range as % of peak, i.e. how
      high "normal" interest was before the hype wave.
    """
    work = align_to_event(df[[date_col, value_col]].dropna(), date_col, event_date)
    work = work.sort_values("days_from_event").reset_index(drop=True)
    if work.empty:
        return {}
    work["smooth"] = (
        work[value_col].rolling(smooth, center=True, min_periods=1).mean() if smooth > 1 else work[value_col]
    )

    candidates = work[work["days_from_event"] >= peak_search_from]
    if candidates.empty:
        candidates = work
    peak_row = candidates.loc[candidates[value_col].idxmax()]
    smooth_peak = float(candidates["smooth"].max()) or 1.0
    peak_off = int(peak_row["days_from_event"])

    out: dict[str, Any] = {
        "event_date": str(_to_ts(event_date).date()),
        "data_start": str(pd.Timestamp(work[date_col].min()).date()),
        "data_end": str(pd.Timestamp(work[date_col].max()).date()),
        "days_observed_after_event": int(work["days_from_event"].max()),
        "peak_date": str(pd.Timestamp(peak_row[date_col]).date()),
        "peak_days_from_event": peak_off,
        "peak_value": float(peak_row[value_col]),
    }

    lo, hi = baseline_days
    base = work[(work["days_from_event"] >= lo) & (work["days_from_event"] <= hi)][value_col]
    out["baseline_pct"] = round(float(base.median()) / smooth_peak * 100, 1) if not base.empty else None

    for frac in thresholds:
        key = f"days_to_{int(frac * 100)}pct"
        off, provisional = _first_sustained_below(
            work["days_from_event"], work["smooth"], frac * smooth_peak, peak_off, sustain
        )
        out[key] = off
        out[f"{key}_provisional"] = provisional

    by_off = work.set_index("days_from_event")["smooth"]
    for h in horizons:
        val = by_off.get(h)
        out[f"retention_d{h}"] = None if val is None or pd.isna(val) else round(float(val) / smooth_peak * 100, 1)
    return out


def biggest_drops(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    *,
    window: int = 3,
    top_n: int = 3,
    after: str | date | None = None,
) -> pd.DataFrame:
    """Largest falls between one rolling window and the next ("the cliffs").

    Compares the mean of each ``window`` points with the mean of the ``window``
    points before it. With monthly data and window=3 this finds the quarters in
    which interest fell the most. ``after`` keeps only drops after a date
    (e.g. the launch), so pre-release dips are ignored.
    """
    work = df[[date_col, value_col]].dropna().copy()
    work[date_col] = pd.to_datetime(work[date_col])
    work = work.sort_values(date_col).reset_index(drop=True)
    roll = work[value_col].rolling(window, min_periods=window).mean()
    prev = roll.shift(window)
    work["before_mean"] = prev.round(1)
    work["after_mean"] = roll.round(1)
    work["change_pct"] = ((roll - prev) / prev.replace(0, pd.NA) * 100).astype(float).round(1)
    # Label each drop by the first point of the "after" window.
    work["drop_starts"] = work[date_col].shift(window - 1)
    if after is not None:
        work = work[work["drop_starts"] >= _to_ts(after)]
    ranked = work.dropna(subset=["change_pct"]).sort_values("change_pct")
    # Keep separate cliffs: skip a drop whose window overlaps one already picked.
    picked: list[int] = []
    for idx in ranked.index:
        if ranked.at[idx, "change_pct"] >= 0:
            break
        if all(abs(idx - p) >= 2 * window for p in picked):
            picked.append(idx)
        if len(picked) >= top_n:
            break
    drops = ranked.loc[picked]
    drops = drops.assign(drop_starts=drops["drop_starts"].dt.strftime("%Y-%m-%d"))
    return drops[["drop_starts", "before_mean", "after_mean", "change_pct"]].reset_index(drop=True)
