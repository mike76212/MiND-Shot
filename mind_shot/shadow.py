"""
Daily-filter shadow log — record-only, never gates a trade.

Borrowed from the 衡金 Aurum teardown (2026-12-17): a daily-timeframe
direction filter. Instead of adding a second live strategy (which would
fight the one-trade-per-asset rule and muddy attribution right after the
conservative risk fix), every trend trade that actually opens is tagged
with the daily direction at entry and whether the filter WOULD have let
it through. The journal then carries both fields next to the realised
R, so the weekly report can compare pass-group vs would-be-blocked-group
expectancy before anyone decides to enforce the filter for real.

Direction rule (previous CLOSED daily candle, no repaint):
  bullish — close > EMA40 and EMA20 > EMA40
  bearish — close < EMA40 and EMA20 < EMA40
  neutral — anything else (the filter would block both sides)
  unknown — daily data unavailable / too short; never blocks anything,
            the trade proceeds exactly as before and is excluded from
            the pass/blocked comparison.
"""
from __future__ import annotations

from typing import Optional, Sequence

from . import indicators as ind
from .models import C, Candle

MIN_CLOSED_DAILY_BARS = 60  # EMA40 needs history before it means anything


def daily_direction(daily_candles: Optional[Sequence[Candle]]) -> str:
    """Direction from daily candles (oldest→newest, last = still forming)."""
    if not daily_candles:
        return "unknown"
    closed = list(daily_candles[:-1])  # drop the still-forming day
    if len(closed) < MIN_CLOSED_DAILY_BARS:
        return "unknown"
    closes = [c[C] for c in closed]
    ema20 = ind.ema(closes, 20)[-1]
    ema40 = ind.ema(closes, 40)[-1]
    last_close = closes[-1]
    if ema20 is None or ema40 is None:
        return "unknown"
    if last_close > ema40 and ema20 > ema40:
        return "bullish"
    if last_close < ema40 and ema20 < ema40:
        return "bearish"
    return "neutral"


def filter_verdict(side: str, direction: str) -> str:
    """Would the daily filter have let this entry through?

    Returns "pass" / "blocked" / "unknown". Neutral blocks both sides;
    unknown (no daily data) is neither — it must not pollute either group.
    """
    if direction == "unknown":
        return "unknown"
    if (side == "long" and direction == "bullish") or \
            (side == "short" and direction == "bearish"):
        return "pass"
    return "blocked"


__all__ = ["daily_direction", "filter_verdict", "MIN_CLOSED_DAILY_BARS"]
