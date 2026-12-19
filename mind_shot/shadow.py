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


# ── SNR path-efficiency shadow log (Adaptive SNR & S/R Pro teardown) ──
SNR_BARS = 20
SNR_SMOOTH_MIN = 0.70
SNR_FLOW_MIN = 0.40


def snr_efficiency(candles: Optional[Sequence[Candle]],
                   confirm_idx: Optional[int] = None):
   if not candles:
       return None, "unknown"
   end = len(candles) - 1 if confirm_idx is None else confirm_idx + 1
   closes = [c[C] for c in candles[:end]][-SNR_BARS:]
   if len(closes) < SNR_BARS:
       return None, "unknown"
   path = sum(abs(b - a) for a, b in zip(closes, closes[1:]))
   if path <= 0:
       return None, "unknown"
   value = abs(closes[-1] - closes[0]) / path
   if value >= SNR_SMOOTH_MIN:
       band = "smooth"
   elif value >= SNR_FLOW_MIN:
       band = "flow"
   else:
       band = "noise"
   return round(value, 4), band


__all__ = ["daily_direction", "filter_verdict", "MIN_CLOSED_DAILY_BARS",
           "snr_efficiency", "SNR_BARS", "SNR_SMOOTH_MIN", "SNR_FLOW_MIN"]
