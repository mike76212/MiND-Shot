"""
Spike shadow log — record-only, never gates or places a trade.

Motivation (2026-12-23): an overnight BTC spike stopped out a trend
short (-1R) and the 4h strategies structurally cannot react to a
15-minute move. Before anyone builds a spike strategy, this log
measures what actually happens after spikes: every detected spike
(up AND down, so follow-through asymmetry is visible) is recorded
with its trigger move and volume ratio, then later polls backfill
the price 1h / 4h / 24h after the trigger. The weekly report can
then answer "does chasing / fading a spike have expectancy?" from
data instead of from one memorable night.

Detection (last CLOSED 15m candle; the still-forming candle is
excluded so volume is complete):
  ret_15m = close / previous close - 1
  ret_60m = close / close 4 bars ago - 1
  vol_ratio = bar volume / median volume of the previous 20 bars
A spike fires when |ret_15m| or |ret_60m| clears the per-asset
threshold AND vol_ratio >= SPIKE_VOL_RATIO_MIN. Thresholds are
INITIAL, UNBACKTESTED values picked from typical BTC/ETH 15m
volatility (ETH moves roughly 1.5x BTC); they exist to collect a
sample, not because they are proven optimal.

Same asset + direction within SPIKE_DEDUPE_SEC is one event, so a
single move counted across several polls does not inflate the
sample. Events live in gs["shadow_spikes"] (capped, oldest dropped)
beside the journal; nothing here touches entries, exits, sizing,
notifications, or demo orders. Any failure degrades to "no record".
"""
from __future__ import annotations

import statistics
import time
from typing import Any, Dict, List, Optional, Sequence

# Candle tuple indices: (open_time_s, open, high, low, close, volume).
_T, _C, _V = 0, 4, 5
BAR_SEC = 900  # 15m

# asset -> (15m threshold, 60m threshold) as fractions. Unbacktested.
SPIKE_THRESHOLDS = {
    "BTC": (0.012, 0.020),
    "ETH": (0.018, 0.030),
}
SPIKE_VOL_RATIO_MIN = 2.0
SPIKE_VOL_BASELINE_BARS = 20
SPIKE_DEDUPE_SEC = 4 * 3600
SPIKE_CAP = 200
SPIKE_HORIZONS = (("1h", 3600), ("4h", 4 * 3600), ("24h", 24 * 3600))


def detect_spike(asset: str, candles: Optional[Sequence]) -> Optional[Dict[str, Any]]:
    """Return a spike event dict from 15m candles, or None.

    ``candles`` is oldest->newest with the final candle still forming
    (same convention as the rest of the engine). Needs at least
    SPIKE_VOL_BASELINE_BARS + 5 closed bars.
    """
    thresholds = SPIKE_THRESHOLDS.get(asset)
    if thresholds is None or not candles:
        return None
    closed = list(candles[:-1])
    if len(closed) < SPIKE_VOL_BASELINE_BARS + 5:
        return None
    bar = closed[-1]
    prev_close = closed[-2][_C]
    hour_ago_close = closed[-5][_C]
    if prev_close <= 0 or hour_ago_close <= 0 or bar[_C] <= 0:
        return None
    ret_15m = bar[_C] / prev_close - 1.0
    ret_60m = bar[_C] / hour_ago_close - 1.0
    baseline = [c[_V] for c in closed[-1 - SPIKE_VOL_BASELINE_BARS:-1]]
    median_vol = statistics.median(baseline) if baseline else 0.0
    if median_vol <= 0:
        return None
    vol_ratio = bar[_V] / median_vol
    thr_15m, thr_60m = thresholds
    if vol_ratio < SPIKE_VOL_RATIO_MIN:
        return None
    if abs(ret_15m) < thr_15m and abs(ret_60m) < thr_60m:
        return None
    direction = "up" if (ret_15m if abs(ret_15m) >= thr_15m else ret_60m) > 0 else "down"
    event: Dict[str, Any] = {
        "asset": asset,
        "direction": direction,
        # Trigger time = close time of the spike bar.
        "ts": int(bar[_T]) + BAR_SEC,
        "price": bar[_C],
        "ret_15m_pct": round(ret_15m * 100, 4),
        "ret_60m_pct": round(ret_60m * 100, 4),
        "vol_ratio": round(vol_ratio, 3),
    }
    for label, _ in SPIKE_HORIZONS:
        event[f"price_{label}"] = None
        event[f"ret_{label}_pct"] = None
        event[f"dir_ret_{label}_pct"] = None
    return event


def _backfill(events: List[Dict[str, Any]], asset: str,
              latest_price: float, now_ts: float) -> None:
    """Fill 1h/4h/24h follow-up fields whose horizon has elapsed."""
    if latest_price <= 0:
        return
    for event in events:
        if event.get("asset") != asset or not event.get("price"):
            continue
        sign = 1.0 if event.get("direction") == "up" else -1.0
        for label, horizon in SPIKE_HORIZONS:
            if event.get(f"price_{label}") is not None:
                continue
            if now_ts >= event["ts"] + horizon:
                ret = latest_price / event["price"] - 1.0
                event[f"price_{label}"] = latest_price
                event[f"ret_{label}_pct"] = round(ret * 100, 4)
                event[f"dir_ret_{label}_pct"] = round(sign * ret * 100, 4)


def update_spike_shadow(gs: Dict[str, Any], asset: str,
                        candles: Optional[Sequence],
                        now_ts: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """One poll for one asset: backfill old events, maybe record a new one.

    Returns the newly recorded event, or None. Mutates only
    gs["shadow_spikes"]; safe on old state files without the key.
    """
    if not candles:
        return None
    now = time.time() if now_ts is None else now_ts
    events = gs.setdefault("shadow_spikes", [])
    _backfill(events, asset, candles[-1][_C], now)
    event = detect_spike(asset, candles)
    if event is None:
        return None
    for old in events:
        if (old.get("asset") == asset
                and old.get("direction") == event["direction"]
                and abs(event["ts"] - old.get("ts", 0)) < SPIKE_DEDUPE_SEC):
            return None
    events.append(event)
    if len(events) > SPIKE_CAP:
        del events[:-SPIKE_CAP]
    return event


__all__ = ["detect_spike", "update_spike_shadow", "SPIKE_THRESHOLDS",
           "SPIKE_VOL_RATIO_MIN", "SPIKE_VOL_BASELINE_BARS",
           "SPIKE_DEDUPE_SEC", "SPIKE_CAP", "SPIKE_HORIZONS"]
