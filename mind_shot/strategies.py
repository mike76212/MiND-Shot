"""
Strategy definitions — the single source of truth for the whole engine.

Mean-reversion strategies, reverse-engineered from the Top-5 playbook
(a 1,620-config sweep on BTC/ETH 4h). Each enabled one fades an extreme back
toward the mean *only while the market is ranging* (ADX(14) < 20). The RSI-2
and Stochastic bracket strategies are disabled for new entries (their state and
journal are retained, and any already-open trade is still managed to exit).
Entry signals are computed on a CLOSED bar; execution is the next bar's open (see trading.py).

Four trend-following strategies run alongside them (Donchian breakout and
EMA pullback, each on BTC and ETH, 4h, both directions). They share the
same Strategy interface, state, journal, cooldown and demo-order machinery,
so their record is kept separate per strategy id. They have NOT been
backtested: ``backtest_win_rate`` is 0.0, rendered as 未回測 in alerts and
treated neutrally by the ML prior. No win rate is claimed for them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from . import indicators as ind
from .models import C, H, L, V, Candle, ExitStyle, Side

Series = Dict[str, List[Optional[float]]]


@dataclass(frozen=True)
class Strategy:
    """One strategy: a pure entry rule plus its exit geometry."""

    id: str
    name: str
    asset: str                       # "BTC" | "ETH"
    timeframe: str                   # "4h"
    source: str                      # indicator series key driving the entry
    long_below: Optional[float]      # mean-reversion: long when source < this
    short_above: Optional[float]     # mean-reversion: short when source > this
    adx_max: float                   # mean-reversion range filter (ADX < adx_max)
    exit_style: ExitStyle
    sl_atr: float                    # hard stop distance in ATR(14) units
    tp_atr: Optional[float] = None   # bracket take-profit in ATR units
    revert_level: float = 0.0        # source crossing this = revert exit
    mean_price_key: Optional[str] = None  # series key of the mean price
    backtest_win_rate: float = 0.0   # playbook figure (percent); 0 = 未回測
    description: str = ""            # zh-TW one-liner for Telegram alerts
    # --- trend-following extensions (defaults keep mean-reversion behaviour) ---
    kind: str = "mean_reversion"     # mean_reversion | trend_donchian | trend_ema_pullback
    adx_min: Optional[float] = None  # trend filter: ADX(14) > adx_min
    warmup_bars: int = 0             # no signal before this bar index
    stop_key_long: Optional[str] = None    # series key: absolute long stop price
    stop_key_short: Optional[str] = None   # series key: absolute short stop price
    tp_r_multiple: Optional[float] = None  # take-profit as multiple of risk (R)
    target_key_long: Optional[str] = None   # dynamic exit level for longs
    target_key_short: Optional[str] = None  # dynamic exit level for shorts
    enabled: bool = True             # False = no new entries; exits still managed

    @property
    def is_trend(self) -> bool:
        return self.kind.startswith("trend_")

    def target_key(self, side: Side) -> Optional[str]:
        """Series key of the dynamic exit/target level for this side."""
        key = self.target_key_long if side == Side.LONG else self.target_key_short
        return key or self.mean_price_key

    def stop_key(self, side: Side) -> Optional[str]:
        return self.stop_key_long if side == Side.LONG else self.stop_key_short

    def entry(self, series: Series, i: int) -> Optional[Side]:
        """Signal on closed bar ``i``, or None. Pure function of bars <= i."""
        if not self.enabled or i < self.warmup_bars:
            return None  # disabled, or warm-up: EMA50 / channels not trustworthy yet
        if self.kind == "trend_donchian":
            return self._donchian_entry(series, i)
        if self.kind == "trend_ema_pullback":
            return self._ema_pullback_entry(series, i)
        adx_v = series["adx"][i]
        v = series[self.source][i]
        if adx_v is None or v is None or adx_v >= self.adx_max:
            return None
        if self.long_below is not None and v < self.long_below:
            return Side.LONG
        if self.short_above is not None and v > self.short_above:
            return Side.SHORT
        return None

    def _donchian_entry(self, series: Series, i: int) -> Optional[Side]:
        """Close breaks the prior 20-bar channel, EMA20/50 aligned, ADX > 20."""
        adx_v = series["adx"][i]
        close = series["closes"][i]
        ema20 = series["ema20"][i]
        ema50 = series["ema50"][i]
        high = series["donchian_high"][i]  # highest high of prior 20 bars
        low = series["donchian_low"][i]    # lowest low of prior 20 bars
        if None in (adx_v, close, ema20, ema50, high, low):
            return None
        if self.adx_min is not None and adx_v <= self.adx_min:
            return None  # ranging market: breakouts are not trusted
        if close > high and ema20 > ema50:
            return Side.LONG
        if close < low and ema20 < ema50:
            return Side.SHORT
        return None

    def _ema_pullback_entry(self, series: Series, i: int) -> Optional[Side]:
        """EMA20/50 set direction; price pulls back to EMA20 and closes back.

        Long: EMA20 > EMA50, the bar's low touches EMA20 without breaking
        EMA50 (回踩不破趨勢), and the close reclaims EMA20 (收盤站回).
        Short is the mirror. Stop prices (pullback extreme -/+ 0.5xATR)
        are precomputed in the series; see trading._stop_price.
        """
        close = series["closes"][i]
        high = series["highs"][i]
        low = series["lows"][i]
        ema20 = series["ema20"][i]
        ema50 = series["ema50"][i]
        if None in (close, high, low, ema20, ema50):
            return None
        if ema20 > ema50 and low <= ema20 < close and low > ema50:
            stop = series["ema_pullback_long_stop"][i]
            if stop is not None and stop < close:
                return Side.LONG
        if ema20 < ema50 and high >= ema20 > close and high < ema50:
            stop = series["ema_pullback_short_stop"][i]
            if stop is not None and stop > close:
                return Side.SHORT
        return None

    def should_exit(self, series: Series, i: int, side: Side) -> bool:
        """Dynamic (non-bracket) exit on closed bar ``i``."""
        if self.kind == "trend_donchian":
            # Trailing exit: close back through the opposite 10-bar channel.
            close = series["closes"][i]
            if side == Side.LONG:
                level = series["donchian_exit_low"][i]
                return level is not None and close < level
            level = series["donchian_exit_high"][i]
            return level is not None and close > level
        if self.exit_style is ExitStyle.BRACKET:
            return False
        v = series[self.source][i]
        if v is None:
            return False
        if side == Side.LONG:
            return v >= self.revert_level
        return v <= self.revert_level

    @property
    def pair(self) -> tuple[str, str]:
        return (self.asset, self.timeframe)


def compute_series(candles: Sequence[Candle]) -> Series:
    """Compute every indicator series any strategy needs (index-aligned)."""
    highs = [c[H] for c in candles]
    lows = [c[L] for c in candles]
    closes = [c[C] for c in candles]
    vols = [c[V] for c in candles]
    atr_values = ind.atr(highs, lows, closes, 14)
    ema20 = ind.ema(closes, 20)
    ema50 = ind.ema(closes, 50)

    def channel(values: List[float], window: int, fn) -> List[Optional[float]]:
        # Prior ``window`` bars only (excludes bar i): no look-ahead.
        return [fn(values[i - window:i]) if i >= window else None
                for i in range(len(values))]

    return {
        "highs": highs,
        "lows": lows,
        "closes": closes,
        "vols": vols,
        "atr": atr_values,
        "adx": ind.adx(highs, lows, closes, 14),
        "rsi2": ind.rsi(closes, 2),
        "rsi14": ind.rsi(closes, 14),
        "stoch_k": ind.stochastic_k(highs, lows, closes, 14),
        "zscore": ind.zscore(closes, 20),
        "vwap_z": ind.vwap_deviation_z(highs, lows, closes, vols, 20),
        # mean-reversion exit anchors (actual prices, for target display)
        "vwap": ind.rolling_vwap(highs, lows, closes, vols, 20),
        "sma20": ind.sma(closes, 20),
        # --- trend-following series ---
        "ema20": ema20,
        "ema50": ema50,
        "donchian_high": channel(highs, 20, max),
        "donchian_low": channel(lows, 20, min),
        "donchian_exit_high": channel(highs, 10, max),
        "donchian_exit_low": channel(lows, 10, min),
        "ema_pullback_long_stop": [
            low - 0.5 * a if a is not None else None
            for low, a in zip(lows, atr_values)],
        "ema_pullback_short_stop": [
            high + 0.5 * a if a is not None else None
            for high, a in zip(highs, atr_values)],
        # Signed EMA alignment in ATR units; the trend strategies' ``source``
        # (dashboard distance display only — entries use the rules above).
        "trend_strength_atr": [
            (fast - slow) / a if a else None
            for fast, slow, a in zip(ema20, ema50, atr_values)],
    }


def _trend_strategies() -> List[Strategy]:
    """Trend-following book: Donchian breakout + EMA pullback, BTC and ETH.

    Both are 4h and two-sided, warm up for 60 bars (EMA50), and carry
    ``backtest_win_rate=0.0`` = 未回測 until a real backtest exists.
    ``adx_max`` is effectively open (999): the trend filter is ``adx_min``
    (Donchian) / EMA alignment (pullback), not the mean-reversion ADX cap.
    """
    out: List[Strategy] = []
    for asset in ("BTC", "ETH"):
        out.append(Strategy(
            id=f"{asset.lower()}_trend_donchian_4h",
            name="趨勢・Donchian突破", asset=asset, timeframe="4h",
            source="trend_strength_atr", long_below=None, short_above=None,
            adx_max=999.0, exit_style=ExitStyle.REVERT, sl_atr=2.0,
            # REVERT-style dynamic exit = opposite 10-bar trailing channel;
            # tp_atr is only a far cap (6xATR = 3R) so payoff stays > 1.
            tp_atr=6.0, mean_price_key="ema50", backtest_win_rate=0.0,
            description=(
                "趨勢跟隨：4小時收盤突破前20根高低點，EMA20與EMA50同向排列"
                "且ADX大於20才進場；停損2倍ATR，反向10根通道移動停利，"
                "遠端停利6倍ATR（3倍風險報酬）封頂。未回測，成績分開累積。"),
            kind="trend_donchian", adx_min=20.0, warmup_bars=60,
            target_key_long="donchian_exit_low",
            target_key_short="donchian_exit_high",
        ))
        out.append(Strategy(
            id=f"{asset.lower()}_trend_ema_pullback_4h",
            name="趨勢・EMA回踩", asset=asset, timeframe="4h",
            source="trend_strength_atr", long_below=None, short_above=None,
            adx_max=999.0, exit_style=ExitStyle.BRACKET,
            # sl_atr/tp_atr are nominal R units (1R stop, 2R target) for the
            # breakeven maths; the real stop price comes from stop_key_* and
            # the real target is tp_r_multiple x actual risk (trading.py).
            sl_atr=1.0, tp_atr=2.0,
            mean_price_key="ema20", backtest_win_rate=0.0,
            description=(
                "趨勢跟隨：EMA20與EMA50定方向，價格回踩EMA20不破趨勢、"
                "收盤站回EMA20順勢進場；停損放回踩低高點外加0.5倍ATR緩衝，"
                "停利2倍風險報酬。未回測，成績分開累積。"),
            kind="trend_ema_pullback", warmup_bars=60,
            stop_key_long="ema_pullback_long_stop",
            stop_key_short="ema_pullback_short_stop", tp_r_multiple=2.0,
        ))
    return out


STRATEGIES: List[Strategy] = [
    Strategy(
        id="vwap_bracket_eth", name="VWAP均值回歸（區間單）",
        asset="ETH", timeframe="4h", source="vwap_z",
        long_below=-2.0, short_above=2.0, adx_max=20.0,
        exit_style=ExitStyle.BRACKET, sl_atr=1.5, tp_atr=0.75,
        backtest_win_rate=78.4,
        description="ETH 價格偏離 VWAP(20) 約2個標準差、且在盤整區間（ADX<20）時逆勢進場，賭價格拉回 VWAP；固定停利停損。",
    ),
    Strategy(
        id="rsi2_bracket_eth", name="RSI-2 超賣反彈（區間單）",
        asset="ETH", timeframe="4h", source="rsi2",
        long_below=10.0, short_above=90.0, adx_max=20.0,
        exit_style=ExitStyle.BRACKET, sl_atr=1.5, tp_atr=0.75,
        backtest_win_rate=72.3, enabled=False,
        description="（已停用新進場）ETH 的 RSI(2) 跌破10（超賣）或衝破90（超買）、且在盤整區間時逆勢進場，賭短線反彈；固定停利停損。",
    ),
    Strategy(
        id="vwap_revert_eth", name="VWAP均值回歸（回歸單）",
        asset="ETH", timeframe="4h", source="vwap_z",
        long_below=-2.0, short_above=2.0, adx_max=20.0,
        exit_style=ExitStyle.REVERT, sl_atr=2.0, tp_atr=None,
        revert_level=0.0, mean_price_key="vwap",
        backtest_win_rate=70.0,
        description="ETH 價格偏離 VWAP(20) 約2個標準差、且在盤整區間（ADX<20）時逆勢進場；價格回到 VWAP 就出場（不設固定停利）。",
    ),
    Strategy(
        id="stoch_bracket_eth", name="隨機指標均值回歸（區間單）",
        asset="ETH", timeframe="4h", source="stoch_k",
        long_below=20.0, short_above=80.0, adx_max=20.0,
        exit_style=ExitStyle.BRACKET, sl_atr=2.0, tp_atr=0.75,
        backtest_win_rate=75.9, enabled=False,
        description="（已停用新進場）ETH 隨機指標 %K(14) 跌破20或衝破80、且在盤整區間時逆勢進場，賭價格反轉；固定停利停損。",
    ),
    Strategy(
        id="zscore_revert_btc", name="Z值均值回歸（回歸單）",
        asset="BTC", timeframe="4h", source="zscore",
        long_below=-1.5, short_above=1.5, adx_max=20.0,
        exit_style=ExitStyle.REVERT, sl_atr=3.0, tp_atr=None,
        revert_level=0.0, mean_price_key="sma20",
        backtest_win_rate=65.1,
        description="BTC 價格偏離 SMA(20) 達1.5個標準差、且在盤整區間（ADX<20）時逆勢進場；價格回到均線就出場（不設固定停利）。",
    ),
] + _trend_strategies()

STRATEGY_BY_ID: Dict[str, Strategy] = {s.id: s for s in STRATEGIES}


def strategies_for(asset: str, timeframe: str) -> List[Strategy]:
    return [s for s in STRATEGIES if s.asset == asset and s.timeframe == timeframe]


def active_pairs() -> List[tuple[str, str]]:
    """Distinct (asset, timeframe) pairs the engine must fetch candles for."""
    seen: List[tuple[str, str]] = []
    for s in STRATEGIES:
        if s.pair not in seen:
            seen.append(s.pair)
    return seen


__all__ = ["Strategy", "STRATEGIES", "STRATEGY_BY_ID", "compute_series",
           "strategies_for", "active_pairs"]
