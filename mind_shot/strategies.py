"""
Five backtested mean-reversion strategies plus four trend-following strategies.

Each mean-reversion rule was selected from a 1,620-config sweep across 30
strategy families and is the single set that clears, simultaneously, on
BTC/ETH 4h: both directions, >=40 trades per 6 months, >60% win rate,
profitable, and surviving an out-of-sample window. The shared edge is "fade
an extreme back toward the mean, ONLY while the market is ranging
(ADX < 25)". See ``Top5-Strategies-Detailed-Playbook.md``.

The trend-following additions (Donchian breakout and EMA pullback, each on
BTC and ETH, 4h, both directions) run in parallel with their own
per-strategy state and journal, so their record is kept separate from the
mean-reversion book. They have NOT been backtested: ``backtest_win_rate``
is 0.0, which the notifier renders as 未回測 and the ML prior treats
neutrally (see ml.base_rate). No win rate is claimed for them.

Signals are computed on a CLOSED bar; the engine acts on the next bar's open. No
indicator here ever reads a future bar.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from . import indicators as ind
from .models import C, H, L, V, Candle, ExitStyle, Side

Num = Optional[float]
Series = Dict[str, List[Num]]


@dataclass(frozen=True)
class Strategy:
    """A self-contained, parameterised rule set (mean-reversion or trend)."""

    id: str
    name: str
    asset: str                       # "BTC" | "ETH"
    timeframe: str                   # "4h"
    source: str                      # key into the indicator series driving entries
    long_below: Optional[float]      # mean-reversion: enter long when source < this
    short_above: Optional[float]     # mean-reversion: enter short when source > this
    adx_max: float                   # mean-reversion range filter: ADX(14) < this
    sl_atr: float                    # stop-loss distance in ATR(14) units
    tp_atr: Optional[float]          # take-profit in ATR units (None = revert exit)
    exit_style: ExitStyle
    backtest_win_rate: float         # playbook figure, for alerts/ML prior; 0 = 未回測
    description: str = ""            # human (zh-TW) one-liner shown in Telegram alerts
    mean_price_key: Optional[str] = None   # series key of the mean (revert target / ML distance)
    revert_level: Optional[float] = None   # source crossing this = "back to the mean" exit
    # --- trend-following extensions (defaults keep mean-reversion behaviour) ---
    kind: str = "mean_reversion"     # mean_reversion | trend_donchian | trend_ema_pullback
    adx_min: Optional[float] = None  # trend filter: only trade when ADX(14) > this
    warmup_bars: int = 0             # no signal before this bar index (EMA50 warm-up)
    stop_key_long: Optional[str] = None    # series key holding the absolute long stop price
    stop_key_short: Optional[str] = None   # series key holding the absolute short stop price
    tp_r_multiple: Optional[float] = None  # take-profit as a multiple of actual risk (R)
    target_key_long: Optional[str] = None  # dynamic exit level shown for longs
    target_key_short: Optional[str] = None  # dynamic exit level shown for shorts

    @property
    def is_trend(self) -> bool:
        return self.kind.startswith("trend_")

    def target_key(self, side: Side) -> Optional[str]:
        """Series key of the dynamic exit/target level for this side."""
        key = self.target_key_long if side == "long" else self.target_key_short
        return key or self.mean_price_key

    def stop_key(self, side: Side) -> Optional[str]:
        return self.stop_key_long if side == "long" else self.stop_key_short

    def entry(self, series: Series, i: int) -> Optional[Side]:
        """Signal on closed bar ``i`` (or None). Pure function of past bars."""
        if i < self.warmup_bars:
            return None  # warm-up: EMA50 / channels not trustworthy yet
        if self.kind == "trend_donchian":
            return self._donchian_entry(series, i)
        if self.kind == "trend_ema_pullback":
            return self._ema_pullback_entry(series, i)
        adx = series["adx"][i]
        value = series[self.source][i]
        if adx is None or value is None or adx >= self.adx_max:
            return None
        if self.long_below is not None and value < self.long_below:
            return Side.LONG
        if self.short_above is not None and value > self.short_above:
            return Side.SHORT
        return None

    def _donchian_entry(self, series: Series, i: int) -> Optional[Side]:
        """Close breaks the prior 20-bar channel, EMA20/50 aligned, ADX > 20."""
        adx = series["adx"][i]
        close = series["close"][i]
        ema20 = series["ema20"][i]
        ema50 = series["ema50"][i]
        high = series["donchian_high"][i]   # highest high of the prior 20 bars
        low = series["donchian_low"][i]     # lowest low of the prior 20 bars
        if None in (adx, close, ema20, ema50, high, low):
            return None
        if self.adx_min is not None and adx <= self.adx_min:
            return None  # ranging market: breakouts are not trusted
        if close > high and ema20 > ema50:
            return Side.LONG
        if close < low and ema20 < ema50:
            return Side.SHORT
        return None

    def _ema_pullback_entry(self, series: Series, i: int) -> Optional[Side]:
        """EMA20/50 set direction; bar dips to EMA20 and closes back through it.

        Long: EMA20 > EMA50, the bar's low touches/crosses EMA20 without
        breaking EMA50 (回踩不破趨勢), and the close reclaims EMA20 on an
        up bar (收盤站回). Short is the mirror. The stop price itself
        (pullback extreme -/+ 0.5*ATR) is precomputed in the series.
        """
        close = series["close"][i]
        open_ = series["open"][i]
        high = series["high"][i]
        low = series["low"][i]
        ema20 = series["ema20"][i]
        ema50 = series["ema50"][i]
        if None in (close, open_, high, low, ema20, ema50):
            return None
        if ema20 > ema50 and low <= ema20 < close and close > open_ and low > ema50:
            stop = series["ema_pullback_long_stop"][i]
            if stop is not None and stop < close:
                return Side.LONG
        if ema20 < ema50 and high >= ema20 > close and close < open_ and high < ema50:
            stop = series["ema_pullback_short_stop"][i]
            if stop is not None and stop > close:
                return Side.SHORT
        return None

    def should_exit(self, series: Series, i: int, side: Side) -> bool:
        """Dynamic (non-bracket) exit check on closed bar ``i``."""
        if self.kind == "trend_donchian":
            # Trailing exit: close back through the opposite 10-bar channel.
            close = series["close"][i]
            if side == "long":
                level = series["donchian_exit_low"][i]
                return level is not None and close < level
            level = series["donchian_exit_high"][i]
            return level is not None and close > level
        if self.exit_style != ExitStyle.REVERT or self.revert_level is None:
            return False
        value = series[self.source][i]
        if value is None:
            return False
        # Long entered below the mean: exit once the source recovers to the level.
        # Short entered above: exit once it falls back to the level.
        return value >= self.revert_level if side == "long" else value <= self.revert_level


def compute_series(candles: Sequence[Candle]) -> Series:
    """Every indicator any strategy needs, aligned 1:1 with ``candles``."""
    closes = [c[C] for c in candles]
    highs = [c[H] for c in candles]
    lows = [c[L] for c in candles]
    opens = [c[0] for c in candles]
    volumes = [c[V] for c in candles]
    atr_values = ind.atr(candles, 14)
    ema20 = ind.ema(closes, 20)
    ema50 = ind.ema(closes, 50)

    def channel(values: List[float], window: int, fn) -> List[Num]:
        # Prior ``window`` bars only (excludes bar i): no look-ahead.
        return [fn(values[i - window:i]) if i >= window else None
                for i in range(len(values))]

    stoch_k, stoch_d = ind.stochastic(candles, 14, 3, 3)
    return {
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "atr": atr_values,
        "adx": ind.adx(candles, 14),
        "rsi2": ind.rsi(closes, 2),
        "rsi14": ind.rsi(closes, 14),
        "vwap": ind.rolling_vwap(candles, 20),
        "vwap_dev_pct": ind.vwap_dev_pct(candles, 20),
        "sma20": ind.sma(closes, 20),
        "zscore": ind.zscore(closes, 20),
        "stoch_k": stoch_k,
        "stoch_d": stoch_d,
        "volume": volumes,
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
            description=(
                "趨勢跟隨：4小時收盤突破前20根高低點，EMA20與EMA50同向排列"
                "且ADX大於20才進場；停損2倍ATR，反向10根通道移動停利，"
                "遠端停利6倍ATR（3倍風險報酬）封頂。未回測，成績分開累積。"),
            source="trend_strength_atr", long_below=None, short_above=None,
            adx_max=999.0, sl_atr=2.0, tp_atr=6.0,
            # REVERT-style dynamic exit = 10-bar trailing channel; tp_atr is
            # only a far cap (3R) so the payoff stays > 1 when it triggers.
            exit_style=ExitStyle.REVERT, backtest_win_rate=0.0,
            mean_price_key="ema50", kind="trend_donchian", adx_min=20.0,
            warmup_bars=60, target_key_long="donchian_exit_low",
            target_key_short="donchian_exit_high",
        ))
        out.append(Strategy(
            id=f"{asset.lower()}_trend_ema_pullback_4h",
            name="趨勢・EMA回踩", asset=asset, timeframe="4h",
            description=(
                "趨勢跟隨：EMA20與EMA50定方向，價格回踩EMA20不破趨勢、"
                "收盤站回EMA20順勢進場；停損放回踩低高點外加0.5倍ATR緩衝，"
                "停利2倍風險報酬。未回測，成績分開累積。"),
            source="trend_strength_atr", long_below=None, short_above=None,
            adx_max=999.0,
            # sl_atr/tp_atr are nominal R units (1R stop, 2R target) for the
            # breakeven maths; the real stop price comes from stop_key_* and
            # the real target is tp_r_multiple x actual risk (see trading.py).
            sl_atr=1.0, tp_atr=2.0,
            exit_style=ExitStyle.BRACKET, backtest_win_rate=0.0,
            mean_price_key="ema20", kind="trend_ema_pullback",
            warmup_bars=60, stop_key_long="ema_pullback_long_stop",
            stop_key_short="ema_pullback_short_stop", tp_r_multiple=2.0,
        ))
    return out


STRATEGIES: List[Strategy] = [
    Strategy(
        id="eth_vwap_bracket_4h", name="VWAP乖離・固定停利", asset="ETH", timeframe="4h",
        description="ETH 跌到比20根VWAP低3.2%以上（或漲高3.2%以上）就逆勢進場，賭價格拉回VWAP；固定停利停損。",
        source="vwap_dev_pct", long_below=-3.2, short_above=3.2, adx_max=25.0,
        sl_atr=1.2, tp_atr=1.6, exit_style=ExitStyle.BRACKET, backtest_win_rate=0.71,
    ),
    Strategy(
        id="eth_rsi2_revert_4h", name="RSI極端・回歸出場", asset="ETH", timeframe="4h",
        description="ETH 的RSI(2)跌到8以下（極度超賣）做多、衝到92以上做空，RSI回到50就出場。",
        source="rsi2", long_below=8.0, short_above=92.0, adx_max=25.0,
        sl_atr=1.0, tp_atr=None, exit_style=ExitStyle.REVERT, backtest_win_rate=0.70,
        mean_price_key="sma20", revert_level=50.0,
    ),
    Strategy(
        id="eth_vwap_revert_4h", name="VWAP乖離・回歸出場", asset="ETH", timeframe="4h",
        description="ETH 偏離20根VWAP達3.5%就逆勢進場，價格回到VWAP附近就出場。",
        source="vwap_dev_pct", long_below=-3.5, short_above=3.5, adx_max=25.0,
        sl_atr=1.0, tp_atr=None, exit_style=ExitStyle.REVERT, backtest_win_rate=0.69,
        mean_price_key="vwap", revert_level=0.0,
    ),
    Strategy(
        id="eth_stoch_revert_4h", name="隨機指標・回歸出場", asset="ETH", timeframe="4h",
        description="ETH 隨機指標跌到5以下做多、衝到95以上做空，回到50就出場。",
        source="stoch_k", long_below=5.0, short_above=95.0, adx_max=25.0,
        sl_atr=1.0, tp_atr=None, exit_style=ExitStyle.REVERT, backtest_win_rate=0.68,
        mean_price_key="sma20", revert_level=50.0,
    ),
    Strategy(
        id="btc_zscore_revert_4h", name="Z分數・回歸出場", asset="BTC", timeframe="4h",
        description="BTC 偏離20根均線達2.5個標準差就逆勢進場，Z分數回到0就出場。",
        source="zscore", long_below=-2.5, short_above=2.5, adx_max=25.0,
        sl_atr=1.0, tp_atr=None, exit_style=ExitStyle.REVERT, backtest_win_rate=0.67,
        mean_price_key="sma20", revert_level=0.0,
    ),
] + _trend_strategies()

STRATEGY_BY_ID: Dict[str, Strategy] = {s.id: s for s in STRATEGIES}
