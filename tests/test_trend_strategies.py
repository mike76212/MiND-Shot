"""Trend-following strategies: Donchian breakout + EMA pullback (BTC/ETH 4h)."""
import unittest

from mind_shot import engine, notifier
from mind_shot.models import Side
from mind_shot.strategies import STRATEGY_BY_ID, compute_series
from mind_shot.trading import Trade, open_trade


def candles_from_closes(closes, spread=0.4):
    out = []
    prev = closes[0]
    for i, close in enumerate(closes):
        out.append((i * 14400, prev, max(prev, close) + spread,
                    min(prev, close) - spread, close, 100.0))
        prev = close
    return out


class TestDonchianBreakout(unittest.TestCase):
    def setUp(self):
        self.strat = STRATEGY_BY_ID["btc_trend_donchian_4h"]

    def test_long_breakout_entry(self):
        closes = [100.0 + i * 0.5 for i in range(80)]
        series = compute_series(candles_from_closes(closes))
        self.assertGreater(series["adx"][-1], 20.0)
        self.assertGreater(series["ema20"][-1], series["ema50"][-1])
        self.assertGreater(closes[-1], series["donchian_high"][-1])
        self.assertEqual(self.strat.entry(series, 79), Side.LONG)

    def test_short_breakout_entry(self):
        closes = [200.0 - i * 0.5 for i in range(80)]
        series = compute_series(candles_from_closes(closes))
        self.assertGreater(series["adx"][-1], 20.0)
        self.assertLess(series["ema20"][-1], series["ema50"][-1])
        self.assertLess(closes[-1], series["donchian_low"][-1])
        self.assertEqual(self.strat.entry(series, 79), Side.SHORT)

    def test_ranging_adx_filter_blocks_breakout(self):
        # Flat market, then one jump through the channel: ADX stays <= 20.
        closes = [100.0] * 79 + [105.0]
        series = compute_series(candles_from_closes(closes))
        self.assertGreater(closes[-1], series["donchian_high"][-1])
        self.assertLessEqual(series["adx"][-1], 20.0)
        self.assertIsNone(self.strat.entry(series, 79))

    def test_warmup_insufficient_data_no_signal(self):
        closes = [100.0 + i * 0.5 for i in range(30)]
        series = compute_series(candles_from_closes(closes))
        self.assertIsNone(series["donchian_high"][10])
        self.assertIsNone(self.strat.entry(series, 29))

    def test_trailing_channel_exit(self):
        series = {"closes": [90.0], "donchian_exit_low": [95.0],
                  "donchian_exit_high": [110.0]}
        self.assertTrue(self.strat.should_exit(series, 0, Side.LONG))
        self.assertFalse(self.strat.should_exit(series, 0, Side.SHORT))

    def test_open_trade_geometry(self):
        closes = [100.0 + i * 0.5 for i in range(80)]
        candles = candles_from_closes(closes)
        candles.append((80 * 14400, 140.0, 140.4, 139.6, 140.0, 100.0))
        series = compute_series(candles)
        trade = open_trade(self.strat, candles, 79, series, {})
        self.assertIsNotNone(trade)
        self.assertEqual(trade.side, "long")
        # 2xATR stop, 6xATR far cap = 3R payoff; target = 10-bar exit channel.
        self.assertAlmostEqual(trade.tp - trade.entry,
                               3.0 * (trade.entry - trade.sl))
        self.assertEqual(trade.target, series["donchian_exit_low"][79])


class TestEmaPullback(unittest.TestCase):
    def setUp(self):
        self.strat = STRATEGY_BY_ID["eth_trend_ema_pullback_4h"]

    def _pullback_candles(self):
        closes = [100.0 + i * 0.5 for i in range(79)]
        candles = candles_from_closes(closes)
        # Pullback bar: dips to EMA20 (low 133) but closes back above it.
        candles.append((79 * 14400, 136.0, 137.0, 133.0, 136.5, 100.0))
        return candles

    def test_pullback_long_entry(self):
        candles = self._pullback_candles()
        series = compute_series(candles)
        self.assertGreater(series["ema20"][-1], series["ema50"][-1])
        self.assertLessEqual(133.0, series["ema20"][-1])
        self.assertGreater(136.5, series["ema20"][-1])
        self.assertEqual(self.strat.entry(series, 79), Side.LONG)

    def test_pullback_short_entry(self):
        closes = [200.0 - i * 0.5 for i in range(79)]
        candles = candles_from_closes(closes)
        candles.append((79 * 14400, 164.0, 167.0, 163.0, 163.5, 100.0))
        series = compute_series(candles)
        self.assertLess(series["ema20"][-1], series["ema50"][-1])
        self.assertEqual(self.strat.entry(series, 79), Side.SHORT)

    def test_warmup_insufficient_data_no_signal(self):
        candles = self._pullback_candles()[:30]
        series = compute_series(candles)
        self.assertIsNone(self.strat.entry(series, 29))

    def test_open_trade_stop_and_2r_target(self):
        candles = self._pullback_candles()
        candles.append((80 * 14400, 136.8, 137.2, 136.4, 137.0, 100.0))
        series = compute_series(candles)
        trade = open_trade(self.strat, candles, 79, series, {})
        self.assertIsNotNone(trade)
        # Stop below pullback low (133) by 0.5xATR buffer; target = 2R.
        self.assertLess(trade.sl, 133.0)
        self.assertAlmostEqual(trade.tp - trade.entry,
                               2.0 * (trade.entry - trade.sl))


class TestTrendRegistryAndAlerts(unittest.TestCase):
    def test_trend_strategies_unbacktested_and_named(self):
        for sid in ("btc_trend_donchian_4h", "eth_trend_donchian_4h",
                    "btc_trend_ema_pullback_4h", "eth_trend_ema_pullback_4h"):
            strat = STRATEGY_BY_ID[sid]
            self.assertIn("趨勢", strat.name)
            self.assertEqual(strat.backtest_win_rate, 0.0)  # 未回測，不編造
            self.assertEqual(strat.timeframe, "4h")
            self.assertTrue(strat.is_trend)

    def test_entry_alert_distinguishes_trend_and_unbacktested(self):
        strat = STRATEGY_BY_ID["btc_trend_donchian_4h"]
        trade = Trade(strategy_id=strat.id, asset="BTC", tf="4h", side="long",
                      entry=100.0, init_sl=96.0, sl=96.0, tp=112.0,
                      exit_style="revert", opened_bar=80, last_bar=79,
                      ml_snap={}, target=94.0)
        _payload, html = notifier.entry_alert(trade, strat, ml_conf=0.6, adx=30.0)
        self.assertIn("趨勢・Donchian突破", html)
        self.assertIn("趨勢單做多", html)
        self.assertIn("未回測", html)
        self.assertIn("趨勢確認", html)
        self.assertIn("移動停利", html)

    def test_open_trades_reads_full_state_for_merge_protection(self):
        trade = Trade(strategy_id="btc_trend_donchian_4h", asset="BTC", tf="4h",
                      side="long", entry=100.0, init_sl=96.0, sl=96.0, tp=112.0,
                      exit_style="revert", opened_bar=80, last_bar=79,
                      ml_snap={}, target=94.0)
        state = {
            "__global__": {"daily_r": 0.0},
            "btc_trend_donchian_4h": {"active_trade": trade.to_dict()},
            "zscore_revert_btc": {"active_trade": None},
        }
        open_trades = engine._open_trades(state)
        self.assertEqual(len(open_trades), 1)
        self.assertEqual(open_trades[0].asset, "BTC")
        self.assertEqual(open_trades[0].side, "long")
        self.assertEqual(engine._open_trades(
            state, exclude_id="btc_trend_donchian_4h"), [])


if __name__ == "__main__":
    unittest.main()
