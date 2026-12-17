"""Unit tests for the strategy registry and entry/exit logic."""
import unittest

from mind_shot.models import ExitStyle, Side
from mind_shot.strategies import (
    STRATEGIES,
    STRATEGY_BY_ID,
    active_pairs,
    strategies_for,
)


class TestRegistry(unittest.TestCase):
    def test_exactly_nine_strategies(self):
        self.assertEqual(len(STRATEGIES), 9)

    def test_unique_ids(self):
        ids = [s.id for s in STRATEGIES]
        self.assertEqual(len(ids), len(set(ids)))

    def test_pairs(self):
        self.assertIn(("ETH", "4h"), active_pairs())
        self.assertIn(("BTC", "4h"), active_pairs())
        self.assertEqual(len(strategies_for("ETH", "4h")), 6)
        self.assertEqual(len(strategies_for("BTC", "4h")), 3)

    def test_bracket_strategies_have_tp(self):
        for s in STRATEGIES:
            if s.exit_style is ExitStyle.BRACKET:
                self.assertIsNotNone(s.tp_atr)
            else:
                self.assertTrue(s.tp_atr is None or s.is_trend)  # Donchian 遠端停利封頂
                self.assertIsNotNone(s.mean_price_key)


class _StubSeries(dict):
    """Minimal series with a single index 0 for entry/exit unit testing."""


def _series(source_key, value, adx, mean_key=None, mean_val=None):
    s = {"adx": [adx], source_key: [value]}
    if mean_key:
        s[mean_key] = [mean_val]
    return s


class TestEntryExit(unittest.TestCase):
    def setUp(self):
        self.vwap = STRATEGY_BY_ID["vwap_bracket_eth"]
        self.zrev = STRATEGY_BY_ID["zscore_revert_btc"]

    def test_entry_long_when_below_threshold_and_adx_ok(self):
        s = _series("vwap_z", -2.5, adx=19.9)
        self.assertIs(self.vwap.entry(s, 0), Side.LONG)

    def test_entry_short_when_above_threshold(self):
        s = _series("vwap_z", 2.5, adx=19.9)
        self.assertIs(self.vwap.entry(s, 0), Side.SHORT)

    def test_no_entry_when_adx_too_high(self):
        s = _series("vwap_z", -2.5, adx=30)   # trending → gated out
        self.assertIsNone(self.vwap.entry(s, 0))

    def test_no_entry_inside_band(self):
        s = _series("vwap_z", -1.0, adx=19.9)
        self.assertIsNone(self.vwap.entry(s, 0))

    def test_no_entry_on_none(self):
        s = _series("vwap_z", None, adx=19.9)
        self.assertIsNone(self.vwap.entry(s, 0))

    def test_revert_exit_long_when_back_to_mean(self):
        s = _series("zscore", 0.1, adx=20)   # z>=0 → exit a long
        self.assertTrue(self.zrev.should_exit(s, 0, Side.LONG))

    def test_revert_no_exit_while_below_mean(self):
        s = _series("zscore", -1.0, adx=20)
        self.assertFalse(self.zrev.should_exit(s, 0, Side.LONG))

    def test_bracket_never_signal_exits(self):
        s = _series("vwap_z", 0.0, adx=20)
        self.assertFalse(self.vwap.should_exit(s, 0, Side.LONG))


if __name__ == "__main__":
    unittest.main()


class TestConservativeFix(unittest.TestCase):
    def test_disabled_strategies_never_enter(self):
        rsi = STRATEGY_BY_ID["rsi2_bracket_eth"]
        stoch = STRATEGY_BY_ID["stoch_bracket_eth"]
        self.assertFalse(rsi.enabled)
        self.assertFalse(stoch.enabled)
        self.assertIsNone(rsi.entry(_series("rsi2", 5.0, adx=10), 0))
        self.assertIsNone(rsi.entry(_series("rsi2", 95.0, adx=10), 0))
        self.assertIsNone(stoch.entry(_series("stoch_k", 10.0, adx=10), 0))
        self.assertIsNone(stoch.entry(_series("stoch_k", 90.0, adx=10), 0))

    def test_enabled_set(self):
        enabled = {s.id for s in STRATEGIES if s.enabled}
        self.assertEqual(enabled, {
            "vwap_bracket_eth", "vwap_revert_eth", "zscore_revert_btc",
            "btc_trend_donchian_4h", "btc_trend_ema_pullback_4h",
            "eth_trend_donchian_4h", "eth_trend_ema_pullback_4h",
        })

    def test_mean_reversion_adx_boundary_20(self):
        for sid, key, val in [
            ("vwap_bracket_eth", "vwap_z", -2.5),
            ("vwap_revert_eth", "vwap_z", -2.5),
            ("zscore_revert_btc", "zscore", -2.0),
        ]:
            strat = STRATEGY_BY_ID[sid]
            self.assertEqual(strat.adx_max, 20.0)
            self.assertIs(strat.entry(_series(key, val, adx=19.999), 0), Side.LONG)
            self.assertIsNone(strat.entry(_series(key, val, adx=20.0), 0))
            self.assertIsNone(strat.entry(_series(key, val, adx=24.9), 0))
