"""Daily-filter shadow log: record-only tagging, never gates a trade."""
import unittest
from unittest.mock import patch

from mind_shot import engine, shadow
from mind_shot.engine import _record_close
from mind_shot.state import empty_global_state
from mind_shot.strategies import STRATEGY_BY_ID
from mind_shot.trading import Trade


def _daily(closes):
    """Daily candles (oldest→newest); caller appends the forming day."""
    return [(i * 86400, c, c, c, c, 1.0) for i, c in enumerate(closes)]


def _fresh():
    gs = empty_global_state()
    return {"__global": gs}, gs


class TestDailyDirection(unittest.TestCase):
    def test_bullish(self):
        closes = [100.0 + i for i in range(100)]          # steady uptrend
        candles = _daily(closes + [closes[-1]])           # + forming day
        self.assertEqual(shadow.daily_direction(candles), "bullish")

    def test_bearish(self):
        closes = [200.0 - i for i in range(100)]          # steady downtrend
        candles = _daily(closes + [closes[-1]])
        self.assertEqual(shadow.daily_direction(candles), "bearish")

    def test_neutral_when_flat(self):
        closes = [100.0] * 100
        candles = _daily(closes + [100.0])
        self.assertEqual(shadow.daily_direction(candles), "neutral")

    def test_forming_day_is_ignored(self):
        # Closed days trend up; a crashing still-forming day must not flip it.
        closes = [100.0 + i for i in range(100)]
        candles = _daily(closes + [1.0])
        self.assertEqual(shadow.daily_direction(candles), "bullish")

    def test_unknown_on_missing_or_short_data(self):
        self.assertEqual(shadow.daily_direction(None), "unknown")
        self.assertEqual(shadow.daily_direction([]), "unknown")
        self.assertEqual(shadow.daily_direction(_daily([100.0] * 30)), "unknown")


class TestFilterVerdict(unittest.TestCase):
    def test_pass_only_with_the_daily_trend(self):
        self.assertEqual(shadow.filter_verdict("long", "bullish"), "pass")
        self.assertEqual(shadow.filter_verdict("short", "bearish"), "pass")

    def test_blocked_against_or_neutral(self):
        self.assertEqual(shadow.filter_verdict("long", "bearish"), "blocked")
        self.assertEqual(shadow.filter_verdict("short", "bullish"), "blocked")
        self.assertEqual(shadow.filter_verdict("long", "neutral"), "blocked")
        self.assertEqual(shadow.filter_verdict("short", "neutral"), "blocked")

    def test_unknown_is_neither(self):
        self.assertEqual(shadow.filter_verdict("long", "unknown"), "unknown")
        self.assertEqual(shadow.filter_verdict("short", "unknown"), "unknown")


def _trend_long_setup():
    """70 flat 4h bars; series forces a Donchian long on the confirm bar."""
    candles = [(i * 14400, 100.0, 100.0, 100.0, 100.0, 1.0) for i in range(70)]
    series = {"adx": [30.0] * 70, "closes": [100.0] * 70,
              "ema20": [110.0] * 70, "ema50": [100.0] * 70,
              "donchian_high": [99.0] * 70, "donchian_low": [90.0] * 70,
              "atr": [10.0] * 70, "trend_strength_atr": [1.0] * 70,
              "donchian_exit_high": [105.0] * 70, "donchian_exit_low": [95.0] * 70}
    return candles, series


def _run(strategy_id, candles, series, daily_direction):
    state, gs = _fresh()
    results = []
    with patch.object(engine.ml, "build_snapshot", return_value={}), \
         patch.object(engine.ml, "predict", return_value=0.9), \
         patch.object(engine.ml, "apply_trained_model", return_value=None), \
         patch.object(engine.notifier, "entry_alert", return_value=({}, "x")), \
         patch.object(engine.notifier, "deliver", return_value=True), \
         patch.object(engine.demo, "place_entry", return_value=""):
        engine.process_strategy(STRATEGY_BY_ID[strategy_id], candles, series,
                                state, gs, results, {},
                                daily_direction=daily_direction)
    return state, gs, results


class TestShadowTagging(unittest.TestCase):
    def test_trend_trade_tagged_pass_and_blocked(self):
        candles, series = _trend_long_setup()
        state, _, results = _run("btc_trend_donchian_4h", candles, series, "bullish")
        self.assertIsNotNone(results[0]["new_entry"])
        trade = state["btc_trend_donchian_4h"]["active_trade"]
        self.assertEqual(trade["shadow_daily_direction"], "bullish")
        self.assertEqual(trade["shadow_daily_filter"], "pass")

        state, _, results = _run("btc_trend_donchian_4h", candles, series, "neutral")
        self.assertIsNotNone(results[0]["new_entry"])  # shadow never blocks
        trade = state["btc_trend_donchian_4h"]["active_trade"]
        self.assertEqual(trade["shadow_daily_filter"], "blocked")

    def test_unknown_direction_still_opens(self):
        candles, series = _trend_long_setup()
        state, _, results = _run("btc_trend_donchian_4h", candles, series, "unknown")
        self.assertIsNotNone(results[0]["new_entry"])
        trade = state["btc_trend_donchian_4h"]["active_trade"]
        self.assertEqual(trade["shadow_daily_direction"], "unknown")
        self.assertEqual(trade["shadow_daily_filter"], "unknown")

    def test_mean_reversion_not_tagged(self):
        candles = [(i * 14400, 100.0, 100.0, 100.0, 100.0, 1.0) for i in range(70)]
        series = {"adx": [19.0] * 70, "vwap_z": [-2.5] * 70, "atr": [10.0] * 70,
                  "vwap": [110.0] * 70}
        state, _, results = _run("vwap_bracket_eth", candles, series, "bullish")
        self.assertIsNotNone(results[0]["new_entry"])
        trade = state["vwap_bracket_eth"]["active_trade"]
        self.assertIsNone(trade["shadow_daily_direction"])
        self.assertIsNone(trade["shadow_daily_filter"])

    def test_daily_fetch_failure_degrades_to_unknown(self):
        with patch.object(engine.market, "fetch_klines",
                          side_effect=RuntimeError("kraken down")):
            directions = engine._fetch_daily_directions()
        self.assertEqual(directions, {"BTC": "unknown", "ETH": "unknown"})


class TestJournalAndOldState(unittest.TestCase):
    def _trade(self, **kw):
        base = dict(strategy_id="btc_trend_donchian_4h", asset="BTC", tf="4h",
                    side="long", entry=100.0, init_sl=80.0, sl=80.0, tp=160.0,
                    exit_style="bracket", opened_bar=0, last_bar=14400, ml_snap={})
        base.update(kw)
        return Trade(**base)

    def test_journal_carries_shadow_fields_with_r(self):
        _, gs = _fresh()
        trade = self._trade(shadow_daily_direction="bearish",
                            shadow_daily_filter="blocked")
        _record_close(gs, trade, {"won": False, "kind": "sl",
                                  "exit_price": 80.0, "pnl_r": -1.0})
        entry = gs["journal"][-1]
        self.assertEqual(entry["shadow_daily_direction"], "bearish")
        self.assertEqual(entry["shadow_daily_filter"], "blocked")
        self.assertEqual(entry["pnl_r"], -1.0)
        self.assertEqual(entry["kind"], "sl")

    def test_journal_omits_shadow_fields_when_not_recorded(self):
        _, gs = _fresh()
        _record_close(gs, self._trade(), {"won": True, "kind": "tp",
                                          "exit_price": 160.0, "pnl_r": 3.0})
        entry = gs["journal"][-1]
        self.assertNotIn("shadow_daily_direction", entry)
        self.assertNotIn("shadow_daily_filter", entry)

    def test_old_state_trade_dict_without_shadow_fields_loads(self):
        old = {"strategy_id": "btc_trend_donchian_4h", "asset": "BTC", "tf": "4h",
               "side": "short", "entry": 100.0, "init_sl": 120.0, "sl": 120.0,
               "tp": 40.0, "exit_style": "bracket", "opened_bar": 0,
               "last_bar": 0, "ml_snap": {}}
        trade = Trade.from_dict(old)
        self.assertIsNone(trade.shadow_daily_direction)
        self.assertIsNone(trade.shadow_daily_filter)


if __name__ == "__main__":
    unittest.main()
