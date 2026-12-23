"""TNR trend-efficiency shadow log: record-only tagging, never gates a trade."""
import unittest
from unittest.mock import patch

from mind_shot import engine, shadow
from mind_shot.engine import _record_close
from mind_shot.state import empty_global_state
from mind_shot.strategies import STRATEGY_BY_ID
from mind_shot.trading import Trade


def _candles(closes):
    return [(i * 14400, c, c, c, c, 1.0) for i, c in enumerate(closes)]


class TestTnrEfficiency(unittest.TestCase):
    def test_accel_when_efficiency_rising(self):
        # Chop, then a clean push: TNR climbs above its 3-reading SMA.
        closes = [100.0, 101.0] * 8 + [102.0, 103.0, 104.0, 105.0, 106.0, 107.0]
        closes.append(closes[-1])  # forming bar, ignored
        value, state = shadow.tnr_efficiency(_candles(closes))
        self.assertAlmostEqual(value, 0.4286, places=4)
        self.assertEqual(state, "accel")

    def test_decel_when_efficiency_falling(self):
        # Clean trend dissolving into chop: TNR drops below its SMA.
        closes = [100.0 + i for i in range(16)] + [115.0, 116.0, 115.0, 116.0, 115.0]
        closes.append(closes[-1])  # forming bar, ignored
        value, state = shadow.tnr_efficiency(_candles(closes))
        self.assertAlmostEqual(value, 0.6923, places=4)
        self.assertEqual(state, "decel")

    def test_exact_value_and_equal_sma_is_decel(self):
        # +2/-1 sawtooth: net 7 over path 21 in every window -> TNR 1/3,
        # equal to its SMA, and only strictly-above counts as accel.
        closes = [100.0]
        for _ in range(7):
            closes += [closes[-1] + 2.0, closes[-1] + 1.0]
        closes += [closes[-1] + 2.0, closes[-1] + 1.0]
        closes.append(closes[-1])  # forming bar, ignored
        value, state = shadow.tnr_efficiency(_candles(closes))
        self.assertAlmostEqual(value, round(1 / 3, 4), places=4)
        self.assertEqual(state, "decel")

    def test_clean_trend_value_one(self):
        closes = [100.0 + i for i in range(25)] + [124.0]  # + forming bar
        value, state = shadow.tnr_efficiency(_candles(closes))
        self.assertAlmostEqual(value, 1.0)
        self.assertEqual(state, "decel")  # pinned at 1.0, never above SMA

    def test_unknown_on_short_flat_or_missing(self):
        self.assertEqual(shadow.tnr_efficiency(None), (None, "unknown"))
        self.assertEqual(shadow.tnr_efficiency([]), (None, "unknown"))
        # 16 closed bars: one short of the 17 the SMA needs.
        self.assertEqual(
            shadow.tnr_efficiency(_candles([100.0 + i for i in range(17)])),
            (None, "unknown"))
        # Zero path everywhere.
        self.assertEqual(shadow.tnr_efficiency(_candles([100.0] * 30)),
                         (None, "unknown"))
        # Zero path in an earlier SMA window, even though price now moves.
        closes = [100.0] * 16 + [101.0, 102.0, 102.0]
        self.assertEqual(shadow.tnr_efficiency(_candles(closes)),
                         (None, "unknown"))

    def test_confirm_idx_excludes_forming_bar(self):
        closes = [100.0 + i for i in range(25)] + [1.0]  # crashing forming bar
        value, state = shadow.tnr_efficiency(_candles(closes), confirm_idx=24)
        self.assertAlmostEqual(value, 1.0)
        self.assertEqual(state, "decel")


def _run(strategy_id, candles, series):
    gs = empty_global_state()
    state = {"__global": gs}
    results = []
    with patch.object(engine.ml, "build_snapshot", return_value={}), \
         patch.object(engine.ml, "predict", return_value=0.9), \
         patch.object(engine.ml, "apply_trained_model", return_value=None), \
         patch.object(engine.notifier, "entry_alert", return_value=({}, "x")), \
         patch.object(engine.notifier, "deliver", return_value=True), \
         patch.object(engine.demo, "place_entry", return_value=""):
        engine.process_strategy(STRATEGY_BY_ID[strategy_id], candles, series,
                                state, gs, results, {},
                                daily_direction="bullish")
    return state, gs, results


class TestTnrTaggingAndJournal(unittest.TestCase):
    def test_trend_trade_tagged_and_journalled(self):
        closes = [100.0 + i * 0.1 for i in range(70)]
        candles = _candles(closes)
        series = {"adx": [30.0] * 70, "closes": closes,
                  "ema20": [110.0] * 70, "ema50": [100.0] * 70,
                  "donchian_high": [99.0] * 70, "donchian_low": [90.0] * 70,
                  "atr": [10.0] * 70, "trend_strength_atr": [1.0] * 70,
                  "donchian_exit_high": [105.0] * 70,
                  "donchian_exit_low": [95.0] * 70}
        state, gs, results = _run("btc_trend_donchian_4h", candles, series)
        self.assertIsNotNone(results[0]["new_entry"])
        trade_dict = state["btc_trend_donchian_4h"]["active_trade"]
        self.assertAlmostEqual(trade_dict["shadow_tnr"], 1.0)
        self.assertEqual(trade_dict["shadow_tnr_state"], "decel")
        # SNR tagging still happens beside it, unchanged.
        self.assertEqual(trade_dict["shadow_snr_band"], "smooth")

        trade = Trade.from_dict(trade_dict)
        _record_close(gs, trade, {"won": True, "kind": "tp",
                                  "exit_price": 160.0, "pnl_r": 3.0})
        entry = gs["journal"][-1]
        self.assertAlmostEqual(entry["shadow_tnr"], 1.0)
        self.assertEqual(entry["shadow_tnr_state"], "decel")
        self.assertEqual(entry["shadow_snr_band"], "smooth")
        self.assertEqual(entry["shadow_daily_filter"], "pass")

    def test_mean_reversion_not_tagged(self):
        candles = _candles([100.0] * 70)
        series = {"adx": [19.0] * 70, "vwap_z": [-2.5] * 70,
                  "atr": [10.0] * 70, "vwap": [110.0] * 70}
        state, gs, results = _run("vwap_bracket_eth", candles, series)
        self.assertIsNotNone(results[0]["new_entry"])
        trade = state["vwap_bracket_eth"]["active_trade"]
        self.assertIsNone(trade["shadow_tnr"])
        self.assertIsNone(trade["shadow_tnr_state"])

    def test_old_state_without_tnr_fields_loads(self):
        old = {"strategy_id": "btc_trend_donchian_4h", "asset": "BTC",
               "tf": "4h", "side": "long", "entry": 100.0, "init_sl": 80.0,
               "sl": 80.0, "tp": 160.0, "exit_style": "bracket",
               "opened_bar": 0, "last_bar": 0, "ml_snap": {}}
        trade = Trade.from_dict(old)
        self.assertIsNone(trade.shadow_tnr)
        self.assertIsNone(trade.shadow_tnr_state)


if __name__ == "__main__":
    unittest.main()
