"""SNR path-efficiency shadow log: record-only tagging, never gates a trade."""
import unittest
from unittest.mock import patch

from mind_shot import engine, shadow
from mind_shot.engine import _record_close
from mind_shot.state import empty_global_state
from mind_shot.strategies import STRATEGY_BY_ID
from mind_shot.trading import Trade


def _candles(closes):
    return [(i * 14400, c, c, c, c, 1.0) for i, c in enumerate(closes)]


class TestSnrEfficiency(unittest.TestCase):
    def test_clean_trend_near_one_smooth(self):
        closes = [100.0 + i for i in range(30)] + [129.0]  # + forming bar
        value, band = shadow.snr_efficiency(_candles(closes))
        self.assertAlmostEqual(value, 1.0)
        self.assertEqual(band, "smooth")

    def test_chop_near_zero_noise(self):
        closes = [100.0, 101.0] * 15 + [100.0]
        value, band = shadow.snr_efficiency(_candles(closes))
        self.assertLess(value, 0.1)
        self.assertEqual(band, "noise")

    def test_flow_band(self):
        # Net +10 over a path of 20 -> 0.5
        closes = [100.0]
        for i in range(19):
            closes.append(closes[-1] + (1.5 if i % 2 == 0 else -0.5))
        closes.append(closes[-1])  # forming bar, ignored
        value, band = shadow.snr_efficiency(_candles(closes))
        self.assertEqual(band, "flow")
        self.assertGreaterEqual(value, 0.40)
        self.assertLess(value, 0.70)

    def test_unknown_on_short_flat_or_missing(self):
        self.assertEqual(shadow.snr_efficiency(None), (None, "unknown"))
        self.assertEqual(shadow.snr_efficiency([]), (None, "unknown"))
        self.assertEqual(shadow.snr_efficiency(_candles([100.0] * 10)),
                         (None, "unknown"))
        self.assertEqual(shadow.snr_efficiency(_candles([100.0] * 30)),
                         (None, "unknown"))  # zero path

    def test_confirm_idx_excludes_forming_bar(self):
        closes = [100.0 + i for i in range(25)] + [1.0]  # crashing forming bar
        value, band = shadow.snr_efficiency(_candles(closes), confirm_idx=24)
        self.assertAlmostEqual(value, 1.0)
        self.assertEqual(band, "smooth")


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


class TestSnrTaggingAndJournal(unittest.TestCase):
    def test_trend_trade_tagged_and_journalled(self):
        # Rising closes into a forced Donchian long -> smooth SNR.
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
        self.assertEqual(trade_dict["shadow_snr_band"], "smooth")
        self.assertAlmostEqual(trade_dict["shadow_snr"], 1.0)

        trade = Trade.from_dict(trade_dict)
        _record_close(gs, trade, {"won": True, "kind": "tp",
                                  "exit_price": 160.0, "pnl_r": 3.0})
        entry = gs["journal"][-1]
        self.assertEqual(entry["shadow_snr_band"], "smooth")
        self.assertAlmostEqual(entry["shadow_snr"], 1.0)
        self.assertEqual(entry["shadow_daily_filter"], "pass")

    def test_mean_reversion_not_tagged(self):
        candles = _candles([100.0] * 70)
        series = {"adx": [19.0] * 70, "vwap_z": [-2.5] * 70,
                  "atr": [10.0] * 70, "vwap": [110.0] * 70}
        state, gs, results = _run("vwap_bracket_eth", candles, series)
        self.assertIsNotNone(results[0]["new_entry"])
        trade = state["vwap_bracket_eth"]["active_trade"]
        self.assertIsNone(trade["shadow_snr"])
        self.assertIsNone(trade["shadow_snr_band"])

    def test_old_state_without_snr_fields_loads(self):
        old = {"strategy_id": "btc_trend_donchian_4h", "asset": "BTC",
               "tf": "4h", "side": "long", "entry": 100.0, "init_sl": 80.0,
               "sl": 80.0, "tp": 160.0, "exit_style": "bracket",
               "opened_bar": 0, "last_bar": 0, "ml_snap": {}}
        trade = Trade.from_dict(old)
        self.assertIsNone(trade.shadow_snr)
        self.assertIsNone(trade.shadow_snr_band)


if __name__ == "__main__":
    unittest.main()
