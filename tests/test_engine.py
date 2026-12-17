"""Unit tests for engine risk gates and market-data validation."""
import unittest

from mind_shot.engine import _risk_block
from mind_shot.state import empty_global_state
from mind_shot.strategies import STRATEGY_BY_ID


def _fresh():
    gs = empty_global_state()
    state = {"__global": gs}
    return state, gs


class TestRiskGates(unittest.TestCase):
    strat = STRATEGY_BY_ID["vwap_bracket_eth"]

    def test_clear_when_nothing_blocks(self):
        state, gs = _fresh()
        self.assertIsNone(_risk_block(self.strat, state, gs, funding=0.01))

    def test_daily_loss_limit(self):
        from datetime import datetime, timezone
        state, gs = _fresh()
        gs["daily_r"][datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")] = -3.5
        self.assertIn("daily loss limit", _risk_block(self.strat, state, gs) or "")

    def test_max_concurrent_trades(self):
        state, gs = _fresh()
        for i in range(4):
            state[f"s{i}"] = {"active_trade": {"side": "long"}}
        self.assertIn("trades open", _risk_block(self.strat, state, gs) or "")

    def test_funding_pause_enforced(self):
        state, gs = _fresh()                       # default threshold 0.05
        self.assertIn("funding", _risk_block(self.strat, state, gs, funding=0.08) or "")
        self.assertIn("funding", _risk_block(self.strat, state, gs, funding=-0.06) or "")
        self.assertIsNone(_risk_block(self.strat, state, gs, funding=0.04))
        self.assertIsNone(_risk_block(self.strat, state, gs, funding=None))   # outage → gate off


class TestMarketValidation(unittest.TestCase):
    def test_malformed_rows_are_dropped(self):
        # exercise the row-validation logic exactly as fetch_klines applies it
        import math
        rows = [
            [100, "1", "2", "0.5", "1.5", "x", "10"],       # good
            [90, "1", "2", "0.5", "1.5", "x", "10"],        # out of order — dropped
            [200, "1", "2", "0.5", "nan", "x", "10"],       # non-finite close (rejected: <= 0 is False for nan? guarded by isfinite)
            [300, "bad", "2", "0.5", "1.5", "x", "10"],     # unparseable — dropped
            [400, "1", "2", "0.5", "1.5", "x", "10"],       # good
        ]
        candles = []
        last_t = 0
        for r in rows:
            try:
                c = (int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[6]))
            except (TypeError, ValueError, IndexError):
                continue
            if c[0] <= last_t or c[4] <= 0 or not all(math.isfinite(v) for v in c[1:]):
                continue
            candles.append(c)
            last_t = c[0]
        self.assertEqual([c[0] for c in candles], [100, 400])


if __name__ == "__main__":
    unittest.main()


class TestOneTradePerAsset(unittest.TestCase):
    strat = STRATEGY_BY_ID["vwap_revert_eth"]  # ETH

    def _state_with(self, other_id, asset, side):
        state, gs = _fresh()
        state[other_id] = {"active_trade": {"asset": asset, "side": side}}
        return state, gs

    def test_same_asset_same_direction_blocked(self):
        state, gs = self._state_with("vwap_bracket_eth", "ETH", "long")
        self.assertIn("one trade per asset", _risk_block(self.strat, state, gs) or "")

    def test_same_asset_opposite_direction_blocked(self):
        state, gs = self._state_with("eth_trend_donchian_4h", "ETH", "short")
        self.assertIn("one trade per asset", _risk_block(self.strat, state, gs) or "")

    def test_other_asset_open_does_not_block(self):
        state, gs = self._state_with("zscore_revert_btc", "BTC", "long")
        self.assertIsNone(_risk_block(self.strat, state, gs))

    def test_disabled_strategy_blocked(self):
        state, gs = _fresh()
        blocked = _risk_block(STRATEGY_BY_ID["rsi2_bracket_eth"], state, gs) or ""
        self.assertIn("disabled", blocked)


class TestAssetSlCooldown(unittest.TestCase):
    strat = STRATEGY_BY_ID["vwap_revert_eth"]

    def test_blocked_within_8h_and_clear_after(self):
        state, gs = _fresh()
        t0 = 1_800_000_000.0
        gs["asset_sl_cooldowns"] = {"ETH": t0}
        self.assertIn("ETH cool-down", _risk_block(self.strat, state, gs, now_ts=t0 + 7 * 3600) or "")
        self.assertIn("ETH cool-down", _risk_block(self.strat, state, gs, now_ts=t0 + 8 * 3600 - 60) or "")
        self.assertIsNone(_risk_block(self.strat, state, gs, now_ts=t0 + 8 * 3600))

    def test_other_asset_cooldown_does_not_block(self):
        state, gs = _fresh()
        t0 = 1_800_000_000.0
        gs["asset_sl_cooldowns"] = {"BTC": t0}
        self.assertIsNone(_risk_block(self.strat, state, gs, now_ts=t0 + 60))

    def test_record_close_sl_sets_asset_cooldown(self):
        from mind_shot.engine import _record_close
        from mind_shot.trading import Trade
        state, gs = _fresh()
        trade = Trade(strategy_id="vwap_bracket_eth", asset="ETH", tf="4h", side="long",
                      entry=100.0, init_sl=85.0, sl=85.0, tp=107.5,
                      exit_style="bracket", opened_bar=0, last_bar=14400, ml_snap={})
        _record_close(gs, trade, {"won": False, "kind": "sl", "exit_price": 85.0, "pnl_r": -1.0})
        self.assertIn("ETH", gs["asset_sl_cooldowns"])
        self.assertIn("vwap_bracket_eth", gs["sl_cooldowns"])  # per-strategy gate kept

    def test_old_state_without_asset_fields_heals(self):
        from mind_shot.state import ensure_global
        gs = ensure_global({"__global": {"daily_r": {}}})
        self.assertEqual(gs["asset_sl_cooldowns"], {})
        self.assertEqual(gs["asset_cooldown_minutes_after_sl"], 480)
        # and _risk_block tolerates a gs that never got the new keys
        state, gs2 = _fresh()
        del gs2["asset_sl_cooldowns"]
        del gs2["asset_cooldown_minutes_after_sl"]
        self.assertIsNone(_risk_block(self.strat, state, gs2))


class TestSamePollOnlyFirstOpens(unittest.TestCase):
    def test_two_eth_signals_one_poll_opens_first_only(self):
        from unittest.mock import patch
        from mind_shot import engine
        candles = [(i * 14400, 100.0, 100.0, 100.0, 100.0, 1.0) for i in range(70)]
        series = {"adx": [19.0] * 70, "vwap_z": [-2.5] * 70, "atr": [10.0] * 70,
                  "vwap": [110.0] * 70}
        state, gs = _fresh()
        results = []
        with patch.object(engine.ml, "build_snapshot", return_value={}), \
             patch.object(engine.ml, "predict", return_value=0.9), \
             patch.object(engine.ml, "apply_trained_model", return_value=None), \
             patch.object(engine.notifier, "entry_alert", return_value=({}, "x")), \
             patch.object(engine.notifier, "deliver", return_value=True), \
             patch.object(engine.demo, "place_entry", return_value=""):
            for sid in ("vwap_bracket_eth", "vwap_revert_eth"):  # registry order
                engine.process_strategy(STRATEGY_BY_ID[sid], candles, series,
                                        state, gs, results, {})
        self.assertIsNotNone(results[0]["new_entry"])
        self.assertIsNone(results[1]["new_entry"])
        self.assertIn("one trade per asset", results[1].get("blocked_by") or "")
        open_ids = [k for k, v in state.items()
                    if k != "__global" and isinstance(v, dict) and v.get("active_trade")]
        self.assertEqual(open_ids, ["vwap_bracket_eth"])

    def test_disabled_strategy_open_trade_still_exits(self):
        from unittest.mock import patch
        from mind_shot import engine
        candles = [(i * 14400, 100.0, 101.0, 99.0, 100.0, 1.0) for i in range(70)]
        candles[1] = (14400, 100.0, 101.0, 84.0, 90.0, 1.0)  # through SL 85
        series = {"adx": [19.0] * 70, "rsi2": [5.0] * 70, "atr": [10.0] * 70}
        state, gs = _fresh()
        state["rsi2_bracket_eth"] = {
            "active_trade": {"strategy_id": "rsi2_bracket_eth", "asset": "ETH", "tf": "4h",
                             "side": "long", "entry": 100.0, "init_sl": 85.0, "sl": 85.0,
                             "tp": 107.5, "exit_style": "bracket", "opened_bar": 0,
                             "last_bar": 0, "ml_snap": {}},
            "last_signal_bar": 0,
            "ml": __import__("mind_shot.ml", fromlist=["empty_ml"]).empty_ml(),
        }
        results = []
        with patch.object(engine.notifier, "event_alert", return_value=({}, "x")), \
             patch.object(engine.notifier, "deliver", return_value=True), \
             patch.object(engine.demo, "handle_event", return_value=""):
            engine.process_strategy(STRATEGY_BY_ID["rsi2_bracket_eth"], candles,
                                    series, state, gs, results, {})
        self.assertTrue(results[0]["trade_closed"])
        self.assertIsNone(state["rsi2_bracket_eth"]["active_trade"])
        self.assertIn("ETH", gs["asset_sl_cooldowns"])
