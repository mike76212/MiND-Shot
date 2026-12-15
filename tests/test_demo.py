"""Unit tests for mind_shot.demo — mocked, no network, no orders."""
import io
import unittest
import urllib.error
from types import SimpleNamespace
from unittest import mock

from mind_shot import config, demo


def _trade():
    # The 2026-12-14 ETH long signal: entry 1449.95, TP 1470.71, SL 1394.59.
    return SimpleNamespace(
        asset="ETH", side="long", entry=1449.95, sl=1394.59, tp=1470.71,
        strategy_id="vwap_bracket_eth", opened_bar=1765713600,
    )


class DemoEntryTests(unittest.TestCase):
    def setUp(self):
        for name, value in [
            ("BINANCE_DEMO_API_KEY", "test-key"),
            ("BINANCE_DEMO_API_SECRET", "test-secret"),
            ("ACCOUNT_USD", 100.0),
            ("ALLOC_PCT", 15.0),
            ("LEVERAGE", 10),
        ]:
            patcher = mock.patch.object(config, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_entry_uses_algo_api_for_tp_sl(self):
        calls = []

        def fake_call(method, path, params):
            calls.append((method, path, params))
            return {"orderId": 12345, "avgPrice": "1450.25"}

        with mock.patch.object(demo, "_call", side_effect=fake_call):
            line = demo.place_entry(_trade())
        self.assertIn("🎮 幣安模擬盤（假錢）", line)
        self.assertIn("・動作：做多 ETH（0.103 顆）", line)
        self.assertIn("・訂單編號：12345", line)
        self.assertIn("・進場價：1,450.25（市價單成交均價）", line)
        self.assertIn("・停利價：1,470.71", line)
        self.assertIn("・停損價：1,394.59", line)
        self.assertIn("・策略：均值回歸（vwap_bracket_eth）", line)
        by_path = {path: params for _, path, params in calls}
        self.assertEqual(by_path["/fapi/v1/marginType"]["marginType"], "ISOLATED")
        self.assertEqual(by_path["/fapi/v1/leverage"]["leverage"], 10)
        market = [p for _, path, p in calls if path == "/fapi/v1/order"]
        self.assertEqual(len(market), 1)
        self.assertEqual(market[0]["type"], "MARKET")
        self.assertEqual(market[0]["quantity"], "0.103")
        self.assertLessEqual(len(market[0]["newClientOrderId"]), 36)
        algo = [p for _, path, p in calls if path == "/fapi/v1/algoOrder"]
        self.assertEqual([p["type"] for p in algo], ["STOP_MARKET", "TAKE_PROFIT_MARKET"])
        self.assertEqual([p["triggerPrice"] for p in algo], ["1394.59", "1470.71"])
        for params in algo:
            self.assertEqual(params["algoType"], "CONDITIONAL")
            self.assertEqual(params["closePosition"], "true")
            self.assertEqual(params["workingType"], "MARK_PRICE")
            self.assertEqual(params["side"], "SELL")
            for forbidden in ("quantity", "reduceOnly", "stopPrice", "timeInForce", "positionSide"):
                self.assertNotIn(forbidden, params)

    def test_algo_failure_reports_binance_code_and_open_position(self):
        def fake_call(method, path, params):
            if path == "/fapi/v1/algoOrder":
                raise urllib.error.HTTPError(
                    "https://testnet.binancefuture.com/fapi/v1/algoOrder",
                    400, "Bad Request", None,
                    io.BytesIO(b'{"code":-4120,"msg":"Order type not supported."}'),
                )
            return {"orderId": 999}

        with mock.patch.object(demo, "_call", side_effect=fake_call):
            line = demo.place_entry(_trade())
        self.assertIn("-4120", line)
        self.assertIn("Order type not supported.", line)
        self.assertIn("・結果：下單失敗", line)
        self.assertIn("・出錯步驟：保護單", line)
        self.assertIn("掛止損失敗", line)
        self.assertIn("・市價單：已送出，保護單未完成，請手動確認", line)
        self.assertIn("・訂單編號：999", line)
        self.assertIn("・策略：均值回歸（vwap_bracket_eth）", line)

    def test_entry_btc_mean_reversion_bullet_format(self):
        trade = _trade()
        trade.asset = "BTC"
        trade.entry = 44800.0
        trade.tp = 47363.6
        trade.sl = 42502.1
        trade.strategy_id = "zscore_revert_btc"
        with mock.patch.object(demo, "_call", lambda *args: {"orderId": 28731161448}):
            line = demo.place_entry(trade)
        self.assertIn("🎮 幣安模擬盤（假錢）", line)
        self.assertIn("・動作：做多 BTC（0.003 顆）", line)
        self.assertIn("・訂單編號：28731161448", line)
        self.assertIn("・進場價：44,800.0（訊號進場價，市價單未回傳成交均價）", line)
        self.assertIn("・停利價：47,363.6", line)
        self.assertIn("・停損價：42,502.1", line)
        self.assertIn("・策略：均值回歸（zscore_revert_btc）", line)

    def test_qty_and_price_precision(self):
        self.assertEqual(demo._qty(_trade()), 0.103)
        self.assertEqual(demo._price("ETH", 1394.59), "1394.59")
        self.assertEqual(demo._price("BTC", 90000.04), "90000.0")

    def test_handle_event_cancels_algo_orders(self):
        calls = []

        def fake_call(method, path, params):
            calls.append((method, path))
            return [] if path == "/fapi/v2/positionRisk" else {}

        with mock.patch.object(demo, "_call", side_effect=fake_call):
            line = demo.handle_event({"type": "tp"}, _trade())
        self.assertIn("・結果：已同步出場（部位已平）", line)
        self.assertIn("・動作：做多 ETH 平倉", line)
        self.assertIn("・保護單：已取消", line)
        self.assertIn("・策略：均值回歸（vwap_bracket_eth）", line)
        self.assertIn(("DELETE", "/fapi/v1/algoOpenOrders"), calls)
        self.assertIn(("DELETE", "/fapi/v1/allOpenOrders"), calls)


if __name__ == "__main__":
    unittest.main()


def _ns(strategy_id, entry=1384.44, sl=1336.76, tp=1408.28, target=None, asset="ETH", side="long"):
    return SimpleNamespace(strategy_id=strategy_id, asset=asset, side=side, entry=entry, sl=sl, tp=tp, target=target, opened_bar=1765713600)


class MergedProtectionTests(unittest.TestCase):
    def test_merged_levels_long_widest_sl_nearest_tp(self):
        trades = [_ns("vwap_bracket_eth"), _ns("rsi2_bracket_eth"), _ns("vwap_revert_eth", sl=1320.87, tp=None, target=1449.81)]
        merged = demo.merged_protection(trades, "ETH", "long")
        self.assertEqual(merged["sl"], 1320.87)
        self.assertEqual(merged["sl_from"], "vwap_revert_eth")
        self.assertEqual(merged["tp"], 1408.28)

    def test_revert_target_can_be_nearest_tp(self):
        trades = [_ns("vwap_bracket_eth"), _ns("vwap_revert_eth", sl=1320.87, tp=None, target=1400.0)]
        merged = demo.merged_protection(trades, "ETH", "long")
        self.assertEqual(merged["tp"], 1400.0)
        self.assertEqual(merged["tp_from"], "vwap_revert_eth")

    def test_sync_no_duplicate_when_existing_matches(self):
        calls = []
        existing = [{"type": "STOP_MARKET", "triggerPrice": "1320.87", "algoStatus": "NEW"}, {"type": "TAKE_PROFIT_MARKET", "triggerPrice": "1408.28", "algoStatus": "NEW"}]
        def fake_call(method, path, params):
            calls.append((method, path, params))
            return existing if path == "/fapi/v1/openAlgoOrders" else {"orderId": 1}
        trades = [_ns("vwap_bracket_eth"), _ns("vwap_revert_eth", sl=1320.87, tp=None, target=1449.81)]
        with mock.patch.object(demo, "_call", fake_call):
            notes, errors, desired = demo.sync_protection("ETH", "long", trades)
        self.assertEqual(errors, [])
        self.assertEqual([(m, p) for m, p, _ in calls], [("GET", "/fapi/v1/openAlgoOrders")])

    def test_sync_replaces_existing_with_merged_pair(self):
        calls = []
        existing = [{"type": "STOP_MARKET", "triggerPrice": "1394.59", "algoStatus": "NEW"}, {"type": "TAKE_PROFIT_MARKET", "triggerPrice": "1470.71", "algoStatus": "NEW"}]
        def fake_call(method, path, params):
            calls.append((method, path, params))
            return existing if path == "/fapi/v1/openAlgoOrders" else {"orderId": 1}
        trades = [_ns("vwap_bracket_eth"), _ns("vwap_revert_eth", sl=1320.87, tp=None, target=1449.81)]
        with mock.patch.object(demo, "_call", fake_call):
            notes, errors, desired = demo.sync_protection("ETH", "long", trades)
        self.assertEqual(errors, [])
        self.assertIn(("DELETE", "/fapi/v1/algoOpenOrders"), [(m, p) for m, p, _ in calls])
        triggers = sorted(params["triggerPrice"] for m, p, params in calls if p == "/fapi/v1/algoOrder")
        self.assertEqual(triggers, ["1320.87", "1408.28"])

    def test_exit_keeps_other_strategy_protection(self):
        calls = []
        existing = [{"type": "STOP_MARKET", "triggerPrice": "1320.87", "algoStatus": "NEW"}, {"type": "TAKE_PROFIT_MARKET", "triggerPrice": "1408.28", "algoStatus": "NEW"}]
        def fake_call(method, path, params):
            calls.append((method, path, params))
            if path == "/fapi/v2/positionRisk":
                return [{"symbol": "ETHUSDT", "positionAmt": "0.324"}]
            if path == "/fapi/v1/openAlgoOrders":
                return existing
            return {"orderId": 7}
        exiting = _ns("stoch_bracket_eth", entry=1449.95, sl=1394.59, tp=1470.71)
        remaining = [_ns("vwap_bracket_eth"), _ns("vwap_revert_eth", sl=1320.87, tp=None, target=1449.81)]
        with mock.patch.object(demo, "_call", fake_call):
            line = demo.handle_event({"type": "trade_closed"}, exiting, open_trades=remaining)
        paths = [(m, p) for m, p, _ in calls]
        self.assertNotIn(("DELETE", "/fapi/v1/allOpenOrders"), paths)
        close = [params for m, p, params in calls if p == "/fapi/v1/order"][0]
        self.assertLess(float(close["quantity"]), 0.324)
        self.assertIn("已同步出場", line)

    def test_exit_last_strategy_cancels_all(self):
        calls = []
        def fake_call(method, path, params):
            calls.append((method, path, params))
            if path == "/fapi/v2/positionRisk":
                return [{"symbol": "ETHUSDT", "positionAmt": "0.108"}]
            return {"orderId": 7}
        with mock.patch.object(demo, "_call", fake_call):
            line = demo.handle_event({"type": "trade_closed"}, _ns("vwap_bracket_eth"), open_trades=[])
        paths = [(m, p) for m, p, _ in calls]
        self.assertIn(("DELETE", "/fapi/v1/algoOpenOrders"), paths)
        self.assertIn(("DELETE", "/fapi/v1/allOpenOrders"), paths)
        self.assertIn("已同步出場", line)
