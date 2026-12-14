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
            return {"orderId": 12345}

        with mock.patch.object(demo, "_call", side_effect=fake_call):
            line = demo.place_entry(_trade())
        self.assertIn("已下單", line)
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
        self.assertIn("掛止損", line)
        self.assertIn("市價單已送出", line)
        self.assertIn("999", line)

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
        self.assertIn("已同步出場", line)
        self.assertIn(("DELETE", "/fapi/v1/algoOpenOrders"), calls)
        self.assertIn(("DELETE", "/fapi/v1/allOpenOrders"), calls)


if __name__ == "__main__":
    unittest.main()
