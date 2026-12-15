"""Read-only Binance testnet check for ETHUSDT and BTCUSDT.

Prints positions and current algo open orders via the correct
GET /fapi/v1/openAlgoOrders endpoint.  Testnet host is
hard-coded in mind_shot.demo; secrets are never printed.
"""
import sys

from mind_shot import demo

SYMBOLS = ["ETHUSDT", "BTCUSDT"]


def main() -> int:
    if not demo.enabled():
        print("demo credentials missing")
        return 1
    for symbol in SYMBOLS:
        rows = demo._call("GET", "/fapi/v2/positionRisk", {"symbol": symbol})
        for row in rows if isinstance(rows, list) else []:
            if row.get("symbol") == symbol:
                print(symbol, "positionAmt", row.get("positionAmt"), "entryPrice", row.get("entryPrice"), "markPrice", row.get("markPrice"))
        orders = demo.open_algo_orders(symbol)
        print(symbol, "openAlgoOrders", len(orders))
        for order in orders:
            print(symbol, "algoId", order.get("algoId"), "type", order.get("type") or order.get("orderType"), "triggerPrice", order.get("triggerPrice"), "algoStatus", order.get("algoStatus"), "closePosition", order.get("closePosition"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
