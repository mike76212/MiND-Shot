"""Guarded manual (re-)placement of merged TP/SL protection.

For ETHUSDT and BTCUSDT long testnet positions: verifies the
position is non-zero, queries GET /fapi/v1/openAlgoOrders,
keeps an existing pair that already matches the desired merged
levels, otherwise cancels existing algo orders for the symbol
and places one closePosition TP/SL pair, then verifies via
openAlgoOrders.  No market orders are placed.  Testnet host is
hard-coded in mind_shot.demo; secrets are never printed.

Levels come from ETH_TP/ETH_SL/BTC_TP/BTC_SL environment
variables (workflow inputs).
"""
import os
import sys

from mind_shot import demo


def _levels(asset):
    tp = os.environ.get(asset + "_TP")
    sl = os.environ.get(asset + "_SL")
    if not tp or not sl:
        raise SystemExit(f"missing {asset}_TP/{asset}_SL")
    return float(tp), float(sl)


def _place(asset):
    symbol = asset + "USDT"
    tp, sl = _levels(asset)
    amount = demo.position_amount(symbol)
    print(symbol, "positionAmt", amount, "desired TP", demo._price(asset, tp), "SL", demo._price(asset, sl))
    if amount == 0:
        raise SystemExit(f"{symbol} position is flat; refusing to place protection")
    if amount < 0:
        raise SystemExit(f"{symbol} position is short; this script is for long positions")
    existing = demo.open_algo_orders(symbol)
    print(symbol, "existing openAlgoOrders", len(existing))
    for order in existing:
        print(symbol, "existing algoId", order.get("algoId"), "type", order.get("type") or order.get("orderType"), "triggerPrice", order.get("triggerPrice"), "algoStatus", order.get("algoStatus"))
    desired = {"tp": tp, "sl": sl}
    if existing and demo._levels_match(asset, desired, demo._existing_levels(existing)):
        print(symbol, "existing protection already matches merged levels; keeping it")
    else:
        if existing:
            print(symbol, "existing protection does not match merged levels; cancelling algo orders")
            demo._call("DELETE", "/fapi/v1/algoOpenOrders", {"symbol": symbol})
        sl_order = demo._place_close_algo(symbol, "SELL", "STOP_MARKET", demo._price(asset, sl))
        print(symbol, "placed SL algoId", sl_order.get("algoId") if isinstance(sl_order, dict) else sl_order)
        tp_order = demo._place_close_algo(symbol, "SELL", "TAKE_PROFIT_MARKET", demo._price(asset, tp))
        print(symbol, "placed TP algoId", tp_order.get("algoId") if isinstance(tp_order, dict) else tp_order)
    orders = demo.open_algo_orders(symbol)
    print(symbol, "verified openAlgoOrders", len(orders))
    for order in orders:
        print(symbol, "algoId", order.get("algoId"), "type", order.get("type") or order.get("orderType"), "triggerPrice", order.get("triggerPrice"), "algoStatus", order.get("algoStatus"), "closePosition", order.get("closePosition"))
    if not demo._levels_match(asset, desired, demo._existing_levels(orders)):
        raise SystemExit(f"{symbol} verification failed: open algo orders do not match desired TP/SL")


def main() -> int:
    if not demo.enabled():
        print("demo credentials missing")
        return 1
    for asset in ("ETH", "BTC"):
        _place(asset)
    print("protection verified for ETHUSDT and BTCUSDT")
    return 0


if __name__ == "__main__":
    sys.exit(main())
