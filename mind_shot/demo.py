"""Binance Demo (testnet) order placement — fake money only.

Hard-coded to the testnet host so this can never touch a live account.
Enabled only when BINANCE_DEMO_API_KEY / BINANCE_DEMO_API_SECRET are set.
Every function returns a short Traditional Chinese status line for Telegram
and never raises.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request

from . import config
from .models import Side
from .trading import Trade

log = logging.getLogger("mind_shot.demo")
HOST = "https://testnet.binancefuture.com"


def enabled() -> bool:
    return bool(config.BINANCE_DEMO_API_KEY and config.BINANCE_DEMO_API_SECRET)


def _call(method: str, path: str, params: dict) -> dict:
    params = dict(params)
    params["timestamp"] = int(time.time() * 1000)
    params["recvWindow"] = 10000
    query = urllib.parse.urlencode(params)
    sig = hmac.new(config.BINANCE_DEMO_API_SECRET.encode(), query.encode(),
                   hashlib.sha256).hexdigest()
    url = f"{HOST}{path}?{query}&signature={sig}"
    req = urllib.request.Request(url, method=method,
                                 headers={"X-MBX-APIKEY": config.BINANCE_DEMO_API_KEY})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode() or "{}")


def _qty(trade: Trade) -> float:
    margin = config.ACCOUNT_USD * config.ALLOC_PCT / 100.0
    notional = margin * config.LEVERAGE
    return math.floor(notional / trade.entry * 1000) / 1000


def _price(asset: str, price: float) -> str:
    return f"{price:.1f}" if asset == "BTC" else f"{price:.2f}"


def place_entry(trade: Trade) -> str:
    if not enabled():
        return ""
    symbol = f"{trade.asset}USDT"
    is_long = trade.side == Side.LONG.value
    side = "BUY" if is_long else "SELL"
    close_side = "SELL" if is_long else "BUY"
    qty = _qty(trade)
    try:
        try:
            _call("POST", "/fapi/v1/marginType", {"symbol": symbol, "marginType": "ISOLATED"})
        except Exception:
            pass
        _call("POST", "/fapi/v1/leverage", {"symbol": symbol, "leverage": config.LEVERAGE})
        order = _call("POST", "/fapi/v1/order", {
            "symbol": symbol, "side": side, "type": "MARKET",
            "quantity": f"{qty:.3f}",
            "newClientOrderId": f"ms-{trade.strategy_id}-{trade.opened_bar}"[:36],
        })
        _call("POST", "/fapi/v1/order", {
            "symbol": symbol, "side": close_side, "type": "STOP_MARKET",
            "stopPrice": _price(trade.asset, trade.sl), "closePosition": "true",
            "workingType": "MARK_PRICE",
        })
        if trade.tp is not None:
            _call("POST", "/fapi/v1/order", {
                "symbol": symbol, "side": close_side, "type": "TAKE_PROFIT_MARKET",
                "stopPrice": _price(trade.asset, trade.tp), "closePosition": "true",
                "workingType": "MARK_PRICE",
            })
        return (f"\n🎮 <b>幣安模擬盤</b>：已下單 {symbol} {qty:.3f}，"
                f"訂單編號 {order.get('orderId')}（假錢）")
    except urllib.error.HTTPError as err:
        body = err.read().decode()[:200]
        log.warning("demo place_entry failed: %s %s", err.code, body)
        return f"\n🎮 <b>幣安模擬盤</b>：下單失敗（{err.code}），訊號照常提示"
    except Exception as err:  # noqa: BLE001
        log.warning("demo place_entry failed: %s", err)
        return "\n🎮 <b>幣安模擬盤</b>：下單失敗，訊號照常提示"


def handle_event(event: dict, trade: Trade) -> str:
    if not enabled():
        return ""
    symbol = f"{trade.asset}USDT"
    try:
        if event.get("type") == "exit":
            positions = _call("GET", "/fapi/v2/positionRisk", {"symbol": symbol})
            for pos in positions if isinstance(positions, list) else []:
                amt = float(pos.get("positionAmt", 0))
                if amt != 0:
                    _call("POST", "/fapi/v1/order", {
                        "symbol": symbol,
                        "side": "SELL" if amt > 0 else "BUY",
                        "type": "MARKET", "quantity": f"{abs(amt):.3f}",
                        "reduceOnly": "true",
                    })
        try:
            _call("DELETE", "/fapi/v1/allOpenOrders", {"symbol": symbol})
        except Exception:
            pass
        return "\n🎮 <b>幣安模擬盤</b>：已同步出場（假錢）"
    except Exception as err:  # noqa: BLE001
        log.warning("demo handle_event failed: %s", err)
        return "\n🎮 <b>幣安模擬盤</b>：同步出場失敗，請到模擬盤確認"


__all__ = ["enabled", "place_entry", "handle_event"]
