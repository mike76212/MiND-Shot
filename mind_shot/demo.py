"""Binance Demo (testnet) order placement — fake money only.

Hard-coded to the testnet host so this can never touch a live account.
Enabled only when BINANCE_DEMO_API_KEY / BINANCE_DEMO_API_SECRET are set.
Every function returns a short Traditional Chinese status line for Telegram
and never raises.

Conditional (TP/SL) orders must use the Algo Order API
(POST /fapi/v1/algoOrder, algoType=CONDITIONAL, triggerPrice=...).
Binance retired STOP_MARKET / TAKE_PROFIT_MARKET on POST /fapi/v1/order
on 2025-12-09; that endpoint now rejects them with HTTP 400 / code -4120.
The market entry itself is still a plain /fapi/v1/order MARKET order, so
with the old code the entry could fill and the stop-loss leg then failed,
leaving an unprotected testnet position while Telegram only said 400.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import html
import os
import re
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


def _safe(text: str) -> str:
    """Strip anything secret-looking before text reaches Telegram/logs."""
    text = re.sub(r"(signature|api[-_]?key|secret)=[^&\s]+", r"\1=***", text, flags=re.I)
    return text[:240]


def _error_detail(err: urllib.error.HTTPError) -> str:
    """HTTP 400 / Binance -4120: <msg> — code+message, never secrets.

    HTML-escaped because the result is embedded in a Telegram HTML message.
    """
    try:
        body = err.read().decode(errors="replace")
    except Exception:  # noqa: BLE001 - diagnostics must never raise
        body = ""
    try:
        payload = json.loads(body)
    except (ValueError, TypeError):
        payload = None
    if isinstance(payload, dict) and ("code" in payload or "msg" in payload):
        detail = f"HTTP {err.code} / Binance {payload.get('code')}: {payload.get('msg', '')}"
    elif body.strip():
        detail = f"HTTP {err.code}: {body.strip()}"
    else:
        detail = f"HTTP {err.code}: {err.reason}"
    return html.escape(_safe(detail))


def _exception_detail(err: Exception) -> str:
    return html.escape(_safe(f"{type(err).__name__}: {err}"))


def _qty(trade: Trade) -> float:
    margin = config.ACCOUNT_USD * config.ALLOC_PCT / 100.0
    notional = margin * config.LEVERAGE
    # Floor to 3 decimals.  Testnet exchangeInfo (2026-12-14): ETHUSDT
    # quantityPrecision=3 / stepSize=0.001 / minNotional=20, BTCUSDT
    # stepSize=0.0001, so 3 decimals is a valid multiple for both and a
    # 150 USDT notional is well above the minimum.
    return math.floor(notional / trade.entry * 1000) / 1000


def _price(asset: str, price: float) -> str:
    return f"{price:.1f}" if asset == "BTC" else f"{price:.2f}"


def _client_order_id(trade: Trade) -> str:
    # Binance allows ^[.A-Z:/a-z0-9_-]{1,36} for newClientOrderId.
    raw = f"ms-{trade.strategy_id}-{trade.opened_bar}"
    return re.sub(r"[^A-Za-z0-9._:/-]", "-", raw)[:36]


def _place_close_algo(symbol: str, close_side: str, order_type: str, trigger_price: str) -> dict:
    """Place a closePosition TP/SL via the Algo Order API.

    closePosition orders must not carry quantity or reduceOnly; the
    trigger is triggerPrice here (stopPrice was the retired endpoint's
    name).  No positionSide (one-way mode default), no timeInForce
    (market-type algo orders do not take one).
    """
    return _call("POST", "/fapi/v1/algoOrder", {
        "algoType": "CONDITIONAL",
        "symbol": symbol,
        "side": close_side,
        "type": order_type,
        "triggerPrice": trigger_price,
        "closePosition": "true",
        "workingType": "MARK_PRICE",
    })


def place_entry(trade: Trade) -> str:
    if not enabled():
        return ""
    symbol = f"{trade.asset}USDT"
    is_long = trade.side == Side.LONG.value
    side = "BUY" if is_long else "SELL"
    close_side = "SELL" if is_long else "BUY"
    step = "準備下單"
    entry_order_id = None
    stop_placed = False
    try:
        qty = _qty(trade)
        if qty <= 0:
            raise ValueError(f"計算出的下單量為 {qty}，名義金額太小")
        step = "設定逐倉模式"
        try:
            _call("POST", "/fapi/v1/marginType", {
                "symbol": symbol,
                "marginType": "ISOLATED",
            })
        except urllib.error.HTTPError as err:
            log.warning("demo marginType not changed for %s: %s", symbol, _error_detail(err))
        except Exception as err:  # noqa: BLE001
            log.warning("demo marginType not changed for %s: %s", symbol, _exception_detail(err))
        step = "設定槓桿"
        _call("POST", "/fapi/v1/leverage", {"symbol": symbol, "leverage": int(config.LEVERAGE)})
        step = "市價進場"
        order = _call("POST", "/fapi/v1/order", {
            "symbol": symbol,
            "side": side,
            "type": "MARKET",
            "quantity": f"{qty:.3f}",
            "newClientOrderId": _client_order_id(trade),
        })
        entry_order_id = order.get("orderId")
        step = "掛止損 STOP_MARKET"
        _place_close_algo(symbol, close_side, "STOP_MARKET", _price(trade.asset, trade.sl))
        stop_placed = True
        if trade.tp is not None:
            step = "掛止盈 TAKE_PROFIT_MARKET"
            _place_close_algo(symbol, close_side, "TAKE_PROFIT_MARKET", _price(trade.asset, trade.tp))
        return (
            f"\n🎮 <b>幣安模擬盤</b>：已下單 {symbol} {qty:.3f}，"
            f"槓桿 {int(config.LEVERAGE)}x 逐倉，止損/止盈已掛，"
            f"訂單編號 {entry_order_id}（假錢）"
        )
    except urllib.error.HTTPError as err:
        detail = _error_detail(err)
        log.warning("demo place_entry failed at %s: %s", step, detail)
        return _entry_failure(step, detail, entry_order_id, stop_placed)
    except Exception as err:  # noqa: BLE001 - never break signal delivery
        detail = _exception_detail(err)
        log.warning("demo place_entry failed at %s: %s", step, detail)
        return _entry_failure(step, detail, entry_order_id, stop_placed)


def _entry_failure(step: str, detail: str, entry_order_id, stop_placed: bool) -> str:
    line = f"\n🎮 <b>幣安模擬盤</b>：下單失敗（{step}；{detail}）"
    if entry_order_id is not None and not stop_placed:
        line += (
            f" ⚠️ 市價單已送出（訂單編號 {entry_order_id}），但止損可能未掛上，"
            "請立即檢查 testnet 持倉並手動補掛止損/止盈"
        )
    elif entry_order_id is not None:
        line += (
            f" ⚠️ 市價單與止損已送出（訂單編號 {entry_order_id}），"
            "但止盈可能未掛上，請檢查 testnet 持倉"
        )
    return line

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
                        "type": "MARKET",
                        # 3 decimals to match entry quantity precision;
                        # 2 decimals would leave a 0.003 ETH remainder.
                        "quantity": f"{abs(amt):.3f}",
                        "reduceOnly": "true",
                    })
        # TP/SL now live in the algo service, so cancelling regular open
        # orders alone would leave the other leg armed.  Best-effort each:
        # one failing must not stop the other.
        for path in ("/fapi/v1/algoOpenOrders", "/fapi/v1/allOpenOrders"):
            try:
                _call("DELETE", path, {"symbol": symbol})
            except Exception as err:  # noqa: BLE001
                log.warning("demo cancel %s failed for %s: %s", path, symbol, _exception_detail(err))
        return "\n🎮 <b>幣安模擬盤</b>：已同步出場（假錢）"
    except urllib.error.HTTPError as err:
        detail = _error_detail(err)
        log.warning("demo handle_event failed: %s", detail)
        return f"\n🎮 <b>幣安模擬盤</b>：同步出場失敗（{detail}）"

    except Exception as err:  # noqa: BLE001 - never break signal delivery
        detail = _exception_detail(err)
        log.warning("demo handle_event failed: %s", detail)
        return f"\n🎮 <b>幣安模擬盤</b>：同步出場失敗（{detail}）"


__all__ = ["enabled", "place_entry", "handle_event"]

