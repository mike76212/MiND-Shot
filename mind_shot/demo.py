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
from .strategies import STRATEGY_BY_ID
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


def _detail(exc):
    if isinstance(exc, urllib.error.HTTPError):
        return _error_detail(exc)
    return _exception_detail(exc)


def merged_protection(trades, asset, side):
    """Merged closePosition TP/SL for one symbol/side.

    Binance allows only one closePosition TP and one SL per symbol
    (a second one is rejected with -4130), so every open strategy
    on the same symbol shares a single pair: the widest stop
    (long: lowest SL, short: highest SL) and the nearest target
    (long: lowest TP, short: highest TP).  A revert-to-mean trade
    has no tp; its target (the mean) is a TP candidate.
    """
    sl_candidates = []
    tp_candidates = []
    for trade in trades or []:
        if getattr(trade, "asset", None) != asset:
            continue
        if getattr(trade, "side", None) != side:
            continue
        if getattr(trade, "sl", None):
            sl_candidates.append((trade.sl, trade.strategy_id))
        if getattr(trade, "tp", None):
            tp_candidates.append((trade.tp, trade.strategy_id))
        target = getattr(trade, "target", None)
        if target and ((side == "long" and target > trade.entry) or (side == "short" and target < trade.entry)):
            tp_candidates.append((target, trade.strategy_id))
    pick = min if side == "long" else max
    sl = pick(sl_candidates) if sl_candidates else (None, None)
    tp = pick(tp_candidates) if tp_candidates else (None, None)
    return {"tp": tp[0], "tp_from": tp[1], "sl": sl[0], "sl_from": sl[1]}


def open_algo_orders(symbol):
    """Current algo open orders (correct endpoint: openAlgoOrders)."""
    result = _call("GET", "/fapi/v1/openAlgoOrders", {"symbol": symbol})
    return result if isinstance(result, list) else []


def _existing_levels(orders):
    levels = {"tp": None, "sl": None}
    for order in orders or []:
        if not isinstance(order, dict):
            continue
        if str(order.get("algoStatus", "NEW")).upper() not in ("NEW", "WORKING", ""):
            continue
        price = order.get("triggerPrice") or order.get("stopPrice")
        if not price:
            continue
        order_type = str(order.get("type") or order.get("orderType") or "")
        if "TAKE_PROFIT" in order_type:
            levels["tp"] = float(price)
        elif "STOP" in order_type:
            levels["sl"] = float(price)
    return levels


def _levels_match(asset, desired, existing):
    for key in ("tp", "sl"):
        if desired.get(key) is None:
            if existing.get(key) is not None:
                return False
        elif existing.get(key) is None:
            return False
        elif float(_price(asset, desired[key])) != float(existing[key]):
            return False
    return True


_TITLE = "🎮 幣安模擬盤（假錢）"


def _fmt_price(asset, price):
    try:
        value = float(price)
    except (TypeError, ValueError):
        return None
    if not value:
        return None
    return f"{value:,.1f}" if asset == "BTC" else f"{value:,.2f}"


def _strategy_label(trade):
    sid = str(getattr(trade, "strategy_id", "") or "")
    spec = STRATEGY_BY_ID.get(sid)
    if spec is not None:
        kind = "趨勢" if spec.is_trend() else "均值回歸"
    elif any(word in sid.lower() for word in ("revert", "zscore", "vwap", "rsi")):
        kind = "均值回歸"
    elif any(word in sid.lower() for word in ("trend", "donchian", "ema", "breakout")):
        kind = "趨勢"
    else:
        return sid or "未知"
    return f"{kind}（{sid}）"


def _action_label(trade, qty=None):
    action = "做多" if trade.side == "long" else "做空" if trade.side == "short" else str(trade.side)
    label = f"{action} {trade.asset}"
    if qty is not None:
        label += f"（{qty:.3f} 顆）"
    return label


def _status(rows):
    lines = [_TITLE]
    lines += [f"・{key}：{value}" for key, value in rows if value not in (None, "")]
    return "\n".join(lines)


def sync_protection(asset, side, trades, preserve_existing=False):
    """Make the symbol carry exactly one merged TP/SL pair.

    Queries open algo orders first: if the active closePosition
    pair already matches the merged levels, nothing is placed
    (no duplicate, so no -4130).  Otherwise existing algo orders
    for the symbol are cancelled and one merged pair is placed.
    With preserve_existing (caller does not know the other open
    strategies), existing levels are merged in, so protection
    only widens the SL / nears the TP, never narrows it.
    Returns (notes, errors, desired); desired gains sl_placed /
    tp_placed flags.  Error lines carry the step plus the
    Binance code/msg from _call.
    """
    symbol = f"{asset}USDT"
    desired = merged_protection(trades, asset, side)
    desired["sl_placed"] = False
    desired["tp_placed"] = False
    notes = []
    errors = []
    try:
        existing_orders = open_algo_orders(symbol)
    except Exception as exc:
        errors.append(f"查詢保護單失敗（{_detail(exc)}）")
        return notes, errors, desired
    existing = _existing_levels(existing_orders)
    if preserve_existing:
        for key in ("tp", "sl"):
            values = [v for v in (desired.get(key), existing.get(key)) if v]
            if values:
                desired[key] = min(values) if side == "long" else max(values)
    if existing_orders and _levels_match(asset, desired, existing):
        desired["sl_placed"] = existing["sl"] is not None
        desired["tp_placed"] = existing["tp"] is not None
        notes.append(f"保護單已存在（停利 {_fmt_price(asset, existing['tp'])}、停損 {_fmt_price(asset, existing['sl'])}），不重複掛單")
        return notes, errors, desired
    if existing_orders:
        try:
            _call("DELETE", "/fapi/v1/algoOpenOrders", {"symbol": symbol})
        except Exception as exc:
            errors.append(f"取消舊保護單失敗（{_detail(exc)}）")
            return notes, errors, desired
    close_side = "SELL" if side == "long" else "BUY"
    placed = []
    if desired.get("sl"):
        try:
            _place_close_algo(symbol, close_side, "STOP_MARKET", _price(asset, desired["sl"]))
            desired["sl_placed"] = True
            placed.append(f"停損 {_fmt_price(asset, desired['sl'])}（來自 {desired['sl_from']}）")
        except Exception as exc:
            errors.append(f"掛止損失敗（{_detail(exc)}）")
    if desired.get("tp"):
        try:
            _place_close_algo(symbol, close_side, "TAKE_PROFIT_MARKET", _price(asset, desired["tp"]))
            desired["tp_placed"] = True
            placed.append(f"停利 {_fmt_price(asset, desired['tp'])}（來自 {desired['tp_from']}）")
        except Exception as exc:
            errors.append(f"掛止盈失敗（{_detail(exc)}）")
    if placed:
        notes.append("合併保護單已掛好：" + "；".join(placed))
    return notes, errors, desired


def place_entry(trade: Trade, open_trades=None) -> str:
    """Mirror a new paper trade onto Binance testnet.

    open_trades: every currently open strategy trade (including
    this one) so protection is merged per symbol instead of each
    strategy placing its own closePosition pair.  When None,
    existing protection levels are preserved and merged in.
    """
    symbol = f"{trade.asset}USDT"
    side = "BUY" if trade.side == "long" else "SELL"
    qty = _qty(trade)
    entry_order_id = None
    avg_price = None
    try:
        _call("POST", "/fapi/v1/marginType", {"symbol": symbol, "marginType": "ISOLATED"})
    except Exception as exc:
        log.warning("demo marginType not changed for %s: %s", symbol, _detail(exc))
    step = "設定槓桿"
    try:
        _call("POST", "/fapi/v1/leverage", {"symbol": symbol, "leverage": config.LEVERAGE})
        step = "市價進場"
        order = _call("POST", "/fapi/v1/order", {"symbol": symbol, "side": side, "type": "MARKET", "quantity": f"{qty:.3f}", "newClientOrderId": _client_order_id(trade)})
        entry_order_id = order.get("orderId") if isinstance(order, dict) else None
        avg_price = order.get("avgPrice") if isinstance(order, dict) else None
    except Exception as exc:
        detail = _detail(exc)
        log.warning("demo entry %s %s: %s", step, symbol, detail)
        return _entry_failure(step, detail, entry_order_id, False, trade, qty)
    trades = list(open_trades) if open_trades is not None else [trade]
    if trade not in trades:
        trades.append(trade)
    notes, errors, desired = sync_protection(trade.asset, trade.side, trades, preserve_existing=open_trades is None)
    if errors:
        detail = "；".join(notes + errors)
        log.warning("demo protection %s: %s", symbol, detail)
        return _entry_failure("保護單", detail, entry_order_id, desired.get("sl_placed", False), trade, qty)
    detail = "；".join(notes)
    avg = _fmt_price(trade.asset, avg_price)
    entry_price = f"{avg}（市價單成交均價）" if avg else f"{_fmt_price(trade.asset, trade.entry)}（訊號進場價，市價單未回傳成交均價）"
    return _status([
        ("動作", _action_label(trade, qty)),
        ("訂單編號", entry_order_id),
        ("進場價", entry_price),
        ("停利價", _fmt_price(trade.asset, trade.tp if trade.tp is not None else getattr(trade, "target", None))),
        ("停損價", _fmt_price(trade.asset, trade.sl)),
        ("策略", _strategy_label(trade)),
        ("保護單", detail),
    ])


def _entry_failure(step: str, detail: str, entry_order_id, stop_placed: bool, trade=None, qty=None) -> str:
    rows = [
        ("結果", "下單失敗"),
        ("動作", _action_label(trade, qty) if trade is not None else None),
        ("出錯步驟", step),
        ("原因", detail),
        ("訂單編號", entry_order_id),
        ("市價單", ("已送出，止損已掛" if stop_placed else "已送出，保護單未完成，請手動確認") if entry_order_id else None),
        ("策略", _strategy_label(trade) if trade is not None else None),
    ]
    return _status(rows)
         
         
     


def position_amount(symbol):
    rows = _call("GET", "/fapi/v2/positionRisk", {"symbol": symbol})
    for row in rows if isinstance(rows, list) else []:
        if row.get("symbol") == symbol:
            return float(row.get("positionAmt") or 0)
    return 0.0


def handle_event(event: dict, trade: Trade, open_trades=None) -> str:
    """Mirror a paper exit onto Binance testnet.

    open_trades: strategy trades still open after this exit.
    When other strategies on the same symbol remain, only this
    strategy quantity is closed and protection is recomputed
    as the merged pair for the remaining strategies -- the old
    behaviour (close the whole merged position and cancel every
    order for the symbol) stripped their protection.  Only when
    nothing remains (or the position is already flat) are all
    algo/regular orders for the symbol cancelled.
    """
    symbol = f"{trade.asset}USDT"
    remaining = [t for t in (open_trades or []) if t.asset == trade.asset and t.side == trade.side and t.strategy_id != trade.strategy_id]
    step = "查詢部位"
    try:
        amount = position_amount(symbol)
        if amount == 0:
            step = "取消保護單"
            _call("DELETE", "/fapi/v1/algoOpenOrders", {"symbol": symbol})
            _call("DELETE", "/fapi/v1/allOpenOrders", {"symbol": symbol})
            return _status([
        ("結果", "已同步出場（部位已平）"),
        ("動作", _action_label(trade) + " 平倉"),
        ("保護單", "已取消"),
        ("策略", _strategy_label(trade)),
    ])
        close_side = "SELL" if amount > 0 else "BUY"
        close_qty = abs(amount) if not remaining else min(abs(amount), _qty(trade))
        step = "市價平倉"
        order = _call("POST", "/fapi/v1/order", {"symbol": symbol, "side": close_side, "type": "MARKET", "quantity": f"{close_qty:.3f}", "reduceOnly": "true"})
        order_id = order.get("orderId") if isinstance(order, dict) else None
        avg_price = order.get("avgPrice") if isinstance(order, dict) else None
        if remaining:
            notes, errors, desired = sync_protection(trade.asset, trade.side, remaining)
            detail = "；".join(notes + errors)
            if errors:
                log.warning("demo exit protection %s: %s", symbol, detail)
                return _status([
        ("結果", "已同步出場，但保護單同步失敗"),
        ("動作", _action_label(trade, close_qty) + " 平倉"),
        ("訂單編號", order_id),
        ("出場價", f"{_fmt_price(trade.asset, avg_price)}（市價單成交均價）" if _fmt_price(trade.asset, avg_price) else None),
        ("出錯步驟", "保護單同步"), ("原因", detail),
        ("原因", detail),
        ("原因", detail),
        ("原因", detail),
        ("策略", _strategy_label(trade)),
    ])
            return _status([
        ("結果", "已同步出場"),
        ("動作", _action_label(trade, close_qty) + " 平倉"),
        ("訂單編號", order_id),
        ("出場價", f"{_fmt_price(trade.asset, avg_price)}（市價單成交均價）" if _fmt_price(trade.asset, avg_price) else None),
        ("保護單", "其餘策略保護已重算" + (f"（{detail}）" if detail else "")),
        ("策略", _strategy_label(trade)),
    ])
        step = "取消保護單"
        _call("DELETE", "/fapi/v1/algoOpenOrders", {"symbol": symbol})
        _call("DELETE", "/fapi/v1/allOpenOrders", {"symbol": symbol})
        return _status([
        ("結果", "已同步出場"),
        ("動作", _action_label(trade, close_qty) + " 平倉"),
        ("訂單編號", order_id),
        ("出場價", f"{_fmt_price(trade.asset, avg_price)}（市價單成交均價）" if _fmt_price(trade.asset, avg_price) else None),
        ("保護單", "已取消"),
        ("策略", _strategy_label(trade)),
    ])
    except Exception as exc:
        detail = _detail(exc)
        log.warning("demo exit %s %s: %s", step, symbol, detail)
        return _status([
        ("結果", "出場同步失敗"),
        ("動作", _action_label(trade) + " 平倉"),
        ("出錯步驟", step),
        ("原因", detail),
        ("策略", _strategy_label(trade)),
    ])
