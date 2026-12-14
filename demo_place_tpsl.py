"""One-off manual placement of missing TP/SL for an existing demo position.

Hard-coded for exactly one job (authorized 2026-12-14):
  Binance Futures testnet/demo, ETHUSDT long, TP 1470.71, SL 1394.59.

Safety properties:
  * Host is hard-coded to the testnet host; no live host is reachable.
  * Secrets come only from the environment and are never printed.
  * Read-only checks run first; aborts if the long is gone or any
    open/algo order already exists for ETHUSDT.
  * Only SELL conditional algo orders with closePosition=true are
    placed. No market order, no position close.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HOST = "https://testnet.binancefuture.com"
SYMBOL = "ETHUSDT"
TP_TRIGGER = "1470.71"
SL_TRIGGER = "1394.59"

API_KEY = os.environ.get("BINANCE_DEMO_API_KEY", "")
API_SECRET = os.environ.get("BINANCE_DEMO_API_SECRET", "")


def signed_request(method: str, path: str, params: dict | None = None):
    """Return (http_status, parsed_json_or_text). Never prints secrets."""
    query = dict(params or {})
    query["timestamp"] = str(int(time.time() * 1000))
    query["recvWindow"] = "10000"
    encoded = urllib.parse.urlencode(query)
    signature = hmac.new(
        API_SECRET.encode(), encoded.encode(), hashlib.sha256
    ).hexdigest()
    url = f"{HOST}{path}?{encoded}&signature={signature}"
    req = urllib.request.Request(
        url, method=method, headers={"X-MBX-APIKEY": API_KEY}
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8", "replace")
            return resp.status, _parse(body)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        return exc.code, _parse(body)
    except Exception as exc:  # network/TLS/timeout: no order state known
        return 0, {"transport_error": f"{type(exc).__name__}: {exc}"}


def _parse(body: str):
    try:
        return json.loads(body)
    except Exception:
        return {"raw": body}


def is_error(status: int, data) -> bool:
    if status != 200:
        return True
    return isinstance(data, dict) and "code" in data and str(data.get("code")) not in ("200", "0")


def as_list(data) -> list:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("orders", "data", "list"):
            if isinstance(data.get(key), list):
                return data[key]
    return []


def show(label: str, status: int, data) -> None:
    print(f"{label}: HTTP {status} {json.dumps(data, sort_keys=True)}")


def order_type_of(order: dict) -> str:
    for key in ("type", "orderType", "algoType"):
        value = order.get(key)
        if value and value != "CONDITIONAL":
            return str(value)
    return ""


def trigger_of(order: dict) -> str:
    for key in ("triggerPrice", "stopPrice", "price"):
        value = order.get(key)
        if value not in (None, "", "0", "0.0", 0):
            return str(value)
    return ""


def main() -> int:
    if not API_KEY or not API_SECRET:
        print("ABORT: BINANCE_DEMO_API_KEY / BINANCE_DEMO_API_SECRET not set")
        return 2
    print(f"host={HOST} symbol={SYMBOL} tp={TP_TRIGGER} sl={SL_TRIGGER}")

    # 1) Read-only: position must still be a nonzero ETHUSDT long.
    status, data = signed_request(
        "GET", "/fapi/v2/positionRisk", {"symbol": SYMBOL}
    )
    if is_error(status, data):
        show("ABORT positionRisk failed", status, data)
        return 1
    positions = [p for p in as_list(data) if p.get("symbol") == SYMBOL]
    longs = []
    for pos in positions:
        try:
            amt = float(pos.get("positionAmt") or 0)
        except (TypeError, ValueError):
            amt = 0.0
        print(
            "position: positionAmt={} entryPrice={} markPrice={} "
            "positionSide={} leverage={} unRealizedProfit={}".format(
                pos.get("positionAmt"), pos.get("entryPrice"),
                pos.get("markPrice"), pos.get("positionSide"),
                pos.get("leverage"), pos.get("unRealizedProfit"),
            )
        )
        if amt > 0:
            longs.append(pos)
    if not longs:
        print("ABORT: no nonzero ETHUSDT long position; placing nothing")
        return 1

    # 2) Read-only: no existing open or algo TP/SL orders may exist.
    #    Note: the algo endpoint is openAlgoOrders (algoOpenOrders 404s).
    for path, label in (
        ("/fapi/v1/openOrders", "openOrders"),
        ("/fapi/v1/openAlgoOrders", "openAlgoOrders"),
    ):
        status, data = signed_request("GET", path, {"symbol": SYMBOL})
        if is_error(status, data):
            show(f"ABORT {label} check failed", status, data)
            return 1
        existing = as_list(data)
        print(f"{label}: {len(existing)} existing order(s)")
        if existing:
            show(f"ABORT existing {label}", status, existing)
            return 1

    # 3) Place TP then SL, same fixed method as mind_shot/demo.py.
    #    Both are attempted so a TP rejection still leaves SL protection;
    #    neither is ever retried, so no duplicate can be created here.
    failures = 0
    for label, order_type, trigger in (
        ("TP", "TAKE_PROFIT_MARKET", TP_TRIGGER),
        ("SL", "STOP_MARKET", SL_TRIGGER),
    ):
        status, data = signed_request(
            "POST",
            "/fapi/v1/algoOrder",
            {
                "algoType": "CONDITIONAL",
                "symbol": SYMBOL,
                "side": "SELL",
                "type": order_type,
                "triggerPrice": trigger,
                "closePosition": "true",
                "workingType": "MARK_PRICE",
            },
        )
        show(f"{label} {order_type} triggerPrice={trigger} result", status, data)
        if is_error(status, data):
            failures += 1

    # 4) Read-only verification of final TP/SL state and position.
    found = {}
    for path, label in (
        ("/fapi/v1/openAlgoOrders", "verify openAlgoOrders"),
        ("/fapi/v1/openOrders", "verify openOrders"),
    ):
        status, data = signed_request("GET", path, {"symbol": SYMBOL})
        show(label, status, data)
        if is_error(status, data):
            failures += 1
            continue
        for order in as_list(data):
            if not isinstance(order, dict):
                continue
            otype, trigger = order_type_of(order), trigger_of(order)
            try:
                trigger_value = float(trigger)
            except (TypeError, ValueError):
                continue
            if otype == "TAKE_PROFIT_MARKET" and abs(trigger_value - float(TP_TRIGGER)) < 1e-9:
                found["TP"] = order
            if otype == "STOP_MARKET" and abs(trigger_value - float(SL_TRIGGER)) < 1e-9:
                found["SL"] = order
    status, data = signed_request(
        "GET", "/fapi/v2/positionRisk", {"symbol": SYMBOL}
    )
    if is_error(status, data):
        show("verify positionRisk failed", status, data)
        failures += 1
    else:
        for pos in as_list(data):
            if pos.get("symbol") == SYMBOL:
                print(
                    "final position: positionAmt={} entryPrice={} "
                    "markPrice={} positionSide={}".format(
                        pos.get("positionAmt"), pos.get("entryPrice"),
                        pos.get("markPrice"), pos.get("positionSide"),
                    )
                )
    print(f"verified TP present: {'TP' in found}; verified SL present: {'SL' in found}")
    if failures or set(found) != {"TP", "SL"}:
        print("RESULT: INCOMPLETE - see exact results above; not retrying")
        return 1
    print("RESULT: OK - TP and SL algo orders verified open on testnet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
