import os, time, hmac, hashlib, json, urllib.request, urllib.error
key = os.environ["BINANCE_DEMO_API_KEY"]
secret = os.environ["BINANCE_DEMO_API_SECRET"]
for host in ["https://demo-fapi.binance.com", "https://testnet.binancefuture.com"]:
    ts = int(time.time() * 1000)
    query = f"timestamp={ts}&recvWindow=10000"
    sig = hmac.new(secret.encode(), query.encode(), hashlib.sha256).hexdigest()
    url = f"{host}/fapi/v2/balance?{query}&signature={sig}"
    req = urllib.request.Request(url, headers={"X-MBX-APIKEY": key})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
        print("OK host:", host)
        for row in data:
            if float(row.get("balance", 0)) != 0:
                print(row.get("asset"), "balance", row.get("balance"), "available", row.get("availableBalance"))
        break
    except urllib.error.HTTPError as e:
        print("FAIL host:", host, e.code, e.read().decode()[:300])
    except Exception as e:
        print("FAIL host:", host, type(e).__name__, str(e)[:200])
else:
    raise SystemExit(1)

# Read-only position check (testnet only; no orders placed/cancelled).
TESTNET_HOST = "https://testnet.binancefuture.com"


def signed_get(path, params=""):
    ts = int(time.time() * 1000)
    query = (params + "&" if params else "") + f"timestamp={ts}&recvWindow=10000"
    sig = hmac.new(secret.encode(), query.encode(), hashlib.sha256).hexdigest()
    url = f"{TESTNET_HOST}{path}?{query}&signature={sig}"
    req = urllib.request.Request(url, headers={"X-MBX-APIKEY": key})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode())


def print_position(p):
    print("POSITION", p.get("symbol"), "positionAmt", p.get("positionAmt"), "entryPrice", p.get("entryPrice"), "markPrice", p.get("markPrice"), "unrealizedProfit", p.get("unRealizedProfit", p.get("unrealizedProfit")))


try:
    positions = signed_get("/fapi/v2/positionRisk")
    nonzero = [p for p in positions if float(p.get("positionAmt", 0)) != 0]
    print("positionRisk host:", TESTNET_HOST)
    print("nonzero positions:", len(nonzero))
    for p in nonzero:
        print_position(p)
    if not nonzero:
        eth = [p for p in positions if p.get("symbol") == "ETHUSDT"]
        for p in eth:
            print_position(p)
        if not eth:
            print("ETHUSDT position row: none")
except urllib.error.HTTPError as e:
    print("FAIL positionRisk", e.code, e.read().decode()[:300])
except Exception as e:
    print("FAIL positionRisk", type(e).__name__, str(e)[:200])

try:
    try:
        algo = signed_get("/fapi/v1/algoOpenOrders")
    except urllib.error.HTTPError as e:
        print("FAIL algoOpenOrders primary", e.code, e.read().decode()[:300])
        algo = signed_get("/fapi/v1/allAlgoOrders", "symbol=ETHUSDT&limit=20")
        print("algo fallback path: /fapi/v1/allAlgoOrders symbol=ETHUSDT limit=20")
    rows = algo if isinstance(algo, list) else algo.get("orders", []) if isinstance(algo, dict) else []
    print("algoOpenOrders host:", TESTNET_HOST)
    print("algo orders returned:", len(rows))
    for o in rows:
        print("ALGO", {k: o.get(k) for k in ("symbol", "side", "type", "orderType", "algoType", "quantity", "origQty", "price", "triggerPrice", "stopPrice", "algoId", "orderId", "algoStatus", "status", "closePosition", "reduceOnly", "createTime", "updateTime") if k in o})
    if not isinstance(algo, list):
        print("algoOpenOrders raw:", str(algo)[:500])
except urllib.error.HTTPError as e:
    print("FAIL algoOpenOrders", e.code, e.read().decode()[:300])
except Exception as e:
    print("FAIL algoOpenOrders", type(e).__name__, str(e)[:200])

try:
    open_orders = signed_get("/fapi/v1/openOrders")
    print("openOrders host:", TESTNET_HOST)
    print("open orders:", len(open_orders))
    for o in open_orders:
        print("OPEN", {k: o.get(k) for k in ("symbol", "side", "type", "origQty", "price", "stopPrice", "orderId", "status", "reduceOnly", "closePosition") if k in o})
except urllib.error.HTTPError as e:
    print("FAIL openOrders", e.code, e.read().decode()[:300])
except Exception as e:
    print("FAIL openOrders", type(e).__name__, str(e)[:200])
