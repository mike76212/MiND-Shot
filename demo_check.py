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
