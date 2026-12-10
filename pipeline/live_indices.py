"""Indices ao vivo no MESMO formato dos arquivos de data/indices (para features_v8.block_b).

coinbase: velas 5m Coinbase; perp: velas 5m do perpetuo (fapi); premium: premiumIndexKlines 5m;
funding: historico de funding; metrics: openInterestHist + razoes L/S 5m (futures/data); dvol: Deribit 1h.
Correspondencia com os arquivos diarios da Binance (metrics):
  sum_open_interest <- openInterestHist.sumOpenInterest
  count_toptrader_long_short_ratio <- topLongShortAccountRatio.longShortRatio
  sum_toptrader_long_short_ratio <- topLongShortPositionRatio.longShortRatio
  count_long_short_ratio <- globalLongShortAccountRatio.longShortRatio
  sum_taker_long_short_vol_ratio <- takerlongshortRatio.buySellRatio
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

S = requests.Session()
S.mount("https://", requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=32))
UA = {"User-Agent": "research-data-client"}
CB = {"BTCUSDT": "BTC-USD", "ETHUSDT": "ETH-USD", "SOLUSDT": "SOL-USD", "XRPUSDT": "XRP-USD"}
FAPI = "https://fapi.binance.com"


def _get(url, params, timeout=6):
    for a in range(2):
        try:
            r = S.get(url, params=params, headers=UA, timeout=timeout)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(0.2)
    return None


def coinbase(sym: str, n: int = 300) -> pd.DataFrame | None:
    j = _get(f"https://api.exchange.coinbase.com/products/{CB[sym]}/candles", {"granularity": 300})
    if not j:
        return None
    df = pd.DataFrame(j, columns=["t", "low", "high", "open", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["t"], unit="s", utc=True)
    return df.drop(columns=["t"]).sort_values("timestamp").tail(n).reset_index(drop=True)


def _fk(path: str, sym: str, limit: int, kind: str) -> pd.DataFrame | None:
    j = _get(FAPI + path, {"symbol": sym, "interval": "5m", "limit": limit})
    if not j:
        return None
    rows = [(int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4])) + ((float(k[5]), float(k[7]), int(k[8]), float(k[9])) if kind == "perp" else ())
            for k in j]
    cols = ["ot", "open", "high", "low", "close"] + (["volume", "quote_volume", "count", "taker_buy_volume"] if kind == "perp" else [])
    df = pd.DataFrame(rows, columns=cols)
    df["timestamp"] = pd.to_datetime(df["ot"], unit="ms", utc=True)
    return df.drop(columns=["ot"])


def perp(sym: str, limit: int = 400):
    return _fk("/fapi/v1/klines", sym, limit, "perp")


def premium(sym: str, limit: int = 400):
    return _fk("/fapi/v1/premiumIndexKlines", sym, limit, "premium")


def funding(sym: str) -> pd.DataFrame | None:
    j = _get(FAPI + "/fapi/v1/fundingRate", {"symbol": sym, "limit": 10})
    if not j:
        return None
    return pd.DataFrame({"timestamp": pd.to_datetime([int(x["fundingTime"]) for x in j], unit="ms", utc=True),
                         "funding_rate": [float(x["fundingRate"]) for x in j]})


def metrics(sym: str, limit: int = 400) -> pd.DataFrame | None:
    eps = {"sum_open_interest": ("/futures/data/openInterestHist", "sumOpenInterest"),
           "count_toptrader_long_short_ratio": ("/futures/data/topLongShortAccountRatio", "longShortRatio"),
           "sum_toptrader_long_short_ratio": ("/futures/data/topLongShortPositionRatio", "longShortRatio"),
           "count_long_short_ratio": ("/futures/data/globalLongShortAccountRatio", "longShortRatio"),
           "sum_taker_long_short_vol_ratio": ("/futures/data/takerlongshortRatio", "buySellRatio")}

    def one(item):
        col, (path, key) = item
        j = _get(FAPI + path, {"symbol": sym, "period": "5m", "limit": min(limit, 500)})
        if not j:
            return col, None
        return col, pd.Series([float(x[key]) for x in j], index=pd.to_datetime([int(x["timestamp"]) for x in j], unit="ms", utc=True))

    with ThreadPoolExecutor(max_workers=5) as ex:
        got = dict(ex.map(one, eps.items()))
    if any(v is None for v in got.values()):
        return None
    df = pd.DataFrame(got)
    df.index.name = "timestamp"
    return df.reset_index().sort_values("timestamp")


def dvol(cur: str) -> pd.DataFrame | None:
    now = int(time.time() * 1000)
    j = _get("https://www.deribit.com/api/v2/public/get_volatility_index_data",
             {"currency": cur, "start_timestamp": now - 40 * 86400 * 1000, "end_timestamp": now, "resolution": "3600"}, timeout=10)
    if not j or not j.get("result", {}).get("data"):
        return None
    df = pd.DataFrame(j["result"]["data"], columns=["t", "open", "high", "low", "close"])
    df["timestamp"] = pd.to_datetime(df["t"], unit="ms", utc=True)
    return df.drop(columns=["t"]).sort_values("timestamp")


def all_frames(sym: str) -> dict:
    cur = sym.replace("USDT", "")
    cur = cur if cur in ("BTC", "ETH") else "BTC"
    jobs = {"coinbase": lambda: coinbase(sym), "perp": lambda: perp(sym), "premium": lambda: premium(sym),
            "funding": lambda: funding(sym), "metrics": lambda: metrics(sym), "dvol": lambda: dvol(cur)}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {k: ex.submit(fn) for k, fn in jobs.items()}
        return {k: f.result() for k, f in futs.items()}


if __name__ == "__main__":
    t = time.time()
    fr = all_frames("ETHUSDT")
    print(round(time.time() - t, 2), "s")
    for k, v in fr.items():
        print(k, None if v is None else (len(v), str(v["timestamp"].iloc[-1]), list(v.columns)[:6]))
