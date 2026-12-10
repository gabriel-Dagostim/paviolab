"""5 anos (2021-11 -> hoje) de velas 5m das ~60 criptos USDT mais liquidas da Binance (data.binance.vision + API).

Filtros: sem stablecoins/acoes tokenizadas, poucos empates (tick fino), listadas ha >= 18 meses.
Saida: data/history_max/multi/<SYM>_5m.parquet (com taker buy, numero de trades e volume em USDT).
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _P
LAB_ROOT = _P(_os.environ.get("LAB_ROOT", _P(__file__).resolve().parents[1]))  # raiz do projeto

import io
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

OUT = (LAB_ROOT / "data" / "history_max" / "multi")
OUT.mkdir(parents=True, exist_ok=True)
S = requests.Session()
S.mount("https://", requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32))
KC = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "num_trades",
      "taker_buy_base", "taker_buy_quote", "ignore"]
EXCL = ("USDC", "FDUSD", "TUSD", "BUSD", "DAI", "USDP", "EUR", "UP", "DOWN", "BULL", "BEAR", "WBTC", "USD1", "XUSD", "RLUSD", "PAXG", "XAUT")
HAVE = {"BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT", "DOGEUSDT", "ADAUSDT", "LTCUSDT"}


def universe(n: int) -> list[str]:
    t = S.get("https://api.binance.com/api/v3/ticker/24hr", timeout=20).json()
    out = []
    for x in sorted(t, key=lambda x: -float(x["quoteVolume"])):
        s = x["symbol"]
        if not s.endswith("USDT"):
            continue
        base = s[:-4]
        if any(base.endswith(e) or base == e for e in EXCL) or (base.endswith("B") and len(base) >= 5):
            continue
        if 0.97 <= float(x["lastPrice"]) <= 1.03 and abs(float(x["priceChangePercent"])) < 0.5:
            continue
        out.append(s)
        if len(out) >= n:
            break
    return out


def _month(sym, y, m):
    url = f"https://data.binance.vision/data/spot/monthly/klines/{sym}/5m/{sym}-5m-{y}-{m:02d}.zip"
    for _ in range(3):
        try:
            r = S.get(url, timeout=60)
            if r.status_code == 404:
                return None
            if r.status_code == 200:
                z = zipfile.ZipFile(io.BytesIO(r.content))
                return pd.read_csv(z.open(z.namelist()[0]), header=None, names=KC)
        except Exception:
            time.sleep(1)
    return None


def fetch(sym: str) -> tuple[str, int, float]:
    out = OUT / f"{sym}_5m.parquet"
    if out.exists():
        d = pd.read_parquet(out)
        return sym, len(d), float((d["close"] == d["open"]).mean())
    months = []
    y, m = 2021, 11
    t = date.today()
    while (y, m) < (t.year, t.month):
        months.append((y, m))
        m += 1
        if m == 13:
            y, m = y + 1, 1
    frames = [f for f in (_month(sym, y, m) for y, m in months) if f is not None]
    start_ms = int(pd.Timestamp(t.replace(day=1)).tz_localize("UTC").timestamp() * 1000)
    while True:
        try:
            rows = S.get("https://api.binance.com/api/v3/klines", params={"symbol": sym, "interval": "5m", "startTime": start_ms, "limit": 1000}, timeout=20).json()
        except Exception:
            break
        if not isinstance(rows, list) or not rows:
            break
        frames.append(pd.DataFrame(rows, columns=KC))
        start_ms = int(rows[-1][0]) + 300_000
        if len(rows) < 1000:
            break
    if not frames:
        return sym, 0, 1.0
    df = pd.concat(frames, ignore_index=True)
    df = df[pd.to_numeric(df["open_time"], errors="coerce").notna()]
    ot = pd.to_numeric(df["open_time"]).astype("int64")
    ot = np.where(ot > 1e14, ot // 1000, ot)
    df["timestamp"] = pd.to_datetime(ot, unit="ms", utc=True)
    for c in ("open", "high", "low", "close", "volume", "quote_volume", "num_trades", "taker_buy_base", "taker_buy_quote"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[["timestamp", "open", "high", "low", "close", "volume", "quote_volume", "num_trades", "taker_buy_base", "taker_buy_quote"]]
    df = df.dropna().drop_duplicates("timestamp").sort_values("timestamp")
    tie = float((df["close"] == df["open"]).mean())
    if len(df) >= 288 * 30 * 18 and tie <= 0.15:   # >= 18 meses; empates sao excluidos do alvo no treino
        df.to_parquet(out, index=False)
    return sym, len(df), tie


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 90
    syms = [s for s in universe(n) if s not in HAVE]
    print(f"[5y] {len(syms)} candidatos", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        for sym, rows, tie in ex.map(fetch, syms):
            ok = rows >= 288 * 30 * 18 and tie <= 0.15
            print(f"{sym}: {rows} velas, empates {tie:.1%} -> {'OK' if ok else 'descartado'}", flush=True)
    print("[done]", flush=True)
