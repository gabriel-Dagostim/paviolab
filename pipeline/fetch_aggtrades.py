"""Fluxo trade a trade (aggTrades, data.binance.vision) resumido POR SEGUNDO, sem guardar o bruto.

Por segundo: volume comprador agressor, volume vendedor agressor, numero de negocios, maior negocio (em USDT),
volume em negocios "grandes" (>= p99 do dia, em USDT) de cada lado.
Saida: data/history_max/flow1s/<SYM>/<data>.parquet. Padrao: ultimos 60 dias de BTC e ETH.
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _P
LAB_ROOT = _P(_os.environ.get("LAB_ROOT", _P(__file__).resolve().parents[1]))  # raiz do projeto

import io
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

OUT = (LAB_ROOT / "data" / "history_max" / "flow1s")
S = requests.Session()
COLS = ["agg_id", "price", "qty", "first_id", "last_id", "ts", "is_buyer_maker", "best_match"]


def day(sym: str, d: date) -> str:
    out = OUT / sym / f"{d.isoformat()}.parquet"
    if out.exists():
        return f"{sym} {d}: cache"
    url = f"https://data.binance.vision/data/spot/daily/aggTrades/{sym}/{sym}-aggTrades-{d.isoformat()}.zip"
    for _ in range(3):
        try:
            r = S.get(url, timeout=300)
            if r.status_code == 404:
                return f"{sym} {d}: 404"
            if r.status_code == 200:
                break
        except Exception:
            r = None
    if r is None or r.status_code != 200:
        return f"{sym} {d}: falhou"
    z = zipfile.ZipFile(io.BytesIO(r.content))
    df = pd.read_csv(z.open(z.namelist()[0]), header=None, names=COLS, usecols=["price", "qty", "ts", "is_buyer_maker"])
    if not str(df.iloc[0, 0]).replace(".", "").isdigit():
        df = df.iloc[1:]
    df["price"] = df["price"].astype(float)
    df["qty"] = df["qty"].astype(float)
    ts = pd.to_numeric(df["ts"]).astype("int64")
    ts = np.where(ts > 1e14, ts // 1000, ts)
    df["sec"] = (ts // 1000).astype("int64")
    df["usd"] = df["price"] * df["qty"]
    maker = df["is_buyer_maker"].astype(str).str.lower().isin(["true", "1"])
    df["buy_usd"] = np.where(~maker, df["usd"], 0.0)   # comprador agressor (taker buy)
    df["sell_usd"] = np.where(maker, df["usd"], 0.0)
    big = df["usd"] >= df["usd"].quantile(0.99)
    df["big_buy"] = np.where(big & ~maker, df["usd"], 0.0)
    df["big_sell"] = np.where(big & maker, df["usd"], 0.0)
    g = df.groupby("sec").agg(buy_usd=("buy_usd", "sum"), sell_usd=("sell_usd", "sum"), n=("usd", "size"),
                              max_usd=("usd", "max"), big_buy=("big_buy", "sum"), big_sell=("big_sell", "sum"),
                              last=("price", "last"))
    g.index = pd.to_datetime(g.index, unit="s", utc=True)
    g.index.name = "timestamp"
    out.parent.mkdir(parents=True, exist_ok=True)
    g.astype("float32").reset_index().to_parquet(out, index=False)
    return f"{sym} {d}: {len(df):,} negocios -> {len(g):,} segundos"


if __name__ == "__main__":
    ndays = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    syms = sys.argv[2:] or ["ETHUSDT", "BTCUSDT"]
    end = date.today() - timedelta(days=1)
    jobs = [(s, end - timedelta(days=i)) for s in syms for i in range(ndays)]
    with ThreadPoolExecutor(max_workers=4) as ex:
        for msg in ex.map(lambda a: day(*a), jobs):
            print(msg, flush=True)
    print("[done]", flush=True)
