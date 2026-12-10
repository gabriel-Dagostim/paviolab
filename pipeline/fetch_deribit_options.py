"""Negocios de opcoes da Deribit (API publica, gratis), ultimos N dias de BTC e ETH.

Guarda cada negocio (tempo, instrumento, lado agressor, quantidade, preco, preco do indice, IV, bloco) e
um resumo por 5 min: premio comprado/vendido em calls e puts, fluxo de vencimentos curtos (<= 2 dias), blocos grandes,
IV media. Saida: data/history_max/options/<CUR>_trades.parquet e <CUR>_5m.parquet
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _P
LAB_ROOT = _P(_os.environ.get("LAB_ROOT", _P(__file__).resolve().parents[1]))  # raiz do projeto

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

OUT = (LAB_ROOT / "data" / "history_max" / "options")
OUT.mkdir(parents=True, exist_ok=True)
S = requests.Session()
URL = "https://history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time"


def fetch(cur: str, days: int) -> pd.DataFrame:
    end = int(time.time() * 1000)
    start = end - days * 86400 * 1000
    rows, t = [], start
    while t < end:
        j = None
        for a in range(4):
            try:
                j = S.get(URL, params={"currency": cur, "kind": "option", "start_timestamp": t, "end_timestamp": end,
                                       "count": 1000, "sorting": "asc", "include_old": "true"}, timeout=30).json()
                break
            except Exception:
                time.sleep(1 + a)
        res = (j or {}).get("result", {})
        tr = res.get("trades", [])
        if not tr:
            break
        for x in tr:
            rows.append((x["timestamp"], x["instrument_name"], x["direction"], float(x["amount"]), float(x["price"]),
                         float(x.get("index_price") or 0), float(x.get("iv") or np.nan), 1 if x.get("block_trade_id") else 0))
        nt = tr[-1]["timestamp"]
        t = nt + 1 if nt >= t else t + 60_000
        if not res.get("has_more") and len(tr) < 1000:
            break
        time.sleep(0.06)
    df = pd.DataFrame(rows, columns=["ts", "inst", "dir", "amount", "price", "index", "iv", "block"])
    df["timestamp"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df.drop(columns=["ts"]).drop_duplicates()


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    p = df["inst"].str.split("-", expand=True)
    df = df.assign(exp=pd.to_datetime(p[1], format="%d%b%y", errors="coerce", utc=True) + pd.Timedelta(hours=8),
                   strike=pd.to_numeric(p[2], errors="coerce"), cp=p[3])
    df["usd"] = df["price"] * df["index"] * df["amount"]
    df["dte_d"] = (df["exp"] - df["timestamp"]).dt.total_seconds() / 86400
    short = df["dte_d"] <= 2
    buy = df["dir"] == "buy"
    call = df["cp"] == "C"
    feats = pd.DataFrame({
        "call_buy_usd": np.where(call & buy, df["usd"], 0.0), "call_sell_usd": np.where(call & ~buy, df["usd"], 0.0),
        "put_buy_usd": np.where(~call & buy, df["usd"], 0.0), "put_sell_usd": np.where(~call & ~buy, df["usd"], 0.0),
        "short_call_buy": np.where(short & call & buy, df["usd"], 0.0), "short_put_buy": np.where(short & ~call & buy, df["usd"], 0.0),
        "block_usd": np.where(df["block"] == 1, df["usd"], 0.0), "iv": df["iv"], "n": 1.0,
    }, index=df["timestamp"])
    g = feats.resample("5min", label="left", closed="left").agg({c: ("mean" if c == "iv" else "sum") for c in feats.columns})
    return g.reset_index()


if __name__ == "__main__":
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    for cur in ("ETH", "BTC"):
        t0 = time.time()
        df = fetch(cur, days)
        df.to_parquet(OUT / f"{cur}_trades.parquet", index=False)
        s5 = summarize(df)
        s5.to_parquet(OUT / f"{cur}_5m.parquet", index=False)
        print(f"{cur}: {len(df):,} negocios de opcoes, {len(s5):,} velas 5m, {time.time() - t0:.0f}s", flush=True)
    print("[done]", flush=True)
