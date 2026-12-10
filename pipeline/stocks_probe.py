"""Sonda rapida: as teorias de reversao em M5 funcionam em acoes/ETFs americanos? (60 dias, yfinance 5m, so pregao regular)

Para cada vela sinal (fechada), entrada no fechamento, saida no fechamento da vela seguinte (5 min).
Mede acerto de direcao e retorno medio em pontos-base (bps) contra o custo (spread estimado).
Sinais: (1) choque |ret| >= 2 ATR -> aposta contra; (2) 3+ velas na mesma direcao com |soma| >= 2 ATR -> contra;
(3) fechamento fora da Bollinger(20,2) -> contra. Comparado com criptos (ETH/BTC Binance, mesmo periodo).
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _P
LAB_ROOT = _P(_os.environ.get("LAB_ROOT", _P(__file__).resolve().parents[1]))  # raiz do projeto

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = LAB_ROOT
STK = ["SPY", "QQQ", "IWM", "AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "META", "GOOGL", "AMD", "NFLX", "JPM", "XOM", "COIN", "MSTR"]
SPREAD_BPS = {"SPY": 0.3, "QQQ": 0.4, "IWM": 0.6}  # ida e volta aproximada; resto 1,5 bps


def signals(d: pd.DataFrame) -> pd.DataFrame:
    c, o, h, l = d["Close"], d["Open"], d["High"], d["Low"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    r = c.diff()
    s = {}
    s["choque2atr"] = np.where(r.abs() >= 2 * atr, -np.sign(r), 0)
    up3 = (r > 0).rolling(3).sum() == 3
    dn3 = (r < 0).rolling(3).sum() == 3
    big = r.rolling(3).sum().abs() >= 2 * atr
    s["sequencia3"] = np.where(up3 & big, -1, np.where(dn3 & big, 1, 0))
    ma, sd = c.rolling(20).mean(), c.rolling(20).std()
    s["bollinger"] = np.where(c > ma + 2 * sd, -1, np.where(c < ma - 2 * sd, 1, 0))
    nxt = c.shift(-1) / c - 1
    same_day = d.index.to_series().dt.date.shift(-1) == d.index.to_series().dt.date
    out = []
    for k, v in s.items():
        m = (v != 0) & same_day.values & nxt.notna().values
        out.append(pd.DataFrame({"sinal": k, "dir": v[m], "ret_bps": (nxt[m] * v[m] * 1e4).values}))
    return pd.concat(out)


rows = []
for sym in STK:
    d = yf.download(sym, period="60d", interval="5m", progress=False, auto_adjust=False, prepost=False)
    if d.empty:
        continue
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    sg = signals(d)
    sg["ativo"], sg["tipo"] = sym, "acao"
    sg["custo_bps"] = SPREAD_BPS.get(sym, 1.5)
    rows.append(sg)
for sym in ("ETHUSDT", "BTCUSDT"):
    d = pd.read_parquet(ROOT / "data" / "history_max" / f"{sym}_5m.parquet")
    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
    d = d[d["timestamp"] >= d["timestamp"].max() - pd.Timedelta(days=60)].set_index("timestamp")
    d = d.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close"})
    sg = signals(d)
    sg["ativo"], sg["tipo"], sg["custo_bps"] = sym, "cripto", 2.0
    rows.append(sg)
df = pd.concat(rows, ignore_index=True)
df["acerto"] = (df["ret_bps"] > 0).astype(int)
df["liq_bps"] = df["ret_bps"] - df["custo_bps"]
res = df.groupby(["tipo", "sinal"]).agg(n=("acerto", "size"), acerto=("acerto", "mean"), ret_bps=("ret_bps", "mean"),
                                       liquido_bps=("liq_bps", "mean")).round(3)
print(res.to_string())
print("\nPor ativo (todos os sinais):")
pa = df.groupby("ativo").agg(n=("acerto", "size"), acerto=("acerto", "mean"), liquido_bps=("liq_bps", "mean")).round(3)
print(pa.sort_values("liquido_bps", ascending=False).to_string())
(ROOT / "reports" / "stocks_probe.json").write_text(json.dumps({"por_sinal": res.reset_index().to_dict("records"),
                                                               "por_ativo": pa.reset_index().to_dict("records")}, indent=1, default=str), encoding="utf-8")
