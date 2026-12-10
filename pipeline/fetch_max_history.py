"""Baixa o maximo de historico gratuito de velas.

Cripto: data.binance.vision (zip mensal 5m com taker buy volume), 2019-01 ate o mes anterior + API para o mes atual.
Forex: Dukascopy datafeed (BID candles 1m por dia, bi5/LZMA), agregado para M5. Padrao: 2021-01-01 ate ontem.

Saida: data/history_max/<SYM>_5m.parquet (colunas timestamp, open, high, low, close, volume[, taker...]).
Uso: python fetch_max_history.py [crypto|forex|all] [ano_inicio_forex]
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _P
LAB_ROOT = _P(_os.environ.get("LAB_ROOT", _P(__file__).resolve().parents[1]))  # raiz do projeto

import io
import lzma
import struct
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

OUT = (LAB_ROOT / "data" / "history_max")
OUT.mkdir(parents=True, exist_ok=True)
RAW_FX = OUT / "raw_dukascopy"
RAW_FX.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (research-data-client)"}

CRYPTO = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT", "DOGEUSDT", "ADAUSDT", "LTCUSDT"]
FOREX = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "EURJPY", "USDCHF", "EURGBP", "AUDJPY", "GBPJPY",
         "NZDUSD", "EURAUD", "GBPAUD", "EURCAD", "CADJPY", "CHFJPY", "AUDCAD", "GBPCAD", "EURCHF", "AUDNZD"]
JPY_LIKE = {"USDJPY", "EURJPY", "AUDJPY", "GBPJPY", "CADJPY", "CHFJPY"}
KCOLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "num_trades",
         "taker_buy_base", "taker_buy_quote", "ignore"]


def _month_iter(y0: int, m0: int, y1: int, m1: int):
    y, m = y0, m0
    while (y, m) <= (y1, m1):
        yield y, m
        m += 1
        if m == 13:
            y, m = y + 1, 1


def fetch_crypto(sym: str, start_year: int = 2017) -> int:
    today = date.today()
    last = today.replace(day=1) - timedelta(days=1)
    frames = []
    s = requests.Session()
    for y, m in _month_iter(start_year, 1, last.year, last.month):
        url = f"https://data.binance.vision/data/spot/monthly/klines/{sym}/5m/{sym}-5m-{y}-{m:02d}.zip"
        try:
            r = s.get(url, timeout=60, headers=UA)
        except Exception:
            continue
        if r.status_code != 200:
            continue
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            with z.open(z.namelist()[0]) as fh:
                df = pd.read_csv(fh, header=None, names=KCOLS)
        if not str(df.iloc[0, 0]).isdigit():
            df = df.iloc[1:]
        frames.append(df)
    # mes atual via API
    start_ms = int(pd.Timestamp(today.replace(day=1)).tz_localize("UTC").timestamp() * 1000)
    while True:
        try:
            r = s.get("https://api.binance.com/api/v3/klines",
                      params={"symbol": sym, "interval": "5m", "startTime": start_ms, "limit": 1000}, timeout=30)
            rows = r.json()
        except Exception:
            break
        if not isinstance(rows, list) or not rows:
            break
        frames.append(pd.DataFrame(rows, columns=KCOLS))
        start_ms = int(rows[-1][0]) + 300_000
        if len(rows) < 1000:
            break
    if not frames:
        return 0
    df = pd.concat(frames, ignore_index=True)
    ot = pd.to_numeric(df["open_time"], errors="coerce")
    # data.binance.vision passou a usar microssegundos em 2025+
    ot = np.where(ot > 1e14, ot // 1000, ot)
    df["timestamp"] = pd.to_datetime(ot, unit="ms", utc=True)
    for c in ("open", "high", "low", "close", "volume", "quote_volume", "num_trades", "taker_buy_base", "taker_buy_quote"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[["timestamp", "open", "high", "low", "close", "volume", "quote_volume", "num_trades",
             "taker_buy_base", "taker_buy_quote"]].dropna().drop_duplicates("timestamp").sort_values("timestamp")
    df.to_parquet(OUT / f"{sym}_5m.parquet", index=False)
    return len(df)


def _duka_day(sym: str, d: date) -> pd.DataFrame | None:
    cache = RAW_FX / sym / f"{d.isoformat()}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    url = f"https://datafeed.dukascopy.com/datafeed/{sym}/{d.year}/{d.month - 1:02d}/{d.day:02d}/BID_candles_min_1.bi5"
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=30, headers=UA)
            if r.status_code == 404:
                return None
            if r.status_code != 200:
                time.sleep(1.5 * (attempt + 1))
                continue
            if not r.content:
                return None
            raw = lzma.decompress(r.content)
            n = len(raw) // 24
            rec = struct.unpack(">" + "iiiiif" * n, raw[: n * 24])
            arr = np.array(rec, dtype=float).reshape(n, 6)
            point = 1e3 if sym in JPY_LIKE else 1e5
            base = pd.Timestamp(d).tz_localize("UTC")
            df = pd.DataFrame({
                "timestamp": base + pd.to_timedelta(arr[:, 0], unit="s"),
                "open": arr[:, 1] / point, "close": arr[:, 2] / point,
                "low": arr[:, 3] / point, "high": arr[:, 4] / point, "volume": arr[:, 5],
            })
            df = df[df["volume"] > 0]  # minutos sem negocio (fim de semana) vem com volume 0
            cache.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(cache, index=False)
            return df
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return None


def fetch_forex(sym: str, start: date) -> int:
    days = []
    d = start
    end = date.today() - timedelta(days=1)
    while d <= end:
        if d.weekday() != 5:  # sabado fechado
            days.append(d)
        d += timedelta(days=1)
    frames = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_duka_day, sym, x): x for x in days}
        for f in as_completed(futs):
            res = f.result()
            if res is not None and len(res):
                frames.append(res)
    if not frames:
        return 0
    m1 = pd.concat(frames, ignore_index=True).sort_values("timestamp").drop_duplicates("timestamp")
    m1 = m1.set_index("timestamp")
    m5 = m1.resample("5min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    m5 = m5.reset_index()
    m5.to_parquet(OUT / f"{sym}_5m.parquet", index=False)
    return len(m5)


if __name__ == "__main__" and (len(sys.argv) < 2 or sys.argv[1] != "histdata"):
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    fx_start = date(int(sys.argv[2]), 1, 1) if len(sys.argv) > 2 else date(2021, 1, 1)
    if what in ("crypto", "all"):
        for s in CRYPTO:
            t = time.time()
            print(f"[crypto] {s}: {fetch_crypto(s)} velas 5m em {time.time() - t:.0f}s", flush=True)
    if what in ("forex", "all"):
        for s in FOREX:
            t = time.time()
            print(f"[forex] {s}: {fetch_forex(s, fx_start)} velas 5m em {time.time() - t:.0f}s", flush=True)
    print("[done]", flush=True)


# ---------------------------------------------------------------------------
# HistData.com (M1 ASCII, horario EST fixo = UTC-5, sem horario de verao)
# ---------------------------------------------------------------------------
import re as _re  # noqa: E402

RAW_HD = OUT / "raw_histdata"
RAW_HD.mkdir(parents=True, exist_ok=True)


def _hd_get(sess: requests.Session, pair: str, year: int, month: int | None) -> pd.DataFrame | None:
    tag = f"{year}" if month is None else f"{year}{month:02d}"
    cache = RAW_HD / f"{pair}_{tag}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    page = f"https://www.histdata.com/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/{pair.lower()}/{year}"
    if month is not None:
        page += f"/{month}"
    for attempt in range(3):
        try:
            r = sess.get(page, timeout=40)
            vals = {k: _re.search(rf'name="{k}" id="{k}" value="([^"]*)"', r.text) for k in
                    ("tk", "date", "datemonth", "platform", "timeframe", "fxpair")}
            if not all(vals.values()):
                return None
            data = {k: v.group(1) for k, v in vals.items()}
            z = sess.post("https://www.histdata.com/get.php", data=data, headers={"Referer": page}, timeout=180)
            zf = zipfile.ZipFile(io.BytesIO(z.content))
            name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
            with zf.open(name) as fh:
                df = pd.read_csv(fh, sep=";", header=None, names=["dt", "open", "high", "low", "close", "volume"])
            ts = pd.to_datetime(df["dt"], format="%Y%m%d %H%M%S") + pd.Timedelta(hours=5)
            df["timestamp"] = ts.dt.tz_localize("UTC")
            df = df[["timestamp", "open", "high", "low", "close", "volume"]]
            df.to_parquet(cache, index=False)
            return df
        except Exception:
            time.sleep(3 * (attempt + 1))
    return None


def fetch_forex_histdata(sym: str, start_year: int = 2019) -> int:
    sess = requests.Session()
    sess.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    today = date.today()
    frames = []
    for y in range(start_year, today.year):
        d = _hd_get(sess, sym, y, None)
        if d is not None:
            frames.append(d)
        time.sleep(0.8)
    for m in range(1, today.month + 1):
        d = _hd_get(sess, sym, today.year, m)
        if d is not None:
            frames.append(d)
        time.sleep(0.8)
    if not frames:
        return 0
    m1 = pd.concat(frames, ignore_index=True).drop_duplicates("timestamp").sort_values("timestamp").set_index("timestamp")
    m5 = m1.resample("5min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "count"}).dropna().reset_index()
    m5 = m5.rename(columns={"volume": "m1_count"})
    m5["volume"] = m5["m1_count"].astype(float)
    m5.to_parquet(OUT / f"{sym}_5m.parquet", index=False)
    return len(m5)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "histdata":
    y0 = int(sys.argv[2]) if len(sys.argv) > 2 else 2019
    for s in FOREX:
        t = time.time()
        print(f"[histdata] {s}: {fetch_forex_histdata(s, y0)} velas 5m em {time.time() - t:.0f}s", flush=True)
    print("[done histdata]", flush=True)
