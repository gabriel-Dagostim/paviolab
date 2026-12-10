"""Features v8 (literatura + indices novos). Todas causais: linha t = vela que ABRE em t e FECHA em t+5min.

Bloco A (so OHLCV, 2019+): fase de 15 min, retornos da mesma fase (1h/1d/5d), volume relativo ao mesmo horario,
Amihud, saltos (variacao bipotencia), autocorrelacao rolante, razao de variancia, Heikin-Ashi, Williams %R, MFI,
Keltner, Donchian, OBV.
Bloco B (indices 2021+, conservador quanto ao momento de publicacao):
  - Coinbase premium usando a vela ANTERIOR (t-5min) para nao depender da publicacao imediata da Coinbase;
  - perpetuo / premium index da Binance na propria vela t (mesma bolsa, publicado no fechamento);
  - metricas (OI, L/S) com snapshot de create_time <= t (na abertura da vela, 5 min de defasagem);
  - funding: ultima taxa ja liquidada; DVOL: ultima hora completa.
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _P
LAB_ROOT = _P(_os.environ.get("LAB_ROOT", _P(__file__).resolve().parents[1]))  # raiz do projeto

from pathlib import Path

import numpy as np
import pandas as pd

IDX = (LAB_ROOT / "data" / "indices")


def _z(x: pd.Series, n: int) -> pd.Series:
    return (x - x.rolling(n, min_periods=max(5, n // 3)).mean()) / x.rolling(n, min_periods=max(5, n // 3)).std().replace(0, np.nan)


def block_a(f: pd.DataFrame) -> pd.DataFrame:
    """f: uma serie ordenada com open/high/low/close/volume/quote_volume (saida do pipeline v7)."""
    o, h, l, c, v = f["open"], f["high"], f["low"], f["close"], f["volume"].astype(float)
    ts = pd.to_datetime(f["timestamp"], utc=True)
    nxt_min = (ts + pd.Timedelta(minutes=5)).dt.minute  # minuto em que a proxima vela (operada) abre
    out = pd.DataFrame(index=f.index)
    out["next_is_qh"] = (nxt_min % 15 == 0).astype(float)
    out["next_is_hour"] = (nxt_min == 0).astype(float)
    out["next_qh_phase"] = (nxt_min % 15) / 5.0
    r = np.log(c / o.replace(0, np.nan))
    atr = f["atr_14"].replace(0, np.nan)
    ra = (c - o) / atr
    # mesma fase: a vela que abriu 1h/1d antes da proxima vela (lag 11 e 287 relativos a linha t)
    for name, lag in (("ph_1h", 11), ("ph_1d", 287), ("ph_2d", 575)):
        out[f"samephase_{name}"] = ra.shift(lag)
    out["samephase_5d_mean"] = sum(ra.shift(287 + 288 * k) for k in range(5)) / 5.0
    out["relvol_tod"] = v / (sum(v.shift(288 * k) for k in range(1, 6)) / 5.0).replace(0, np.nan)
    qv = f["quote_volume"].astype(float) if "quote_volume" in f else v * c
    out["amihud_z"] = _z(r.abs() / qv.replace(0, np.nan) * 1e9, 288)
    bv = (np.pi / 2) * (r.abs() * r.abs().shift(1)).rolling(48, min_periods=20).mean()
    out["jump_score"] = r.abs() / np.sqrt(bv.replace(0, np.nan))
    out["jump_recent3"] = (out["jump_score"] > 4).astype(float).rolling(3).max()
    out["autocorr_48"] = r.rolling(48, min_periods=30).corr(r.shift(1))
    out["autocorr_288"] = r.rolling(288, min_periods=100).corr(r.shift(1))
    var1 = r.rolling(96, min_periods=50).var()
    r2 = np.log(c / c.shift(2))
    r6 = np.log(c / c.shift(6))
    out["vr2"] = r2.rolling(96, min_periods=50).var() / (2 * var1).replace(0, np.nan)
    out["vr6"] = r6.rolling(288, min_periods=100).var() / (6 * var1).replace(0, np.nan)
    ha_c = (o + h + l + c) / 4
    ha_o = ha_c.copy()
    ha_o.iloc[0] = (o.iloc[0] + c.iloc[0]) / 2
    ha_o_vals = ha_o.to_numpy(copy=True)
    hc = ha_c.to_numpy()
    for i in range(1, len(ha_o_vals)):
        ha_o_vals[i] = (ha_o_vals[i - 1] + hc[i - 1]) / 2
    ha_dir = np.sign(hc - ha_o_vals)
    st = np.zeros(len(ha_dir))
    for i in range(len(ha_dir)):
        st[i] = ha_dir[i] if i == 0 or np.sign(st[i - 1]) != ha_dir[i] else st[i - 1] + ha_dir[i]
    out["ha_dir"] = ha_dir
    out["ha_streak"] = st
    hh, ll = h.rolling(14).max(), l.rolling(14).min()
    out["williams_r"] = -100 * (hh - c) / (hh - ll).replace(0, np.nan)
    tp = (h + l + c) / 3
    mf = tp * v
    pos = mf.where(tp > tp.shift(1), 0.0).rolling(14).sum()
    neg = mf.where(tp < tp.shift(1), 0.0).rolling(14).sum()
    out["mfi_14"] = 100 - 100 / (1 + pos / neg.replace(0, np.nan))
    ema20 = c.ewm(span=20, adjust=False).mean()
    out["keltner_pos"] = (c - ema20) / (2 * atr)
    dh, dl = h.rolling(20).max(), l.rolling(20).min()
    out["donchian_pos"] = (c - dl) / (dh - dl).replace(0, np.nan)
    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    out["obv_slope_z"] = _z(obv.diff(6), 288)
    return out


def _asof(left: pd.DataFrame, right: pd.DataFrame, on_left: pd.Series, cols: list[str], tol: str) -> pd.DataFrame:
    l2 = pd.DataFrame({"k": pd.to_datetime(on_left.reset_index(drop=True), utc=True).astype("datetime64[ns, UTC]"),
                       "_i": np.arange(len(on_left))}).sort_values("k")
    r2 = right[["timestamp"] + cols].rename(columns={"timestamp": "k"})
    r2["k"] = pd.to_datetime(r2["k"], utc=True).astype("datetime64[ns, UTC]")
    r2 = r2.sort_values("k")
    m = pd.merge_asof(l2, r2, on="k", direction="backward", tolerance=pd.Timedelta(tol))
    return m.sort_values("_i")[cols].reset_index(drop=True)


def _load(kind: str, sym: str, frames: dict | None):
    if frames is not None:
        return frames.get(kind)
    p = IDX / f"{kind}_{sym}.parquet"
    return pd.read_parquet(p) if p.exists() else None


def block_b(f: pd.DataFrame, sym: str, frames: dict | None = None) -> pd.DataFrame:
    """frames: dados ao vivo (live_indices.all_frames); sem frames, le data/indices."""
    ts = pd.to_datetime(f["timestamp"], utc=True).reset_index(drop=True)
    out = pd.DataFrame(index=range(len(ts)))
    close = f["close"].reset_index(drop=True).astype(float)
    atr = f["atr_14"].reset_index(drop=True).replace(0, np.nan)
    cb = _load("coinbase", sym, frames)
    if cb is not None:
        cb = cb[["timestamp", "close"]].rename(columns={"close": "cb_close"})
        prev = _asof(None, cb, ts - pd.Timedelta(minutes=5), ["cb_close"], "1min")["cb_close"]
        bin_prev = close.shift(1)
        prem = (prev - bin_prev) / bin_prev * 1e4
        out["cb_prem_bps"] = prem
        out["cb_prem_z"] = _z(prem, 288)
        out["cb_prem_d"] = prem.diff()
    pp = _load("perp", sym, frames)
    if pp is not None:
        pp = pp.rename(
            columns={"close": "perp_close", "volume": "perp_vol", "taker_buy_volume": "perp_tbv"})
        m = _asof(None, pp, ts, ["perp_close", "perp_vol", "perp_tbv"], "1min")
        basis = (m["perp_close"] - close) / close * 1e4
        out["v8_basis_bps"] = basis
        out["v8_basis_z"] = _z(basis, 288)
        out["perp_taker_ratio"] = (m["perp_tbv"] / m["perp_vol"].replace(0, np.nan))
        out["perp_spot_vol_ratio"] = m["perp_vol"] / f["volume"].reset_index(drop=True).replace(0, np.nan)
    pi = _load("premium", sym, frames)
    if pi is not None:
        pi = pi[["timestamp", "close"]].rename(columns={"close": "prem_idx"})
        m = _asof(None, pi, ts, ["prem_idx"], "1min")["prem_idx"]
        out["prem_idx_bps"] = m * 1e4
        out["prem_idx_z"] = _z(m, 288)
    fu = _load("funding", sym, frames)
    if fu is not None:
        m = _asof(None, fu, ts, ["funding_rate"], "9h")["funding_rate"]
        out["v8_funding_bps"] = m * 1e4
    mt = _load("metrics", sym, frames)
    if mt is not None:
        cols = ["sum_open_interest", "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio",
                "count_long_short_ratio", "sum_taker_long_short_vol_ratio"]
        m = _asof(None, mt, ts, cols, "6min")
        oi = m["sum_open_interest"].astype(float)
        out["oi_chg_1"] = oi.pct_change(1)
        out["oi_chg_6"] = oi.pct_change(6)
        out["oi_chg_z"] = _z(oi.pct_change(1), 288)
        out["toptrader_ls_z"] = _z(m["sum_toptrader_long_short_ratio"].astype(float), 288)
        out["global_ls_z"] = _z(m["count_long_short_ratio"].astype(float), 288)
        out["taker_ls_ratio"] = m["sum_taker_long_short_vol_ratio"].astype(float)
        out["taker_ls_z"] = _z(np.log(m["sum_taker_long_short_vol_ratio"].astype(float).replace(0, np.nan)), 288)
    cur = sym.replace("USDT", "")
    dv = _load("dvol", "BTC" if cur not in ("BTC", "ETH") else cur, frames) if frames is None else frames.get("dvol")
    if dv is not None:
        dv = dv[["timestamp", "close"]].rename(columns={"close": "dvol"})
        dv["timestamp"] = dv["timestamp"] + pd.Timedelta(hours=1)  # so disponivel quando a hora fecha
        m = _asof(None, dv, ts + pd.Timedelta(minutes=5), ["dvol"], "3h")["dvol"]
        out["dvol"] = m
        out["dvol_chg_24h"] = m - m.shift(288)
        rv = np.log(close / close.shift(1)).rolling(288, min_periods=100).std() * np.sqrt(288 * 365) * 100
        out["vrp"] = m - rv
    return out

# --- build fingerprint (nao remover) ---
# fp:U2FsdGVkX1+utuOMRQDmWZXdgQa/tikBua+MYFuCYpbjjQDDf0BgQLA1JfvuCEGr
# fp:/BEwCN0ORNFalmEih7sSLxtGYj/VixRQYzjF8uwX56LzDsZL8mZhE1R5k4W+/R9b
# fp:AvvRQ3mij9mp11uK/pR8YomQ7Y0oM7+LOg1tgxycmcEXv+taljhDyerEmpxBt1ec
# fp:4D86Q2917KWnz5/A6rdxZLXFqeMVXVcBP7/TrjOGRNUbUoCRcsZKwZqfaQ7DPxKu
# fp:tfQxeIy6P+J8PTURttpFmwWA4WB5HWPxxKZFRBUQbxwuJhGv6LMgIv70EL/MItmh
# fp:UL4gy5at/5rUHKvp2AfhuSMqzADonHd1Au8eetLOtj7u8l5rcpuia5gX7DmgimAC
# fp:jvesozkioZUbxwDgvoXUmA==
# ---------------------------------------
