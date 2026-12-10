"""Variantes parametrizadas das teorias centrais (para teste prospectivo em massa).

Cada variante: f(df_features) -> Series +1/-1/0 sobre a vela fechada (causal).
Nome: familia|parametros|veto (veto: '-' sem veto, 'A' movimento previo forte exigido, 'AC' + mercado nao parado).
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd


def _sig(call, put, idx):
    c = pd.Series(call, index=idx).fillna(False).to_numpy(bool)
    p = pd.Series(put, index=idx).fillna(False).to_numpy(bool)
    return pd.Series(np.where(c & ~p, 1, np.where(p & ~c, -1, 0)), index=idx)


def _streak(direction: pd.Series) -> np.ndarray:
    d = np.sign(direction.fillna(0).to_numpy())
    out = np.zeros(len(d))
    for i in range(len(d)):
        out[i] = d[i] if i == 0 or d[i] == 0 or np.sign(out[i - 1]) != d[i] else out[i - 1] + d[i]
    return out


def climax(m: float, body: float):
    def f(df):
        rng = df["high"] - df["low"]
        mult = rng / rng.shift(1).rolling(20, min_periods=12).mean().replace(0, np.nan)
        cl = (mult >= m) & (df["body_ratio"] >= body)
        return _sig(cl & (df["close"] < df["open"]), cl & (df["close"] > df["open"]), df.index)
    return f


def exhaust(k: int, rsi_hi: float):
    def f(df):
        st = pd.Series(_streak(df["direction"]), index=df.index)
        return _sig((st <= -k) & (df["rsi_14"] <= 100 - rsi_hi), (st >= k) & (df["rsi_14"] >= rsi_hi), df.index)
    return f


def ema_stretch(d: float, r7: float):
    def f(df):
        x = df["dist_ema_21_atr"]
        return _sig((x <= -d) & (df["rsi_7"] <= r7) & (df["close"] < df["open"]),
                    (x >= d) & (df["rsi_7"] >= 100 - r7) & (df["close"] > df["open"]), df.index)
    return f


def bb_snap(k: float):
    def f(df):
        mid = df["close"].rolling(20).mean()
        sd = df["close"].rolling(20).std(ddof=0)
        return _sig((df["close"] < mid - k * sd) & (df["close"] < df["open"]),
                    (df["close"] > mid + k * sd) & (df["close"] > df["open"]), df.index)
    return f


def zscore(z: float, w: int):
    def f(df):
        r = (df["close"] - df["open"]) / df["open"].replace(0, np.nan)
        mu, sd = r.shift(1).rolling(w, min_periods=w // 2).mean(), r.shift(1).rolling(w, min_periods=w // 2).std().replace(0, np.nan)
        zz = (r - mu) / sd
        return _sig((zz <= -z) & (df["body_ratio"] >= 0.45), (zz >= z) & (df["body_ratio"] >= 0.45), df.index)
    return f


def wick_reject(wr: float, ext: float):
    """Pavio longo na extremidade da banda (rejeicao)."""
    def f(df):
        return _sig((df["lower_wick_ratio"] >= wr) & (df["bb_pos"] <= ext), (df["upper_wick_ratio"] >= wr) & (df["bb_pos"] >= 1 - ext), df.index)
    return f


def momentum_follow(m: float):
    """Contra-teste: seguir a vela forte (testa se momentum vence em algum ativo)."""
    def f(df):
        ra = (df["close"] - df["open"]) / df["atr_14"].replace(0, np.nan)
        return _sig(ra >= m, ra <= -m, df.index)
    return f


def hour_turn_oversold(r: float):
    """Achado do minerador: extremo de RSI na vela que fecha na virada da hora."""
    def f(df):
        ts = pd.to_datetime(df["timestamp"], utc=True) + pd.Timedelta(minutes=5)
        ht = ts.dt.minute == 0
        return _sig(ht & (df["rsi_7"] <= r), ht & (df["rsi_7"] >= 100 - r), df.index)
    return f


def qh_extreme(r: float):
    """Efeito dos 15 min (arXiv 2607.09426): extremo na vela que fecha em :00/:15/:30/:45."""
    def f(df):
        ts = pd.to_datetime(df["timestamp"], utc=True) + pd.Timedelta(minutes=5)
        q = ts.dt.minute % 15 == 0
        return _sig(q & (df["rsi_7"] <= r), q & (df["rsi_7"] >= 100 - r), df.index)
    return f


FAMILIES = {
    "climax": (climax, [dict(m=m, body=b) for m, b in itertools.product((1.6, 1.8, 2.0, 2.4), (0.5, 0.65))]),
    "exhaust": (exhaust, [dict(k=k, rsi_hi=r) for k, r in itertools.product((3, 4, 5), (65, 70, 75))]),
    "ema_stretch": (ema_stretch, [dict(d=d, r7=r) for d, r in itertools.product((2.0, 2.5, 3.0), (15, 20, 25))]),
    "bb_snap": (bb_snap, [dict(k=k) for k in (2.0, 2.5, 3.0)]),
    "zscore": (zscore, [dict(z=z, w=w) for z, w in itertools.product((1.8, 2.2, 2.6), (24, 48, 96))]),
    "wick_reject": (wick_reject, [dict(wr=w, ext=e) for w, e in itertools.product((0.5, 0.6), (0.05, 0.15))]),
    "momentum_follow": (momentum_follow, [dict(m=m) for m in (1.0, 1.5, 2.0)]),
    "hour_turn": (hour_turn_oversold, [dict(r=r) for r in (20, 25, 30)]),
    "qh_extreme": (qh_extreme, [dict(r=r) for r in (15, 20, 25)]),
}


def vetoes(df: pd.DataFrame, d: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """A: movimento previo das 3 ultimas velas >= 0,79 ATR contra a aposta; C: bb_width fora do quintil inferior."""
    ra = ((df["close"] - df["open"]) / df["atr_14"].replace(0, np.nan))
    last3 = ra.rolling(3).sum().to_numpy() * d.to_numpy()
    a_ok = last3 < -0.79
    bbw = df["bb_width"]
    q20 = bbw.rolling(288, min_periods=100).quantile(0.2)
    c_ok = (bbw > q20).to_numpy()
    return a_ok, c_ok


def all_variants(df: pd.DataFrame) -> dict[str, int]:
    """Sinal da ULTIMA linha para cada variante x veto."""
    out = {}
    for fam, (fn, grid) in FAMILIES.items():
        for prm in grid:
            s = fn(**prm)(df)
            v = int(s.iloc[-1])
            if v == 0:
                continue
            a_ok, c_ok = vetoes(df.tail(300), s.tail(300))
            tag = fam + "|" + ",".join(f"{k}={x}" for k, x in prm.items())
            out[tag + "|-"] = v
            if a_ok[-1]:
                out[tag + "|A"] = v
                if c_ok[-1]:
                    out[tag + "|AC"] = v
    return out
