"""Inferencia ao vivo do v8b (BTC/ETH) + teste de paridade com o pipeline historico."""
from __future__ import annotations
import os as _os
from pathlib import Path as _P
LAB_ROOT = _P(_os.environ.get("LAB_ROOT", _P(__file__).resolve().parents[1]))  # raiz do projeto

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = LAB_ROOT
sys.path.insert(0, str(ROOT / "src"))
from features_v8 import block_a, block_b  # noqa: E402
from train_model import PlattCalibrator  # noqa: E402,F401

SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"]
_M: dict = {}
S = requests.Session()


class _Unp(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "PlattCalibrator":
            from train_model import PlattCalibrator as P
            return P
        return super().find_class(module, name)


def bundle():
    if "b" not in _M:
        with open(ROOT / "models" / "model_v8b.pkl", "rb") as fh:
            _M["b"] = _Unp(fh).load()
    return _M["b"]


def klines_long(sym: str, end_open: pd.Timestamp | None = None, n: int = 2000) -> pd.DataFrame:
    """n velas 5m terminando na vela que ABRE em end_open (inclusive). Sem end_open: ate a ultima disponivel."""
    out = []
    end_ms = None if end_open is None else int(end_open.timestamp() * 1000)
    remaining = n
    while remaining > 0:
        params = {"symbol": sym, "interval": "5m", "limit": min(1000, remaining)}
        if end_ms is not None:
            params["endTime"] = end_ms
        rows = S.get("https://api.binance.com/api/v3/klines", params=params, timeout=8).json()
        if not rows:
            break
        out = rows + out
        end_ms = int(rows[0][0]) - 1
        remaining -= len(rows)
    df = pd.DataFrame([(int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]), float(k[7]), int(k[8]),
                        float(k[9]), float(k[10])) for k in out],
                      columns=["ot", "open", "high", "low", "close", "volume", "quote_volume", "num_trades", "taker_buy_base", "taker_buy_quote"])
    df["timestamp"] = pd.to_datetime(df["ot"], unit="ms", utc=True)
    return df.drop(columns=["ot"]).drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def row_features(rich: pd.DataFrame, rich_btc: pd.DataFrame | None, sym: str, frames: dict | None) -> pd.DataFrame:
    a = block_a(rich)
    b = block_b(rich, sym, frames)
    b.index = rich.index
    f = pd.concat([rich, a, b], axis=1)
    row = f.iloc[[-1]].copy()
    for c in ("btc_ret_1_atr", "btc_ret_3_atr", "btc_taker_delta", "btc_climax_bull", "btc_climax_bear"):
        row[c] = np.nan
    if rich_btc is not None:
        bl = rich_btc.set_index("timestamp")
        ts = row["timestamp"].iloc[0]
        if ts in bl.index:
            r = bl.loc[ts]
            row["btc_ret_1_atr"], row["btc_ret_3_atr"], row["btc_taker_delta"] = r["ret_1_atr"], r["ret_3_atr"], r["taker_delta"]
            row["btc_climax_bull"], row["btc_climax_bear"] = r["is_climax_bull"], r["is_climax_bear"]
    row["coin_vs_btc_div1"] = row["ret_1_atr"] - row["btc_ret_1_atr"].fillna(0)
    row["coin_vs_btc_div3"] = row["ret_3_atr"] - row["btc_ret_3_atr"].fillna(0)
    row["sym_id"] = float(SYMS.index(sym))
    return row


def predict(row: pd.DataFrame) -> float:
    b = bundle()
    X = row.reindex(columns=b["features"]).astype(float)
    return float(b["calibrator"].predict(b["lgbm"].predict_proba(X)[:, 1])[0])


if __name__ == "__main__":
    import lab_core as F
    import live_indices as LI
    from train_model_v8 import CACHE
    sym = sys.argv[1] if len(sys.argv) > 1 else "ETHUSDT"
    ts0 = pd.Timestamp(sys.argv[2] if len(sys.argv) > 2 else "2026-11-27 10:00:00", tz="UTC")
    # caminho historico (arquivos)
    hist = pd.read_parquet(CACHE / f"{sym}.parquet").sort_values("timestamp").reset_index(drop=True)
    hb = pd.read_parquet(CACHE / "BTCUSDT.parquet").sort_values("timestamp").reset_index(drop=True)
    i = int(np.where(hist["timestamp"] == ts0)[0][0])
    rh = row_features(hist.iloc[: i + 1].reset_index(drop=True), hb[hb["timestamp"] <= ts0].reset_index(drop=True), sym, None)
    # caminho ao vivo (APIs)
    kl = klines_long(sym, ts0, 2000)
    kb = klines_long("BTCUSDT", ts0, 2000)
    rich = F._rich_features(kl).reset_index(drop=True)
    rich_b = F._rich_features(kb).reset_index(drop=True)
    fr = LI.all_frames(sym)
    rl = row_features(rich, rich_b, sym, fr)
    feats = bundle()["features"]
    a = rh.reindex(columns=feats).astype(float).iloc[0]
    b = rl.reindex(columns=feats).astype(float).iloc[0]
    diff = ((a - b).abs() / (a.abs() + 1e-9)).sort_values(ascending=False)
    print("vela", ts0, "| p_up historico", round(predict(rh), 4), "| p_up ao vivo", round(predict(rl), 4))
    print("maiores diferencas relativas:")
    print(pd.DataFrame({"hist": a[diff.index[:15]], "live": b[diff.index[:15]], "rel": diff[:15]}).to_string())
