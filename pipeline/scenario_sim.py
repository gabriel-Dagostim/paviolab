"""Simulacao de cenarios por analogos historicos (k-vizinhos) para os sinais das teorias.

Para cada sinal (teoria da whitelist ou gatilho da doutrina) em BTC/ETH/SOL/XRP:
  - descreve a vela fechada por 22 features padronizadas (anatomia, sequencia, RSI, BB, EMAs, volume, MTF, hora);
  - busca os K=300 cenarios mais parecidos no PASSADO (ate 2025-12-31, todas as 8 criptos, mesmo sentido do sinal);
  - simula a proxima vela pelos desfechos desses analogos: P(win), e o drawdown intravela tipico (1m, 2024+).
Avaliacao honesta: consultas = sinais de 2026 (nunca vistos pelo indice). Mede se P(win) dos analogos separa
vencedores de perdedores (WR por faixa de P), ou seja, se a simulacao melhora a taxa de acerto.
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _P
LAB_ROOT = _P(_os.environ.get("LAB_ROOT", _P(__file__).resolve().parents[1]))  # raiz do projeto

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

ROOT = LAB_ROOT
sys.path.insert(0, str(ROOT / "src"))
from train_model_v5_doctrine import summarize  # noqa: E402

EV = ROOT / "data" / "history_max" / "v6_events"
FEATS = ["ret_1_atr", "ret_3_atr", "ret_6_atr", "range_vs_atr", "body_ratio", "upper_wick_ratio", "lower_wick_ratio",
         "close_pos_in_range", "rsi_7", "rsi_14", "bb_pos", "dist_ema_21_atr", "dist_ema_50_atr", "adx_14",
         "m15_rsi14", "h1_rsi14", "atr_rel_24", "vol_ratio_5_50", "taker_buy_ratio", "quote_vol_z24", "hour_sin", "hour_cos"]


def main(k: int = 300) -> None:
    t0 = time.time()
    parts = [pd.read_parquet(p) for p in EV.glob("*_events.parquet")]
    df = pd.concat(parts, ignore_index=True)
    df["ts"] = pd.to_datetime(df["timestamp"], utc=True)
    df["win"] = np.where(df["doc_dir"] == 1, df["target_up"], df["target_down"]).astype(int)
    X = df[FEATS].astype(float)
    # orienta pelo sentido do sinal (cenario de CALL espelhado = cenario de PUT)
    sgn = df["doc_dir"].astype(float).values
    for c in ("ret_1_atr", "ret_3_atr", "ret_6_atr", "dist_ema_21_atr", "dist_ema_50_atr"):
        X[c] = X[c] * sgn
    for c in ("rsi_7", "rsi_14", "m15_rsi14", "h1_rsi14"):
        X[c] = (X[c] - 50) * sgn
    X["bb_pos"] = (X["bb_pos"] - 0.5) * sgn
    X["close_pos_in_range"] = (X["close_pos_in_range"] - 0.5) * sgn
    X["taker_buy_ratio"] = (X["taker_buy_ratio"] - 0.5) * sgn
    uw, lw = X["upper_wick_ratio"].copy(), X["lower_wick_ratio"].copy()
    X["upper_wick_ratio"] = np.where(sgn > 0, uw, lw)
    X["lower_wick_ratio"] = np.where(sgn > 0, lw, uw)
    hist = (df["ts"] < pd.Timestamp("2026-01-01", tz="UTC")).values
    mu, sd = X[hist].mean(), X[hist].std().replace(0, 1)
    Z = ((X - mu) / sd).clip(-6, 6).fillna(0).to_numpy(dtype=np.float32)
    q = (~hist) & df["symbol"].isin(["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"]).values
    nn = NearestNeighbors(n_neighbors=k, algorithm="auto", n_jobs=-1).fit(Z[hist])
    _, idx = nn.kneighbors(Z[q])
    hw = df.loc[hist, "win"].to_numpy()
    p_analog = hw[idx].mean(axis=1)
    out = df.loc[q, ["ts", "symbol", "doc_tag", "doc_dir", "win", "target_tie"]].copy()
    out["p_analog"] = p_analog
    out.to_parquet(ROOT / "reports" / "scenario_sim_2026.parquet", index=False)
    res = {"k": k, "consultas_2026": int(q.sum()), "base": summarize(out["win"].values, out["target_tie"].values)}
    for thr in (0.50, 0.52, 0.54, 0.56, 0.58, 0.60):
        m = out["p_analog"].values >= thr
        res[f"p>={thr}"] = summarize(out["win"].values[m], out["target_tie"].values[m])
    # combinado com o v6 (OOF 2026)
    v6 = pd.read_parquet(ROOT / "reports" / "v6_long_crypto_oof.parquet")
    v6["ts"] = pd.to_datetime(v6["ts_utc"], utc=True)
    mm = out.merge(v6[["ts", "symbol", "p_win"]], on=["ts", "symbol"], how="left")
    for thr in (0.52, 0.55):
        for a in (0.52, 0.55):
            m = (mm["p_win"].values >= thr) & (mm["p_analog"].values >= a)
            res[f"v6>={thr}&analog>={a}"] = summarize(mm["win"].values[m], mm["target_tie"].values[m])
        m = mm["p_win"].values >= thr
        res[f"v6>={thr}"] = summarize(mm["win"].values[m], mm["target_tie"].values[m])
    res["elapsed_s"] = round(time.time() - t0)
    (ROOT / "reports" / "scenario_sim.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for kk, v in res.items():
        if isinstance(v, dict):
            print(kk, v["trades"], v["wr_digital"], v["wilson95_digital"], flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
