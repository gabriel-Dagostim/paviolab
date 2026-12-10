"""Teste: prever a proxima vela M5 SO com as ultimas 50 velas (formato puro, sem indicadores nem indices).

Features por vela (lags 1..50, normalizados pelo ATR14 no fechamento atual): retorno, corpo, pavio sup/inf, volume relativo
(media 50), fluxo comprador (taker). Treino 2021-2024, teste 2025-2026 (fora da amostra). Digital: empate = derrota.
Compara com o V8B nas mesmas velas.
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _P
LAB_ROOT = _P(_os.environ.get("LAB_ROOT", _P(__file__).resolve().parents[1]))  # raiz do projeto

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = LAB_ROOT
H = ROOT / "data" / "history_max"
BE = 0.5376
out = {}
for sym in ("ETHUSDT", "BTCUSDT"):
    d = pd.read_parquet(H / f"{sym}_5m.parquet")
    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
    d = d[d["timestamp"] >= "2021-01-01"].reset_index(drop=True)
    o, h, l, c, v = (d[k].astype("float32").values for k in ("open", "high", "low", "close", "volume"))
    tb = d["taker_buy_base"].astype("float32").values if "taker_buy_base" in d else v * 0.5
    tr = np.maximum(h - l, np.maximum(abs(h - np.r_[c[0], c[:-1]]), abs(l - np.r_[c[0], c[:-1]])))
    atr = pd.Series(tr).rolling(14).mean().values
    vm = pd.Series(v).rolling(50).mean().values
    base = {"ret": (c - np.r_[c[0], c[:-1]]), "body": (c - o), "up": (h - np.maximum(o, c)), "dn": (np.minimum(o, c) - l)}
    X = {}
    for k in range(50):
        sh = lambda a: np.r_[np.full(k, np.nan), a[:len(a) - k]]  # noqa: E731
        for nm, arr in base.items():
            X[f"{nm}_{k}"] = sh(arr) / atr
        X[f"vol_{k}"] = sh(v) / vm
        X[f"tk_{k}"] = sh(tb / np.maximum(v, 1e-9)) - 0.5
    X = pd.DataFrame(X).astype("float32")
    nxt_o, nxt_c = np.r_[o[1:], np.nan], np.r_[c[1:], np.nan]
    y_up = (nxt_c > nxt_o).astype(int)
    tie = (nxt_c == nxt_o)
    yr = d["timestamp"].dt.year.values
    ok = ~np.isnan(atr) & ~np.isnan(vm) & ~np.isnan(nxt_c)
    ok[:60] = False
    tr_m = ok & (yr <= 2024) & ~tie
    te_m = ok & (yr >= 2025)
    sp = np.where(tr_m)[0]
    cut = sp[int(len(sp) * 0.85)]
    m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=63, min_child_samples=400, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.5, verbose=-1)
    a, b = sp[sp < cut], sp[sp >= cut]
    m.fit(X.values[a], y_up[a], eval_set=[(X.values[b], y_up[b])], callbacks=[lgb.early_stopping(100, verbose=False)])
    p = m.predict_proba(X.values[te_m])[:, 1]
    conf = np.maximum(p, 1 - p)
    win = np.where(p >= 0.5, y_up[te_m] == 1, (y_up[te_m] == 0) & ~tie[te_m])
    res = {"todas": [int(len(win)), round(float(win.mean()), 4)]}
    for q in (0.8, 0.9, 0.95, 0.99):
        t = np.quantile(conf, q)
        mk = conf >= t
        res[f"top{int(round((1 - q) * 100))}%"] = [int(mk.sum()), round(float(win[mk].mean()), 4)]
    out[sym] = res
    print(sym, res, flush=True)
(ROOT / "reports" / "test_last50.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
