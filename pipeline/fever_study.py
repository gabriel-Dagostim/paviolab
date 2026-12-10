"""Termometro de febre do mercado: atencao do publico (Wikipedia por hora) + Fear & Greed (diario).

Pergunta: a febre muda o acerto dos sinais do V8B (OOF honesto ETH/BTC 2023-2026, confianca >= 0,545)?
Features conhecidas no momento do sinal: hora cheia ANTERIOR completa (atraso de 2 h por seguranca) e F&G do dia anterior.
Regra escolhida em 2023-2024, testada em 2025-2026.
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _P
LAB_ROOT = _P(_os.environ.get("LAB_ROOT", _P(__file__).resolve().parents[1]))  # raiz do projeto

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = LAB_ROOT
OUT = ROOT / "data" / "history_max" / "fever"
OUT.mkdir(parents=True, exist_ok=True)
S = requests.Session()
S.headers["User-Agent"] = "market-research-bot/1.0 (educational)"
ARTS = [("en", "Bitcoin"), ("en", "Ethereum")]


def wiki(lang, art):
    p = OUT / f"wiki_{lang}_{art}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    rows = []
    for y in range(2022, 2027):
        u = (f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/{lang}.wikipedia/all-access/user/{art}/daily/"
             f"{y}0101/{y}1231")
        r = S.get(u, timeout=60)
        if r.status_code == 200:
            rows += [(it["timestamp"], it["views"]) for it in r.json().get("items", [])]
        time.sleep(0.3)
    df = pd.DataFrame(rows, columns=["ts", "views"])
    df["timestamp"] = pd.to_datetime(df["ts"], format="%Y%m%d00", utc=True)
    df = df.drop(columns="ts").drop_duplicates("timestamp")
    df.to_parquet(p, index=False)
    return df


def fng():
    p = OUT / "fng.parquet"
    if p.exists():
        return pd.read_parquet(p)
    j = S.get("https://api.alternative.me/fng/?limit=0&format=json", timeout=30).json()["data"]
    df = pd.DataFrame([(int(x["timestamp"]), int(x["value"])) for x in j], columns=["ts", "fng"])
    df["timestamp"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    df = df.drop(columns="ts").sort_values("timestamp")
    df.to_parquet(p, index=False)
    return df


h = None
for lang, art in ARTS:
    w = wiki(lang, art).set_index("timestamp")["views"].rename(f"{lang}_{art}")
    print(lang, art, len(w), "horas", flush=True)
    h = w.to_frame() if h is None else h.join(w, how="outer")
h = h.sort_index().asfreq("1D")
tot = h.sum(axis=1, min_count=1)
feat = pd.DataFrame(index=h.index)
med30 = tot.rolling(30, min_periods=7).median()
feat["febre_1d"] = tot / med30  # atencao de ontem relativa ao mes
feat["febre_3d"] = tot.rolling(3).mean() / med30
feat["febre_acel"] = tot / tot.rolling(7).mean()  # aceleracao da atencao
feat["febre_btc_eth"] = h["en_Ethereum"] / h["en_Bitcoin"]
feat = feat.shift(1)  # so o dia anterior completo
fg = fng().set_index("timestamp")["fng"]
fg = fg.shift(1)  # F&G de ontem

o = pd.read_parquet(ROOT / "reports" / "v8cmp_oof_v8b.parquet")
o["timestamp"] = pd.to_datetime(o["timestamp"], utc=True)
o["conf"] = np.maximum(o["p_up"], 1 - o["p_up"])
o = o[o["conf"] >= 0.545].copy()
o["win"] = np.where(o["p_up"] >= 0.5, o["y_up"] == 1, (o["y_up"] == 0) & (o["y_tie"] == 0)).astype(int)
o["dir"] = np.where(o["p_up"] >= 0.5, 1, -1)
key = (o["timestamp"] + pd.Timedelta(minutes=5)).dt.floor("1D")
for c in feat.columns:
    o[c] = feat[c].reindex(key).values
o["fng"] = fg.reindex(key).values
o["fng_extremo"] = (o["fng"] - 50).abs()
o["fng_dir"] = (o["fng"] - 50) * o["dir"]  # >0: aposta a favor do humor; <0: contra o humor
o["year"] = o["timestamp"].dt.year
tr, te = o[o["year"] <= 2024], o[o["year"] >= 2025]
print(f"\nV8B >= 0,545: treino 2023-24 n={len(tr)} WR={tr['win'].mean():.4f} | teste 2025-26 n={len(te)} WR={te['win'].mean():.4f}")
res = {}
for col in ["febre_1d", "febre_3d", "febre_acel", "febre_btc_eth", "fng", "fng_extremo", "fng_dir"]:
    q = pd.qcut(tr[col], 5, labels=False, duplicates="drop")
    edges = tr[col].quantile([0.2, 0.4, 0.6, 0.8]).values
    gtr = tr.groupby(q)["win"].mean()
    qte = np.digitize(te[col], edges)
    gte = te.groupby(qte)["win"].agg(["size", "mean"])
    best = None
    for qv in (0.1, 0.2, 0.3, 0.7, 0.8, 0.9):
        c = tr[col].quantile(qv)
        for side in ("<=", ">"):
            mk = (tr[col] <= c) if side == "<=" else (tr[col] > c)
            if mk.mean() < 0.6:
                continue
            wr = tr.loc[mk, "win"].mean()
            if best is None or wr > best[0]:
                best = (wr, c, side)
    wr_tr, c, side = best
    mk = (te[col] <= c) if side == "<=" else (te[col] > c)
    res[col] = {"quintis_treino": [round(x, 4) for x in gtr.values], "quintis_teste": [round(x, 4) for x in gte["mean"].values],
                "regra": f"{col} {side} {c:.3f}", "treino": round(wr_tr, 4),
                "teste_mantidos": [int(mk.sum()), round(float(te.loc[mk, 'win'].mean()), 4)],
                "teste_vetados": [int((~mk).sum()), round(float(te.loc[~mk, 'win'].mean()), 4)]}
    print(col, res[col], flush=True)
(ROOT / "reports" / "fever_study.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
