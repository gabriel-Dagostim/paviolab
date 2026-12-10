"""Fluxo trade a trade (aggTrades por segundo) + opcoes Deribit como inputs para os sinais do executor (ETH/BTC).

Sinais: (a) combinacoes de reversao da whitelist; (b) V8B (OOF honesto) com confianca >= 0,545.
Entrada +2 s, saida no fechamento da vela M5 (velas de 1 s). Features CONHECIDAS no fechamento da vela sinal:
- fluxo: desequilibrio comprador/vendedor (10/30/60/300 s), ordens grandes, explosao de intensidade, maior negocio;
- opcoes: premio liquido calls x puts (5 e 30 min), vencimentos curtos, blocos, variacao de IV.
Validacao: corte escolhido nos dias iniciais (~2/3), testado no terco final.
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _P
LAB_ROOT = _P(_os.environ.get("LAB_ROOT", _P(__file__).resolve().parents[1]))  # raiz do projeto

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = LAB_ROOT
sys.path.insert(0, str(ROOT / "src"))
import lab_core as F  # noqa: E402
import theories_antigravity as TA  # noqa: E402
import theories_sim10 as S10  # noqa: E402
from sim10_common import add_sim10_window_features  # noqa: E402

H = ROOT / "data" / "history_max"
WL = F.whitelist()


def flow_frame(sym):
    parts = [pd.read_parquet(p) for p in sorted((H / "flow1s" / sym).glob("*.parquet"))]
    fl = pd.concat(parts, ignore_index=True)
    fl["timestamp"] = pd.to_datetime(fl["timestamp"], utc=True)
    fl = fl.set_index("timestamp").sort_index()
    full = fl.reindex(pd.date_range(fl.index.min(), fl.index.max(), freq="1s"), fill_value=0.0)
    full["last"] = fl["last"].reindex(full.index).ffill()
    return full


def signals(sym, start, end):
    raw = pd.read_parquet(H / f"{sym}_5m.parquet")
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    raw = raw[raw["timestamp"] >= start - pd.Timedelta(days=5)].reset_index(drop=True)
    one = pd.read_parquet(H / "s1full" / f"{sym}_1s.parquet").set_index("timestamp")
    last5 = raw["timestamp"].max()
    a = one[one.index > last5 + pd.Timedelta(minutes=5)].resample("5min", label="left", closed="left").agg(
        {"close": ["first", "max", "min", "last"], "volume": "sum", "taker_buy": "sum"}).dropna()
    if len(a):
        a.columns = ["open", "high", "low", "close", "volume", "taker_buy_base"]
        a = a.reset_index()
        a["quote_volume"] = a["volume"] * a["close"]
        a["num_trades"] = np.nan
        a["taker_buy_quote"] = a["taker_buy_base"] * a["close"]
        raw = pd.concat([raw, a[raw.columns.intersection(a.columns)]], ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    f = F._rich_features(raw).reset_index(drop=True)
    fs = add_sim10_window_features(f, include_lags=False)
    d = np.zeros(len(f), dtype=int)
    best = np.zeros(len(f))
    for (s_, th), pr in WL.items():
        if s_ != sym:
            continue
        if th in ("CLIMAX", "EXHAUST"):
            sig = np.where(f["doc_tag"].values == th, f["doc_dir"].values, 0)
        elif th in TA.THEORIES:
            sig = np.sign(TA.THEORIES[th](f).fillna(0).values).astype(int)
        elif th in S10.THEORIES:
            sig = np.sign(S10.THEORIES[th](fs).values).astype(int)
        else:
            continue
        upd = (sig != 0) & (pr > best)
        d = np.where(upd, sig, d)
        best = np.where(upd, pr, best)
    m = (f["timestamp"] >= start).values & (f["timestamp"] <= end).values & (d != 0)
    rev = pd.DataFrame({"t": pd.to_datetime(f["timestamp"][m], utc=True) + pd.Timedelta(minutes=5), "dir": d[m], "fonte": "reversao",
                        "atr": f["atr_14"].values[m]})
    o = pd.read_parquet(ROOT / "reports" / "v8cmp_oof_v8b.parquet")
    o["timestamp"] = pd.to_datetime(o["timestamp"], utc=True)
    o = o[(o["symbol"] == sym) & (o["timestamp"] >= start) & (o["timestamp"] <= end)]
    conf = np.maximum(o["p_up"], 1 - o["p_up"])
    o = o[conf >= 0.545]
    atr_map = f.set_index("timestamp")["atr_14"]
    v8 = pd.DataFrame({"t": o["timestamp"] + pd.Timedelta(minutes=5), "dir": np.where(o["p_up"] >= 0.5, 1, -1), "fonte": "v8b",
                       "atr": atr_map.reindex(o["timestamp"]).values})
    return pd.concat([rev, v8], ignore_index=True), one["close"]


rows = []
for sym, cur in (("ETHUSDT", "ETH"), ("BTCUSDT", "BTC")):
    fl = flow_frame(sym)
    start, end = fl.index.min() + pd.Timedelta(hours=1), min(fl.index.max(), pd.Timestamp("2026-11-26 23:00", tz="UTC"))
    sg, c1 = signals(sym, start, end - pd.Timedelta(minutes=10))
    opt = None
    op = H / "options" / f"{cur}_5m.parquet"
    if op.exists():
        opt = pd.read_parquet(op)
        opt["timestamp"] = pd.to_datetime(opt["timestamp"], utc=True)
        opt = opt.set_index("timestamp").sort_index()
    B = pd.DatetimeIndex(sg["t"])
    d = sg["dir"].values
    buy, sell = fl["buy_usd"], fl["sell_usd"]
    feats = {}
    for w in (10, 30, 60, 300):
        b_, s_ = buy.rolling(w).sum(), sell.rolling(w).sum()
        feats[f"flow_imb{w}"] = ((b_ - s_) / (b_ + s_).replace(0, np.nan)).reindex(B - pd.Timedelta(seconds=1)).values * d
    for w in (60, 300):
        bb, bs = fl["big_buy"].rolling(w).sum(), fl["big_sell"].rolling(w).sum()
        feats[f"big_imb{w}"] = ((bb - bs) / (bb + bs).replace(0, np.nan)).reindex(B - pd.Timedelta(seconds=1)).fillna(0).values * d
    n30, n300 = fl["n"].rolling(30).sum(), fl["n"].rolling(300).sum()
    feats["intensidade30"] = (n30 / (n300 / 10)).reindex(B - pd.Timedelta(seconds=1)).values
    mx60 = fl["max_usd"].rolling(60).max()
    med = fl["max_usd"].rolling(3600).median()
    feats["maior60_rel"] = (mx60 / med.replace(0, np.nan)).reindex(B - pd.Timedelta(seconds=1)).values
    if opt is not None:
        prem = (opt["call_buy_usd"] - opt["call_sell_usd"]) - (opt["put_buy_usd"] - opt["put_sell_usd"])
        tot = opt[["call_buy_usd", "call_sell_usd", "put_buy_usd", "put_sell_usd"]].sum(axis=1)
        k = B - pd.Timedelta(minutes=5)  # barra de opcoes que fecha no fechamento da vela sinal
        feats["opc_liq5"] = (prem / tot.replace(0, np.nan)).reindex(k).values * d
        feats["opc_liq30"] = (prem.rolling(6).sum() / tot.rolling(6).sum().replace(0, np.nan)).reindex(k).values * d
        sh = opt["short_call_buy"] - opt["short_put_buy"]
        feats["opc_curto30"] = (sh.rolling(6).sum() / tot.rolling(6).sum().replace(0, np.nan)).reindex(k).values * d
        feats["opc_bloco30"] = opt["block_usd"].rolling(6).sum().reindex(k).values
        feats["opc_iv_d30"] = (opt["iv"].ffill() - opt["iv"].ffill().shift(6)).reindex(k).values
    en = c1.reindex(B + pd.Timedelta(seconds=1)).values
    ex = c1.reindex(B + pd.Timedelta(minutes=5) - pd.Timedelta(seconds=1)).values
    win = np.where(d == 1, ex > en, ex < en).astype(int)
    df = pd.DataFrame(feats)
    df["win"], df["t"], df["symbol"], df["fonte"] = win, B, sym, sg["fonte"].values
    ok = ~np.isnan(en) & ~np.isnan(ex)
    rows.append(df[ok])
    print(sym, int(ok.sum()), "sinais", flush=True)
df = pd.concat(rows, ignore_index=True)
df.to_parquet(ROOT / "reports" / "flow_options_base.parquet")
cut = df["t"].quantile(0.66)
print(f"base n={len(df)} WR={df['win'].mean():.4f} | corte treino/teste em {cut}")
res, oos = {}, {}
for fonte in ("reversao", "v8b", "todos"):
    g0 = df if fonte == "todos" else df[df["fonte"] == fonte]
    tr, te = g0[g0["t"] < cut], g0[g0["t"] >= cut]
    print(f"\n== {fonte}: n={len(g0)} WR={g0['win'].mean():.4f} | treino {len(tr)} teste {len(te)}")
    for col in [c for c in g0.columns if c not in ("win", "t", "symbol", "fonte")]:
        x = g0[col]
        if x.notna().sum() < 200:
            continue
        q = pd.qcut(x, 5, labels=False, duplicates="drop")
        gq = g0.groupby(q)["win"].agg(["size", "mean"])
        res[f"{fonte}|{col}"] = float(gq["mean"].max() - gq["mean"].min())
        best = None
        for qv in (0.1, 0.2, 0.3, 0.7, 0.8, 0.9):
            c = tr[col].quantile(qv)
            for side in ("<=", ">"):
                mk = (tr[col] <= c) if side == "<=" else (tr[col] > c)
                if mk.mean() < 0.5:
                    continue
                wr = tr.loc[mk, "win"].mean()
                if best is None or wr > best[0]:
                    best = (wr, c, side)
        if best is None:
            continue
        wr_tr, c, side = best
        mk = (te[col] <= c) if side == "<=" else (te[col] > c)
        oos[f"{fonte}|{col}"] = {"regra": f"{col} {side} {c:.4f}", "treino": round(float(wr_tr), 4),
                                 "teste_mantidos": [int(mk.sum()), round(float(te.loc[mk, 'win'].mean()), 4)],
                                 "teste_vetados": [int((~mk).sum()), round(float(te.loc[~mk, 'win'].mean()), 4)]}
        print(f"{col:16s} quintis " + " ".join(f"{r['mean']:.3f}" for _, r in gq.iterrows()) + f" | {oos[f'{fonte}|{col}']}")
(ROOT / "reports" / "flow_options_study.json").write_text(json.dumps({"spread": res, "oos": oos}, indent=1), encoding="utf-8")
