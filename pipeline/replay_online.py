"""Replay dia a dia ("ontem como se fosse hoje") com micro-ajuste ONLINE e sem olhar o futuro.

Para cada dia D dos ultimos ~60 dias (sinais reais de ETH/BTC: reversao da whitelist + V8B OOF, entrada +1 s):
- o ajuste e escolhido SO com dias < D (janela movel de 3, 7 ou 14 dias) e aplicado ao dia D inteiro;
- depois o dia D entra no historico e o processo repete para D+1.
Variantes de micro-ajuste:
  A fixo: todos os sinais (referencia)
  B balde: so opera (ativo, fonte, faixa de 4 h) cuja taxa de acerto movel >= 54% (min. 15 sinais)
  C regra: a cada dia escolhe a melhor regra de 1 feature (fluxo/opcoes, quantis) na janela e aplica em D
  D limiar_v8: a cada dia escolhe o limiar de confianca do V8B (0,545..0,60) que mais lucrou na janela
  E combinado: B + D
Metrica: acerto digital e lucro esperado a payout 86% (ponto de equilibrio 53,76%), por dia e no total.
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _P
LAB_ROOT = _P(_os.environ.get("LAB_ROOT", _P(__file__).resolve().parents[1]))  # raiz do projeto

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = LAB_ROOT
BE, PAY = 0.5376, 0.86

df = pd.read_parquet(ROOT / "reports" / "flow_options_base.parquet")
df["t"] = pd.to_datetime(df["t"], utc=True)
o = pd.read_parquet(ROOT / "reports" / "v8cmp_oof_v8b.parquet")
o["t"] = pd.to_datetime(o["timestamp"], utc=True) + pd.Timedelta(minutes=5)
o["conf"] = np.maximum(o["p_up"], 1 - o["p_up"])
df = df.merge(o[["t", "symbol", "conf"]], on=["t", "symbol"], how="left")
df.loc[df["fonte"] != "v8b", "conf"] = np.nan
df["dia"] = df["t"].dt.floor("D")
df["hb"] = df["t"].dt.hour // 4
FEATS = [c for c in df.columns if c.startswith(("flow_", "big_", "intens", "maior", "opc_"))]
dias = sorted(df["dia"].unique())


def lucro(w):
    w = np.asarray(w)
    return float(w.sum() * PAY - (len(w) - w.sum()))


def balde(hist, dd):
    g = hist.groupby(["symbol", "fonte", "hb"])["win"].agg(["size", "mean"])
    ok = g[(g["size"] >= 15) & (g["mean"] >= 0.54)].index
    key = pd.MultiIndex.from_frame(dd[["symbol", "fonte", "hb"]])
    return key.isin(ok)


def regra(hist, dd):
    best = (lucro(hist["win"]) / max(len(hist), 1), None)
    for col in FEATS:
        x = hist[col]
        if x.notna().sum() < 100:
            continue
        for q in (0.2, 0.3, 0.7, 0.8):
            c = x.quantile(q)
            for side in (0, 1):
                mk = (x <= c) if side == 0 else (x > c)
                if mk.mean() < 0.5:
                    continue
                ev = lucro(hist.loc[mk, "win"]) / mk.sum()
                if ev > best[0]:
                    best = (ev, (col, c, side))
    if best[1] is None:
        return np.ones(len(dd), bool), "nenhuma"
    col, c, side = best[1]
    mk = (dd[col] <= c) if side == 0 else (dd[col] > c)
    return (mk | dd[col].isna()).values, f"{col}{'<=' if side == 0 else '>'}{c:.3f}"


def limiar(hist, dd):
    best_t, best_l = 0.545, -1e9
    hv = hist[hist["fonte"] == "v8b"]
    for t in (0.545, 0.55, 0.56, 0.57, 0.58, 0.60):
        l = lucro(hv.loc[hv["conf"] >= t, "win"])
        if l > best_l:
            best_t, best_l = t, l
    return ((dd["fonte"] != "v8b") | (dd["conf"] >= best_t)).values, best_t


out = {}
for W in (3, 7, 14):
    recs = []
    for i, D in enumerate(dias):
        if i < W:
            continue
        hist = df[(df["dia"] >= dias[i - W]) & (df["dia"] < D)]
        dd = df[df["dia"] == D]
        base_v8 = ((dd["fonte"] != "v8b") | (dd["conf"] >= 0.545)).values
        mB = balde(hist, dd)
        mC, rg = regra(hist, dd)
        mD, th = limiar(hist, dd)
        r = {"dia": str(D)[:10], "regra": rg, "limiar": th}
        for nome, m in (("A_fixo", base_v8), ("B_balde", base_v8 & mB), ("C_regra", base_v8 & mC), ("D_limiar", mD),
                        ("E_balde+limiar", mD & mB)):
            w = dd["win"].values[m]
            r[nome] = (int(len(w)), int(w.sum()))
        recs.append(r)
    R = pd.DataFrame(recs)
    res = {}
    for nome in ("A_fixo", "B_balde", "C_regra", "D_limiar", "E_balde+limiar"):
        n = sum(x[0] for x in R[nome]); w = sum(x[1] for x in R[nome])
        dias_pos = sum(1 for x in R[nome] if x[0] and (x[1] * PAY - (x[0] - x[1])) > 0)
        res[nome] = {"trades": n, "acerto": round(w / max(n, 1), 4), "lucro_u": round(w * PAY - (n - w), 1),
                     "dias_lucro": f"{dias_pos}/{len(R)}"}
    out[f"janela_{W}d"] = res
    print(f"\n== janela movel {W} dias ({len(R)} dias testados, cada um sem ver o proprio dia)")
    for k, v in res.items():
        print(f"  {k:16s} {v}")
    if W == 7:
        R.to_csv(ROOT / "reports" / "replay_online_7d_por_dia.csv", index=False)
        print("  regras escolhidas (ultimos 8 dias):", list(R["regra"].tail(8)))
        print("  limiar v8 escolhido (ultimos 8 dias):", list(R["limiar"].tail(8)))
(ROOT / "reports" / "replay_online.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
