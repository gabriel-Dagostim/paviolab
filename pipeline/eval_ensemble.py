"""Ensemble v9 (multiativo) + v8b (indices): media das probabilidades calibradas, avaliada nas MESMAS velas OOF
de ETH/BTC (2023-2026). Promove so se superar os dois modelos sozinhos em 2025-2026 (lucro esperado a 86%).
Pesos testados: 0,3 / 0,5 / 0,7 para o v9 (escolhido em 2023-2024, aplicado em 2025-2026).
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
from train_model_v5_doctrine import summarize  # noqa: E402

BE = 0.5376


def stats(df, pcol, years, thr):
    g = df[df["year"].isin(years)]
    conf = np.maximum(g[pcol], 1 - g[pcol])
    win = np.where(g[pcol] >= 0.5, g["y_up"] == 1, (g["y_up"] == 0) & (g["y_tie"] == 0)).astype(int)
    mk = conf >= thr
    s = summarize(win[mk.values], g["y_tie"].values[mk.values].astype(int))
    return s["trades"], s["wr_digital"], s["trades"] * (s["wr_digital"] - BE)


if __name__ == "__main__":
    v9 = pd.read_parquet(ROOT / "reports" / "v9cmp_oof_v9_multi.parquet")
    v8 = pd.read_parquet(ROOT / "reports" / "v8cmp_oof_v8b.parquet")
    for d in (v9, v8):
        d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
    m = v9.merge(v8[["timestamp", "symbol", "p_up"]].rename(columns={"p_up": "p_v8"}), on=["timestamp", "symbol"], how="inner")
    m = m.rename(columns={"p_up": "p_v9"})
    out = {}
    best_w, best_sc = None, -1e9
    for w in (0.3, 0.5, 0.7):
        m[f"p_ens{w}"] = w * m["p_v9"] + (1 - w) * m["p_v8"]
        sc = sum(stats(m, f"p_ens{w}", [2023, 2024], t)[2] for t in (0.545, 0.56))
        out[f"escolha_2023_24_w{w}"] = round(sc, 1)
        if sc > best_sc:
            best_w, best_sc = w, sc
    out["peso_v9_escolhido"] = best_w
    for col in ("p_v9", "p_v8", f"p_ens{best_w}"):
        for thr in (0.545, 0.56, 0.58):
            for yrs, lab in (([2025], "2025"), ([2026], "2026"), ([2025, 2026], "2025-26")):
                n, wr, sc = stats(m, col, yrs, thr)
                out[f"{col}|{thr}|{lab}"] = [n, round(wr, 4), round(sc, 1)]
    sc_ens = sum(out[f"p_ens{best_w}|{t}|2025-26"][2] for t in (0.545, 0.56))
    sc_v9 = sum(out[f"p_v9|{t}|2025-26"][2] for t in (0.545, 0.56))
    sc_v8 = sum(out[f"p_v8|{t}|2025-26"][2] for t in (0.545, 0.56))
    out["decisao"] = "ENSEMBLE" if sc_ens > max(sc_v9, sc_v8) else ("V9" if sc_v9 > sc_v8 else "V8B")
    (ROOT / "reports" / "ensemble_eval.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k, v in out.items():
        print(k, v)
