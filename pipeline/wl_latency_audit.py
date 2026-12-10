"""Auditoria da whitelist na latencia REAL: entrada +2 s (preco da vela de 1 s), saida no fechamento seguinte (+300 s).

Periodo com velas de 1 s: jun-nov/2026. Regra de suspensao escolhida em jun-ago e julgada em set-nov:
  suspende (ativo, teoria) se WR jun-ago em +2 s < 53,76% com n >= 25.
Relata o efeito agregado em set-nov (mantidos x suspensos). Saida: reports/wl_latency_audit.json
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
BE = 0.5376
WLROWS = json.loads((ROOT / "reports" / "fast_whitelist.json").read_text(encoding="utf-8"))
V8THR = {(r["symbol"], r["tag"]): float(r.get("thr") or r.get("conf_min") or 0) for r in WLROWS}
o8 = pd.read_parquet(ROOT / "reports" / "v8cmp_oof_v8b.parquet")
o8["timestamp"] = pd.to_datetime(o8["timestamp"], utc=True)


def frame(sym):
    raw = pd.read_parquet(H / f"{sym}_5m.parquet")
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    raw = raw[raw["timestamp"] >= "2026-05-20"].reset_index(drop=True)
    one = pd.read_parquet(H / "s1full" / f"{sym}_1s.parquet")
    one["timestamp"] = pd.to_datetime(one["timestamp"], utc=True)
    one = one.set_index("timestamp")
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
    return raw, one["close"]


rows = []
for sym in sorted({r["symbol"] for r in WLROWS}):
    p5 = H / f"{sym}_5m.parquet"
    if not p5.exists() or not (H / "s1full" / f"{sym}_1s.parquet").exists():
        continue
    raw, c1 = frame(sym)
    f = F._rich_features(raw).reset_index(drop=True)
    fs = add_sim10_window_features(f, include_lags=False)
    ts = pd.to_datetime(f["timestamp"], utc=True)
    win0 = ts >= pd.Timestamp("2026-06-01", tz="UTC")
    for r in [x for x in WLROWS if x["symbol"] == sym]:
        th = r["tag"]
        if th in ("CLIMAX", "EXHAUST"):
            sig = np.where(f["doc_tag"].values == th, f["doc_dir"].values, 0)
        elif th in TA.THEORIES:
            sig = np.sign(TA.THEORIES[th](f).fillna(0).values).astype(int)
        elif th in S10.THEORIES:
            sig = np.sign(S10.THEORIES[th](fs).values).astype(int)
        elif th.lower().startswith("v8b"):
            o = o8[o8["symbol"] == sym].set_index("timestamp")["p_up"]
            p = o.reindex(ts).values
            conf = np.maximum(p, 1 - p)
            cf = np.nan_to_num(conf)
            ok = ((cf >= 0.545) & (cf < 0.56)) if "exp" in th.lower() else (cf >= 0.56)
            sig = np.where(ok, np.where(p >= 0.5, 1, -1), 0)
        else:
            continue
        m = (sig != 0) & win0.values
        if m.sum() == 0:
            continue
        B = ts[m] + pd.Timedelta(minutes=5)
        en = c1.reindex(B + pd.Timedelta(seconds=2)).values
        ex = c1.reindex(B + pd.Timedelta(seconds=299)).values
        d = sig[m]
        win = np.where(d == 1, ex > en, ex < en).astype(float)
        win[np.isnan(en) | np.isnan(ex)] = np.nan
        rows.append(pd.DataFrame({"symbol": sym, "tag": th, "status": r.get("status", "validada"), "t": B, "dir": d, "win": win}))
    print(sym, "ok", flush=True)
df = pd.concat(rows, ignore_index=True).dropna(subset=["win"])
df.to_parquet(ROOT / "reports" / "wl_latency_signals.parquet", index=False)
cal = df[df["t"] < "2026-09-01"]
tst = df[df["t"] >= "2026-09-01"]
g_cal = cal.groupby(["symbol", "tag"])["win"].agg(["size", "mean"])
g_tst = tst.groupby(["symbol", "tag"])["win"].agg(["size", "mean"])
g_all = df.groupby(["symbol", "tag"])["win"].agg(["size", "mean"])
susp = g_cal[(g_cal["size"] >= 25) & (g_cal["mean"] < BE)].index
kept_t = tst[~pd.MultiIndex.from_frame(tst[["symbol", "tag"]]).isin(susp)]
susp_t = tst[pd.MultiIndex.from_frame(tst[["symbol", "tag"]]).isin(susp)]
print(f"\nTeste set-nov: todos n={len(tst)} WR={tst['win'].mean():.4f} | mantidos n={len(kept_t)} WR={kept_t['win'].mean():.4f} | "
      f"suspensos n={len(susp_t)} WR={susp_t['win'].mean() if len(susp_t) else float('nan'):.4f}")
tab = g_all.join(g_cal, rsuffix="_junago").join(g_tst, rsuffix="_setnov").round(4)
tab.columns = ["n_total", "wr_total", "n_junago", "wr_junago", "n_setnov", "wr_setnov"]
tab["suspender_pela_regra"] = tab.index.isin(susp)
print(tab.sort_values("wr_total").to_string())
out = {"teste_setnov": {"todos": [len(tst), round(float(tst["win"].mean()), 4)],
                        "mantidos": [len(kept_t), round(float(kept_t["win"].mean()), 4)],
                        "suspensos": [len(susp_t), round(float(susp_t["win"].mean()), 4) if len(susp_t) else None]},
       "tabela": tab.reset_index().to_dict("records")}
(ROOT / "reports" / "wl_latency_audit.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
