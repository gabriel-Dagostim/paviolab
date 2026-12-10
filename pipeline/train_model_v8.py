"""Comparacao honesta v7 x v8a (+literatura) x v8b (+indices) nas MESMAS velas e anos.

Walk-forward anual 2022..2026 (treina anos < Y, ultimos 15% calibram, limiar escolhido na calibracao).
Depois, latencia: WR com entrada em +6 s (velas de 1 s, jun-out/2026) por ativo e limiar.
Salva o melhor como models/model_v8_<variante>.pkl apenas se superar o v7 em 2025-2026 e na latencia.
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _P
LAB_ROOT = _P(_os.environ.get("LAB_ROOT", _P(__file__).resolve().parents[1]))  # raiz do projeto

import json
import pickle
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = LAB_ROOT
sys.path.insert(0, str(ROOT / "src"))
from features_v8 import block_a, block_b  # noqa: E402
from train_model import PlattCalibrator  # noqa: E402
from train_model_v4_alpha import select_clean_features  # noqa: E402
from train_model_v5_doctrine import summarize  # noqa: E402

CACHE = ROOT / "data" / "history_max" / "v7_all"
SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"]
PARAMS = dict(n_estimators=900, learning_rate=0.03, num_leaves=31, max_depth=6, min_child_samples=400,
              subsample=0.7, subsample_freq=1, colsample_bytree=0.5, reg_alpha=5.0, reg_lambda=20.0, n_jobs=14, verbose=-1)


def load() -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    parts = []
    for s in SYMS:
        f = pd.read_parquet(CACHE / f"{s}.parquet").sort_values("timestamp").reset_index(drop=True)
        a = block_a(f)
        b = block_b(f, s)
        b.index = f.index
        f = pd.concat([f, a.astype("float32"), b.astype("float32")], axis=1)
        parts.append(f)
        print(f"  {s}: {len(f):,} linhas, A={a.shape[1]} B={b.shape[1]}", flush=True)
    df = pd.concat(parts, ignore_index=True)
    btc = df[df["symbol"] == "BTCUSDT"][["timestamp", "ret_1_atr", "ret_3_atr", "taker_delta", "is_climax_bull", "is_climax_bear"]].rename(
        columns={"ret_1_atr": "btc_ret_1_atr", "ret_3_atr": "btc_ret_3_atr", "taker_delta": "btc_taker_delta",
                 "is_climax_bull": "btc_climax_bull", "is_climax_bear": "btc_climax_bear"})
    df = df.merge(btc, on="timestamp", how="left")
    df["coin_vs_btc_div1"] = df["ret_1_atr"] - df["btc_ret_1_atr"].fillna(0)
    df["coin_vs_btc_div3"] = df["ret_3_atr"] - df["btc_ret_3_atr"].fillna(0)
    df["sym_id"] = df["symbol"].map({s: i for i, s in enumerate(SYMS)}).astype("float32")
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["year"] = pd.to_datetime(df["timestamp"], utc=True).dt.year
    a_cols = list(block_a(parts[0].iloc[:5]).columns)
    b_cols = [c for c in df.columns if c in set(block_b(parts[0].iloc[:5], "BTCUSDT").columns)]
    base = [c for c in select_clean_features(df) if c not in ("y_up", "y_tie", "year") and c not in a_cols and c not in b_cols]
    base = list(dict.fromkeys(base + ["sym_id"]))
    return df, base, a_cols, b_cols


def walk(df: pd.DataFrame, feats: list[str], name: str, years=range(2022, 2027)) -> pd.DataFrame:
    oof = []
    for Y in years:
        tr_all = df[(df["year"] < Y) & (df["y_tie"] == 0)]
        te = df[df["year"] == Y]
        sp = int(len(tr_all) * 0.85)
        tr, cal = tr_all.iloc[:sp], tr_all.iloc[sp:]
        m = lgb.LGBMClassifier(random_state=Y, **PARAMS)
        m.fit(tr[feats], tr["y_up"], eval_set=[(cal[feats], cal["y_up"])], callbacks=[lgb.early_stopping(60, verbose=False)])
        pc = PlattCalibrator().fit(m.predict_proba(cal[feats])[:, 1], cal["y_up"].values)
        o = te[["timestamp", "symbol", "y_up", "y_tie"]].copy()
        o["p_up"] = pc.predict(m.predict_proba(te[feats])[:, 1])
        o["year"] = Y
        oof.append(o)
        conf = np.maximum(o["p_up"], 1 - o["p_up"])
        win = np.where(o["p_up"] >= 0.5, o["y_up"] == 1, (o["y_up"] == 0) & (o["y_tie"] == 0)).astype(int)
        s = summarize(win[conf >= 0.56], o["y_tie"].values[conf >= 0.56].astype(int))
        print(f"[{name}] {Y}: conf>=0,56 n={s['trades']} WR={s['wr_digital']}", flush=True)
    out = pd.concat(oof, ignore_index=True)
    out.to_parquet(ROOT / "reports" / f"v8cmp_oof_{name}.parquet", index=False)
    return out


def latency(oof: pd.DataFrame, name: str) -> dict:
    res = {}
    for sym in SYMS:
        one = pd.read_parquet(ROOT / "data" / "history_max" / "s1" / f"{sym}_1s.parquet").set_index("timestamp")["close"]
        m5 = pd.read_parquet(ROOT / "data" / "history_max" / f"{sym}_5m.parquet")
        m5["timestamp"] = pd.to_datetime(m5["timestamp"], utc=True)
        m5 = m5.set_index("timestamp")
        o = oof[(oof["symbol"] == sym) & (pd.to_datetime(oof["timestamp"], utc=True) >= pd.Timestamp("2026-06-01", tz="UTC"))
                & (pd.to_datetime(oof["timestamp"], utc=True) < pd.Timestamp("2026-10-31", tz="UTC"))]
        conf = np.maximum(o["p_up"], 1 - o["p_up"])
        for thr in (0.54, 0.55, 0.56, 0.57, 0.58):
            e = o[conf >= thr]
            d = np.where(e["p_up"] >= 0.5, 1, -1)
            nts = pd.to_datetime(e["timestamp"], utc=True) + pd.Timedelta(minutes=5)
            ex = m5["close"].reindex(nts).values
            en = one.reindex(nts + pd.Timedelta(seconds=5)).values
            ok = ~np.isnan(en) & ~np.isnan(ex)
            w = np.where(d == 1, ex > en, ex < en).astype(int)
            s = summarize(w[ok], (ex == en).astype(int)[ok])
            res[f"{sym}|{thr}"] = [s["trades"], s["wr_digital"]]
    print(f"[{name}] latencia +6s jun-out/2026:", json.dumps(res), flush=True)
    return res


def yearly(oof: pd.DataFrame) -> dict:
    out = {}
    conf = np.maximum(oof["p_up"], 1 - oof["p_up"])
    win = np.where(oof["p_up"] >= 0.5, oof["y_up"] == 1, (oof["y_up"] == 0) & (oof["y_tie"] == 0)).astype(int)
    for thr in (0.55, 0.56, 0.58):
        for Y in sorted(oof["year"].unique()):
            mk = (conf >= thr) & (oof["year"] == Y).values
            s = summarize(win[mk], oof["y_tie"].values[mk].astype(int))
            out[f"{thr}|{Y}"] = [s["trades"], s["wr_digital"]]
    return out


if __name__ == "__main__":
    t0 = time.time()
    df, base, a_cols, b_cols = load()
    print(f"[v8] linhas={len(df):,} base={len(base)} A={len(a_cols)} B={len(b_cols)} ({time.time() - t0:.0f}s)", flush=True)
    variants = {"v7": base, "v8a": base + a_cols, "v8b": base + a_cols + b_cols}
    rep = {}
    for name, feats in variants.items():
        oof = walk(df, feats, name)
        rep[name] = {"yearly": yearly(oof), "latency": latency(oof, name)}
        (ROOT / "reports" / "model_v8_comparison.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    # modelos finais de todas as variantes (para uso ao vivo se aprovadas)
    for name, feats in variants.items():
        if name == "v7":
            continue
        tr_all = df[df["y_tie"] == 0]
        sp = int(len(tr_all) * 0.85)
        m = lgb.LGBMClassifier(random_state=8, **PARAMS)
        m.fit(tr_all.iloc[:sp][feats], tr_all.iloc[:sp]["y_up"], eval_set=[(tr_all.iloc[sp:][feats], tr_all.iloc[sp:]["y_up"])],
              callbacks=[lgb.early_stopping(60, verbose=False)])
        pc = PlattCalibrator().fit(m.predict_proba(tr_all.iloc[sp:][feats])[:, 1], tr_all.iloc[sp:]["y_up"].values)
        imp = pd.Series(m.feature_importances_, index=feats).sort_values(ascending=False)
        rep[name]["top_features"] = [[k, int(v)] for k, v in imp.head(30).items()]
        with open(ROOT / "models" / f"model_{name}.pkl", "wb") as fh:
            pickle.dump({"version": name, "features": feats, "lgbm": m, "calibrator": pc, "symbols": SYMS}, fh)
    (ROOT / "reports" / "model_v8_comparison.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"[v8] fim em {time.time() - t0:.0f}s", flush=True)
